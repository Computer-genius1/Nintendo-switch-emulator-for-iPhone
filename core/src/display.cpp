// The Android-style buffer queue that programs use to hand finished frames to the screen.
#include "system.h"
#include <algorithm>

namespace {
struct ParcelReader {
    const std::vector<u8>& d;
    size_t pos = 0, end = 0;
    explicit ParcelReader(const std::vector<u8>& v) : d(v) {
        u32 h[2] = {};
        if (d.size() >= 16) std::memcpy(h, d.data(), 8);
        if (h[1] <= d.size() && h[0] <= d.size() - h[1]) { pos = h[1]; end = pos + h[0]; }
        i32();                                      // strict mode policy
        s32 len = i32();                            // interface name, UTF-16 with terminator
        skip((size_t(std::max(len, 0)) + 1) * 2);
    }
    void skip(size_t n) { pos = std::min(end, pos + std::min((n + 3) & ~size_t(3), d.size())); }
    s32 i32() { s32 v = 0; if (pos + 4 <= end) { std::memcpy(&v, &d[pos], 4); pos += 4; } return v; }
    std::vector<u8> flat() {
        u32 n = u32(i32());
        i32();                                      // file descriptor count
        n = u32(std::min<size_t>(n, end - pos));
        std::vector<u8> r(d.begin() + long(pos), d.begin() + long(pos + n));
        skip(n);
        return r;
    }
};
struct ParcelWriter {
    std::vector<u8> d = std::vector<u8>(16);
    template <class T> void put(const T& v) { size_t n = d.size(); d.resize(n + sizeof v); std::memcpy(&d[n], &v, sizeof v); }
    std::vector<u8> finish() {
        u32 h[4] = {u32(d.size() - 16), 16, 0, u32(d.size())};
        std::memcpy(d.data(), h, 16);
        return d;
    }
};
constexpr s32 kBadValue = -22, kWouldBlock = -11;
u32 field(const std::vector<u8>& g, size_t off) { u32 v = 0; if (off + 4 <= g.size()) std::memcpy(&v, &g[off], 4); return v; }
} // namespace

void Display::update_event() {
    // Signalled exactly while a buffer can be dequeued.
    bool can = !free_order.empty();
    if (can && !buffer_event->set) sys.kernel.signal(*buffer_event);
    else if (!can) buffer_event->set = false;
}

void Display::reset() {
    for (auto& s : slots) s = {};
    queue.clear();
    free_order.clear();
    update_event();
}

std::vector<u8> Display::transact(u32 code, const std::vector<u8>& parcel) {
    ParcelReader in(parcel);
    ParcelWriter out;
    auto status_only = [&](s32 s) { out.put<s32>(s); return out.finish(); };
    auto queue_info = [&] { out.put<u32>(1280); out.put<u32>(720); out.put<u32>(0); out.put<u32>(u32(queue.size())); };
    s32 slot = -1;
    auto valid = [&](Slot::S want) { return slot >= 0 && slot < 64 && slots[slot].state == want; };
    switch (code) {
    case 1:     // request buffer: the caller already owns the memory, so nothing to return
        slot = in.i32();
        out.put<u32>(0);
        return status_only(slot >= 0 && slot < 64 && slots[slot].state != Slot::Empty ? 0 : kBadValue);
    case 3: {   // dequeue
        s32 status = kWouldBlock;
        if (!free_order.empty()) { slot = free_order.front(); free_order.pop_front(); slots[slot].state = Slot::Dequeued; status = 0; }
        update_event();
        out.put<s32>(slot);
        out.put<u32>(1);                 // has a (signalled) fence
        out.put<u32>(36); out.put<u32>(0);
        for (int i = 0; i < 9; i++) out.put<u32>(0);
        return status_only(status);
    }
    case 7: {   // queue
        slot = in.i32();
        bool ok = valid(Slot::Dequeued);
        if (ok) {
            auto info = in.flat();
            for (u32 i = 0; i < 4; i++) slots[slot].crop[i] = s32(field(info, 12 + i * 4));
            slots[slot].transform = field(info, 32);
            slots[slot].state = Slot::Queued;
            queue.push_back(slot);
        }
        queue_info();
        return status_only(ok ? 0 : kBadValue);
    }
    case 4: case 8:   // detach, cancel
        slot = in.i32();
        if (valid(Slot::Dequeued)) {
            if (code == 4) slots[slot] = {}; else { slots[slot].state = Slot::Free; free_order.push_front(slot); }
            update_event();
        }
        return status_only(0);
    case 9: {   // query
        s32 what = in.i32();
        out.put<s32>(what == 0 ? 1280 : what == 1 ? 720 : what == 2 ? 1 : 0);
        return status_only(0);
    }
    case 10: queue_info(); return status_only(0);   // connect
    case 11: reset(); return status_only(0);        // disconnect
    case 14: {  // set preallocated buffer
        slot = in.i32();
        if (slot < 0 || slot >= 64) return status_only(kBadValue);
        std::erase(free_order, slot);
        std::erase(queue, slot);
        slots[slot] = {};
        if (in.i32()) { slots[slot].state = Slot::Free; slots[slot].gbuf = in.flat(); free_order.push_back(slot); }
        update_event();
        return status_only(0);
    }
    }
    sys.log_once("unimplemented buffer queue transaction " + std::to_string(code));
    return status_only(-38);
}

void Display::vsync() {
    sys.kernel.signal(*vsync_event);
    if (queue.empty()) return;
    int slot = queue.front();
    queue.pop_front();
    present(slots[slot]);
    int configured = 0;
    for (int i = 0; i < 64; i++) {
        configured += slots[i].state != Slot::Empty;
        if (slots[i].state == Slot::Front) { slots[i].state = Slot::Free; free_order.push_back(i); }
    }
    slots[slot].state = Slot::Front;
    if (configured == 1) { slots[slot].state = Slot::Free; free_order.push_back(slot); }   // single-buffered
    update_event();
}

/// Copies a finished surface out of guest memory, undoing the GPU's block-linear layout.
void Display::present(const Slot& slot) {
    const std::vector<u8>& g = slot.gbuf;
    u32 map = field(g, 44), width = field(g, 92), height = field(g, 96), layout = field(g, 108), pitch = field(g, 112),
        offset = field(g, 120), bh = field(g, 128), format = field(g, 16);
    auto m = maps.find(map);
    if (m == maps.end() || !width || !height || width > 4096 || height > 4096 || bh > 5) return;
    u32 bpp = format == 4 || format == 6 || format == 7 ? 2 : 4;
    if (pitch < width * bpp || pitch > 0x10000) return;
    u64 base = m->second.addr + offset;
    const Memory& mem = sys.kernel.mem;
    std::vector<u32> img(size_t(width) * height);
    std::vector<u8> line(pitch + 64);
    try {
        for (u32 y = 0; y < height; y++) {
            u32 row_bytes = width * bpp;
            if (layout == 3) {
                u32 block = 8u << bh;
                u64 row = u64(y / block) * (pitch / 64) * block * 64 + (y % block / 8) * 512;
                u32 sub = (y % 8 / 2) * 64 + (y & 1) * 16;
                for (u32 x = 0; x < row_bytes; x += 16) {
                    u64 a = base + row + u64(x / 64) * block * 64 + sub + (x % 64 / 32) * 256 + (x % 32 / 16) * 32;
                    auto v = mem.read<V128>(a);
                    std::memcpy(&line[x], &v, 16);
                }
            } else mem.read_block(base + u64(y) * pitch, line.data(), row_bytes);
            u32* dst = &img[size_t(y) * width];
            if (bpp == 4) {
                std::memcpy(dst, line.data(), row_bytes);
                if (format == 5) for (u32 x = 0; x < width; x++) dst[x] = (dst[x] & 0xff00ff00) | (dst[x] >> 16 & 0xff) | (dst[x] & 0xff) << 16;
                for (u32 x = 0; x < width; x++) dst[x] |= 0xff000000;
            } else for (u32 x = 0; x < width; x++) {
                u16 p; std::memcpy(&p, &line[x * 2], 2);
                u32 r, gr, b;
                if (format == 4) { r = (p >> 11) * 255 / 31; gr = (p >> 5 & 63) * 255 / 63; b = (p & 31) * 255 / 31; }
                else if (format == 6) { r = (p >> 11) * 255 / 31; gr = (p >> 6 & 31) * 255 / 31; b = (p >> 1 & 31) * 255 / 31; }
                else { r = (p & 15) * 17; gr = (p >> 4 & 15) * 17; b = (p >> 8 & 15) * 17; }
                dst[x] = r | gr << 8 | b << 16 | 0xff000000;
            }
        }
    } catch (GuestFault&) { sys.log_once("frame buffer is not mapped"); return; }
    // Crop, then mirror: OpenGL programs hand over images whose first row is the bottom one.
    u32 cx = 0, cy = 0, cw = width, ch = height;
    const s32* c = slot.crop;
    if (c[0] >= 0 && c[1] >= 0 && c[2] > c[0] && c[3] > c[1] && u32(c[2]) <= width && u32(c[3]) <= height) { cx = u32(c[0]); cy = u32(c[1]); cw = u32(c[2] - c[0]); ch = u32(c[3] - c[1]); }
    bool mirror_x = slot.transform & 1, mirror_y = slot.transform & 2;
    if (cw != width || ch != height || mirror_x || mirror_y) {
        std::vector<u32> o(size_t(cw) * ch);
        for (u32 y = 0; y < ch; y++) {
            const u32* src = &img[size_t(cy + (mirror_y ? ch - 1 - y : y)) * width + cx];
            u32* dst = &o[size_t(y) * cw];
            if (mirror_x) std::reverse_copy(src, src + cw, dst); else std::copy(src, src + cw, dst);
        }
        img.swap(o);
        width = cw; height = ch;
    }
    std::lock_guard lock(sys.host_lock);
    sys.frame.width = width;
    sys.frame.height = height;
    sys.frame.rgba.swap(img);
    sys.frame.serial++;
}
