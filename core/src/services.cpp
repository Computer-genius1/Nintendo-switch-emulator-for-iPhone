// High-level implementations of the system services homebrew relies on.
#include "gpu.h"
#include "system.h"
#include <algorithm>
#include <cmath>
#include <ctime>

namespace {
Result result_none() { return 0; }
ServiceRef stub(const char* n) { return service(n, [n](IpcContext& c) { return unknown_command(c, n); }); }
Result object(IpcContext& c, ServiceRef s) { c.out_objects.push_back(std::move(s)); return 0; }
template <class T> Result value(IpcContext& c, T v) { c.push(v); return 0; }

// ---- Application manager ----
constexpr u64 kAruid = 0x51, kLayerId = 1;

ServiceRef common_state() {
    return service("am:ICommonStateGetter", [](IpcContext& c) -> Result {
        System& s = c.sys;
        switch (c.command) {
        case 0: c.out_copy.push_back(s.applet_event); return 0;
        case 1: {
            if (s.applet_messages.empty()) return make_result(128, 3);
            c.push(s.applet_messages.front());
            s.applet_messages.pop_front();
            s.applet_event->set = !s.applet_messages.empty();
            return 0;
        }
        case 5: return value<u8>(c, 0);           // handheld
        case 6: return value<u32>(c, 0);
        case 7: return value<u8>(c, 0);
        case 8: return value<u8>(c, 0);
        case 9: return value<u8>(c, 1);           // in focus
        case 13: case 61: c.out_copy.push_back(std::make_shared<KEvent>()); return 0;
        case 50: case 55: return value<u8>(c, 0);
        case 60: c.push<u32>(1280); c.push<u32>(720); return 0;
        case 53: for (int i = 0; i < 4; i++) c.push<u32>(0); return 0;
        case 10: case 11: case 12: case 52: case 66: case 67: case 90: return 0;
        case 91: return value<u32>(c, 0x00020003);
        }
        return unknown_command(c, "am:ICommonStateGetter");
    });
}
ServiceRef self_controller() {
    return service("am:ISelfController", [](IpcContext& c) -> Result {
        switch (c.command) {
        case 0: c.sys.kernel.finished = true; return 0;
        case 1: case 2: case 3: case 4: case 10: case 11: case 12: case 13: case 14: case 15: case 16: case 17: case 18: case 19: case 20:
        case 45: case 50: case 51: case 60: case 61: case 62: case 64: case 65: case 68: case 72: case 80: case 100: case 120: return 0;
        case 9: {                                  // a library applet may be started now: always
            auto e = std::make_shared<KEvent>();
            e->set = true;
            c.out_copy.push_back(e);
            return 0;
        }
        case 91: c.out_copy.push_back(std::make_shared<KEvent>()); return 0;
        case 40: return value<u64>(c, kLayerId);
        case 63: return value<u32>(c, 0);
        case 67: case 69: return value<u8>(c, 0);
        case 90: return value<u64>(c, 0);
        }
        return unknown_command(c, "am:ISelfController");
    });
}
ServiceRef app_functions() {
    return service("am:IApplicationFunctions", [](IpcContext& c) -> Result {
        switch (c.command) {
        case 1: {
            if (c.arg<u32>() != 2) return make_result(128, 2);       // no launch parameter
            std::vector<u8> d(0x88);                                 // the preselected user
            u32 magic = 0xc79497ca;
            auto u = user_id();
            std::memcpy(d.data(), &magic, 4); d[4] = 1; std::memcpy(&d[8], u.data(), 16);
            return object(c, make_applet_storage(std::move(d)));
        }
        case 20: ensure_saves(c.sys); return value<u64>(c, 0);
        case 21: return value<u64>(c, 0x53552d6e65);   // "en-US"
        case 22: case 30: case 31: case 32: case 33: case 60: case 66: case 67: case 68: case 70: case 100: case 101: case 102: case 1000: case 72: case 80: case 90: case 131: case 170:
        case 25: case 110: case 111: case 121: case 124: case 181: case 190: return 0;
        case 26: case 28: case 35: c.push<u64>(64 << 20); c.push<u64>(16 << 20); return 0;     // save sizes: no real limit
        case 29: c.push<u32>(0); c.push<u32>(0); c.push<u64>(0); return 0;
        case 122: case 151: return make_result(128, 3);     // no data waiting
        case 23: for (char ch : c.sys.version) c.push(ch); return 0;
        case 40: return value<u8>(c, 1);
        case 50: c.push<u64>(0); c.push<u64>(0); return 0;
        case 65: return value<u8>(c, 0);
        case 123: return value<s32>(c, -1);
        case 130: case 140: case 150: case 160: c.out_copy.push_back(std::make_shared<KEvent>()); return 0;
        case 200: return value<u32>(c, 0);
        }
        return unknown_command(c, "am:IApplicationFunctions");
    });
}
ServiceRef window_controller() {
    return service("am:IWindowController", [](IpcContext& c) -> Result {
        switch (c.command) {
        case 1: case 2: return value<u64>(c, kAruid);
        case 10: case 11: case 12: case 20: case 21: return 0;
        }
        return unknown_command(c, "am:IWindowController");
    });
}
ServiceRef applet_proxy() {
    return service("am:IApplicationProxy", [](IpcContext& c) -> Result {
        switch (c.command) {
        case 0: return object(c, common_state());
        case 1: return object(c, self_controller());
        case 2: return object(c, window_controller());
        case 3: return object(c, service("am:IAudioController", [](IpcContext& a) -> Result {
            if (a.command == 1 || a.command == 2) return value<float>(a, 1.0f);
            if (a.command <= 4) return 0;
            return unknown_command(a, "am:IAudioController");
        }));
        case 4: return object(c, stub("am:IDisplayController"));
        case 11: return object(c, make_applet_creator());
        case 20: return object(c, app_functions());
        case 1000: return object(c, stub("am:IDebugFunctions"));
        }
        return unknown_command(c, "am:IApplicationProxy");
    });
}

// ---- Settings ----
constexpr const char* kLanguages[] = {"ja", "en-US", "fr", "de", "it", "es", "zh-CN", "ko", "nl", "pt", "ru", "zh-TW", "en-GB", "fr-CA", "es-419", "zh-Hans", "zh-Hant", "pt-BR"};
u64 lang_code(size_t i) { u64 v = 0; std::memcpy(&v, kLanguages[i], strlen(kLanguages[i])); return v; }
Result settings(IpcContext& c) {
    switch (c.command) {
    case 0: return value<u64>(c, lang_code(1));
    case 1: case 5: {
        std::vector<u64> l;
        for (size_t i = 0; i < std::size(kLanguages); i++) l.push_back(lang_code(i));
        u32 n = c.out_bufs.empty() ? 0 : u32(std::min<u64>(l.size(), c.out_bufs[0].size / 8));
        c.write_buf(0, l.data(), n * 8);
        return value<u32>(c, n);
    }
    case 2: { u32 i = c.arg<u32>(); return i < std::size(kLanguages) ? value<u64>(c, lang_code(i)) : make_result(105, 625); }
    case 3: case 6: return value<u32>(c, std::size(kLanguages));
    case 4: return value<u32>(c, 1);   // region: Americas
    case 7: return value<u32>(c, 1);
    case 8: return value<u8>(c, 0);
    }
    return unknown_command(c, "set");
}
Result system_settings(IpcContext& c) {
    switch (c.command) {
    case 3: case 4: {
        u8 fw[0x100] = {13, 2, 1};
        std::strcpy(reinterpret_cast<char*>(fw + 0x68), "13.2.1");
        std::strcpy(reinterpret_cast<char*>(fw + 0x80), "Homebrew environment 13.2.1");
        c.write_buf(0, fw, sizeof fw);
        return 0;
    }
    case 23: return value<u32>(c, 1);   // dark theme
    }
    return unknown_command(c, "set:sys");
}

// ---- Clock ----
struct Calendar { u16 year; u8 month, day, hour, minute, second, pad; u32 wday, yday; char zone[8]; u32 dst; s32 offset; };
Calendar to_calendar(u64 posix) {
    time_t t = time_t(posix);
    tm l{};
    localtime_r(&t, &l);
    Calendar r{u16(l.tm_year + 1900), u8(l.tm_mon + 1), u8(l.tm_mday), u8(l.tm_hour), u8(l.tm_min), u8(l.tm_sec), 0, u32(l.tm_wday), u32(l.tm_yday), {}, u32(l.tm_isdst > 0), s32(l.tm_gmtoff)};
    if (l.tm_zone) strncpy(r.zone, l.tm_zone, 7);
    return r;
}
Result time_zone(IpcContext& c) {
    switch (c.command) {
    case 0: { char n[0x24] = "UTC"; for (char ch : n) c.push(ch); return 0; }
    case 2: return value<u32>(c, 1);
    case 4: { std::vector<u8> z(0x4000); c.write_buf(0, z.data(), z.size()); return 0; }
    case 100: case 101: return value(c, to_calendar(c.arg<u64>()));
    case 201: case 202: {
        auto a = c.arg<Calendar>();
        tm l{};
        l.tm_year = a.year - 1900; l.tm_mon = a.month - 1; l.tm_mday = a.day; l.tm_hour = a.hour; l.tm_min = a.minute; l.tm_sec = a.second; l.tm_isdst = -1;
        u64 t = u64(mktime(&l));
        c.write_buf(0, &t, 8);
        return value<u32>(c, 1);
    }
    }
    return unknown_command(c, "time:ITimeZoneService");
}
ServiceRef time_service() {
    return service("time", [](IpcContext& c) -> Result {
        switch (c.command) {
        case 0: case 1: case 4: return object(c, service("time:ISystemClock", [](IpcContext& k) -> Result {
            if (k.command == 0) return value<u64>(k, u64(time(nullptr)));
            if (k.command == 1) return 0;   // the guest may not change the host clock
            return unknown_command(k, "time:ISystemClock");
        }));
        case 2: return object(c, service("time:ISteadyClock", [](IpcContext& k) -> Result {
            if (k.command == 0) { k.push<u64>(k.sys.kernel.now_ns() / 1000000000); k.push<u64>(1); k.push<u64>(0); return 0; }
            if (k.command == 200) return value<u64>(k, 0);
            return unknown_command(k, "time:ISteadyClock");
        }));
        case 3: return object(c, service("time:ITimeZoneService", time_zone));
        case 20: c.out_copy.push_back(c.sys.time_mem); return 0;
        }
        return unknown_command(c, "time");
    });
}

// ---- Input ----
void set_vibration(System& sys, u32 handle, Vibration v) {
    std::lock_guard lock(sys.host_lock);
    sys.vibration[handle >> 16 & 1] = v;
}
Result hid(IpcContext& c) {
    switch (c.command) {
    case 0: return object(c, service("hid:IAppletResource", [](IpcContext& r) -> Result {
        if (r.command) return unknown_command(r, "hid:IAppletResource");
        r.out_copy.push_back(r.sys.hid_mem);
        return 0;
    }));
    case 1: case 11: case 21: case 31: case 91: case 103: case 104: case 109:    // activate a device
    case 67: case 69: case 70: case 72: case 79: case 81: case 204: case 207: case 100: case 102: case 107: case 120: case 122: case 123: case 124: case 125: case 126: case 128: case 131:
    case 58: case 59: case 61: case 63: case 65: case 130: case 132: case 133: case 134: case 135: case 209: case 210: case 212: case 300: case 301: case 302: case 522: case 525: case 1000:
    case 303: case 304: case 305: case 306: case 307: case 309: case 310: return 0;
    case 101: return value<u32>(c, 0x1f);
    case 106: c.out_copy.push_back(std::make_shared<KEvent>()); return 0;
    case 108: return value<u64>(c, 1);
    case 121: return value<u64>(c, 0);
    case 200: c.push<u32>(1); c.push<u32>(c.arg<u32>() >> 16 & 1 ? 2 : 1); return 0;
    case 66: { std::lock_guard lock(c.sys.host_lock); c.sys.motion_wanted = true; return 0; }
    case 68: case 205: case 211: return value<u8>(c, 1);
    case 129: return value<u32>(c, 0);
    case 1001: return value<u64>(c, 2);
    case 71: c.push<float>(0.03f); c.push<float>(0.4f); return 0;
    case 80: return value<u32>(c, 1);
    case 82: {
        std::lock_guard lock(c.sys.host_lock);
        auto& g = c.sys.motion.gyro;
        return value<u8>(c, g[0] * g[0] + g[1] * g[1] + g[2] * g[2] < 1e-5f);
    }
    case 83: case 208: return value<u8>(c, 0);
    case 201: set_vibration(c.sys, c.arg<u32>(0), c.arg<Vibration>(4)); return 0;
    case 202: { std::lock_guard lock(c.sys.host_lock); return value(c, c.sys.vibration[c.arg<u32>() >> 16 & 1]); }
    case 206: {
        auto h = c.read_buf(0), v = c.read_buf(1);
        for (size_t i = 0; (i + 1) * 4 <= h.size() && (i + 1) * sizeof(Vibration) <= v.size(); i++) {
            u32 handle; Vibration x;
            std::memcpy(&handle, &h[i * 4], 4); std::memcpy(&x, &v[i * sizeof x], sizeof x);
            set_vibration(c.sys, handle, x);
        }
        return 0;
    }
    case 203: return object(c, service("hid:IActiveVibrationDeviceList", [](IpcContext&) { return result_none(); }));
    }
    return unknown_command(c, "hid");
}

// ---- Display ----
struct Binder : Service {
    const char* name() const override { return "vi:IHOSBinderDriver"; }
    Result handle(IpcContext& c) override {
        switch (c.command) {
        case 0: case 3: {
            auto out = c.sys.display.transact(c.arg<u32>(4), c.read_buf(0));
            c.write_buf(0, out.data(), out.size());
            return 0;
        }
        case 1: return 0;   // reference counts
        case 2: c.out_copy.push_back(c.sys.display.buffer_event); return 0;
        }
        return unknown_command(c, name());
    }
};
/// Flattened binder object naming the layer's graphic buffer producer.
Result write_native_window(IpcContext& c) {
    const u32 p[] = {0x28, 0x10, 0, 0x38, 2, 0, 1, 0, 0, 0, 0x70736964, 0x00007672, 0, 0};   // "dispdrv"
    c.write_buf(0, p, sizeof p);
    c.push<u64>(sizeof p);
    return 0;
}
Result display_service(IpcContext& c) {
    switch (c.command) {
    case 100: case 103: return object(c, std::make_shared<Binder>());
    case 101: case 102: return object(c, service("vi:display", display_service));
    case 1000: case 1010: case 1011: return value<u64>(c, 0);
    case 1020: case 2021: case 2031: case 2101: case 1101: case 2205: case 2011: case 6000: case 7000: case 4201: case 4205: return 0;
    case 1102: c.push<u64>(1280); c.push<u64>(720); return 0;
    case 1200: case 1202: return value<u64>(c, 0);
    case 1203: c.push<u32>(1280); c.push<u32>(720); return 0;
    case 2010: return value<u64>(c, kLayerId);
    case 2020: return write_native_window(c);
    case 2012: case 2030: case 2312: c.push<u64>(kLayerId); return write_native_window(c);
    case 2102: return value<u64>(c, 1);
    case 5202: c.out_copy.push_back(c.sys.display.vsync_event); return 0;
    }
    return unknown_command(c, "vi");
}

// ---- Graphics driver ----
struct NvDriver : Service {
    struct File {
        std::string path;
        std::shared_ptr<gpu::AddressSpace> as;
        std::shared_ptr<gpu::Channel> channel;
    };
    std::map<u32, File> files;
    u32 next = 1;
    const char* name() const override { return "nvdrv"; }
    static bool known(const std::string& p) {
        return p == "/dev/nvmap" || p == "/dev/nvhost-ctrl" || p == "/dev/nvhost-ctrl-gpu" || p == "/dev/nvhost-as-gpu" || p == "/dev/nvhost-gpu";
    }
    static u32 next_syncpt(System& sys) { return sys.next_syncpt < 192 ? sys.next_syncpt++ : 191; }

    // GPU address spaces
    u32 address_space(System& sys, File& f, u32 nr, std::vector<u8>& d) {
        auto rd = [&](size_t o) { u32 v = 0; if (o + 4 <= d.size()) std::memcpy(&v, &d[o], 4); return v; };
        auto rd64 = [&](size_t o) { return rd(o) | u64(rd(o + 4)) << 32; };
        auto wr64 = [&](size_t o, u64 v) { if (o + 8 <= d.size()) std::memcpy(&d[o], &v, 8); };
        gpu::AddressSpace& as = *f.as;
        switch (nr) {
        case 1: { auto c = files.find(rd(0)); if (c == files.end() || !c->second.channel) return 4; c->second.channel->as = f.as; return 0; }
        case 2: {
            u64 size = u64(rd(0)) * rd(4), a = as.alloc(size, rd(8) & 1 ? 0 : std::max<u64>(rd64(16), rd(4)), rd(8) & 1 ? rd64(16) : 0);
            if (!a) return 6;
            wr64(16, a);
            return 0;
        }
        case 3: {
            u64 a = rd64(0), size = u64(rd(8)) * rd(12);
            for (auto it = as.mappings.lower_bound(a); it != as.mappings.end() && it->first < a + size;) it = as.mappings.erase(it);
            as.unmap(a, size);
            as.free(a);
            return 0;
        }
        case 5: {
            auto it = as.mappings.find(rd64(0));
            if (it == as.mappings.end()) return 0;
            as.unmap(it->first, it->second.size);
            if (it->second.owns) as.free(it->first);
            as.mappings.erase(it);
            return 0;
        }
        case 6: {
            u32 flags = rd(0), handle = rd(8);
            u64 offset = rd64(16), size = rd64(24), at = rd64(32);
            if (flags & 0x100) {         // change part of an existing mapping
                auto it = as.mappings.upper_bound(at);
                if (it == as.mappings.begin()) return 4;
                --it;
                if (at + offset + size > it->first + it->second.size) return 4;
                return 0;                // only the memory kind changes, which has no effect here
            }
            auto m = sys.display.maps.find(handle);
            if (m == sys.display.maps.end() || !m->second.addr) return 4;
            u64 total = (u64(m->second.size) + 0xfff) & ~0xfffull;
            if (offset & 0xfff || offset >= total) return 4;
            if (!size) size = total - offset;
            size = (size + 0xfff) & ~0xfffull;
            if (size > total - offset) return 4;
            bool fixed = flags & 1;
            if (!fixed) at = as.alloc(size, std::max<u64>(rd(12), 0x10000));
            if (!at || at & 0xfff) return 6;
            u64 cpu = m->second.addr + offset;
            as.map(at, size, [&](u64 off) { return sys.kernel.mem.host_ptr(cpu + off); });
            as.mappings[at] = {size, handle, offset, !fixed};
            wr64(32, at);
            return 0;
        }
        case 8: {
            struct { u64 offset; u32 page, pad; u64 pages; } r[2] = {{0x4000000, 0x1000, 0, 0x3fbfff}, {0x400000000, 0x10000, 0, 0xfbffff}};
            if (d.size() >= 16 + sizeof r) std::memcpy(&d[16], r, sizeof r);
            return 0;
        }
        case 9: return 0;
        }
        return 1;
    }
    // Command submission: work is finished by the time the call returns.
    u32 channel(System& sys, File& f, u32 req, std::vector<u8>& d, const std::vector<u8>& extra) {
        auto rd = [&](size_t o) { u32 v = 0; if (o + 4 <= d.size()) std::memcpy(&v, &d[o], 4); return v; };
        auto wr = [&](size_t o, u32 v) { if (o + 4 <= d.size()) std::memcpy(&d[o], &v, 4); };
        gpu::Channel& ch = *f.channel;
        switch (req & 0xffff) {
        case 0x4801: case 0x4803: case 0x480b: case 0x480c: case 0x480d: case 0x4714: return 0;
        case 0x4809: wr(8, 1); wr(12, 0); return 0;
        case 0x4808: case 0x481b: {
            u32 n = rd(8), flags = rd(12), value = rd(20), before = sys.syncpts[ch.syncpt];
            const std::vector<u8>& list = (req & 0xff) == 8 ? d : extra;
            size_t at = (req & 0xff) == 8 ? 24 : 0;
            if (at > list.size() || n > (list.size() - at) / 8) return 4;
            if (!ch.as) return 4;
            for (u32 i = 0; i < n; i++) { u64 e; std::memcpy(&e, &list[at + i * 8], 8); ch.submit(e); }
            ch.finish();
            if (flags & 0x100) before += value;
            u32& now = sys.syncpts[ch.syncpt];
            if (s32(before - now) > 0) now = before;
            wr(16, ch.syncpt); wr(20, now);
            return 0;
        }
        case 0x4816: case 0x4817: std::fill(d.begin(), d.end(), u8(0)); return 0;
        case 0x481a: wr(12, ch.syncpt); wr(16, sys.syncpts[ch.syncpt]); return 0;
        }
        return 1;
    }
    u32 gpu_info(System& sys, u32 nr, std::vector<u8>& d) {
        auto put = [&](size_t at, const void* p, size_t n) { if (at + n <= d.size()) std::memcpy(&d[at], p, n); };
        switch (nr) {
        case 1: { u32 v = 0x1000; put(0, &v, 4); return 0; }
        case 2: { const u32 v[] = {0x20, 0x20, 0x400, 0x800, 0x20, 0x20, 0xc0, 0x20, 0x40, 0x10}; put(0, v, sizeof v); return 0; }
        case 3: case 4: return 0;
        case 5: {
            struct {
                u32 arch = 0x120, impl = 0xb, rev = 0xa1, gpcs = 1;
                u64 l2 = 0x40000, on_board = 0;
                u32 tpcs = 2, bus = 0x20, big_page = 0x20000, compression_page = 0x20000, pde = 0x1b, big_pages = 0x30000, gpc_mask = 1, sm = 0x503, spa = 0x503,
                    warps = 0x80, va_bits = 0x28, reserved = 0;
                u64 flags = 0x55;
                u32 twod = 0x902d, threed = 0xb197, compute = 0xb1c0, gpfifo = 0xb06f, inline_class = 0xa140, dma = 0xb0b5, fbps = 1, fbp_en = 0, ltc = 2, lts = 1,
                    tex_per_tpc = 0, max_gpc = 1, rop0 = 0x21d70, rop1 = 0;
                u64 name = 0x6230326d67, reserved2 = 0;
            } c;
            static_assert(sizeof c == 0xa0);
            u64 size = sizeof c;
            put(0, &size, 8);
            put(16, &c, sizeof c);
            return 0;
        }
        case 6: { u32 v = 3; put(d.size() >= 20 ? 16 : 8, &v, 4); return 0; }
        case 0x14: { const u32 v[] = {7, 1}; put(0, v, 8); return 0; }
        case 0x1c: { u64 t = sys.kernel.now_ns(); put(0, &t, 8); return 0; }
        }
        return 1;
    }

    u32 ioctl(System& sys, u32 fd, u32 req, std::vector<u8>& d, const std::vector<u8>& extra) {
        auto it = files.find(fd);
        if (it == files.end()) return 4;
        auto rd = [&](size_t o) { u32 v = 0; if (o + 4 <= d.size()) std::memcpy(&v, &d[o], 4); return v; };
        auto wr = [&](size_t o, u32 v) { if (o + 4 <= d.size()) std::memcpy(&d[o], &v, 4); };
        Display& disp = sys.display;
        const std::string& path = it->second.path;
        u32 nr = req & 0xff;
        if (path == "/dev/nvmap") {
            if (nr == 1) { u32 h = disp.next_map++; disp.maps[h].size = rd(0); wr(4, h); return 0; }
            u32 h = nr == 0xe ? rd(4) : rd(0);
            auto m = disp.maps.find(h);
            if (m == disp.maps.end()) return 4;
            switch (nr) {
            case 3: wr(4, h); return 0;
            case 4: m->second.align = rd(12); m->second.kind = rd(16) & 0xff; m->second.addr = rd(24) | u64(rd(28)) << 32; return 0;
            case 5: wr(16, m->second.size); disp.maps.erase(m); return 0;
            case 9: { u32 p = rd(4); wr(8, p == 1 ? m->second.size : p == 2 ? m->second.align : p == 5 ? m->second.kind : p == 4 ? 0x40000000 : 0); return 0; }
            case 0xe: wr(0, h); return 0;
            }
        } else if (path == "/dev/nvhost-ctrl") {
            u32 id = rd(0);
            if (nr == 0x14 && id < 192) { wr(4, sys.syncpts[id]); return 0; }
            if (nr == 0x15 && id < 192) { sys.syncpts[id]++; return 0; }
            if (nr >= 0x14 && nr <= 0x20) return 0;   // submitted work is always complete already
        }
        u32 e = 1;
        if (it->second.as) e = address_space(sys, it->second, nr, d);
        else if (it->second.channel) e = channel(sys, it->second, req, d, extra);
        else if (path == "/dev/nvhost-ctrl-gpu") e = gpu_info(sys, nr, d);
        if (e) sys.log_once("graphics driver request failed: " + path + " 0x" + hex(req) + ", error " + std::to_string(e));
        return e;
    }
    Result handle(IpcContext& c) override {
        switch (c.command) {
        case 0: {
            auto raw = c.read_buf(0);
            std::string path(raw.begin(), std::find(raw.begin(), raw.end(), 0));
            if (!known(path)) {
                c.sys.log_once("graphics device " + path + " is not supported");
                c.push<u32>(0); c.push<u32>(2);
                return 0;
            }
            File& f = files[next];
            f.path = path;
            if (path == "/dev/nvhost-as-gpu") f.as = std::make_shared<gpu::AddressSpace>();
            if (path == "/dev/nvhost-gpu") { f.channel = std::make_shared<gpu::Channel>(c.sys); f.channel->syncpt = next_syncpt(c.sys); }
            c.push<u32>(next++); c.push<u32>(0);
            return 0;
        }
        case 1: case 11: case 12: {
            u32 req = c.arg<u32>(4);
            auto d = c.read_buf(0);
            d.resize(req >> 16 & 0x3fff);
            u32 e = ioctl(c.sys, c.arg<u32>(0), req, d, c.command == 11 ? c.read_buf(1) : std::vector<u8>());
            if (req >> 31) c.write_buf(0, d.data(), d.size());
            return value<u32>(c, e);
        }
        case 2: files.erase(c.arg<u32>()); return value<u32>(c, 0);
        case 3: return value<u32>(c, 0);
        case 4: { c.out_copy.push_back(std::make_shared<KEvent>()); return value<u32>(c, 0); }
        case 8: case 13: return value<u32>(c, 0);
        }
        return unknown_command(c, name());
    }
};

// ---- Audio ----
/// Audio inputs and outputs take the same commands, two of them under other numbers.
ServiceRef open_audio(System& sys, u32 rate, bool capture) {
    auto a = std::make_shared<AudioOut>();
    a->rate = rate;
    a->capture = capture;
    std::erase_if(sys.audio, [](auto& w) { return w.expired(); });
    sys.audio.push_back(a);
    const char* name = capture ? "audin:IAudioIn" : "audout:IAudioOut";
    return service(name, [a, name](IpcContext& c) -> Result {
        static const u8 input[] = {0, 1, 2, 3, 4, 5, 6, 3, 7, 8, 7, 9, 12, 13, 11};      // the output's number for each of the input's
        u32 command = !a->capture ? c.command : c.command < std::size(input) ? input[c.command] : ~0u;
        switch (command) {
        case 0: return value<u32>(c, !a->started);
        case 1: a->started = true; a->front_end = 0; return 0;
        case 2: a->started = false; return 0;
        case 3: case 7: {
            struct { u64 next, buffer, capacity, size, offset; } b{};
            auto raw = c.read_buf(0);
            std::memcpy(&b, raw.data(), std::min(raw.size(), sizeof b));
            if (a->queue.size() >= 32) return make_result(153, 8);
            if (b.size > 16 << 20) return make_result(153, 7);
            a->queue.push_back({c.arg<u64>(), b.buffer + b.offset, b.size});
            return 0;
        }
        case 4: c.out_copy.push_back(a->event); return 0;
        case 5: case 8: {
            std::vector<u64> tags;
            size_t cap = c.out_bufs.empty() ? 0 : c.out_bufs[0].size / 8;
            while (!a->released.empty() && tags.size() < cap) { tags.push_back(a->released.front()); a->released.pop_front(); }
            u32 n = u32(tags.size());
            if (tags.empty()) tags.push_back(0);
            c.write_buf(0, tags.data(), tags.size() * 8);
            return value<u32>(c, n);
        }
        case 6: { u64 t = c.arg<u64>(); bool f = false; for (auto& b : a->queue) f |= b.tag == t; return value<u8>(c, f); }
        case 9: return value<u32>(c, u32(a->queue.size()));
        case 10: return value<u64>(c, a->played);
        case 11: { bool any = !a->queue.empty(); for (auto& b : a->queue) a->released.push_back(b.tag); a->queue.clear(); a->front_end = 0; if (any) c.sys.kernel.signal(*a->event); return value<u8>(c, any); }
        case 12: a->volume = c.arg<float>(); return 0;
        case 13: return value<float>(c, a->volume);
        }
        return unknown_command(c, name);
    });
}
Result audio_out(IpcContext& c) {
    char dev[0x100] = "DeviceOut";
    switch (c.command) {
    case 0: case 2: c.write_buf(0, dev, sizeof dev); return value<u32>(c, 1);
    case 1: case 3: {
        u32 rate = c.arg<u32>(0), ch = c.arg<u32>(4) & 0xffff;
        if (rate && rate != 48000) return make_result(153, 3);
        if (ch && ch != 2) return make_result(153, 4);
        c.write_buf(0, dev, sizeof dev);
        c.push<u32>(48000); c.push<u32>(2); c.push<u32>(2); c.push<u32>(1);   // 16-bit PCM, stopped
        return object(c, open_audio(c.sys, 48000, false));
    }
    }
    return unknown_command(c, "audout:u");
}
Result audio_in(IpcContext& c) {
    char dev[0x100] = "BuiltInHeadset";
    switch (c.command) {
    case 0: case 2: case 4: c.write_buf(0, dev, sizeof dev); return value<u32>(c, 1);
    case 1: case 3: {
        u32 rate = c.arg<u32>(0);
        if (rate && rate != 48000) return make_result(153, 3);
        c.write_buf(0, dev, sizeof dev);
        c.push<u32>(48000); c.push<u32>(2); c.push<u32>(2); c.push<u32>(1);   // 16-bit PCM, stopped
        return object(c, open_audio(c.sys, 48000, true));
    }
    }
    return unknown_command(c, "audin:u");
}

// ---- Account ----
constexpr u8 kAvatar[] = {
    255,216,255,224,0,16,74,70,73,70,0,1,1,0,0,1,0,1,0,0,255,219,0,67,0,20,14,15,18,15,13,20,
    18,16,18,23,21,20,24,30,50,33,30,28,28,30,61,44,46,36,50,73,64,76,75,71,64,70,69,80,90,115,98,80,
    85,109,86,69,70,100,136,101,109,119,123,129,130,129,78,96,141,151,140,125,150,115,126,129,124,255,219,0,67,1,21,23,
    23,30,26,30,59,33,33,59,124,83,70,83,124,124,124,124,124,124,124,124,124,124,124,124,124,124,124,124,124,124,124,124,
    124,124,124,124,124,124,124,124,124,124,124,124,124,124,124,124,124,124,124,124,124,124,124,124,124,124,124,124,124,124,255,192,
    0,17,8,0,64,0,64,3,1,34,0,2,17,1,3,17,1,255,196,0,23,0,1,1,1,1,0,0,0,0,0,0,
    0,0,0,0,0,0,0,6,5,1,255,196,0,48,16,0,2,1,3,2,3,6,3,9,0,0,0,0,0,0,0,1,
    2,0,3,4,17,6,18,33,49,145,5,65,97,129,161,177,19,35,193,50,51,81,98,113,209,225,240,241,255,196,0,25,
    1,0,2,3,1,0,0,0,0,0,0,0,0,0,0,0,0,0,4,1,2,5,3,255,196,0,31,17,0,2,3,0,
    1,5,1,0,0,0,0,0,0,0,0,0,0,2,1,3,17,33,4,19,49,50,65,18,255,218,0,12,3,1,0,2,
    17,3,17,0,63,0,223,136,137,148,58,34,38,61,230,162,182,160,219,40,41,184,96,120,144,112,189,123,253,165,149,25,
    231,22,8,153,136,242,108,68,196,182,212,180,42,62,219,138,77,68,119,48,59,135,159,12,205,165,101,117,12,164,50,145,
    144,65,200,34,75,35,39,180,4,52,79,131,177,17,40,72,136,136,1,143,169,46,218,133,154,209,76,134,174,72,39,242,
    142,126,227,203,50,82,84,106,123,102,169,107,78,186,242,162,72,97,224,113,199,168,29,100,188,210,233,179,183,192,189,158,
    194,81,105,123,182,97,82,209,178,66,141,233,224,57,17,237,235,39,102,254,150,182,111,137,90,228,240,64,62,24,241,60,
    9,250,117,150,191,59,115,164,87,236,82,68,68,203,25,17,17,0,56,202,174,165,88,6,82,48,65,25,4,73,251,205,
    52,25,183,89,213,10,9,251,21,57,15,208,244,253,227,181,53,1,86,106,54,56,200,60,107,115,30,56,31,95,246,97,
    87,185,175,114,219,171,213,122,135,36,141,199,128,207,224,59,163,148,213,100,115,184,113,118,89,224,218,182,211,47,191,55,
    117,148,32,238,165,196,159,50,56,122,202,26,52,105,208,164,180,169,40,68,81,128,4,130,165,90,173,22,45,70,163,211,
    98,49,149,98,14,38,215,103,234,42,136,251,47,190,98,49,251,192,0,43,228,57,255,0,121,203,93,85,141,206,232,35,
    44,20,209,56,172,174,161,148,134,82,50,8,57,4,78,196,78,194,98,234,75,230,161,110,182,212,200,221,88,29,199,60,
    66,255,0,63,67,54,164,126,161,168,207,218,213,85,142,66,5,85,240,24,207,185,51,191,78,191,167,231,225,75,39,20,
    204,136,137,166,44,34,34,0,80,105,155,230,220,214,110,70,220,23,66,79,28,247,129,239,214,81,200,110,203,168,212,251,
    78,217,144,224,154,129,124,137,193,244,50,230,103,117,43,143,177,244,98,185,216,63,255,217,};
Result profile(IpcContext& c) {
    struct { std::array<u64, 2> id; u64 edited; char name[32]; } base = {user_id(), 0, "Player"};
    switch (c.command) {
    case 0: { u8 data[0x80] = {}; c.write_buf(0, data, sizeof data); return value(c, base); }
    case 1: return value(c, base);
    case 10: return value<u32>(c, sizeof kAvatar);
    case 11: c.write_buf(0, kAvatar, sizeof kAvatar); return value<u32>(c, sizeof kAvatar);
    }
    return unknown_command(c, "acc:IProfile");
}
Result account(IpcContext& c) {
    switch (c.command) {
    case 0: return value<u32>(c, 1);
    case 101: case 102: return object(c, service("acc:IManagerForApplication", [](IpcContext& m) -> Result {
        if (m.command == 160 || m.command == 170) return 0;
        return m.command <= 4 || m.command == 130 || m.command == 150 ? make_result(124, 200) : unknown_command(m, "acc:IManagerForApplication");      // no online account is linked
    }));
    case 110: case 111: case 99: case 160: return 0;
    case 103: return make_result(124, 200);
    case 131: case 141: { std::array<u64, 2> ids[8] = {user_id()}; c.write_buf(0, ids, sizeof ids); return 0; }
    case 150: return value<u8>(c, 0);
    case 1: return value<u8>(c, c.arg<std::array<u64, 2>>() == user_id());
    case 2: case 3: { std::array<u64, 2> ids[8] = {user_id()}; c.write_buf(0, ids, sizeof ids); return 0; }
    case 4: case 51: return value(c, user_id());
    case 5: return c.arg<std::array<u64, 2>>() == user_id() ? object(c, service("acc:IProfile", profile)) : make_result(124, 100);
    case 50: return value<u8>(c, 0);
    case 100: case 140: return 0;
    }
    return unknown_command(c, "acc");
}

// ---- Battery ----
Result power(IpcContext& c) {
    switch (c.command) {
    case 0: return value<u32>(c, 100);
    case 1: return value<u32>(c, 1);               // charging
    case 2: case 3: case 5: case 6: case 8: case 9: case 10: case 11: return 0;
    case 4: case 14: return value<u8>(c, 1);
    case 7: return object(c, service("psm:IPsmSession", [](IpcContext& s) -> Result {
        if (s.command == 0) { s.out_copy.push_back(std::make_shared<KEvent>()); return 0; }
        return s.command <= 4 ? 0 : unknown_command(s, "psm:IPsmSession");
    }));
    case 12: return value<u32>(c, 3);
    case 13: case 15: return value<double>(c, 100);
    case 16: c.out_copy.push_back(std::make_shared<KEvent>()); return 0;
    }
    return unknown_command(c, "psm");
}

// ---- Shared font ----
constexpr u32 kFontMemory = 0x1100000, kFontKinds = 6;
ServiceRef shared_font(System& sys) {
    FILE* f = sys.font_path.empty() ? nullptr : fopen(sys.font_path.c_str(), "rb");
    if (!f) return nullptr;
    if (!sys.font_mem) sys.font_mem = std::make_shared<KSharedMemory>(sys.kernel.mem.alloc_backing(kFontMemory), kFontMemory);
    u32 size = u32(fread(sys.font_mem->host + 8, 1, kFontMemory - 8, f));
    fclose(f);
    return service("pl", [size](IpcContext& c) -> Result {          // every kind is the same font
        switch (c.command) {
        case 0: return 0;
        case 1: return value<u32>(c, 1);
        case 2: return value<u32>(c, size);
        case 3: return value<u32>(c, 8);
        case 4: c.out_copy.push_back(c.sys.font_mem); return 0;
        case 5: case 6: {
            u32 kinds[kFontKinds], offsets[kFontKinds], sizes[kFontKinds];
            for (u32 i = 0; i < kFontKinds; i++) { kinds[i] = i; offsets[i] = 8; sizes[i] = size; }
            c.write_buf(0, kinds, sizeof kinds); c.write_buf(1, offsets, sizeof offsets); c.write_buf(2, sizes, sizeof sizes);
            c.push<u32>(1); c.push<u32>(kFontKinds);
            return 0;
        }
        }
        return unknown_command(c, "pl");
    });
}
} // namespace

ServiceRef System::open_service(const std::string& n) {
    if (n == "appletOE" || n == "appletAE") return service("am", [](IpcContext& c) -> Result {
        switch (c.command) { case 0: case 100: case 200: case 201: case 300: case 350: return object(c, applet_proxy()); }
        return unknown_command(c, "am");
    });
    if (n == "apm" || n == "apm:p" || n == "apm:am") return service("apm", [](IpcContext& c) -> Result {
        if (c.command == 0) return object(c, service("apm:ISession", [](IpcContext& s) -> Result {
            if (s.command == 0) return 0;
            if (s.command == 1) return value<u32>(s, 0x00020003);
            return unknown_command(s, "apm:ISession");
        }));
        if (c.command == 1) return value<u32>(c, 0);
        return unknown_command(c, "apm");
    });
    if (n == "set") return service("set", settings);
    if (n == "set:sys") return service("set:sys", system_settings);
    if (n == "time:u" || n == "time:a" || n == "time:s" || n == "time:su") return time_service();
    if (n == "hid") return service("hid", hid);
    if (n == "vi:m" || n == "vi:s" || n == "vi:u") return service("vi", [](IpcContext& c) -> Result {
        if (c.command <= 2) return object(c, service("vi:display", display_service));
        return unknown_command(c, "vi:root");
    });
    if (n == "nvdrv" || n == "nvdrv:a" || n == "nvdrv:s" || n == "nvdrv:t") return std::make_shared<NvDriver>();
    if (n == "audout:u") return service("audout:u", audio_out);
    if (n == "audin:u") return service("audin:u", audio_in);
    if (n == "acc:u0" || n == "acc:u1" || n == "acc:su") return service("acc", account);
    if (n == "psm") return service("psm", power);
    if (auto net = make_network_service(*this, n)) return net;
    if (auto game = make_game_service(*this, n)) return game;
    if (n == "hwopus") return make_opus_service();
    if (n == "pl:u" || n == "pl:s") return shared_font(*this);
    if (n == "audren:u") return make_audio_renderer_manager();
    if (n == "fsp-srv") return make_filesystem(*this);
    if (n == "csrng") return service("csrng", [](IpcContext& c) -> Result {
        if (c.command) return unknown_command(c, "csrng");
        if (c.out_bufs.empty()) return 0;
        std::vector<u8> v(std::min<u64>(c.out_bufs[0].size, 1 << 20));
        FILE* f = fopen("/dev/urandom", "rb");
        size_t got = f ? fread(v.data(), 1, v.size(), f) : 0;
        if (f) fclose(f);
        c.write_buf(0, v.data(), got);
        return 0;
    });
    return nullptr;
}
