// Library applets: small system programs, such as the on-screen keyboard, that a program can start.
#include "system.h"
#include <algorithm>
#include <array>

/// The one user account that exists.
std::array<u64, 2> user_id() { return {0x4c616e7465726e31, 1}; }

namespace {
constexpr Result kNoData = 128 | 3 << 9, kBadRange = 128 | 503 << 9, kCanceled = 128 | 22 << 9;

/// A block of bytes passed between programs, either held here or in guest memory.
struct Storage : Service {
    std::vector<u8> data;
    u64 addr = 0, size = 0;            // set when it stands for a transfer memory object
    const char* name() const override { return "am:IStorage"; }
    std::vector<u8> read(System& sys, u64 off, u64 n) const {
        u64 total = addr ? size : data.size();
        if (off >= total) return {};
        n = std::min(n, total - off);
        std::vector<u8> v(n);
        if (addr) sys.kernel.mem.read_block(addr + off, v.data(), n); else std::copy_n(data.begin() + long(off), n, v.begin());
        return v;
    }
    Result handle(IpcContext& c) override {
        if (c.command > 1) return unknown_command(c, name());
        auto keep = self.lock();
        c.out_objects.push_back(service("am:IStorageAccessor", [keep](IpcContext& a) -> Result {
            auto& s = *keep;
            u64 total = s.addr ? s.size : s.data.size(), off = a.arg<u64>();
            switch (a.command) {
            case 0: case 1: a.push<u64>(total); return a.command ? unknown_command(a, "am:ITransferStorageAccessor") : 0;
            case 10: {
                auto v = a.read_buf(0);
                if (off > total || v.size() > total - off) return kBadRange;
                if (s.addr) a.sys.kernel.mem.write_block(s.addr + off, v.data(), v.size()); else std::copy(v.begin(), v.end(), s.data.begin() + long(off));
                return 0;
            }
            case 11: {
                if (a.out_bufs.empty()) return 0;
                if (off > total || a.out_bufs[0].size > total - off) return kBadRange;
                auto v = s.read(a.sys, off, a.out_bufs[0].size);
                a.write_buf(0, v.data(), v.size());
                return 0;
            }
            }
            return unknown_command(a, "am:IStorageAccessor");
        }));
        return 0;
    }
    std::weak_ptr<Storage> self;
};
std::shared_ptr<Storage> make_storage(std::vector<u8> d) {
    auto s = std::make_shared<Storage>();
    s->data = std::move(d);
    s->self = s;
    return s;
}

// ---- Text ----
void put_utf8(std::string& s, u32 c) {
    if (c < 0x80) s += char(c);
    else if (c < 0x800) { s += char(0xc0 | c >> 6); s += char(0x80 | (c & 63)); }
    else if (c < 0x10000) { s += char(0xe0 | c >> 12); s += char(0x80 | (c >> 6 & 63)); s += char(0x80 | (c & 63)); }
    else { s += char(0xf0 | c >> 18); s += char(0x80 | (c >> 12 & 63)); s += char(0x80 | (c >> 6 & 63)); s += char(0x80 | (c & 63)); }
}
std::string from_utf16(const u8* p, size_t bytes) {
    std::string s;
    auto at = [&](size_t i) { return u32(p[i * 2] | p[i * 2 + 1] << 8); };
    for (size_t i = 0, n = bytes / 2; i < n && at(i); i++) {
        u32 c = at(i);
        if (c >= 0xd800 && c < 0xdc00 && i + 1 < n && (at(i + 1) & 0xfc00) == 0xdc00) c = 0x10000 + ((c & 0x3ff) << 10) + (at(++i) & 0x3ff);
        else if (c >= 0xd800 && c < 0xe000) c = 0xfffd;
        put_utf8(s, c);
    }
    return s;
}
std::vector<u8> to_utf16(const std::string& s, size_t max_units) {
    std::vector<u8> r;
    auto put = [&](u32 u) { r.push_back(u8(u)); r.push_back(u8(u >> 8)); };
    for (size_t i = 0; i < s.size();) {
        u8 b = u8(s[i++]);
        u32 c = b, n = b >= 0xf0 ? 3 : b >= 0xe0 ? 2 : b >= 0xc0 ? 1 : 0;
        if (n) c = b & (0x3f >> n);
        for (; n && i < s.size() && (u8(s[i]) & 0xc0) == 0x80; n--) c = c << 6 | (u8(s[i++]) & 63);
        if (r.size() / 2 + (c > 0xffff ? 2 : 1) > max_units) break;
        if (c > 0xffff) { c -= 0x10000; put(0xd800 | (c >> 10 & 0x3ff)); put(0xdc00 | (c & 0x3ff)); } else put(c);
    }
    return r;
}

// ---- Applets ----
struct KeyboardConfig {
    u32 type; u8 ok[18]; u16 left, right; u8 dictionary, pad; u32 disabled, cursor; u8 header[130], sub[258], guide[514]; u16 pad2;
    u32 max_length, min_length, password, draw_type; u16 newline; u8 blur, pad3; u32 initial_offset, initial_size, words_offset; s32 words; u8 check;
};
static_assert(offsetof(KeyboardConfig, header) == 0x24 && offsetof(KeyboardConfig, max_length) == 0x3ac && offsetof(KeyboardConfig, check) == 0x3d0);
constexpr size_t kTextBytes = 0x7d4;

struct Applet : Service, LibraryApplet {
    System& sys;
    u32 id, mode;
    Result result = 0;
    std::deque<std::shared_ptr<Storage>> in, out, live_in, live_out;
    std::shared_ptr<KEvent> done = std::make_shared<KEvent>(), out_event = std::make_shared<KEvent>(), live_event = std::make_shared<KEvent>();
    std::shared_ptr<TextRequest> text;
    bool check = false, checking = false;
    size_t max_units = 0;
    std::vector<u8> typed;

    Applet(System& s, u32 i, u32 m) : sys(s), id(i), mode(m) {}
    const char* name() const override { return "am:ILibraryAppletAccessor"; }
    void withdraw() { if (text) { std::lock_guard l(sys.host_lock); if (sys.text.lock() == text) sys.text.reset(); } text = nullptr; }
    void finish(Result r, std::vector<u8> reply = {}) {
        withdraw();
        checking = false;
        result = r;
        if (!reply.empty()) { out.push_back(make_storage(std::move(reply))); sys.kernel.signal(*out_event); }
        sys.kernel.signal(*done);
    }
    void start() {
        switch (id) {
        case 0x0c: { std::vector<u8> r(12); r[0] = 1; return finish(0, r); }                    // controller setup: one player
        case 0x0e: return finish(0);                                                            // error message
        case 0x10: { std::vector<u8> r(24); auto u = user_id(); std::memcpy(&r[8], u.data(), 16); return finish(0, r); }
        case 0x11: if (mode == 0) return start_keyboard(); break;
        }
        sys.log_once("system applet " + std::to_string(id) + " is not supported");
        finish(kCanceled);
    }
    void start_keyboard() {
        KeyboardConfig k{};
        if (in.size() < 2) return finish(kCanceled);
        auto raw = in[1]->read(sys, 0, sizeof k);
        std::memcpy(&k, raw.data(), std::min(raw.size(), sizeof k));
        text = std::make_shared<TextRequest>();
        text->title = from_utf16(k.header, sizeof k.header);
        text->message = from_utf16(k.sub, sizeof k.sub);
        text->hint = from_utf16(k.guide, sizeof k.guide);
        max_units = std::min<size_t>(k.max_length ? k.max_length : 500, kTextBytes / 2 - 1);
        text->min_length = k.min_length; text->max_length = u32(max_units);
        text->password = k.password; text->multiline = k.newline; text->number = k.type == 1;
        if (in.size() > 2 && k.initial_size) {
            auto v = in[2]->read(sys, k.initial_offset, std::min<u64>(u64(k.initial_size) * 2, kTextBytes));
            text->text = from_utf16(v.data(), v.size());
        }
        check = k.check;
        ask();
    }
    void ask() { std::lock_guard l(sys.host_lock); text->state = TextRequest::Waiting; text->id = ++sys.text_serial; sys.text = text; }
    void accept() {
        std::vector<u8> r(4 + kTextBytes);
        std::copy(typed.begin(), typed.end(), r.begin() + 4);
        finish(0, r);
    }
    void update() override {
        if (!text) return;
        if (checking) {
            if (live_in.empty()) return;
            auto r = live_in.front()->read(sys, 0, 4 + kTextBytes);
            live_in.pop_front();
            checking = false;
            u32 verdict = 1;
            if (r.size() >= 4) std::memcpy(&verdict, r.data(), 4);
            if (!verdict) return accept();
            if (verdict == 3) return;                    // the program handles it silently
            text->message = r.size() > 4 ? from_utf16(r.data() + 4, r.size() - 4) : "";
            return ask();
        }
        TextRequest::State s;
        { std::lock_guard l(sys.host_lock); s = text->state; }
        if (s == TextRequest::Waiting) return;
        if (s == TextRequest::Canceled) return finish(kCanceled);
        typed = to_utf16(text->text, max_units);
        if (!check) return accept();
        std::vector<u8> q(8 + kTextBytes);
        u64 n = typed.size() + 2;
        std::memcpy(q.data(), &n, 8);
        std::copy(typed.begin(), typed.end(), q.begin() + 8);
        live_out.push_back(make_storage(std::move(q)));
        checking = true;
        sys.kernel.signal(*live_event);
    }
    Result pop(IpcContext& c, std::deque<std::shared_ptr<Storage>>& q, KEvent& e) {
        if (q.empty()) return kNoData;
        c.out_objects.push_back(q.front());
        q.pop_front();
        e.set = !q.empty();
        return 0;
    }
    Result handle(IpcContext& c) override {
        auto storage = c.in_objects.empty() ? nullptr : std::dynamic_pointer_cast<Storage>(c.in_objects[0]);
        switch (c.command) {
        case 0: c.out_copy.push_back(done); return 0;
        case 1: c.push<u8>(done->set); return 0;
        case 10: start(); return 0;
        case 20: case 25: if (!done->set) finish(kCanceled); return 0;
        case 30: return result;
        case 50: case 60: return 0;
        case 100: case 102: if (!storage) return kNoData; if (c.command == 100) in.push_back(storage); return 0;
        case 101: return pop(c, out, *out_event);
        case 103: if (!storage) return kNoData; live_in.push_back(storage); return 0;
        case 104: return pop(c, live_out, *live_event);
        case 105: c.out_copy.push_back(out_event); return 0;
        case 106: c.out_copy.push_back(live_event); return 0;
        case 110: c.push<u8>(0); return 0;
        case 120: c.push<u32>(id); c.push<u32>(mode); return 0;
        case 160: c.push<u64>(0); return 0;
        }
        return unknown_command(c, name());
    }
};
} // namespace

ServiceRef make_applet_storage(std::vector<u8> data) { return make_storage(std::move(data)); }
ServiceRef make_applet_creator() {
    return service("am:ILibraryAppletCreator", [](IpcContext& c) -> Result {
        auto from_handle = [&](u64 size) -> Result {
            auto t = c.in_handles.empty() ? nullptr : std::dynamic_pointer_cast<KTransferMemory>(c.sys.kernel.get(c.in_handles[0]));
            if (!t) return kNoData;
            auto s = make_storage({});
            s->addr = t->addr;
            s->size = std::min(size, t->size);
            c.out_objects.push_back(s);
            return 0;
        };
        switch (c.command) {
        case 0: {
            auto a = std::make_shared<Applet>(c.sys, c.arg<u32>(0), c.arg<u32>(4));
            std::erase_if(c.sys.applets, [](auto& w) { return w.expired(); });
            c.sys.applets.push_back(a);
            c.out_objects.push_back(a);
            return 0;
        }
        case 1: return 0;
        case 2: c.push<u8>(0); return 0;
        case 10: {
            u64 n = c.arg<u64>();
            if (n > 16u << 20) return kBadRange;
            c.out_objects.push_back(make_storage(std::vector<u8>(n)));
            return 0;
        }
        case 11: return from_handle(c.arg<u64>(8));
        case 12: return from_handle(c.arg<u64>(0));
        }
        return unknown_command(c, "am:ILibraryAppletCreator");
    });
}
