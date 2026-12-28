#include "../include/emulator.h"
#include "system.h"
#include <algorithm>
#include <atomic>
#include <cmath>

struct Emulator {
    System sys;
    std::string error;
    std::atomic<bool> exit_requested{false};
    EmuStatus status = EMU_FINISHED;
    Emulator(const char* sd, u64 mem) : sys(sd, mem) {}
};

Emulator* emu_create(const char* sd, uint64_t mem, void (*log)(void*, const char*), void* ctx) {
    try {
        mem = std::clamp<u64>(mem, 64ull << 20, 2048ull << 20) & ~0x1fffffull;
        auto* e = new Emulator(sd, mem);
        e->sys.log_fn = log;
        e->sys.log_ctx = ctx;
        return e;
    } catch (std::exception&) { return nullptr; }
}
void emu_destroy(Emulator* e) { delete e; }
bool emu_load(Emulator* e, const char* path) {
    try { e->sys.load(path); e->status = EMU_RUNNING; return true; }
    catch (std::exception& x) { e->error = x.what(); return false; }
}
EmuStatus emu_run(Emulator* e, uint32_t ms) {
    if (e->status != EMU_RUNNING) return e->status;
    try {
        if (e->exit_requested.exchange(false)) e->sys.request_exit();
        e->sys.run(u64(ms) * 1000000);
        if (e->sys.kernel.finished) e->status = EMU_FINISHED;
    } catch (std::exception& x) { e->error = x.what(); e->status = EMU_CRASHED; }
    return e->status;
}
void emu_request_exit(Emulator* e) { e->exit_requested = true; }
const char* emu_error(Emulator* e) { return e->error.c_str(); }

void emu_set_input(Emulator* e, const EmuInput* in) {
    InputState s;
    s.buttons = in->buttons;
    auto axis = [](float v) { return std::isfinite(v) ? s32(std::clamp(v, -1.f, 1.f) * 32767) : 0; };
    s.lx = axis(in->lx); s.ly = axis(in->ly); s.rx = axis(in->rx); s.ry = axis(in->ry);
    s.touches = std::clamp(in->touch_count, 0, 10);
    for (int i = 0; i < s.touches; i++) s.touch[i] = {in->touches[i].id, std::min(in->touches[i].x, 1279u), std::min(in->touches[i].y, 719u)};
    std::lock_guard lock(e->sys.host_lock);
    e->sys.input = s;
}
bool emu_wants_motion(Emulator* e) { std::lock_guard lock(e->sys.host_lock); return e->sys.motion_wanted; }
void emu_set_motion(Emulator* e, const float accel[3], const float turns[3]) {
    MotionState m;
    for (int i = 0; i < 3; i++) {
        if (std::isfinite(accel[i])) m.accel[i] = std::clamp(accel[i], -8.f, 8.f);
        if (std::isfinite(turns[i])) m.gyro[i] = std::clamp(turns[i], -6.f, 6.f);
    }
    std::lock_guard lock(e->sys.host_lock);
    e->sys.motion = m;
}
void emu_get_rumble(Emulator* e, float* low, float* high) {
    std::lock_guard lock(e->sys.host_lock);
    auto& v = e->sys.vibration;
    auto level = [](float a, float b) { a = a > b ? a : b; return a > 0 ? std::min(a, 1.f) : 0.f; };   // NaN counts as off
    *low = level(v[0].low, v[1].low);
    *high = level(v[0].high, v[1].high);
}
bool emu_copy_frame(Emulator* e, uint32_t* out, size_t cap, uint32_t* w, uint32_t* h, uint64_t* serial) {
    std::lock_guard lock(e->sys.host_lock);
    const Frame& f = e->sys.frame;
    *w = f.width; *h = f.height;
    if (f.serial == *serial || f.rgba.size() > cap) return false;
    std::memcpy(out, f.rgba.data(), f.rgba.size() * 4);
    *serial = f.serial;
    return true;
}
bool emu_wants_microphone(Emulator* e) { std::lock_guard lock(e->sys.host_lock); return e->sys.microphone_wanted; }
void emu_write_microphone(Emulator* e, const int16_t* samples, size_t count) {
    std::lock_guard lock(e->sys.host_lock);
    auto& q = e->sys.microphone;
    if (!e->sys.microphone_wanted) return;
    q.insert(q.end(), samples, samples + count);
    if (q.size() > 9600) q.erase(q.begin(), q.end() - 9600);      // a fifth of a second behind is late enough
}
size_t emu_read_audio(Emulator* e, int16_t* out, size_t frames) {
    std::lock_guard lock(e->sys.host_lock);
    auto& q = e->sys.pcm;
    size_t n = std::min(frames * 2, q.size()) & ~size_t(1);
    std::copy_n(q.begin(), n, out);
    q.erase(q.begin(), q.begin() + long(n));
    return n / 2;
}

void emu_set_font(Emulator* e, const char* path) { e->sys.font_path = path; }
void emu_set_certificates(Emulator* e, const char* path) { e->sys.certificates_path = path; }
void emu_allow_network(Emulator* e, bool allow) { e->sys.network_allowed = allow; }
void emu_use_graphics_chip(Emulator* e, bool use) { e->sys.accelerate = use; }
void emu_draw_counts(Emulator* e, uint64_t* chip, uint64_t* software) { *chip = e->sys.chip_draws; *software = e->sys.software_draws; }
uint32_t emu_text_request(Emulator* e, EmuTextRequest* out) {
    std::lock_guard lock(e->sys.host_lock);
    auto t = e->sys.text.lock();
    if (!t || t->state != TextRequest::Waiting) return 0;
    if (out) {
        *out = {};
        out->id = t->id; out->min_length = t->min_length; out->max_length = t->max_length;
        out->password = t->password; out->multiline = t->multiline; out->number = t->number;
        auto put = [](char* to, size_t n, const std::string& s) {
            size_t k = std::min(n - 1, s.size());
            while (k < s.size() && k && (u8(s[k]) & 0xc0) == 0x80) k--;      // never cut a character in half
            std::memcpy(to, s.data(), k);
        };
        put(out->title, sizeof out->title, t->title); put(out->message, sizeof out->message, t->message);
        put(out->hint, sizeof out->hint, t->hint); put(out->text, sizeof out->text, t->text);
    }
    return t->id;
}
void emu_answer_text(Emulator* e, uint32_t id, const char* text) {
    std::lock_guard lock(e->sys.host_lock);
    auto t = e->sys.text.lock();
    if (!t || t->id != id || t->state != TextRequest::Waiting) return;
    if (text) t->text = text;
    t->state = text ? TextRequest::Answered : TextRequest::Canceled;
}

EmuFileKind emu_identify(const char* path) {
    FILE* f = fopen(path, "rb");
    if (!f) return EMU_FILE_UNREADABLE;
    u8 head[0x104] = {};
    size_t n = fread(head, 1, sizeof head, f);
    fclose(f);
    if (n >= 0x14 && !std::memcmp(head + 0x10, "NRO0", 4)) return EMU_FILE_HOMEBREW;
    if (n >= 0x104 && !std::memcmp(head + 0x100, "HEAD", 4)) return EMU_FILE_PACKAGED_GAME;
    Package p;
    try {
        switch (open_package(path, p)) {
        case PackageKind::Program: return EMU_FILE_PROGRAM;
        case PackageKind::Encrypted: return EMU_FILE_PACKAGED_GAME;
        case PackageKind::None: break;
        }
    } catch (std::exception&) {}
    return EMU_FILE_UNKNOWN;
}

/// Title and author in the first language that has them.
static void read_names(const FileSlice& nacp, char* title, size_t tn, char* author, size_t an) {
    char names[0x300];
    for (u64 i = 0; i < 16; i++) {
        if (nacp.read(i * sizeof names, names, sizeof names) != sizeof names) return;
        names[0x1ff] = names[0x2ff] = 0;
        if (!names[0]) continue;
        snprintf(title, tn, "%s", names);
        snprintf(author, an, "%s", names + 0x200);
        return;
    }
}
static long read_package_metadata(const char* path, char* title, size_t tn, char* author, size_t an, uint8_t* icon, size_t cap) {
    Package p;
    try { if (open_package(path, p) != PackageKind::Program) return -1; } catch (std::exception&) { return -1; }
    read_names(p.control, title, tn, author, an);
    if (!p.icon || p.icon.size > 4u << 20) return 0;
    if (icon && p.icon.size <= cap && p.icon.read(0, icon, p.icon.size) != p.icon.size) return 0;
    return long(p.icon.size);
}
long emu_read_metadata(const char* path, char* title, size_t tn, char* author, size_t an, uint8_t* icon, size_t cap) {
    if (tn) title[0] = 0;
    if (an) author[0] = 0;
    std::unique_ptr<FILE, int (*)(FILE*)> f(fopen(path, "rb"), [](FILE* p) { return p ? fclose(p) : 0; });
    u8 head[0x20];
    if (!f || fread(head, 1, sizeof head, f.get()) != sizeof head || std::memcmp(head + 0x10, "NRO0", 4)) return read_package_metadata(path, title, tn, author, an, icon, cap);
    u32 base;
    std::memcpy(&base, head + 0x18, 4);
    struct { char magic[4]; u32 version; u64 icon_off, icon_size, nacp_off, nacp_size; } a;
    auto read_at = [&](u64 off, void* p, size_t n) { return off < 1ull << 40 && !fseeko(f.get(), off_t(off), SEEK_SET) && fread(p, 1, n, f.get()) == n; };
    if (!read_at(base, &a, sizeof a) || std::memcmp(a.magic, "ASET", 4)) return 0;
    char names[0x300];
    if (a.nacp_size >= sizeof names && a.nacp_off < 1ull << 40 && read_at(base + a.nacp_off, names, sizeof names)) {
        names[0x1ff] = names[0x2ff] = 0;
        snprintf(title, tn, "%s", names);
        snprintf(author, an, "%s", names + 0x200);
    }
    if (a.icon_size > 4u << 20 || a.icon_off >= 1ull << 40) return 0;
    if (icon && a.icon_size <= cap && !read_at(base + a.icon_off, icon, a.icon_size)) return 0;
    return long(a.icon_size);
}
