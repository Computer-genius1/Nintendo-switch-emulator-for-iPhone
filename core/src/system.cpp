#include "system.h"
#include "../include/emulator.h"
#include <algorithm>
#include <cmath>
#include <ctime>
#include <random>

std::string hex(u64 v) { char b[20]; snprintf(b, sizeof b, "%llx", (unsigned long long)v); return b; }

System::System(std::string sd, u64 memory_size) : sd_dir(std::move(sd)), kernel(*this, memory_size), display(*this) {
    hid_mem = std::make_shared<KSharedMemory>(kernel.mem.alloc_backing(0x40000), 0x40000);
    time_mem = std::make_shared<KSharedMemory>(kernel.mem.alloc_backing(0x1000), 0x1000);
    update_time_mem();
}
void System::log(const std::string& s) { if (log_fn) log_fn(log_ctx, s.c_str()); }
void System::request_exit() {
    applet_messages.push_back(4);
    kernel.signal(*applet_event);
}

// ---- Program loading ----
void System::load(const std::string& path) {
    EmuFileKind kind = emu_identify(path.c_str());
    if (kind == EMU_FILE_UNREADABLE) throw std::runtime_error("The file could not be opened.");
    if (kind == EMU_FILE_HOMEBREW) return load_homebrew(path);
    if (kind == EMU_FILE_PACKAGED_GAME)
        throw std::runtime_error("This package is encrypted. This emulator can't decrypt games. It runs homebrew programs (.nro) and packages that aren't encrypted.");
    Package p;
    if (open_package(path, p) != PackageKind::Program) throw std::runtime_error("This is not a program for the emulated console.");
    load_program(p);
}

/// Maps the modules one after the other, as the console's loader does, and starts the first.
void System::load_program(Package& p) {
    ProgramInfo info = read_program_info(p.files.at("main.npdm"));
    kernel.grow_memory(0xcd400000);                    // what the console gives games
    kernel.program_id = info.program_id;
    kernel.system_resource = info.system_resource;
    Memory& mem = kernel.mem;
    u64 at = Kernel::kCodeBase, used = 0;
    std::vector<std::string> order = {"rtld", "main"};
    for (int i = 0; i < 10; i++) order.push_back("subsdk" + std::to_string(i));
    order.push_back("sdk");
    for (auto& name : order) {
        auto f = p.files.find(name);
        if (f == p.files.end()) continue;
        Module m = read_module(f->second);
        auto pages = [](u64 n) { return (n + 0xfff) & ~0xfffull; };
        u64 total = std::max(pages(m.image.size()), pages(u64(m.data.offset) + m.data.size + m.bss));
        if (at + total > Kernel::kStackRegion - 0x1000) throw std::runtime_error("The program needs too much memory.");
        u8* host = mem.alloc_backing(total);
        std::memcpy(host, m.image.data(), m.image.size());
        mem.map(at, pages(m.text.size), host, Memory::CodeStatic, Memory::RX);
        if (m.ro.size) mem.map(at + m.ro.offset, pages(m.ro.size), host + m.ro.offset, Memory::CodeStatic, Memory::R);
        if (u64 n = pages(u64(m.data.size) + m.bss)) mem.map(at + m.data.offset, n, host + m.data.offset, Memory::CodeMutable, Memory::RW);
        at += total; used += total;
    }
    u64 stack = std::max(info.stack_size, 0x4000u), top = Kernel::kStackRegion + Kernel::kStackRegionSize - 0x10000;
    mem.map(top - stack, stack, mem.alloc_backing(stack), Memory::MappedMemory, Memory::RW);
    kernel.used_memory = used + stack;
    romfs = p.romfs;
    packaged = true;
    if (p.control) { p.control.read(0x3060, version, sizeof version); version[15] = 0; }
    auto t = kernel.create_thread(Kernel::kCodeBase, 0, top, info.priority, info.core);
    t->ctx.x[1] = kernel.add_handle(t);
    kernel.start_thread(*t);
}

void System::load_homebrew(const std::string& path) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) throw std::runtime_error("The file could not be opened.");
    std::vector<u8> d;
    {
        std::unique_ptr<FILE, int (*)(FILE*)> guard(f, fclose);
        u8 head[0x20];
        if (fread(head, 1, sizeof head, f) != sizeof head) throw std::runtime_error("The program is incomplete; try copying it again.");
        u32 size;
        std::memcpy(&size, head + 0x18, 4);
        if (size < 0x80 || size > 256u << 20) throw std::runtime_error("The program's header is damaged.");
        d.resize(size);
        rewind(f);
        if (fread(d.data(), 1, size, f) != size) throw std::runtime_error("The program is incomplete; try copying it again.");
    }
    u32 seg[6], bss;
    std::memcpy(seg, &d[0x20], sizeof seg);
    std::memcpy(&bss, &d[0x38], 4);
    u32 expect = 0;
    for (int i = 0; i < 3; i++) {
        if (seg[2 * i] != expect || (seg[2 * i + 1] & 0xfff) || seg[2 * i + 1] > d.size() - expect) throw std::runtime_error("The program's header is damaged.");
        expect += seg[2 * i + 1];
    }
    if (bss > 512u << 20) throw std::runtime_error("The program needs too much memory.");
    u64 bss_size = (u64(bss) + 0xfff) & ~0xfffull, total = expect + bss_size;
    if (!seg[1] || !seg[5] || total > 0x10000000) throw std::runtime_error("The program's header is damaged.");

    Memory& mem = kernel.mem;
    u8* img = mem.alloc_backing(total);
    std::memcpy(img, d.data(), expect);
    constexpr u64 base = Kernel::kCodeBase;
    mem.map(base + seg[0], seg[1], img + seg[0], Memory::CodeStatic, Memory::RX);
    if (seg[3]) mem.map(base + seg[2], seg[3], img + seg[2], Memory::CodeStatic, Memory::R);
    mem.map(base + seg[4], seg[5] + bss_size, img + seg[4], Memory::CodeMutable, Memory::RW);

    // Loader page: exit stub, configuration list, argument string and scratch space.
    constexpr u64 env = 0x07000000, stack_size = 0x100000, stack_top = Kernel::kStackRegion + Kernel::kStackRegionSize - 0x10000;
    u8* page = mem.alloc_backing(0x2000);
    const u32 stub = 0xd40000e1;   // svc 7: ExitProcess
    std::memcpy(page, &stub, 4);
    mem.map(env, 0x1000, page, Memory::CodeStatic, Memory::RX);
    mem.map(env + 0x1000, 0x1000, page + 0x1000, Memory::CodeMutable, Memory::RW);
    mem.map(stack_top - stack_size, stack_size, mem.alloc_backing(stack_size), Memory::MappedMemory, Memory::RW);
    kernel.used_memory = total + stack_size;

    auto t = kernel.create_thread(base, env + 0x1000, stack_top, 0x2c, 0);
    std::random_device rd;
    struct Entry { u32 key, flags; u64 v[2]; };
    const Entry cfg[] = {
        {1, 0, {kernel.add_handle(t), 0}},
        {5, 0, {0, env + 0x1800}},
        {6, 0, {~0ull, ~0ull}},
        {7, 0, {0, 0}},
        {10, 0, {0xffff8001, 0}},
        {14, 0, {u64(rd()) << 32 | rd(), u64(rd()) << 32 | rd()}},
        {16, 0, {13u << 16 | 2 << 8 | 1, 0}},
        {0, 0, {0, 0}},
    };
    mem.poke_block(env + 0x1000, cfg, sizeof cfg);
    const char args[] = "sdmc:/program.nro";
    mem.poke_block(env + 0x1800, args, sizeof args);
    t->ctx.x[1] = ~0ull;
    t->ctx.x[30] = env;
    rom_path = path;
    kernel.start_thread(*t);
}

void System::run(u64 ns) {
    try { kernel.run(ns); }
    catch (GuestFault& e) {
        const CpuState& s = kernel.cpu.st;
        const char* what = e.kind == GuestFault::Undefined ? "hit an unsupported instruction" : e.kind == GuestFault::Fetch ? "jumped to an invalid address" : e.kind == GuestFault::Read ? "read invalid memory" : "wrote to invalid memory";
        char msg[256];
        snprintf(msg, sizeof msg, "The program crashed: it %s (%s %llx, at %llx, called from %llx).", what, e.kind == GuestFault::Undefined ? "opcode" : "address",
                 (unsigned long long)(e.kind == GuestFault::Undefined ? e.insn : e.addr), (unsigned long long)(s.pc - Kernel::kCodeBase), (unsigned long long)(s.x[30] - Kernel::kCodeBase));
        throw std::runtime_error(msg);
    }
}

// ---- Periodic device work ----
u64 System::poll(u64 now) {
    constexpr u64 frame_ns = 1000000000 / 60;
    if (now >= next_vsync_) {
        next_vsync_ = now >= next_vsync_ + 4 * frame_ns ? now + frame_ns : next_vsync_ + frame_ns;   // don't replay long stalls
        update_input();
        display.vsync();
    }
    if (now >= next_time_) { update_time_mem(); next_time_ = now + 1000000000; }
    update_audio(now);
    for (size_t i = 0; i < applets.size(); i++) if (auto a = applets[i].lock()) a->update();
    u64 next = next_vsync_;
    for (size_t i = 0; i < renderers.size(); i++) if (auto r = renderers[i].lock(); r && r->started) { r->update(now); next = std::min(next, r->next); }
    for (auto& w : audio) if (auto a = w.lock(); a && a->started && !a->queue.empty()) next = std::min(next, a->front_end);
    return next;
}

/// Queues what an output buffer holds; keeps at most half a second for a host that stopped reading.
void System::begin_buffer(AudioOut& a, const AudioOut::Buf& b) {
    if (a.capture) return;
    std::vector<s16> s(b.size / 2);
    try { kernel.mem.read_block(b.addr, s.data(), s.size() * 2); } catch (GuestFault&) { log_once("audio buffer is not mapped"); }
    std::lock_guard lock(host_lock);
    for (s16 v : s) pcm.push_back(s16(std::clamp(float(v) * a.volume, -32768.f, 32767.f)));
    while (pcm.size() > 48000) pcm.pop_front();
}
/// Fills an input buffer whose time is up with what the microphone heard, in both channels.
void System::record(AudioOut& a, const AudioOut::Buf& b) {
    std::vector<s16> s(b.size / 4 * 2);
    {
        std::lock_guard lock(host_lock);
        size_t n = std::min(microphone.size(), s.size() / 2);
        for (size_t i = 0; i < n; i++) s[i * 2] = s[i * 2 + 1] = s16(std::clamp(float(microphone[i]) * a.volume, -32768.f, 32767.f));
        microphone.erase(microphone.begin(), microphone.begin() + long(n));
    }
    try { kernel.mem.write_block(b.addr, s.data(), s.size() * 2); } catch (GuestFault&) { log_once("audio buffer is not mapped"); }
}
void System::update_audio(u64 now) {
    bool recording = false;
    for (auto& w : audio) if (auto a = w.lock()) recording |= a->started && a->capture;
    if (recording != microphone_wanted) {
        std::lock_guard lock(host_lock);
        microphone_wanted = recording;
        microphone.clear();
    }
    for (size_t i = 0; i < audio.size(); i++) {
        auto a = audio[i].lock();
        if (!a || !a->started) continue;
        bool done = false;
        while (!a->queue.empty()) {
            auto& b = a->queue.front();
            u64 length = b.size / 4 * 1000000000ull / a->rate;
            if (!a->front_end) {   // a buffer starts playing now
                begin_buffer(*a, b);
                a->front_end = now + length;
            }
            if (a->front_end > now) break;
            if (a->capture) record(*a, b);
            a->played += b.size / 4;
            a->released.push_back(b.tag);
            a->queue.pop_front();
            done = true;
            // Chain the next buffer to the exact end of this one unless we fell far behind.
            if (!a->queue.empty() && now - a->front_end < 50000000) {
                auto& n = a->queue.front();
                u64 end = a->front_end + n.size / 4 * 1000000000ull / a->rate;
                a->front_end = 0;
                begin_buffer(*a, n);
                a->front_end = std::max<u64>(end, 1);
            } else a->front_end = 0;
        }
        if (done) kernel.signal(*a->event);
    }
}

void System::update_time_mem() {
    // Clocks are published as {counter, two copies}; an even counter selects copy 0.
    auto put = [&](size_t off, const void* p, size_t n) { std::memcpy(time_mem->host + off + 8, p, n); std::memcpy(time_mem->host + off + 8 + n, p, n); };
    struct { s64 base; u64 id[2]; } steady = {0, {1, 0}};
    s64 up = s64(kernel.now_ns() / 1000000000);
    struct { s64 offset, point; u64 id[2]; } clock = {s64(time(nullptr)) - up, up, {1, 0}};
    put(0x00, &steady, sizeof steady);
    put(0x38, &clock, sizeof clock);
    put(0x80, &clock, sizeof clock);
}

void System::update_input() {
    InputState in;
    MotionState move;
    { std::lock_guard lock(host_lock); in = input; move = motion; }
    u8* base = hid_mem->host;
    u64 n = ++input_samples_, tail = n % 17, count = std::min<u64>(n, 16);
    auto lifo = [&](u8* p, const void* state, size_t size) {
        std::memcpy(p + 0x20 + tail * (size + 8), &n, 8);
        std::memcpy(p + 0x28 + tail * (size + 8), state, size);
        const u64 h[4] = {0, 17, tail, count};
        std::memcpy(p, h, 32);
    };
    struct { u64 sample; s32 count; u32 pad; struct { u64 dt; u32 attr, id, x, y, dx, dy, angle, pad; } t[16]; } touch{};
    touch.sample = n;
    touch.count = std::clamp(in.touches, 0, 16);
    for (int i = 0; i < touch.count; i++) touch.t[i] = {0, 0, in.touch[i].id, in.touch[i].x, in.touch[i].y, 15, 15, 0, 0};
    lifo(base + 0x400, &touch, sizeof touch);

    // Built-in controls are the "handheld" controller, entry 8 of the controller table.
    u8* pad = base + 0x9a00 + 8 * 0x5000;
    const u32 style = 2, device = 0xc, attr_ok = 0;
    std::memcpy(pad, &style, 4);
    std::memcpy(pad + 0x08, &attr_ok, 4);
    std::memcpy(pad + 0x4188, &device, 4);
    // Stick directions are also reported as buttons.
    u64 b = in.buttons;
    auto dirs = [&](s32 x, s32 y, int first) {
        if (x < -16384) b |= 1ull << first;
        if (y > 16384) b |= 2ull << first;
        if (x > 16384) b |= 4ull << first;
        if (y < -16384) b |= 8ull << first;
    };
    dirs(in.lx, in.ly, 16);
    dirs(in.rx, in.ry, 20);
    struct { u64 sample, buttons; s32 s[4]; u32 attr, pad; } state = {n, b, {in.lx, in.ly, in.rx, in.ry}, 0x3f, 0};
    lifo(pad + 0x28 + 0x350, &state, sizeof state);

    // Motion: turn the orientation (each row is one of the console's axes) by the gyroscope's reading.
    u64 now = kernel.now_ns(), dt = motion_time_ ? now - motion_time_ : 0;
    motion_time_ = now;
    constexpr int kSteps = 8;
    float w[3];
    for (int i = 0; i < 3; i++) { w[i] = move.gyro[i] * 6.2831853f * float(dt) * 1e-9f / kSteps; angle_[i] += move.gyro[i] * float(dt) * 1e-9f; }
    auto& d = direction_;
    for (int s = 0; s < kSteps; s++) {
        float n0[3], n1[3];
        for (int k = 0; k < 3; k++) { n0[k] = d[0][k] + w[2] * d[1][k] - w[1] * d[2][k]; n1[k] = d[1][k] - w[2] * d[0][k] + w[0] * d[2][k]; }
        float l = std::sqrt(n0[0] * n0[0] + n0[1] * n0[1] + n0[2] * n0[2]);
        for (float& v : n0) v /= l;
        float p = n0[0] * n1[0] + n0[1] * n1[1] + n0[2] * n1[2];
        for (int k = 0; k < 3; k++) n1[k] -= p * n0[k];
        l = std::sqrt(n1[0] * n1[0] + n1[1] * n1[1] + n1[2] * n1[2]);
        for (int k = 0; k < 3; k++) { d[0][k] = n0[k]; d[1][k] = n1[k] / l; }
        for (int k = 0; k < 3; k++) d[2][k] = d[0][(k + 1) % 3] * d[1][(k + 2) % 3] - d[0][(k + 2) % 3] * d[1][(k + 1) % 3];
    }
    struct { u64 dt, sample; float accel[3], gyro[3], angle[3], direction[3][3]; u32 attr, pad; } six = {dt, n, {}, {}, {}, {}, 1, 0};
    static_assert(sizeof six == 0x60);
    std::memcpy(six.accel, move.accel, 12); std::memcpy(six.gyro, move.gyro, 12);
    std::memcpy(six.angle, angle_, 12); std::memcpy(six.direction, d, 36);
    lifo(pad + 0x1e60, &six, sizeof six);
}
