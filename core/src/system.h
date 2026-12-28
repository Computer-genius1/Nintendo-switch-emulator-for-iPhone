#pragma once
#include "kernel.h"
#include "package.h"
#include <array>
#include <atomic>
#include <map>
#include <mutex>
#include <optional>
#include <set>

std::string hex(u64 v);

struct InputState {
    u64 buttons = 0;
    s32 lx = 0, ly = 0, rx = 0, ry = 0;      // -32767..32767
    int touches = 0;
    struct { u32 id, x, y; } touch[16] = {};   // 1280x720 screen space
};

/// Movement of the console, held in landscape: x to the right, y up the screen, z out of the screen.
struct MotionState { float accel[3] = {0, 0, -1}, gyro[3] = {}; };   // in g and turns per second
/// One of the two rumble motors, as the program last set it.
struct Vibration { float low = 0, low_hz = 160, high = 0, high_hz = 320; };

struct Frame { u32 width = 0, height = 0; std::vector<u32> rgba; u64 serial = 0; };

// ---- IPC ----
struct Service;
using ServiceRef = std::shared_ptr<Service>;
struct IpcBuffer { u64 addr = 0, size = 0; };

/// A decoded request together with the reply being built for it.
struct IpcContext {
    System& sys;
    u32 command = 0;
    std::vector<u8> in;
    std::vector<IpcBuffer> in_bufs, out_bufs;
    std::vector<u32> in_handles;
    std::vector<ServiceRef> in_objects;

    std::vector<u8> out;
    std::vector<ServiceRef> out_objects;
    std::vector<ObjRef> out_copy, out_move;

    template <class T> T arg(size_t off = 0) const { T v{}; if (off + sizeof(T) <= in.size()) std::memcpy(&v, in.data() + off, sizeof(T)); return v; }
    template <class T> void push(const T& v) { size_t n = out.size(); out.resize(n + sizeof(T)); std::memcpy(out.data() + n, &v, sizeof(T)); }
    std::vector<u8> read_buf(size_t i) const;
    std::string read_str(size_t i) const;
    void write_buf(size_t i, const void* p, u64 n) const;
};
struct Service {
    virtual ~Service() = default;
    virtual const char* name() const = 0;
    virtual Result handle(IpcContext& c) = 0;
};
/// Service defined by a function, for interfaces without interesting state.
struct FnService : Service {
    const char* n;
    std::function<Result(IpcContext&)> f;
    FnService(const char* n_, std::function<Result(IpcContext&)> f_) : n(n_), f(std::move(f_)) {}
    const char* name() const override { return n; }
    Result handle(IpcContext& c) override { return f(c); }
};
template <class F> ServiceRef service(const char* n, F f) { return std::make_shared<FnService>(n, std::move(f)); }
Result unknown_command(IpcContext& c, const char* svc);

// ---- Devices ----
/// Display: buffer queue plus the surface memory handles behind it.
struct Display {
    explicit Display(System& s) : sys(s), buffer_event(std::make_shared<KEvent>()), vsync_event(std::make_shared<KEvent>()) {}
    struct Slot { enum S { Empty, Free, Dequeued, Queued, Front } state = Empty; std::vector<u8> gbuf; s32 crop[4] = {}; u32 transform = 0; };
    struct NvMap { u32 size = 0; u64 addr = 0; u32 align = 0, kind = 0; };
    System& sys;
    std::shared_ptr<KEvent> buffer_event, vsync_event;
    Slot slots[64];
    std::deque<int> queue, free_order;
    std::map<u32, NvMap> maps;
    u32 next_map = 1;
    void vsync();
    void update_event();
    std::vector<u8> transact(u32 code, const std::vector<u8>& parcel);
    void reset();
private:
    void present(const Slot& slot);
};
/// An open audio output, or input when `capture` is set.
struct AudioOut {
    struct Buf { u64 tag, addr, size; };
    std::deque<Buf> queue;
    std::deque<u64> released;
    std::shared_ptr<KEvent> event = std::make_shared<KEvent>();
    bool started = false, capture = false;
    u64 front_end = 0, played = 0;     // guest time at which the front buffer finishes
    u32 rate = 48000;
    float volume = 1.0f;
};

/// Mixes voices into the output every five milliseconds while started.
struct AudioRenderer {
    virtual ~AudioRenderer() = default;
    virtual void update(u64 now) = 0;
    bool started = false;
    u64 next = 0;
};

/// Text a program asks the player for. Shared with the host; guarded by host_lock.
struct TextRequest {
    enum State { Waiting, Answered, Canceled } state = Waiting;
    u32 id = 0, min_length = 0, max_length = 0;
    bool password = false, multiline = false, number = false;
    std::string title, message, hint, text;        // `text` starts as the suggestion and ends as the answer
};
struct LibraryApplet {
    virtual ~LibraryApplet() = default;
    virtual void update() = 0;
};

/// Everything making up one emulated console.
struct System {
    System(std::string sd_dir, u64 memory_size);
    /// Loads a homebrew NRO or an unencrypted program package. Throws std::runtime_error with a user-facing message.
    void load(const std::string& path);
    void load_homebrew(const std::string& path);
    void load_program(Package& p);
    void run(u64 ns);
    /// Advances displays, audio and input; returns the guest time of the next event.
    u64 poll(u64 now);
    void request_exit();

    std::shared_ptr<KSession> connect_port(const std::string& name);
    ServiceRef open_service(const std::string& name);
    void log(const std::string& s);
    void log_once(const std::string& s) { if (seen_.insert(s).second) log(s); }

    FileSlice romfs;                           // assets of a packaged program
    bool packaged = false;
    char version[16] = "1.0.0";
    std::string sd_dir, rom_path, font_path, certificates_path;
    Kernel kernel;
    Display display;
    u32 syncpts[192] = {}, next_syncpt = 32;   // graphics progress counters
    std::vector<std::weak_ptr<AudioOut>> audio;
    std::vector<std::weak_ptr<AudioRenderer>> renderers;
    std::vector<std::weak_ptr<LibraryApplet>> applets;
    std::shared_ptr<KSharedMemory> font_mem;
    std::shared_ptr<void> sockets;
    bool network_allowed = false;
    bool accelerate = true;                    // draw with the graphics chip where possible
    std::atomic<u64> chip_draws{0}, software_draws{0};
    std::shared_ptr<KEvent> applet_event = std::make_shared<KEvent>();
    std::deque<u32> applet_messages;
    std::shared_ptr<KSharedMemory> hid_mem, time_mem;
    void (*log_fn)(void*, const char*) = nullptr;
    void* log_ctx = nullptr;

    // Shared with the host front end; guarded by host_lock.
    std::mutex host_lock;
    InputState input;
    MotionState motion;                    // guarded by host_lock
    Vibration vibration[2];                // guarded by host_lock
    bool motion_wanted = false;            // guarded by host_lock
    Frame frame;
    std::deque<s16> pcm;
    std::deque<s16> microphone;            // mono, 48 kHz
    bool microphone_wanted = false;
    std::weak_ptr<TextRequest> text;
    u32 text_serial = 0;

    void update_time_mem();
private:
    void update_input();
    void update_audio(u64 now);
    void begin_buffer(AudioOut& a, const AudioOut::Buf& b);
    void record(AudioOut& a, const AudioOut::Buf& b);
    std::set<std::string> seen_;
    u64 next_vsync_ = 0, next_time_ = 0, input_samples_ = 0;
    u64 motion_time_ = 0;
    float angle_[3] = {}, direction_[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
};

ServiceRef make_filesystem(System& sys);
void ensure_saves(System& sys);
ServiceRef make_game_service(System& sys, const std::string& name);         // null for other names
ServiceRef make_audio_renderer_manager();
ServiceRef make_applet_creator();
ServiceRef make_network_service(System& sys, const std::string& name);      // null for other names
ServiceRef make_ssl_service();
ServiceRef make_opus_service();
ServiceRef make_applet_storage(std::vector<u8> data);
std::array<u64, 2> user_id();
