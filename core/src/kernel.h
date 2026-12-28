#pragma once
#include "cpu.h"
#include <chrono>
#include <deque>
#include <functional>
#include <list>
#include <memory>
#include <stdexcept>
#include <vector>

using Result = u32;
constexpr Result make_result(u32 module, u32 desc) { return module | desc << 9; }
namespace kres {
constexpr Result InvalidSize = make_result(1, 101), InvalidAddress = make_result(1, 102), OutOfMemory = make_result(1, 104),
    InvalidMemoryState = make_result(1, 106), InvalidMemoryRange = make_result(1, 110), InvalidHandle = make_result(1, 114),
    TimedOut = make_result(1, 117), Cancelled = make_result(1, 118), OutOfRange = make_result(1, 119),
    InvalidEnum = make_result(1, 120), NotFound = make_result(1, 121), SessionClosed = make_result(1, 123),
    InvalidState = make_result(1, 125), NotImplemented = make_result(1, 33);
}

class Kernel;
struct System;

struct KObject {
    virtual ~KObject() = default;
    virtual bool signaled() const { return false; }
};
using ObjRef = std::shared_ptr<KObject>;

/// Answer of a service call that has to wait; never reaches the guest.
constexpr Result kRetry = 0xffffffff;

/// One event shared by its readable and writable handles.
struct KEvent : KObject {
    bool set = false;
    bool signaled() const override { return set; }
};
struct KSharedMemory : KObject {
    u8* host; u64 size;
    KSharedMemory(u8* h, u64 s) : host(h), size(s) {}
};
struct KTransferMemory : KObject { u64 addr = 0, size = 0; };
struct KProcess : KObject {};
struct KResourceLimit : KObject {};
struct KSession : KObject {
    /// Handles the message in the caller's TLS buffer at `tls`.
    virtual Result request(System& sys, u64 tls) = 0;
};

struct KThread : KObject {
    enum State { Created, Ready, WaitSync, WaitMutex, WaitCondVar, WaitAddress, WaitService, Sleeping, Dead };
    CpuState ctx;
    State state = Created;
    u64 id = 0, tls = 0, core_mask = 0xf;
    s32 priority = 44, core = 0;
    u64 deadline = ~0ull;                 // guest time in ns
    std::vector<ObjRef> wait_objs;
    u64 wait_key = 0, mutex_addr = 0;     // condition variable / address arbiter key and mutex
    u32 mutex_tag = 0;
    bool cancel = false, suspended = false;
    u64 round = 0;                        // scheduling round it last ran in
    // A service call that has to wait is repeated until it is done; this lasts across the repeats.
    u64 ipc_since = 0, ipc_progress = 0;
    std::shared_ptr<void> ipc_state;
    bool signaled() const override { return state == Dead; }
};
using ThreadRef = std::shared_ptr<KThread>;

/// Emulated kernel: owns threads, handles and the system call layer.
class Kernel {
public:
    static constexpr u64 kCodeBase = 0x08000000, kTlsBase = 0x04000000, kStackRegion = 0x20000000, kStackRegionSize = 0x40000000,
        kHeapBase = 0x100000000, kHeapRegionSize = 0x100000000, kAliasBase = 0x200000000, kAliasSize = 0x40000000;

    Kernel(System& sys, u64 memory_size);

    /// Runs guest threads for about `ns` of host time.
    void run(u64 ns);
    ThreadRef create_thread(u64 entry, u64 arg, u64 sp, s32 prio, s32 core);
    void start_thread(KThread& t);
    /// Makes room for `size` bytes, or as much as the host allows. Only before the program starts.
    void grow_memory(u64 size);

    u32 add_handle(ObjRef o);
    ObjRef get(u32 handle);
    template <class T> std::shared_ptr<T> get_as(u32 h) { return std::dynamic_pointer_cast<T>(get(h)); }
    void signal(KEvent& e);

    u64 now_ns() const { return paused_ ? pause_time_ : host_ns() - offset_; }
    u64 ticks() const { return u64(u128(now_ns()) * 12 / 625); }   // 19.2 MHz
    void pause();
    void resume();

    bool finished = false;
    u64 used_memory = 0;
    u64 program_id = 0x0100000000001000;      // the one homebrew runs under
    u64 system_resource = 0;                  // memory for tables, which allows mapping more by address
    Memory mem;
    Cpu cpu;
    ThreadRef current;

private:
    static u64 host_ns();
    void handle_svc(int n);
    void switch_to(const ThreadRef& t);
    void block(KThread::State s, u64 timeout_ns);
    void wake(KThread& t, Result r);
    void check_sync(KThread& t);
    void check_timeouts();
    void unlock_mutex(u64 addr);
    void exit_thread();
    Result wait_sync(u64 handles, s32 count, s64 timeout);
    Result get_info(u64& out, u32 id, u32 handle, u64 sub);
    Result map_memory(u64 dst, u64 src, u64 size);
    Result unmap_memory(u64 dst, u64 src, u64 size);
    Result map_physical(u64 va, u64 size);
    Result unmap_physical(u64 va, u64 size);
    Result send_request(u32 handle, u64 message);
    ThreadRef pick_thread();
    u64 used() const { return used_memory + heap_size_ + physical_size_; }
    u64 alloc_tls();
    u32 host_read32(u64 a) { return mem.read<u32>(a); }

    System& sys_;
    std::vector<ThreadRef> threads_;
    size_t next_thread_ = 0;
    u64 round_ = 1;
    int next_core_ = 0;
    std::vector<ObjRef> handles_{1};
    std::vector<u32> free_handles_;
    std::vector<u64> free_tls_;
    u64 tls_next_ = kTlsBase, tls_mapped_ = kTlsBase;
    u64 next_tid_ = 1, memory_size_, heap_size_ = 0;
    u8 *heap_ = nullptr, *physical_ = nullptr;
    u64 physical_size_ = 0, exception_context_ = 0;
    u64 offset_, pause_time_ = 0;
    bool paused_ = true, reschedule_ = false;
};
