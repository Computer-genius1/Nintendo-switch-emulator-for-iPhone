#include "kernel.h"
#include "system.h"
#include <algorithm>
#include <random>
#include <thread>

constexpr u32 kCurrentThread = 0xffff8000, kCurrentProcess = 0xffff8001, kMutexWaiters = 0x40000000;
constexpr u64 kQuantum = 20000;   // instructions per time slice

u64 Kernel::host_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

Kernel::Kernel(System& sys, u64 memory_size) : cpu(mem), sys_(sys), memory_size_(memory_size) {
    cpu.tick = [](void* k) { return static_cast<Kernel*>(k)->ticks(); };
    cpu.tick_ctx = this;
    offset_ = host_ns();
    heap_ = mem.alloc_backing(memory_size);
}

void Kernel::grow_memory(u64 size) {
    for (; size > memory_size_; size = size / 4 * 3 & ~0x1fffffull)
        try { heap_ = mem.alloc_backing(size); memory_size_ = size; return; } catch (std::bad_alloc&) {}
}

void Kernel::pause() { if (!paused_) { pause_time_ = now_ns(); paused_ = true; } }
void Kernel::resume() { if (paused_) { offset_ = host_ns() - pause_time_; paused_ = false; } }

// ---- Handles ----
u32 Kernel::add_handle(ObjRef o) {
    u32 i;
    if (!free_handles_.empty()) { i = free_handles_.back(); free_handles_.pop_back(); handles_[i] = std::move(o); }
    else { i = u32(handles_.size()); handles_.push_back(std::move(o)); }
    return i << 15 | 1;   // same shape as real handles, and clear of the mutex waiter bit
}
ObjRef Kernel::get(u32 h) {
    if (h == kCurrentThread) return current;
    static const ObjRef process = std::make_shared<KProcess>();
    if (h == kCurrentProcess) return process;
    u32 i = h >> 15;
    return (h & 0x7fff) == 1 && i < handles_.size() ? handles_[i] : nullptr;
}

// ---- Threads ----
u64 Kernel::alloc_tls() {
    if (!free_tls_.empty()) { u64 a = free_tls_.back(); free_tls_.pop_back(); static const u8 z[0x200] = {}; mem.write_block(a, z, sizeof z); return a; }
    if (tls_next_ == tls_mapped_) {
        mem.map(tls_mapped_, 0x1000, mem.alloc_backing(0x1000), Memory::ThreadLocal, Memory::RW);
        tls_mapped_ += 0x1000;
    }
    u64 a = tls_next_;
    tls_next_ += 0x200;
    return a;
}

ThreadRef Kernel::create_thread(u64 entry, u64 arg, u64 sp, s32 prio, s32 core) {
    auto t = std::make_shared<KThread>();
    t->id = next_tid_++;
    t->tls = alloc_tls();
    t->ctx.pc = entry;
    t->ctx.sp = sp;
    t->ctx.x[0] = arg;
    t->ctx.tpidrro = t->tls;
    t->priority = prio;
    t->core = core < 0 ? 0 : core;
    threads_.push_back(t);
    return t;
}
void Kernel::start_thread(KThread& t) { t.state = KThread::Ready; }

void Kernel::switch_to(const ThreadRef& t) {
    if (current == t) return;
    if (current) current->ctx = cpu.st;
    current = t;
    if (t) { cpu.st = t->ctx; cpu.st.excl = false; }
}

void Kernel::block(KThread::State s, u64 timeout_ns) {
    current->state = s;
    u64 now = now_ns();
    current->deadline = timeout_ns > ~0ull - now ? ~0ull : now + timeout_ns;
    reschedule_ = true;
}

void Kernel::wake(KThread& t, Result r) {
    t.state = KThread::Ready;
    t.deadline = ~0ull;
    t.wait_objs.clear();
    (&t == current.get() ? cpu.st : t.ctx).x[0] = r;
}

void Kernel::check_sync(KThread& t) {
    for (size_t i = 0; i < t.wait_objs.size(); i++)
        if (t.wait_objs[i]->signaled()) {
            wake(t, 0);
            (&t == current.get() ? cpu.st : t.ctx).x[1] = i;
            return;
        }
}
void Kernel::signal(KEvent& e) {
    e.set = true;
    for (auto& t : threads_) if (t->state == KThread::WaitSync) check_sync(*t);
}

void Kernel::check_timeouts() {
    u64 now = now_ns();
    for (auto& t : threads_) {
        if (t->deadline > now) continue;
        switch (t->state) {
        case KThread::Sleeping: wake(*t, 0); break;
        case KThread::WaitService: t->state = KThread::Ready; t->deadline = ~0ull; break;
        case KThread::WaitSync: case KThread::WaitCondVar: case KThread::WaitAddress: wake(*t, kres::TimedOut); break;
        default: break;
        }
    }
}

/// Hands the mutex to its best waiter, or marks it free.
void Kernel::unlock_mutex(u64 addr) {
    KThread* next = nullptr;
    int waiters = 0;
    for (auto& t : threads_)
        if (t->state == KThread::WaitMutex && t->mutex_addr == addr) {
            waiters++;
            if (!next || t->priority < next->priority) next = t.get();
        }
    mem.write<u32>(addr, next ? next->mutex_tag | (waiters > 1 ? kMutexWaiters : 0) : 0);
    if (next) wake(*next, 0);
}

void Kernel::exit_thread() {
    ThreadRef t = current;
    t->state = KThread::Dead;
    free_tls_.push_back(t->tls);
    reschedule_ = true;
    for (auto& o : threads_) if (o->state == KThread::WaitSync) check_sync(*o);
}

/// The console runs the most urgent thread of each of its four cores at the same time. Here they take
/// turns: every round gives each core one slice. A core without work helps out with another's threads.
ThreadRef Kernel::pick_thread() {
    for (int tries = 0; tries < 2; tries++) {
        if (next_core_ == 4) { next_core_ = 0; round_++; }
        for (; next_core_ < 4; next_core_++) {
            size_t best = threads_.size();
            bool own = false;
            for (size_t i = 0; i < threads_.size(); i++) {
                size_t k = (next_thread_ + i) % threads_.size();
                KThread& t = *threads_[k];
                if (t.state != KThread::Ready || t.suspended || t.round == round_) continue;
                bool mine = t.core == next_core_;
                if (!mine && !(t.core_mask >> next_core_ & 1)) continue;
                if (best == threads_.size() || (mine && !own) || (mine == own && t.priority < threads_[best]->priority)) { best = k; own = mine; }
            }
            if (best == threads_.size()) continue;
            // Among equals the next one in the list has its turn.
            threads_[best]->round = round_;
            next_thread_ = best + 1;
            next_core_++;
            return threads_[best];
        }
    }
    return nullptr;
}

void Kernel::run(u64 ns) {
    resume();
    u64 end = now_ns() + ns;
    while (!finished) {
        u64 now = now_ns();
        if (now >= end) break;
        u64 next_event = sys_.poll(now);
        check_timeouts();
        std::erase_if(threads_, [&](const ThreadRef& t) { return t->state == KThread::Dead && t != current; });

        ThreadRef pick = pick_thread();
        if (!pick) {
            if (threads_.empty() || std::all_of(threads_.begin(), threads_.end(), [](auto& t) { return t->state == KThread::Dead; })) { finished = true; break; }
            u64 until = std::min(end, next_event);
            for (auto& t : threads_) until = std::min(until, t->deadline);
            now = now_ns();
            if (until > now) std::this_thread::sleep_for(std::chrono::nanoseconds(until - now));
            continue;
        }
        switch_to(pick);
        reschedule_ = false;
        s64 left = kQuantum;
        while (left > 0 && !reschedule_ && !finished) {
            left -= s64(cpu.run(left));
            if (cpu.svc < 0) break;   // quantum used up or a yield hint
            handle_svc(cpu.svc);
        }
    }
    if (current) current->ctx = cpu.st;
    pause();
}

// ---- System calls ----
Result Kernel::wait_sync(u64 ptr, s32 count, s64 timeout) {
    if (count < 0 || count > 64) return kres::OutOfRange;
    std::vector<ObjRef> objs;
    for (s32 i = 0; i < count; i++) {
        auto o = get(mem.read<u32>(ptr + 4 * i));
        if (!o) return kres::InvalidHandle;
        if (o->signaled()) { cpu.st.x[1] = i; return 0; }
        objs.push_back(std::move(o));
    }
    if (timeout == 0) return kres::TimedOut;
    if (current->cancel) { current->cancel = false; return kres::Cancelled; }
    current->wait_objs = std::move(objs);
    block(KThread::WaitSync, u64(timeout));
    return kres::TimedOut;   // overwritten on wake
}

Result Kernel::map_memory(u64 dst, u64 src, u64 size) {
    if (!Memory::range_ok(dst, size) || !Memory::range_ok(src, size)) return kres::InvalidAddress;
    if (!mem.is_mapped(src, size)) return kres::InvalidMemoryState;
    if (dst < kStackRegion || dst + size > kStackRegion + kStackRegionSize) return kres::InvalidMemoryRange;
    if (!mem.is_free(dst, size)) return kres::InvalidMemoryState;
    mem.alias(dst, src, size, Memory::MappedMemory, Memory::RW);
    mem.protect(src, size, Memory::None);
    return 0;
}
Result Kernel::unmap_memory(u64 dst, u64 src, u64 size) {
    if (!Memory::range_ok(dst, size) || !Memory::range_ok(src, size)) return kres::InvalidAddress;
    if (!mem.is_mapped(dst, size) || !mem.is_mapped(src, size)) return kres::InvalidMemoryState;
    mem.unmap(dst, size);
    mem.protect(src, size, Memory::RW);
    return 0;
}

/// Maps fresh memory at an address the program chose in the alias region; pages it already has there stay.
Result Kernel::map_physical(u64 va, u64 size) {
    if (!Memory::range_ok(va, size)) return kres::InvalidAddress;
    if (!system_resource) return kres::InvalidState;
    if (va < kAliasBase || va + size > kAliasBase + kAliasSize) return kres::InvalidMemoryRange;
    if (!physical_) try { physical_ = mem.alloc_backing(kAliasSize); } catch (std::bad_alloc&) { return kres::OutOfMemory; }
    std::vector<std::pair<u64, u64>> holes;
    u64 need = 0;
    for (u64 a = va; a < va + size;) {
        auto q = mem.query(a);
        u64 end = std::min(q.addr + q.size, va + size);
        if (q.type == Memory::Unmapped) { holes.push_back({a, end - a}); need += end - a; }
        else if (q.type != Memory::Heap) return kres::InvalidMemoryState;
        a = end;
    }
    if (used() + need > memory_size_) return kres::OutOfMemory;
    for (auto [a, n] : holes) mem.map(a, n, physical_ + (a - kAliasBase), Memory::Heap, Memory::RW);
    physical_size_ += need;
    return 0;
}
Result Kernel::unmap_physical(u64 va, u64 size) {
    if (!Memory::range_ok(va, size)) return kres::InvalidAddress;
    if (!system_resource) return kres::InvalidState;
    if (va < kAliasBase || va + size > kAliasBase + kAliasSize) return kres::InvalidMemoryRange;
    std::vector<std::pair<u64, u64>> parts;
    for (u64 a = va; a < va + size;) {
        auto q = mem.query(a);
        u64 end = std::min(q.addr + q.size, va + size);
        if (q.type == Memory::Heap) parts.push_back({a, end - a});
        else if (q.type != Memory::Unmapped) return kres::InvalidMemoryState;
        a = end;
    }
    for (auto [a, n] : parts) { mem.unmap(a, n); Memory::discard(physical_ + (a - kAliasBase), n); physical_size_ -= n; }
    return 0;
}

Result Kernel::send_request(u32 handle, u64 message) {
    auto s = get_as<KSession>(handle);
    if (!s) return kres::InvalidHandle;
    KThread& t = *current;
    if (!t.ipc_since) t.ipc_since = std::max<u64>(now_ns(), 1);
    Result r = s->request(sys_, message);
    if (r == kRetry) {
        cpu.st.pc -= 4;                                  // run the same call again shortly
        u64 waited = now_ns() - t.ipc_since;
        block(KThread::WaitService, std::clamp<u64>(waited / 16, 100000, 2000000));
        return r;
    }
    t.ipc_since = t.ipc_progress = 0;
    t.ipc_state = nullptr;
    return r;
}

Result Kernel::get_info(u64& out, u32 id, u32, u64 sub) {
    switch (id) {
    case 0: out = 0xf; break;                         // allowed cores
    case 1: out = 0xffffffff0000000full | 0xfffffff0; break;
    case 2: out = kAliasBase; break;       case 3: out = kAliasSize; break;
    case 4: out = kHeapBase; break;        case 5: out = kHeapRegionSize; break;
    case 6: case 21: out = memory_size_; break;
    case 7: case 22: out = used(); break;
    case 8: out = 0; break;
    case 9: out = add_handle(std::make_shared<KResourceLimit>()); break;
    case 10: out = 0; break;
    case 11: { static std::random_device rd; out = u64(rd()) << 32 | rd(); break; }
    case 12: out = 0x00200000; break;      case 13: out = Memory::kAddressSpace - 0x00200000; break;
    case 14: out = kStackRegion; break;    case 15: out = kStackRegionSize; break;
    case 16: out = system_resource; break;
    case 17: out = system_resource ? std::min(system_resource, physical_size_ >> 9) : 0; break;      // its tables
    case 18: out = program_id; break;
    case 20: if (!exception_context_) exception_context_ = alloc_tls(); out = exception_context_; break;
    case 23: out = 1; break;
    case 25: case 0xF0000002: out = sub == ~0ull || sub < 4 ? ticks() : 0; break;
    default: return kres::InvalidEnum;
    }
    return 0;
}

void Kernel::handle_svc(int n) {
    u64* x = cpu.st.x;
    auto ret = [&](Result r) { x[0] = r; };
    switch (n) {
    case 0x01: {   // SetHeapSize
        u64 size = x[1];
        if (size & 0x1fffff) return ret(kres::InvalidSize);
        if (size > heap_size_ && size + physical_size_ > memory_size_) return ret(kres::OutOfMemory);
        if (size > memory_size_) return ret(kres::OutOfMemory);
        if (size > heap_size_) mem.map(kHeapBase + heap_size_, size - heap_size_, heap_ + heap_size_, Memory::Heap, Memory::RW);
        else if (size < heap_size_) {
            mem.unmap(kHeapBase + size, heap_size_ - size);
            Memory::discard(heap_ + size, heap_size_ - size);
        }
        heap_size_ = size;
        x[1] = kHeapBase;
        return ret(0);
    }
    case 0x02: case 0x03:   // SetMemoryPermission, SetMemoryAttribute
        if (!Memory::range_ok(x[0], x[1])) return ret(kres::InvalidAddress);
        if (!mem.is_mapped(x[0], x[1])) return ret(kres::InvalidMemoryState);
        if (n == 2) mem.protect(x[0], x[1], u32(x[2]) & 7); else mem.set_attr(x[0], x[1], u32(x[2]), u32(x[3]));
        return ret(0);
    case 0x04: return ret(map_memory(x[0], x[1], x[2]));
    case 0x05: return ret(unmap_memory(x[0], x[1], x[2]));
    case 0x06: {   // QueryMemory
        auto q = mem.query(x[2]);
        struct { u64 addr, size; u32 type, attr, perm, ipc, dev, pad; } info = {q.addr, q.size, q.type, q.attr, q.perm, 0, 0, 0};
        mem.write(x[0], info);
        x[1] = 0;
        return ret(0);
    }
    case 0x07: finished = true; return;
    case 0x08: {   // CreateThread
        auto t = create_thread(x[1], x[2], x[3], s32(x[4]), s32(x[5]));
        x[1] = add_handle(t);
        return ret(0);
    }
    case 0x09: {
        auto t = get_as<KThread>(u32(x[0]));
        if (!t) return ret(kres::InvalidHandle);
        if (t->state != KThread::Created) return ret(kres::InvalidState);
        start_thread(*t);
        return ret(0);
    }
    case 0x0a: exit_thread(); return;
    case 0x0b: {   // SleepThread; zero and negative values are yields
        s64 ns = s64(x[0]);
        if (ns > 0) block(KThread::Sleeping, u64(ns)); else reschedule_ = true;
        return;
    }
    case 0x0c: { auto t = get_as<KThread>(u32(x[1])); if (!t) return ret(kres::InvalidHandle); x[1] = u32(t->priority); return ret(0); }
    case 0x0d: { auto t = get_as<KThread>(u32(x[0])); if (!t) return ret(kres::InvalidHandle); t->priority = s32(x[1]); return ret(0); }
    case 0x0e: { auto t = get_as<KThread>(u32(x[2])); if (!t) return ret(kres::InvalidHandle); x[1] = u32(t->core); x[2] = t->core_mask; return ret(0); }
    case 0x0f: {
        auto t = get_as<KThread>(u32(x[0]));
        if (!t) return ret(kres::InvalidHandle);
        if (s32(x[1]) >= 0) t->core = s32(x[1]);
        if (x[2]) t->core_mask = x[2];
        return ret(0);
    }
    case 0x10: x[0] = u32(current->core); return;
    case 0x11: { auto e = get_as<KEvent>(u32(x[0])); if (!e) return ret(kres::InvalidHandle); signal(*e); return ret(0); }
    case 0x12: { auto e = get_as<KEvent>(u32(x[0])); if (!e) return ret(kres::InvalidHandle); e->set = false; return ret(0); }
    case 0x13: {   // MapSharedMemory
        auto s = get_as<KSharedMemory>(u32(x[0]));
        if (!s) return ret(kres::InvalidHandle);
        if (!Memory::range_ok(x[1], x[2]) || x[2] > s->size) return ret(kres::InvalidSize);
        if (!mem.is_free(x[1], x[2])) return ret(kres::InvalidMemoryState);
        mem.map(x[1], x[2], s->host, Memory::SharedMem, u32(x[3]) & 3);
        return ret(0);
    }
    case 0x14:
        if (!get_as<KSharedMemory>(u32(x[0]))) return ret(kres::InvalidHandle);
        if (!Memory::range_ok(x[1], x[2])) return ret(kres::InvalidAddress);
        mem.unmap(x[1], x[2]);
        return ret(0);
    case 0x15: {   // CreateTransferMemory
        if (!Memory::range_ok(x[1], x[2])) return ret(kres::InvalidAddress);
        auto t = std::make_shared<KTransferMemory>();
        t->addr = x[1]; t->size = x[2];
        x[1] = add_handle(t);
        return ret(0);
    }
    case 0x16: {
        u32 h = u32(x[0]);
        if (h == kCurrentThread || h == kCurrentProcess) return ret(0);
        if (!get(h)) return ret(kres::InvalidHandle);
        handles_[h >> 15].reset();
        free_handles_.push_back(h >> 15);
        return ret(0);
    }
    case 0x17: {   // ResetSignal
        auto o = get(u32(x[0]));
        if (!o) return ret(kres::InvalidHandle);
        if (!o->signaled()) return ret(kres::InvalidState);
        if (auto e = std::dynamic_pointer_cast<KEvent>(o)) e->set = false;
        return ret(0);
    }
    case 0x18: return ret(wait_sync(x[1], s32(x[2]), s64(x[3])));
    case 0x19: {   // CancelSynchronization
        auto t = get_as<KThread>(u32(x[0]));
        if (!t) return ret(kres::InvalidHandle);
        if (t->state == KThread::WaitSync) wake(*t, kres::Cancelled); else t->cancel = true;
        return ret(0);
    }
    case 0x1a: {   // ArbitrateLock(owner, address, own tag)
        if (mem.read<u32>(x[1]) != (u32(x[0]) | kMutexWaiters)) return ret(0);
        if (!get_as<KThread>(u32(x[0]))) return ret(kres::InvalidHandle);
        current->mutex_addr = x[1];
        current->mutex_tag = u32(x[2]);
        block(KThread::WaitMutex, ~0ull);
        return;
    }
    case 0x1b: unlock_mutex(x[0]); return ret(0);
    case 0x1c: {   // WaitProcessWideKeyAtomic(mutex, condvar, tag, timeout)
        u64 m = x[0], cv = x[1], timeout = x[3];
        current->mutex_tag = u32(x[2]);
        unlock_mutex(m);
        mem.write<u32>(cv, 1);
        if (timeout == 0) return ret(kres::TimedOut);
        current->mutex_addr = m;
        current->wait_key = cv;
        block(KThread::WaitCondVar, timeout);
        return;
    }
    case 0x1d: {   // SignalProcessWideKey(condvar, count)
        u64 cv = x[0];
        s32 count = s32(x[1]);
        for (;;) {
            KThread* best = nullptr;
            for (auto& t : threads_)
                if (t->state == KThread::WaitCondVar && t->wait_key == cv && (!best || t->priority < best->priority)) best = t.get();
            if (!best) { mem.write<u32>(cv, 0); break; }
            if (s32(x[1]) > 0 && count-- <= 0) break;
            u32 owner = mem.read<u32>(best->mutex_addr);
            if (owner == 0) { mem.write<u32>(best->mutex_addr, best->mutex_tag); wake(*best, 0); }
            else { mem.write<u32>(best->mutex_addr, owner | kMutexWaiters); best->state = KThread::WaitMutex; best->deadline = ~0ull; }
        }
        return ret(0);
    }
    case 0x1e: x[0] = ticks(); return;
    case 0x1f: {   // ConnectToNamedPort
        auto s = sys_.connect_port(mem.read_string(x[1], 12));
        if (!s) return ret(kres::NotFound);
        x[1] = add_handle(s);
        return ret(0);
    }
    case 0x21: case 0x22: {   // SendSyncRequest, SendSyncRequestWithUserBuffer(address, size, session)
        if (n == 0x22 && (!Memory::range_ok(x[0], x[1]) || !mem.is_mapped(x[0], x[1]))) return ret(kres::InvalidAddress);
        Result r = n == 0x21 ? send_request(u32(x[0]), current->tls) : send_request(u32(x[2]), x[0]);
        if (r != kRetry) ret(r);
        return;
    }
    case 0x24: x[1] = 0x51; return ret(0);
    case 0x25: { auto t = get_as<KThread>(u32(x[1])); if (!t) return ret(kres::InvalidHandle); x[1] = t->id; return ret(0); }
    case 0x26: {   // Break
        if (u32(x[0]) >> 31) return ret(0);   // notification only
        u32 rc = 0;
        if (x[2] == 4 && x[1] && x[1] < Memory::kAddressSpace) try { rc = mem.read<u32>(x[1]); } catch (GuestFault&) {}
        char msg[128];
        snprintf(msg, sizeof msg, "The program aborted (code %u, result %04u-%04u).", u32(x[0]), 2000 + (rc & 511), rc >> 9 & 8191);
        throw std::runtime_error(msg);
    }
    case 0x27: sys_.log("guest: " + mem.read_string(x[0], std::min<u64>(x[1], 1024))); return ret(0);
    case 0x29: { u64 v = 0; Result r = get_info(v, u32(x[1]), u32(x[2]), x[3]); x[1] = v; return ret(r); }
    case 0x2a: case 0x2b: return ret(0);
    case 0x2c: return ret(map_physical(x[0], x[1]));
    case 0x2d: return ret(unmap_physical(x[0], x[1]));
    case 0x30: case 0x31: case 0x37: {   // limit, use and highest use of a resource
        if (!get_as<KResourceLimit>(u32(x[1]))) return ret(kres::InvalidHandle);
        static const u64 most[] = {0, 800, 900, 200, 900};
        u32 which = u32(x[2]);
        if (which > 4) return ret(kres::InvalidEnum);
        u64 now = which == 0 ? used() : which == 1 ? threads_.size() : 32;
        x[1] = n != 0x30 ? now : which == 0 ? memory_size_ : most[which];
        return ret(0);
    }
    case 0x32: {   // SetThreadActivity: collectors stop other threads this way to look at their registers
        auto t = get_as<KThread>(u32(x[0]));
        if (!t || t == current) return ret(kres::InvalidHandle);
        if (x[1] > 1) return ret(kres::InvalidEnum);
        if (t->state == KThread::Dead || t->suspended == bool(x[1])) return ret(kres::InvalidState);
        t->suspended = x[1];
        return ret(0);
    }
    case 0x33: {   // GetThreadContext3
        auto t = get_as<KThread>(u32(x[1]));
        if (!t || t == current) return ret(kres::InvalidHandle);
        if (!t->suspended) return ret(kres::InvalidState);
        struct { u64 r[29], fp, lr, sp, pc; u32 pstate, pad; V128 v[32]; u32 fpcr, fpsr; u64 tpidr; } out{};
        static_assert(sizeof out == 0x320);
        const CpuState& s = t->ctx;
        std::memcpy(out.r, s.x, sizeof out.r);
        out.fp = s.x[29]; out.lr = s.x[30]; out.sp = s.sp; out.pc = s.pc; out.pstate = s.nzcv();
        std::memcpy(out.v, s.v, sizeof out.v);
        out.fpcr = s.fpcr; out.fpsr = s.fpsr; out.tpidr = s.tpidr;
        mem.write_block(x[0], &out, sizeof out);
        return ret(0);
    }
    case 0x36: return ret(0);   // SynchronizePreemptionState
    case 0x34: {   // WaitForAddress(address, type, value, timeout)
        u64 a = x[0];
        s32 v = mem.read<s32>(a), want = s32(x[2]);
        bool wait = x[1] == 2 ? v == want : v < want;
        if (!wait) return ret(kres::InvalidState);
        if (x[1] == 1) mem.write<s32>(a, v - 1);
        if (x[3] == 0) return ret(kres::TimedOut);
        current->wait_key = a;
        block(KThread::WaitAddress, x[3]);
        return;
    }
    case 0x35: {   // SignalToAddress(address, type, value, count)
        u64 a = x[0];
        s32 v = mem.read<s32>(a), want = s32(x[2]), count = s32(x[3]);
        if (x[1]) {
            if (v != want) return ret(kres::InvalidState);
            s32 waiting = s32(std::count_if(threads_.begin(), threads_.end(), [&](auto& t) { return t->state == KThread::WaitAddress && t->wait_key == a; }));
            s32 nv = v + 1;
            if (x[1] == 2) nv = waiting == 0 ? v + 1 : count <= 0 || waiting <= count ? v - 1 : v;
            mem.write<s32>(a, nv);
        }
        for (s32 done = 0; count <= 0 || done < count; done++) {
            KThread* best = nullptr;
            for (auto& t : threads_)
                if (t->state == KThread::WaitAddress && t->wait_key == a && (!best || t->priority < best->priority)) best = t.get();
            if (!best) break;
            wake(*best, 0);
        }
        return ret(0);
    }
    case 0x45: {   // CreateEvent: both handles refer to the same object
        auto e = std::make_shared<KEvent>();
        x[1] = add_handle(e);
        x[2] = add_handle(e);
        return ret(0);
    }
    case 0x50: {   // CreateSharedMemory
        if (!x[1] || (x[1] & 0xfff) || x[1] > memory_size_) return ret(kres::InvalidSize);
        x[1] = add_handle(std::make_shared<KSharedMemory>(mem.alloc_backing(x[1]), x[1]));
        return ret(0);
    }
    default:
        sys_.log_once("unimplemented system call 0x" + hex(u32(n)));
        return ret(kres::NotImplemented);
    }
}
