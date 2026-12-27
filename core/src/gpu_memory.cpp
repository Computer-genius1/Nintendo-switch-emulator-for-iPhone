#include "gpu.h"
#include <algorithm>
#include <condition_variable>
#include <mutex>
#include <thread>

namespace gpu {

bool AddressSpace::allocated(u64 va, u64 size) const {
    auto it = ranges_.upper_bound(va);
    if (it == ranges_.begin()) return false;
    --it;
    return va + size <= it->first + it->second;
}

u64 AddressSpace::alloc(u64 size, u64 align, u64 fixed) {
    size = (size + kPage - 1) & ~(kPage - 1);
    if (!size || size > kLimit) return 0;
    if (align < kPage || (align & (align - 1))) align = 0x10000;
    if (fixed) {
        if (fixed >= kLimit || size > kLimit - fixed) return 0;
        auto it = ranges_.lower_bound(fixed);
        if (it != ranges_.end() && it->first < fixed + size) return 0;
        if (it != ranges_.begin() && std::prev(it)->first + std::prev(it)->second > fixed) return 0;
        ranges_[fixed] = size;
        return fixed;
    }
    u64 at = 0x10000000;       // keeps clear of the shader memory windows
    for (auto& [start, len] : ranges_) {
        if (at + size <= start) break;
        at = std::max(at, (start + len + align - 1) & ~(align - 1));
    }
    if (at + size > kLimit) return 0;
    ranges_[at] = size;
    return at;
}
void AddressSpace::free(u64 va) { ranges_.erase(va); }

void AddressSpace::map(u64 va, u64 size, const std::function<u8*(u64)>& page_host) {
    if (va >= kLimit || size > kLimit - va) return;
    for (u64 off = 0; off < size; off += kPage) {
        auto& leaf = top_[(va + off) >> 26];
        if (!leaf) leaf = std::make_unique<Leaf>();
        (*leaf)[(va + off) >> 12 & 0x3fff] = page_host(off);
    }
    generation++;
}
void AddressSpace::unmap(u64 va, u64 size) { map(va, size, [](u64) -> u8* { return nullptr; }); }

u8* AddressSpace::span(u64 va, u64 size) const {
    u8* base = ptr(va);
    if (!base || size > kLimit) return nullptr;
    for (u64 p = (va & ~(kPage - 1)) + kPage; p < va + size; p += kPage)
        if (ptr(p) != base + (p - va)) return nullptr;
    return base;
}
void AddressSpace::read(u64 va, void* out, u64 n) const {
    for (u8* o = static_cast<u8*>(out); n;) {
        u64 c = std::min(n, kPage - (va & (kPage - 1)));
        if (u8* p = ptr(va)) std::memcpy(o, p, c); else std::memset(o, 0, c);
        o += c; va += c; n -= c;
    }
}
void AddressSpace::write(u64 va, const void* in, u64 n) {
    for (const u8* i = static_cast<const u8*>(in); n;) {
        u64 c = std::min(n, kPage - (va & (kPage - 1)));
        if (u8* p = ptr(va)) std::memcpy(p, i, c);
        i += c; va += c; n -= c;
    }
}

// ---- Surface layouts ----
static u32 gob_x(u32 x) { return (x & 32) << 3 | (x & 16) << 1 | (x & 15); }
static u32 gob_y(u32 y) { return (y & 6) << 5 | (y & 1) << 4; }

u64 gob_offset(u32 xb, u32 y, u32 z, u32 pitch_gobs, u32 height, u32 bh, u32 bd) {
    u64 block = 512ull << (bh + bd);
    u64 rows = (height + (8u << bh) - 1) >> (3 + bh);
    return (u64(z >> bd) * rows * pitch_gobs + u64(y >> (3 + bh)) * pitch_gobs + xb / 64) * block
        + (z & ((1u << bd) - 1)) * (512ull << bh) + (y >> 3 & ((1u << bh) - 1)) * 512 + gob_x(xb & 63) + gob_y(y & 7);
}
Layout Layout::block_linear(u32 w, u32 h, u32 bpp, u32 bh, u32 bd) {
    Layout l;
    l.x.resize(w);
    l.y.resize(h);
    u32 block = 512u << (bh + bd), gobs = (w * bpp + 63) / 64;
    for (u32 i = 0; i < w; i++) l.x[i] = i * bpp / 64 * block + gob_x(i * bpp & 63);
    for (u32 i = 0; i < h; i++) l.y[i] = (i >> (3 + bh)) * gobs * block + (i >> 3 & ((1u << bh) - 1)) * 512 + gob_y(i & 7);
    l.bd = bd;
    l.slice_block = 512u << bh;
    l.slice = gobs * ((h + (8u << bh) - 1) >> (3 + bh)) * block;
    l.size = l.slice;
    return l;
}
Layout Layout::pitch(u32 w, u32 h, u32 bpp, u32 stride) {
    Layout l;
    l.x.resize(w);
    l.y.resize(h);
    for (u32 i = 0; i < w; i++) l.x[i] = i * bpp;
    for (u32 i = 0; i < h; i++) l.y[i] = i * stride;
    l.slice = l.slice_block = h * stride;
    l.size = u64(h) * stride;
    return l;
}

// ---- Worker threads ----
namespace {
struct Pool {
    std::mutex m;
    std::condition_variable wake, done;
    std::vector<std::thread> threads;
    const std::function<void(int, int)>* job = nullptr;
    std::atomic<int> next{0};
    int count = 0, running = 0;
    u64 serial = 0;
    bool quit = false;
    Pool() {
        int n = std::clamp(int(std::thread::hardware_concurrency()), 1, 8) - 1;
        for (int i = 0; i < n; i++) threads.emplace_back([this, i] { loop(i + 1); });
    }
    ~Pool() {
        { std::lock_guard l(m); quit = true; }
        wake.notify_all();
        for (auto& t : threads) t.join();
    }
    void loop(int id) {
        u64 seen = 0;
        std::unique_lock l(m);
        for (;;) {
            wake.wait(l, [&] { return quit || serial != seen; });
            if (quit) return;
            seen = serial;
            if (!job) continue;
            auto* j = job;
            running++;
            l.unlock();
            for (int i; (i = next.fetch_add(1)) < count;) (*j)(i, id);
            l.lock();
            if (!--running) done.notify_all();
        }
    }
};
Pool& pool() { static Pool p; return p; }
std::mutex pool_user;      // several emulator instances may share the pool
}
int worker_count() { return int(pool().threads.size()) + 1; }
void parallel_for(int n, const std::function<void(int, int)>& f) {
    Pool& p = pool();
    std::lock_guard user(pool_user);
    if (n <= 1 || p.threads.empty()) { for (int i = 0; i < n; i++) f(i, 0); return; }
    {
        std::lock_guard l(p.m);
        p.job = &f; p.count = n; p.next = 0; p.serial++;
    }
    p.wake.notify_all();
    for (int i; (i = p.next.fetch_add(1)) < n;) f(i, 0);
    std::unique_lock l(p.m);
    p.job = nullptr;           // late wakers find nothing to do
    p.done.wait(l, [&] { return p.running == 0; });
}
} // namespace gpu
