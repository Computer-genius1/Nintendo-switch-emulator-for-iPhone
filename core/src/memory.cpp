#include "memory.h"
#include <algorithm>
#include <new>
#include <sys/mman.h>
#include <unistd.h>

static void* reserve(u64 size) {
    void* p = mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (p == MAP_FAILED) throw std::bad_alloc();
    return p;
}

Memory::Memory() {
    u8*** tables[] = {&host_, &rtab_, &wtab_, &xtab_};
    for (auto t : tables) *t = static_cast<u8**>(reserve(kNumPages * sizeof(u8*)));
    regions_[0] = {kAddressSpace, Unmapped, None, 0};
}

Memory::~Memory() {
    for (u8** t : {host_, rtab_, wtab_, xtab_}) munmap(t, kNumPages * sizeof(u8*));
    for (auto& [p, n] : backings_) munmap(p, n);
}

u8* Memory::alloc_backing(u64 size) {
    u8* p = static_cast<u8*>(reserve(size));
    backings_.emplace_back(p, size);
    return p;
}

void Memory::discard(u8* host, u64 size) {
    // Guest pages are 4 KiB, but the host's may be larger.
    static const u64 page = u64(sysconf(_SC_PAGESIZE));
    u8* end = host + size;
    u8* a = reinterpret_cast<u8*>((reinterpret_cast<uintptr_t>(host) + page - 1) & ~uintptr_t(page - 1));
    u8* b = reinterpret_cast<u8*>(reinterpret_cast<uintptr_t>(end) & ~uintptr_t(page - 1));
    if (a >= b) { std::memset(host, 0, size); return; }
    std::memset(host, 0, size_t(a - host));
    std::memset(b, 0, size_t(end - b));
    if (mmap(a, size_t(b - a), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON | MAP_FIXED, -1, 0) == MAP_FAILED) std::memset(a, 0, size_t(b - a));
}

void Memory::split(u64 va) {
    if (va >= kAddressSpace) return;
    auto it = std::prev(regions_.upper_bound(va));
    if (it->first == va) return;
    Region tail = it->second;
    tail.size = it->first + it->second.size - va;
    it->second.size = va - it->first;
    regions_[va] = tail;
}

void Memory::set_region(u64 va, u64 size, Region r) {
    split(va);
    split(va + size);
    regions_.erase(regions_.lower_bound(va), regions_.lower_bound(va + size));
    r.size = size;
    auto it = regions_.emplace(va, r).first;
    auto same = [](const Region& a, const Region& b) {
        return a.type == b.type && a.perm == b.perm && a.attr == b.attr;
    };
    if (auto next = std::next(it); next != regions_.end() && same(it->second, next->second)) {
        it->second.size += next->second.size;
        regions_.erase(next);
    }
    if (it != regions_.begin())
        if (auto prev = std::prev(it); same(prev->second, it->second)) {
            prev->second.size += it->second.size;
            regions_.erase(it);
        }
}

void Memory::apply_perm(u64 page, u32 perm) {
    u8* h = host_[page];
    rtab_[page] = (perm & R) ? h : nullptr;
    wtab_[page] = (perm & W) ? h : nullptr;
    xtab_[page] = (perm & X) ? h : nullptr;
}

void Memory::map(u64 va, u64 size, u8* host, u32 type, u32 perm) {
    for (u64 i = 0; i < size >> kPageBits; i++) {
        host_[(va >> kPageBits) + i] = host + (i << kPageBits);
        apply_perm((va >> kPageBits) + i, perm);
    }
    set_region(va, size, {size, type, perm, 0});
    code_generation++;
}

void Memory::unmap(u64 va, u64 size) {
    for (u64 p = va >> kPageBits; p < (va + size) >> kPageBits; p++)
        host_[p] = rtab_[p] = wtab_[p] = xtab_[p] = nullptr;
    set_region(va, size, {size, Unmapped, None, 0});
    code_generation++;
}

void Memory::protect(u64 va, u64 size, u32 perm) {
    split(va);
    split(va + size);
    for (u64 p = va >> kPageBits; p < (va + size) >> kPageBits; p++) apply_perm(p, perm);
    for (auto it = regions_.find(va); it != regions_.end() && it->first < va + size; ++it) it->second.perm = perm;
    code_generation++;
}

void Memory::set_attr(u64 va, u64 size, u32 mask, u32 value) {
    split(va);
    split(va + size);
    for (auto it = regions_.find(va); it != regions_.end() && it->first < va + size; ++it)
        it->second.attr = (it->second.attr & ~mask) | (value & mask);
}

bool Memory::alias(u64 dst, u64 src, u64 size, u32 type, u32 perm) {
    if (!is_mapped(src, size)) return false;
    for (u64 i = 0; i < size >> kPageBits; i++) {
        host_[(dst >> kPageBits) + i] = host_[(src >> kPageBits) + i];
        apply_perm((dst >> kPageBits) + i, perm);
    }
    set_region(dst, size, {size, type, perm, 0});
    code_generation++;
    return true;
}

bool Memory::is_free(u64 va, u64 size) const {
    for (u64 p = va >> kPageBits; p < (va + size) >> kPageBits; p++)
        if (host_[p]) return false;
    return true;
}
bool Memory::is_mapped(u64 va, u64 size) const {
    for (u64 p = va >> kPageBits; p < (va + size) >> kPageBits; p++)
        if (!host_[p]) return false;
    return true;
}

Memory::Info Memory::query(u64 va) const {
    if (va >= kAddressSpace) return {kAddressSpace, 0 - kAddressSpace, Reserved, 0, 0};
    auto it = std::prev(regions_.upper_bound(va));
    // Merge neighbours that only differ by how they were created.
    return {it->first, it->second.size, it->second.type, it->second.attr, it->second.perm};
}

template <class F>
void Memory::walk(u64 va, u64 size, GuestFault::Kind kind, u8* const* tab, F&& f) const {
    // Validate everything first so that a faulting access has no partial effect.
    if (size == 0) return;
    if (va >= kAddressSpace || size > kAddressSpace - va) throw GuestFault{va, kind};
    for (u64 p = va >> kPageBits; p <= (va + size - 1) >> kPageBits; p++)
        if (!tab[p]) throw GuestFault{std::max(va, p << kPageBits), kind};
    for (u64 done = 0; done < size;) {
        u64 off = (va + done) & kPageMask, n = std::min(size - done, kPageSize - off);
        f(tab[(va + done) >> kPageBits] + off, done, n);
        done += n;
    }
}

void Memory::read_block(u64 va, void* out, u64 size) const {
    walk(va, size, GuestFault::Read, rtab_, [&](u8* h, u64 d, u64 n) { std::memcpy((u8*)out + d, h, n); });
}
void Memory::write_block(u64 va, const void* in, u64 size) {
    walk(va, size, GuestFault::Write, wtab_, [&](u8* h, u64 d, u64 n) { std::memcpy(h, (const u8*)in + d, n); });
}
void Memory::poke_block(u64 va, const void* in, u64 size) {
    walk(va, size, GuestFault::Write, host_, [&](u8* h, u64 d, u64 n) { std::memcpy(h, (const u8*)in + d, n); });
}
std::string Memory::read_string(u64 va, u64 max) const {
    std::string s;
    while (s.size() < max) {
        char c = read<char>(va + s.size());
        if (!c) break;
        s += c;
    }
    return s;
}
