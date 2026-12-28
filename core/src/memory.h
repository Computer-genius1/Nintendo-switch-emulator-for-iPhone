#pragma once
#include "common.h"
#include <map>
#include <vector>

/// Guest virtual memory: a flat page table over a 16 GiB address space.
/// The tables are lazily committed by the host, so unused ranges cost nothing.
class Memory {
public:
    static constexpr u64 kPageBits = 12, kPageSize = 1ull << kPageBits, kPageMask = kPageSize - 1;
    static constexpr u64 kAddressSpace = 1ull << 34;
    static constexpr u64 kNumPages = kAddressSpace >> kPageBits;

    enum Perm : u32 { None = 0, R = 1, W = 2, X = 4, RW = 3, RX = 5 };
    // Memory state values as reported by the QueryMemory system call.
    enum Type : u32 {
        Unmapped = 0, CodeStatic = 3, CodeMutable = 4, Heap = 5, SharedMem = 6,
        ThreadLocal = 0xC, MappedMemory = 0xB, Reserved = 0x10,
    };
    struct Region { u64 size; u32 type, perm, attr; };
    struct Info { u64 addr, size; u32 type, attr, perm; };

    Memory();
    ~Memory();
    Memory(const Memory&) = delete;
    Memory& operator=(const Memory&) = delete;

    static bool range_ok(u64 va, u64 size) {
        return !((va | size) & kPageMask) && size && va < kAddressSpace && size <= kAddressSpace - va;
    }
    /// Allocates zeroed host memory that lives as long as this object.
    u8* alloc_backing(u64 size);
    /// Zeroes part of a backing and gives its memory back to the host.
    static void discard(u8* host, u64 size);
    void map(u64 va, u64 size, u8* host, u32 type, u32 perm);
    void unmap(u64 va, u64 size);
    void protect(u64 va, u64 size, u32 perm);
    void set_attr(u64 va, u64 size, u32 mask, u32 value);
    /// Makes dst an alias of src's host pages. Returns false if src is not fully mapped.
    bool alias(u64 dst, u64 src, u64 size, u32 type, u32 perm);
    bool is_free(u64 va, u64 size) const;
    bool is_mapped(u64 va, u64 size) const;
    Info query(u64 va) const;

    template <class T> T read(u64 va) const {
        u64 page = va >> kPageBits, off = va & kPageMask;
        if (page < kNumPages && off <= kPageSize - sizeof(T)) [[likely]]
            if (const u8* p = rtab_[page]) [[likely]] { T v; std::memcpy(&v, p + off, sizeof(T)); return v; }
        T v; read_block(va, &v, sizeof(T)); return v;
    }
    template <class T> void write(u64 va, const T& v) {
        u64 page = va >> kPageBits, off = va & kPageMask;
        if (page < kNumPages && off <= kPageSize - sizeof(T)) [[likely]]
            if (u8* p = wtab_[page]) [[likely]] { std::memcpy(p + off, &v, sizeof(T)); return; }
        write_block(va, &v, sizeof(T));
    }
    const u8* readable(u64 page) const { return rtab_[page]; }
    void read_block(u64 va, void* out, u64 size) const;
    void write_block(u64 va, const void* in, u64 size);
    /// Kernel-side write that ignores the guest's write permission.
    void poke_block(u64 va, const void* in, u64 size);
    std::string read_string(u64 va, u64 max) const;
    /// Host address behind a guest page, ignoring permissions. Backing memory is never freed, so it stays valid.
    u8* host_ptr(u64 va) const {
        u64 page = va >> kPageBits;
        return page < kNumPages && host_[page] ? host_[page] + (va & kPageMask) : nullptr;
    }
    const u8* fetch_page(u64 page) const { return page < kNumPages ? xtab_[page] : nullptr; }

    /// Bumped whenever cached decoded instructions might be stale.
    u64 code_generation = 1;

private:
    void split(u64 va);
    void set_region(u64 va, u64 size, Region r);
    void apply_perm(u64 page, u32 perm);
    template <class F> void walk(u64 va, u64 size, GuestFault::Kind kind, u8* const* tab, F&& f) const;

    u8 **host_, **rtab_, **wtab_, **xtab_;
    std::map<u64, Region> regions_;   // covers the entire address space
    std::vector<std::pair<u8*, u64>> backings_;
};
