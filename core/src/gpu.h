#pragma once
// Emulated graphics processor (NVIDIA Maxwell "GM20B").
// Commands run to completion when a program submits them; drawing is done in software.
#include "common.h"
#include <array>
#include <atomic>
#include <functional>
#include <map>
#include <memory>
#include <unordered_map>
#include <vector>

class Memory;
struct System;
namespace gpu {

/// A GPU virtual address space. Pages point straight at host memory.
class AddressSpace {
public:
    static constexpr u64 kPage = 4096, kLimit = 1ull << 40;
    AddressSpace() : top_(1 << 14) {}
    /// Reserves a range; `fixed` picks the address. Returns 0 on failure.
    u64 alloc(u64 size, u64 align, u64 fixed = 0);
    void free(u64 va);
    void map(u64 va, u64 size, const std::function<u8*(u64)>& page_host);
    void unmap(u64 va, u64 size);
    bool allocated(u64 va, u64 size) const;

    u8* ptr(u64 va) const {
        if (va >= kLimit) return nullptr;
        auto& leaf = top_[va >> 26];
        u8* p = leaf ? (*leaf)[va >> 12 & 0x3fff] : nullptr;
        return p ? p + (va & 0xfff) : nullptr;
    }
    /// Host pointer to a range that is contiguous in host memory, else null.
    u8* span(u64 va, u64 size) const;
    /// Unmapped memory reads as zero and ignores writes, as on hardware with fault recovery.
    void read(u64 va, void* out, u64 n) const;
    void write(u64 va, const void* in, u64 n);
    u32 read32(u64 va) const { u32 v = 0; if (u8* p = (va & 3) ? nullptr : ptr(va)) std::memcpy(&v, p, 4); else read(va, &v, 4); return v; }
    void write32(u64 va, u32 v) { if (u8* p = (va & 3) ? nullptr : ptr(va)) std::memcpy(p, &v, 4); else write(va, &v, 4); }

    u32 generation = 1;      // bumped whenever a mapping changes
    struct Mapping { u64 size; u32 handle; u64 buffer_offset; bool owns; };
    std::map<u64, Mapping> mappings;
private:
    using Leaf = std::array<u8*, 1 << 14>;
    std::vector<std::unique_ptr<Leaf>> top_;
    std::map<u64, u64> ranges_;
};

/// Memory layout of a 2D/3D surface. Offsets are separable per axis, so they are kept as tables.
struct Layout {
    std::vector<u32> x;      // per element
    std::vector<u32> y;      // per row
    u32 slice_block = 0, slice = 0, bd = 0;
    static Layout block_linear(u32 width, u32 height, u32 bpp, u32 bh, u32 bd);
    static Layout pitch(u32 width, u32 height, u32 bpp, u32 stride);
    u64 z(u32 z) const { return u64(z >> bd) * slice + (z & ((1u << bd) - 1)) * slice_block; }
    u64 size = 0;
};
u64 gob_offset(u32 xb, u32 y, u32 z, u32 pitch_gobs, u32 height, u32 bh, u32 bd);

/// Macro processor: small programs drivers upload to expand compact commands.
struct Mme {
    std::vector<u32> code = std::vector<u32>(0x1000);
    u32 start[0x100] = {};
    u32 code_ptr = 0, start_ptr = 0;
};

struct Renderer;
struct RendererDelete { void operator()(Renderer*) const; };

/// One command stream with its engine state.
class Channel {
public:
    explicit Channel(System& s);
    void submit(u64 entry);
    void finish();                 // after the last entry of a submission
    std::shared_ptr<AddressSpace> as;
    u32 syncpt = 0;

    // 3D engine state, also read by the renderer
    u32 r3d[0x2000] = {};
    struct ConstBuf { u64 addr = 0; u32 size = 0; bool valid = false; };
    ConstBuf cb[5][18];
    u32 attr_const[32][4];
    u32 instance = 0;
    u64 samples_passed = 0, prims_generated = 0, prims_captured = 0;
    System& sys;

    u64 addr3d(u32 r) const { return (u64(r3d[r] & 0xff) << 32) | r3d[r + 1]; }
    float f3d(u32 r) const { float f; std::memcpy(&f, &r3d[r], 4); return f; }

private:
    void word(u32 w);
    void method(u32 sub, u32 m, u32 v, bool last);
    void method3d(u32 m, u32 v);
    void run_macro(u32 idx, const std::vector<u32>& params);
    void inline_data(u32* r, u32 m, u32 v);
    void copy_engine();
    void blit_2d();
    void semaphore(u32* r);
    void write_semaphore(u64 addr, u64 payload, bool one_word);
    bool condition();
    /// A draw that waits for more instances: drivers send each instance as a draw of its own, and
    /// running them together is far cheaper. Anything that could change the result runs it first.
    struct { bool on = false, indexed = false; u32 prim = 0, first = 0, count = 0, start = 0, n = 0; } held_;
    void hold_draw(bool indexed, u32 first, u32 count);
    void run_held_draw();
    // Command stream position; a command may continue in the next submitted chunk.
    u32 cmd_mode_ = 0, cmd_sub_ = 0, cmd_method_ = 0, cmd_left_ = 0;
    bool cmd_first_ = false;
    u32 class_[8] = {};            // engine bound to each subchannel
    u32 regs_[4][0x1000] = {};     // compute, inline, 2D and copy engines
    u32 shadow_[0x1000] = {};
    Mme mme_;
    int macro_ = -1;
    std::vector<u32> macro_params_;
    std::vector<u8> inline_buf_;
    std::vector<u32> pushed_indices_;
    u32 inline_left_ = 0;
    std::unique_ptr<Renderer, RendererDelete> renderer_;
};

// ---- Worker threads ----
/// Runs f(index, worker) for index in [0, n) on all cores and returns when done.
void parallel_for(int n, const std::function<void(int, int)>& f);
int worker_count();

// ---- Pixel formats ----
/// Colour render target and 2D engine formats.
struct ColorFormat { u8 bpp = 0; u8 kind = 0; bool srgb = false; bool integer = false; };
ColorFormat color_format(u32 f);
void unpack_color(u32 fmt, const u8* p, float out[4]);     // integer formats return raw bits
void pack_color(u32 fmt, const float in[4], u8* p);
float srgb_to_linear(float);
float linear_to_srgb(float);
} // namespace gpu
