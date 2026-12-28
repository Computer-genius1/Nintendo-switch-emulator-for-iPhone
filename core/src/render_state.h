#pragma once
// What a draw call needs besides its vertices, decoded from the engine's registers.
#include "render.h"
#include "shader.h"
#include <algorithm>
#include <bit>
#include <cmath>

namespace gpu {
// Final vertex layout, in words; pixel shader inputs start at kVary.
enum { kPos = 0, kSize = 4, kLayer = 5, kView = 6, kClip = 7, kVary = 15 };

struct Surface {
    u8* base = nullptr;
    u32 width = 0, height = 0, layers = 1, bpp = 0, format = 0;
    ColorFormat cf;
    u64 layer_stride = 0;
    std::shared_ptr<Layout> layout;
    bool volume = false;
    u64 bytes() const { return volume ? layout->z(layers - 1) + layout->slice : layer_stride * (layers - 1) + layout->size; }
    u8* row(u32 layer) const { return base + (volume ? layout->z(layer) : layer * layer_stride); }
};
struct Rect { s32 x0, y0, x1, y1; void clip(s32 a, s32 b, s32 c, s32 d) { x0 = std::max(x0, a); y0 = std::max(y0, b); x1 = std::min(x1, c); y1 = std::min(y1, d); } };

struct BlendState { bool on = false; u8 eq[2] = {1, 1}; u8 src[2] = {2, 2}, dst[2] = {1, 1}; };
struct StencilSide { u32 fail = 1, zfail = 1, zpass = 1, func = 7, ref = 0, mask = 255, write = 255; };
struct RasterState {
    u32 targets = 0;
    Surface color[8];
    u32 write_mask[8] = {};
    BlendState blend[8];
    float blend_color[4] = {};
    Surface depth;
    u32 depth_kind = 0;            // 0 none, otherwise the hardware depth format
    bool ztest = false, zwrite = false, stest = false;
    u32 zfunc = 7;
    StencilSide side[2];
    u32 alpha_func = 7;
    float alpha_ref = 0;
    bool alpha_test = false, alpha_to_coverage = false, logic = false;
    u32 logic_op = 3;
    u32 sx = 1, sy = 1, samples = 1, sample_mask = 0xffff;
    s32 sample_x[8] = {}, sample_y[8] = {};       // 1/256 pixel
    u8 grid_x[8] = {}, grid_y[8] = {};
    const Program* fs = nullptr;
    const Env* env = nullptr;
    bool shade = false, early = false, early_write = false;
    s8 out_reg[8][4];
    int depth_reg = -1, mask_reg = -1;
};
/// A triangle, line (third vertex ~0) or point (second as well), and the vertex that supplies flat inputs.
struct PrimIndex { u32 v[3]; u32 prov; };

// ---- Depth formats ----
/// Converts a depth value to what the buffer can hold, as a float that compares exactly.
inline float quantize(u32 kind, float z) {
    switch (kind) {
    case 0x0a: case 0x19: case 0x1e: case 0x1f: return z;
    case 0x13: return float(u32(std::clamp(z, 0.0f, 1.0f) * 65535.0f + 0.5f));
    }
    return std::nearbyintf(std::clamp(z, 0.0f, 1.0f) * 16777215.0f);
}
/// Whether a 24-bit depth value sits in the low bits: X8Z24, S8Z24, V8Z24 and the X24S8 variant.
inline bool low_depth(u32 kind) { return kind == 0x15 || kind == 0x16 || kind == 0x18 || kind == 0x1d; }
inline float load_depth(u32 kind, const u8* p) {
    u32 v = 0;
    if (kind == 0x13) { u16 h; std::memcpy(&h, p, 2); return h; }
    if (kind == 0x17) return 0;
    std::memcpy(&v, p, 4);
    switch (kind) { case 0x0a: case 0x19: case 0x1e: case 0x1f: return std::bit_cast<float>(v); }
    return float(low_depth(kind) ? v & 0xffffff : v >> 8);
}
inline void store_depth(u32 kind, u8* p, float z) {
    if (kind == 0x13) { u16 h = u16(z); std::memcpy(p, &h, 2); return; }
    if (kind == 0x17) return;
    u32 v;
    std::memcpy(&v, p, 4);
    switch (kind) { case 0x0a: case 0x19: case 0x1e: case 0x1f: v = std::bit_cast<u32>(z); break; default: v = low_depth(kind) ? (v & 0xff000000) | u32(z) : (v & 255) | u32(z) << 8; }
    std::memcpy(p, &v, 4);
}
/// Where a depth buffer keeps its stencil value, or null.
inline u8* stencil_ptr(u32 kind, u8* p) {
    switch (kind) { case 0x16: return p + 3; case 0x14: case 0x17: return p; case 0x19: case 0x1d: case 0x1f: return p + 4; }
    return nullptr;
}

/// Called by tests after each group of pixels has been shaded.
extern void (*check_shading)(const RasterState&, const Exec&);
} // namespace gpu
