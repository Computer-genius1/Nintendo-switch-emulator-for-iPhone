// Draw calls, clears and compute jobs. Triangles are binned into tiles that worker threads shade in parallel.
#include "render.h"
#include "shader.h"
#include "system.h"
#include "tess.h"
#include <algorithm>
#include <bit>
#include <cmath>
#include <mutex>

namespace gpu {
namespace {
constexpr int kTile = 64;
template <class Fn> inline void each(u64 m, Fn f) { for (; m; m &= m - 1) f(std::countr_zero(m)); }
inline float F(u32 v) { return std::bit_cast<float>(v); }

// ---- Final vertex layout, in words ----
enum { kPos = 0, kSize = 4, kLayer = 5, kView = 6, kClip = 7, kVary = 15 };

struct Surface {
    u8* base = nullptr;
    u32 width = 0, height = 0, layers = 1, bpp = 0, format = 0;
    ColorFormat cf;
    u64 layer_stride = 0;
    std::shared_ptr<Layout> layout;
    bool volume = false;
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
struct Tri {
    s64 a[3], b[3], c[3];
    Rect box;
    float x0, y0, z0, zx, zy, zmin, zmax;
    u32 planes, layer;
    bool front;
};
/// Triangles set up by one worker, in submission order.
struct TriChunk { std::vector<Tri> tris; std::vector<float> planes; };

u32 compare_index(u32 f) { return f == 0 ? 7 : f >= 0x200 ? (f - 0x200) & 7 : (f - 1) & 7; }
template <class T> bool compare(u32 f, T a, T b) {
    switch (f) { case 0: return false; case 1: return a < b; case 2: return a == b; case 3: return a <= b;
                 case 4: return a > b; case 5: return a != b; case 6: return a >= b; }
    return true;
}
u32 stencil_op(u32 op) {
    switch (op) { case 0: return 2; case 0x1e00: return 1; case 0x1e01: return 3; case 0x1e02: return 4; case 0x1e03: return 5;
                  case 0x150a: return 6; case 0x8507: return 7; case 0x8508: return 8; }
    return op;
}
u8 apply_stencil(u32 op, u8 v, u32 ref, u32 write) {
    u32 n = v;
    switch (op) { case 2: n = 0; break; case 3: n = ref; break; case 4: n = v == 255 ? 255 : v + 1u; break; case 5: n = v ? v - 1u : 0; break;
                  case 6: n = ~u32(v); break; case 7: n = v + 1u; break; case 8: n = v - 1u; break; }
    return u8((v & ~write) | (n & write));
}
// Normalised blend enumerations: factors follow the D3D numbering plus 20..23 for constants.
u8 blend_factor(u32 v) {
    if (!(v & 0x4000)) return u8(v & 31);
    switch (v & ~0x4000u) {
    case 0: return 1; case 1: return 2; case 0x300: return 3; case 0x301: return 4; case 0x302: return 5; case 0x303: return 6; case 0x304: return 7;
    case 0x305: return 8; case 0x306: return 9; case 0x307: return 10; case 0x308: return 11; case 0x8001: return 20; case 0x8002: return 21;
    case 0x8003: return 22; case 0x8004: return 23; case 0x88f9: return 16; case 0x88fa: return 17; case 0x8589: return 18; case 0x88fb: return 19;
    }
    return 2;
}
u8 blend_equation(u32 v) { return v == 0x8006 ? 1 : v == 0x800a ? 2 : v == 0x800b ? 3 : v == 0x8007 ? 4 : v == 0x8008 ? 5 : u8(v & 7); }

u32 depth_bpp(u32 f) { return f == 0x13 ? 2 : f == 0x17 ? 1 : f == 0x19 || f == 0x1d || f == 0x1e || f == 0x1f ? 8 : 4; }
/// Converts a depth value to what the buffer can hold, as a float that compares exactly.
inline float quantize(u32 kind, float z) {
    switch (kind) {
    case 0x0a: case 0x19: case 0x1e: case 0x1f: return z;
    case 0x13: return float(u32(std::clamp(z, 0.0f, 1.0f) * 65535.0f + 0.5f));
    }
    return std::nearbyintf(std::clamp(z, 0.0f, 1.0f) * 16777215.0f);
}
inline float load_depth(u32 kind, const u8* p) {
    u32 v = 0;
    if (kind == 0x13) { u16 h; std::memcpy(&h, p, 2); return h; }
    if (kind == 0x17) return 0;
    std::memcpy(&v, p, 4);
    switch (kind) { case 0x0a: case 0x19: case 0x1e: case 0x1f: return F(v); case 0x16: case 0x1d: return float(v & 0xffffff); }
    return float(v >> 8);
}
inline void store_depth(u32 kind, u8* p, float z) {
    if (kind == 0x13) { u16 h = u16(z); std::memcpy(p, &h, 2); return; }
    if (kind == 0x17) return;
    u32 v;
    std::memcpy(&v, p, 4);
    switch (kind) { case 0x0a: case 0x19: case 0x1e: case 0x1f: v = std::bit_cast<u32>(z); break; case 0x16: case 0x1d: v = (v & 0xff000000) | u32(z); break; default: v = (v & 255) | u32(z) << 8; }
    std::memcpy(p, &v, 4);
}
inline u8* stencil_ptr(u32 kind, u8* p) {
    switch (kind) { case 0x16: return p + 3; case 0x14: case 0x17: return p; case 0x19: case 0x1d: case 0x1f: return p + 4; }
    return nullptr;
}

// ---- Per-worker shading of one tile ----
struct TileWorker {
    Exec exec;
    const RasterState* st = nullptr;
    int quads = 0;
    s32 qx[16], qy[16];
    const Tri* tri[16];
    const float* planes[16];
    u64 cov[8];
    u32 seen[kTile / 2];
    s32 tile_x = 0, tile_y = 0;
    u64 passed = 0;

    void begin_tile(s32 x, s32 y) { tile_x = x; tile_y = y; quads = 0; std::memset(seen, 0, sizeof seen); std::memset(cov, 0, sizeof cov); }
    void raster(const Tri& t, const float* pl);
    void flush();
private:
    void add_quad(const Tri& t, const float* pl, s32 x, s32 y, const u8* c);
    bool depth_stencil(const Tri& t, u8* p, float z, bool write);
    void write_color(u32 rt, u32 sample, u64 m, const u32* const (&reg)[4], const u32* const (&reg1)[4]);
    alignas(64) float c_[4][kLanes], d_[4][kLanes], s1_[4][kLanes], f_[4][kLanes];
};

static inline s64 floor_div(s64 a, s64 b) { s64 q = a / b; return q - (a % b != 0 && (a ^ b) < 0); }

void TileWorker::raster(const Tri& t, const float* pl) {
    s32 x0 = std::max(t.box.x0, tile_x), x1 = std::min(t.box.x1, tile_x + kTile);
    s32 y0 = std::max(t.box.y0, tile_y), y1 = std::min(t.box.y1, tile_y + kTile);
    if (x0 >= x1 || y0 >= y1) return;
    u32 ns = st->samples;
    bool inside = ns == 1;
    if (inside) for (int e = 0; e < 3; e++) {
        s64 cx = t.a[e] >= 0 ? x0 : x1 - 1, cy = t.b[e] >= 0 ? y0 : y1 - 1;
        if (t.a[e] * (cx * 256 + 128) + t.b[e] * (cy * 256 + 128) + t.c[e] < 0) inside = false;
        cx = t.a[e] >= 0 ? x1 - 1 : x0; cy = t.b[e] >= 0 ? y1 - 1 : y0;
        if (t.a[e] * (cx * 256 + 128) + t.b[e] * (cy * 256 + 128) + t.c[e] < 0) return;
    }
    auto span = [&](s32 y, u32 s, s32& lo, s32& hi) {
        lo = x0; hi = x1;
        if (inside) return;
        for (int e = 0; e < 3; e++) {
            s64 r = t.c[e] + t.b[e] * (s64(y) * 256 + st->sample_y[s]) + t.a[e] * st->sample_x[s], a = t.a[e] * 256;
            if (a > 0) lo = s32(std::max<s64>(lo, -floor_div(r, a)));
            else if (a < 0) hi = s32(std::min<s64>(hi, floor_div(r, -a) + 1));
            else if (r < 0) { hi = lo; return; }
        }
    };
    for (s32 y = y0 & ~1; y < y1; y += 2) {
        s32 lo[8][2], hi[8][2], a = x1, b = x0;
        for (u32 s = 0; s < ns; s++) for (int k = 0; k < 2; k++) {
            if (y + k < y0 || y + k >= y1 || !(st->sample_mask >> s & 1)) { lo[s][k] = hi[s][k] = 0; continue; }
            span(y + k, s, lo[s][k], hi[s][k]);
            if (lo[s][k] < hi[s][k]) { a = std::min(a, lo[s][k]); b = std::max(b, hi[s][k]); }
        }
        for (s32 x = a & ~1; x < b; x += 2) {
            u8 c[8];
            u32 any = 0;
            for (u32 s = 0; s < ns; s++) {
                u32 m = 0;
                for (int k = 0; k < 2; k++) for (int j = 0; j < 2; j++) m |= u32(x + j >= lo[s][k] && x + j < hi[s][k]) << (k * 2 + j);
                c[s] = u8(m);
                any |= m;
            }
            if (any) add_quad(t, pl, x, y, c);
        }
    }
}
bool TileWorker::depth_stencil(const Tri& t, u8* p, float z, bool write) {
    const RasterState& s = *st;
    u32 kind = s.depth_kind;
    if (s.stest) {
        u8* sp = stencil_ptr(kind, p);
        const StencilSide& side = s.side[t.front ? 0 : 1];
        u8 v = sp ? *sp : 0;
        bool ok = compare(side.func, side.ref & side.mask, v & side.mask);
        bool zok = !s.ztest || compare(s.zfunc, z, load_depth(kind, p));
        if (write && sp) *sp = apply_stencil(!ok ? side.fail : !zok ? side.zfail : side.zpass, v, side.ref, side.write);
        if (!ok || !zok) return false;
    } else if (s.ztest && !compare(s.zfunc, z, load_depth(kind, p))) return false;
    if (write && s.zwrite && s.ztest) store_depth(kind, p, z);
    return true;
}
void TileWorker::add_quad(const Tri& t, const float* pl, s32 x, s32 y, const u8* c) {
    const RasterState& s = *st;
    u32 bx = u32(x - tile_x) / 2, by = u32(y - tile_y) / 2;
    if (quads == 16 || (seen[by] >> bx & 1)) flush();
    u8 keep[8];
    std::memcpy(keep, c, s.samples);
    if (s.early) {
        const Layout& l = *s.depth.layout;
        u8* base = s.depth.row(t.layer);
        u32 any = 0;
        if (s.samples == 1 && s.ztest && !s.stest && s.depth_kind != 0x13 && s.depth.bpp == 4 && u32(y) + 1 < l.y.size()) {
            // The usual case, a quad at a time. Its pixels are neighbours in memory.
            f4 z = t.z0 + t.zx * (float(x) + f4{0.5f, 1.5f, 0.5f, 1.5f} - t.x0) + t.zy * (float(y) + f4{0.5f, 0.5f, 1.5f, 1.5f} - t.y0);
            z = __builtin_elementwise_min(__builtin_elementwise_max(z, f4(t.zmin)), f4(t.zmax));
            u8 *r0 = base + l.x[u32(x)] + l.y[u32(y)], *r1 = base + l.x[u32(x)] + l.y[u32(y) + 1];
            u4 old;
            std::memcpy(&old, r0, 8); std::memcpy(reinterpret_cast<u8*>(&old) + 8, r1, 8);
            bool is_float = s.depth_kind == 0x0a, low = s.depth_kind == 0x16;
            f4 was;
            u4 now;
            if (is_float) { was = std::bit_cast<f4>(old); now = std::bit_cast<u4>(z); }
            else {
                z = __builtin_elementwise_rint(__builtin_elementwise_min(__builtin_elementwise_max(z, f4(0.0f)), f4(1.0f)) * 16777215.0f);
                was = __builtin_convertvector(low ? old & 0xffffffu : old >> 8, f4);
                now = __builtin_convertvector(z, u4);
                now = low ? now | (old & 0xff000000u) : now << 8 | (old & 255u);
            }
            typedef s32 i4 __attribute__((ext_vector_type(4)));
            i4 ok;
            switch (s.zfunc) {
            case 0: ok = i4(0); break; case 1: ok = z < was; break; case 2: ok = z == was; break; case 3: ok = z <= was; break; case 4: ok = z > was; break;
            case 5: ok = z != was; break; case 6: ok = z >= was; break; default: ok = i4(-1);
            }
            ok &= -(i4(keep[0]) >> i4{0, 1, 2, 3} & 1);
            i4 bits = ok & i4{1, 2, 4, 8};
            keep[0] = u8(bits[0] | bits[1] | bits[2] | bits[3]);
            any = keep[0];
            if (any && s.early_write && s.zwrite) {
                // Pixels outside the triangle may belong to another one, but never to another thread.
                old = (u4(ok) & now) | (~u4(ok) & old);
                std::memcpy(r0, &old, 8); std::memcpy(r1, reinterpret_cast<u8*>(&old) + 8, 8);
            }
        } else for (u32 k = 0; k < s.samples; k++) for (int j = 0; j < 4; j++) {
            if (!(keep[k] >> j & 1)) continue;
            s32 px = x + (j & 1), py = y + (j >> 1);
            float z = t.z0 + t.zx * (float(px) + float(s.sample_x[k]) / 256 - t.x0) + t.zy * (float(py) + float(s.sample_y[k]) / 256 - t.y0);
            z = quantize(s.depth_kind, std::clamp(z, t.zmin, t.zmax));
            u8* p = base + l.x[u32(px) * s.sx + s.grid_x[k]] + l.y[u32(py) * s.sy + s.grid_y[k]];
            if (!depth_stencil(t, p, z, s.early_write)) keep[k] &= u8(~(1u << j));
            else any = 1;
        }
        if (!any) return;
    }
    int q = quads++;
    seen[by] |= 1u << bx;
    qx[q] = x; qy[q] = y; tri[q] = &t; planes[q] = pl;
    for (u32 k = 0; k < s.samples; k++) cov[k] |= u64(keep[k]) << (4 * q);
}
void TileWorker::flush() {
    if (!quads) return;
    const RasterState& s = *st;
    int nq = quads;
    u64 any = 0, used = nq == 16 ? ~0ull : (1ull << (4 * nq)) - 1;
    for (u32 k = 0; k < s.samples; k++) any |= cov[k];
    if (s.shade) {
        Exec& e = exec;
        e.plain_stage();
        e.start(*s.fs, *s.env, used);
        e.helper = used & ~any;
        for (int q = 0; q < nq; q++) {
            e.quad[q] = {tri[q]->x0, tri[q]->y0, planes[q]};
            for (int j = 0; j < 4; j++) { e.fx[q * 4 + j] = float(qx[q] + (j & 1)) + 0.5f; e.fy[q * 4 + j] = float(qy[q] + (j >> 1)) + 0.5f; }
        }
        for (int i = 0; i < kLanes; i++) { u32 m = 0; for (u32 k = 0; k < s.samples; k++) m |= u32(cov[k] >> i & 1) << k; e.coverage[i] = m; }
        while (!e.run()) e.resume();
        u64 alive = ~e.killed;
        if (s.alpha_test) {
            const u32* a = e.r[s.out_reg[0][3] >= 0 ? s.out_reg[0][3] : 255];
            each(any & alive, [&](int i) { if (!compare(s.alpha_func, F(a[i]), s.alpha_ref)) alive &= ~(1ull << i); });
        }
        for (u32 k = 0; k < s.samples; k++) cov[k] &= alive;
        if (s.mask_reg >= 0) for (u32 k = 0; k < s.samples; k++) each(cov[k], [&](int i) { if (!(e.r[s.mask_reg][i] >> k & 1)) cov[k] &= ~(1ull << i); });
        if (s.alpha_to_coverage && s.out_reg[0][3] >= 0)
            for (u32 k = 0; k < s.samples; k++) each(cov[k], [&](int i) { if (F(e.r[s.out_reg[0][3]][i]) * float(s.samples) < float(k) + 0.5f) cov[k] &= ~(1ull << i); });
    }
    if (s.depth_kind && !(s.early && s.early_write)) {
        const Layout& l = *s.depth.layout;
        for (u32 k = 0; k < s.samples; k++) each(cov[k], [&](int i) {
            const Tri& t = *tri[i / 4];
            s32 px = qx[i / 4] + (i & 1), py = qy[i / 4] + (i >> 1 & 1);
            float z = s.depth_reg >= 0 ? F(exec.r[s.depth_reg][i])
                                       : t.z0 + t.zx * (float(px) + float(s.sample_x[k]) / 256 - t.x0) + t.zy * (float(py) + float(s.sample_y[k]) / 256 - t.y0);
            z = quantize(s.depth_kind, std::clamp(z, t.zmin, t.zmax));
            u8* p = s.depth.row(t.layer) + l.x[u32(px) * s.sx + s.grid_x[k]] + l.y[u32(py) * s.sy + s.grid_y[k]];
            if (!depth_stencil(t, p, z, true)) cov[k] &= ~(1ull << i);
        });
    }
    for (u32 k = 0; k < s.samples; k++) passed += u64(std::popcount(cov[k]));
    if (s.shade) for (u32 rt = 0; rt < s.targets; rt++) {
        if (!s.write_mask[rt] || !s.color[rt].base) continue;
        const u32 *reg[4], *reg1[4];
        bool has = false;
        for (int c = 0; c < 4; c++) {
            has |= s.out_reg[rt][c] >= 0;
            reg[c] = exec.r[s.out_reg[rt][c] >= 0 ? s.out_reg[rt][c] : 255];
            reg1[c] = exec.r[s.out_reg[1][c] >= 0 ? s.out_reg[1][c] : 255];
        }
        if (!has) continue;
        for (u32 k = 0; k < s.samples; k++) if (cov[k]) write_color(rt, k, cov[k], reg, reg1);
    }
    quads = 0;
    std::memset(seen, 0, sizeof seen);
    std::memset(cov, 0, sizeof cov);
}
#define LANES _Pragma("clang loop vectorize(assume_safety)") for (int i = 0; i < kLanes; i++)
static u32 logic(u32 op, u32 s, u32 d) {
    switch (op) { case 0: return 0; case 1: return s & d; case 2: return s & ~d; case 3: return s; case 4: return ~s & d; case 5: return d; case 6: return s ^ d;
                  case 7: return s | d; case 8: return ~(s | d); case 9: return ~(s ^ d); case 10: return ~d; case 11: return s | ~d; case 12: return ~s; case 13: return ~s | d; case 14: return ~(s & d); }
    return ~0u;
}
void TileWorker::write_color(u32 rt, u32 sample, u64 m, const u32* const (&reg)[4], const u32* const (&reg1)[4]) {
    const RasterState& s = *st;
    const Surface& f = s.color[rt];
    const Layout& l = *f.layout;
    const BlendState& b = s.blend[rt];
    u32 wm = s.write_mask[rt];
    u8* ptr[kLanes];
    u8* row = nullptr;
    int lastq = -1;
    each(m, [&](int i) {
        int q = i >> 2;
        if (q != lastq) { row = f.row(std::min(tri[q]->layer, f.layers - 1)); lastq = q; }
        ptr[i] = row + l.x[u32(qx[q] + (i & 1)) * s.sx + s.grid_x[sample]] + l.y[u32(qy[q] + (i >> 1 & 1)) * s.sy + s.grid_y[sample]];
    });
    u32 kind = f.cf.kind;
    bool blend = b.on && !f.cf.integer;
    bool need = blend || wm != 15 || s.logic;
    alignas(64) u32 old[kLanes] = {}, px[kLanes];
    if (kind) {
        if (need) each(m, [&](int i) { std::memcpy(&old[i], ptr[i], 4); });
        int rs = kind == 1 || kind == 3 ? 0 : 16, bs = 16 - rs;
        for (int c = 0; c < 4; c++) { const u32* r = reg[c]; float* o = c_[c]; LANES { float v = F(r[i]); o[i] = v > 0 ? (v < 1 ? v : 1.0f) : 0.0f; } }
        if (blend) {
            if (f.cf.srgb) {
                for (int i = 0; i < kLanes; i++) { d_[0][i] = srgb_to_linear(float(old[i] >> rs & 255) / 255); d_[1][i] = srgb_to_linear(float(old[i] >> 8 & 255) / 255); d_[2][i] = srgb_to_linear(float(old[i] >> bs & 255) / 255); }
            } else {
                float *r = d_[0], *g = d_[1], *bl = d_[2];
                LANES { r[i] = float(s32(old[i] >> rs & 255)) * (1 / 255.0f); g[i] = float(s32(old[i] >> 8 & 255)) * (1 / 255.0f); bl[i] = float(s32(old[i] >> bs & 255)) * (1 / 255.0f); }
            }
            float* a = d_[3];
            if (kind > 2) LANES a[i] = 1; else LANES a[i] = float(s32(old[i] >> 24)) * (1 / 255.0f);
        }
    } else {
        for (int c = 0; c < 4; c++) std::memcpy(c_[c], reg[c], sizeof c_[c]);
        if (need) each(m, [&](int i) { float t[4]; unpack_color(f.format, ptr[i], t); for (int c = 0; c < 4; c++) d_[c][i] = t[c]; });
    }
    if (blend) {
        for (int c = 0; c < 4; c++) std::memcpy(s1_[c], reg1[c], sizeof s1_[c]);
        // Alpha is blended last because the colour factors read it.
        alignas(64) float sa[kLanes];
        std::memcpy(sa, c_[3], sizeof sa);
        auto factor = [&](u32 code, int c, float* out) {
            const float *src = c == 3 ? sa : c_[c], *dst = d_[c], *da = d_[3], *s1 = s1_[c], *s1a = s1_[3];
            float k = s.blend_color[c], ka = s.blend_color[3];
            switch (code) {
            case 1: LANES out[i] = 0; break;
            case 3: LANES out[i] = src[i]; break;
            case 4: LANES out[i] = 1 - src[i]; break;
            case 5: LANES out[i] = sa[i]; break;
            case 6: LANES out[i] = 1 - sa[i]; break;
            case 7: LANES out[i] = da[i]; break;
            case 8: LANES out[i] = 1 - da[i]; break;
            case 9: LANES out[i] = dst[i]; break;
            case 10: LANES out[i] = 1 - dst[i]; break;
            case 11: if (c == 3) LANES out[i] = 1; else LANES { float x = 1 - da[i]; out[i] = sa[i] < x ? sa[i] : x; } break;
            case 16: LANES out[i] = s1[i]; break;
            case 17: LANES out[i] = 1 - s1[i]; break;
            case 18: LANES out[i] = s1a[i]; break;
            case 19: LANES out[i] = 1 - s1a[i]; break;
            case 20: LANES out[i] = k; break;
            case 21: LANES out[i] = 1 - k; break;
            case 22: LANES out[i] = ka; break;
            case 23: LANES out[i] = 1 - ka; break;
            default: LANES out[i] = 1;
            }
        };
        alignas(64) float result[4][kLanes];
        for (int c = 0; c < 4; c++) {
            int k = c == 3;
            float *x = f_[0], *y = f_[1], *o = result[c];
            const float *src = c_[c], *dst = d_[c];
            if (b.eq[k] < 4) { factor(b.src[k], c, x); factor(b.dst[k], c, y); }
            switch (b.eq[k]) {
            case 2: LANES o[i] = src[i] * x[i] - dst[i] * y[i]; break;
            case 3: LANES o[i] = dst[i] * y[i] - src[i] * x[i]; break;
            case 4: LANES o[i] = src[i] < dst[i] ? src[i] : dst[i]; break;
            case 5: LANES o[i] = src[i] > dst[i] ? src[i] : dst[i]; break;
            default: LANES o[i] = src[i] * x[i] + dst[i] * y[i];
            }
        }
        std::memcpy(c_, result, sizeof result);
    }
    if (kind) {
        int rs = kind == 1 || kind == 3 ? 0 : 16, bs = 16 - rs;
        const float *r = c_[0], *g = c_[1], *bl = c_[2], *a = c_[3];
        if (f.cf.srgb) {
            for (int i = 0; i < kLanes; i++)
                px[i] = u32(linear_to_srgb(r[i]) * 255 + 0.5f) << rs | u32(linear_to_srgb(g[i]) * 255 + 0.5f) << 8 | u32(linear_to_srgb(bl[i]) * 255 + 0.5f) << bs
                      | u32(std::clamp(a[i], 0.0f, 1.0f) * 255 + 0.5f) << 24;
        } else {
            auto q = [](float v) { float x = v > 0 ? (v < 1 ? v : 1.0f) : 0.0f; return u32(s32(x * 255 + 0.5f)); };
            LANES px[i] = q(r[i]) << rs | q(g[i]) << 8 | q(bl[i]) << bs | q(a[i]) << 24;
        }
        if (s.logic) LANES px[i] = logic(s.logic_op, px[i], old[i]);
        if (wm != 15) {
            u32 k = (wm & 1 ? 255u << rs : 0) | (wm & 2 ? 0xff00u : 0) | (wm & 4 ? 255u << bs : 0) | (wm & 8 ? 0xff000000u : 0);
            LANES px[i] = (px[i] & k) | (old[i] & ~k);
        }
        if (kind > 2) LANES px[i] |= 0xff000000u;
        each(m, [&](int i) { std::memcpy(ptr[i], &px[i], 4); });
        return;
    }
    each(m, [&](int i) {
        float t[4];
        for (int c = 0; c < 4; c++) t[c] = wm >> c & 1 ? c_[c][i] : d_[c][i];
        pack_color(f.format, t, ptr[i]);
    });
}

// ---- Vertex input ----
struct AttribSource {
    u16 slot;                 // destination word, of four
    bool constant = true, integer = false, instanced = false;
    u32 value[4];
    u64 addr = 0, end = 0;
    u32 stride = 0, size = 0, type = 0, element = 0, divisor = 0, bytes = 0;
    bool bgra = false;
    const u8* host = nullptr;
};
struct AttrLayout { u8 n, bits, bytes; };
AttrLayout attr_layout(u32 size) {
    switch (size) {
    case 0x01: return {4, 32, 16}; case 0x02: return {3, 32, 12}; case 0x03: return {4, 16, 8}; case 0x04: return {2, 32, 8}; case 0x05: return {3, 16, 6};
    case 0x0a: case 0x24: return {4, 8, 4}; case 0x0f: return {2, 16, 4}; case 0x12: return {1, 32, 4}; case 0x13: return {3, 8, 3}; case 0x18: return {2, 8, 2};
    case 0x1b: return {1, 16, 2}; case 0x1d: case 0x34: return {1, 8, 1}; case 0x30: return {4, 10, 4}; case 0x31: return {3, 11, 4};
    }
    return {0, 0, 0};
}
u32 attr_component(u32 raw, u32 bits, u32 type) {
    s32 sv = s32(raw << (32 - bits)) >> (32 - bits);
    double max = bits == 32 ? 4294967295.0 : double((1u << bits) - 1);
    switch (type) {
    case 1: return std::bit_cast<u32>(float(std::max(-1.0, double(sv) / std::floor(max / 2))));
    case 2: return std::bit_cast<u32>(float(double(raw) / max));
    case 3: return u32(sv);
    case 4: return raw;
    case 5: return std::bit_cast<u32>(float(raw));
    case 6: return std::bit_cast<u32>(float(sv));
    }
    if (bits == 32) return raw;
    if (bits == 16) return std::bit_cast<u32>(half_to_float(u16(raw)));
    int mant = int(bits) - 5;
    u32 e = raw >> mant, m = raw & ((1u << mant) - 1);
    float f = e == 31 ? (m ? NAN : INFINITY) : e ? std::ldexp(1 + float(m) / float(1 << mant), int(e) - 15) : std::ldexp(float(m), -14 - mant);
    return std::bit_cast<u32>(f);
}
void fetch_attrib(const AttribSource& a, const AddressSpace& as, u32 index, u32 out[4]) {
    if (a.constant) { std::memcpy(out, a.value, 16); return; }
    out[0] = out[1] = out[2] = 0;
    out[3] = a.integer ? 1 : 0x3f800000;
    u64 off = u64(a.stride) * (a.instanced ? a.element : index);
    AttrLayout l = attr_layout(a.size);
    if (a.addr + off + a.bytes > a.end) { out[3] = 0; return; }        // out of bounds fetches read zero
    u8 raw[16];
    if (a.host) std::memcpy(raw, a.host + off, a.bytes); else as.read(a.addr + off, raw, a.bytes);
    if (a.size == 1 && a.type == 7) { std::memcpy(out, raw, 16); }
    else if (l.bits == 10 || l.bits == 11) {
        u32 w;
        std::memcpy(&w, raw, 4);
        for (u32 i = 0; i < l.n; i++) {
            u32 bits = l.bits == 10 ? (i == 3 ? 2 : 10) : (i == 2 ? 10 : 11), sh = l.bits * i;
            out[i] = attr_component(w >> sh & ((1u << bits) - 1), bits, a.type);
        }
    } else for (u32 i = 0; i < l.n; i++) {
        u32 v = 0;
        std::memcpy(&v, raw + i * l.bits / 8, l.bits / 8);
        out[i] = l.bits == 32 && a.type == 7 ? v : attr_component(v, l.bits, a.type);
    }
    if (a.bgra) std::swap(out[0], out[2]);
}
struct ScreenVertex { float x, y, z, iw; const u32* v; float s, t; };
struct PrimIndex { u32 v[3]; u32 prov; };
} // namespace

struct Renderer::Impl {
    std::vector<std::unique_ptr<TileWorker>> workers;
    std::unordered_map<u64, std::unique_ptr<Program>> programs;
    std::unordered_map<u64, std::shared_ptr<Layout>> layouts;
    TextureCache textures;
    std::vector<u32> verts, unique_index, slot_of, slot_epoch, indices;
    u32 epoch = 0;
    std::vector<PrimIndex> prims;
    std::vector<TriChunk> chunks;
    std::vector<u32> tile_count, tile_list;
    std::vector<std::string> problems;
    Env env[5];
    std::mutex lock;

    TileWorker& worker(int i) {
        std::lock_guard l(lock);
        if (workers.size() <= size_t(i)) workers.resize(size_t(i) + 1);
        if (!workers[size_t(i)]) workers[size_t(i)] = std::make_unique<TileWorker>();
        return *workers[size_t(i)];
    }
    const Program* program(Channel& c, u64 segment, u64 offset, bool compute) {
        u64 addr = segment + offset;
        auto& p = programs[addr << 1 | u64(compute)];
        if (p) {
            const u8* now = c.as->span(addr, p->code.size());
            if (now && !std::memcmp(now, p->code.data(), p->code.size())) return p->ok ? p.get() : nullptr;
        }
        if (programs.size() > 4096) { programs.clear(); return program(c, segment, offset, compute); }
        auto& q = programs[addr << 1 | u64(compute)];
        q = decode_program(*c.as, addr, compute, segment);
        if (!q->ok) c.sys.log_once("graphics: " + q->problem);
        return q->ok ? q.get() : nullptr;
    }
    std::shared_ptr<Layout> layout(u32 w, u32 h, u32 bpp, u32 bh, u32 bd, bool linear, u32 stride) {
        u64 key = u64(w) | u64(h) << 15 | u64(bpp) << 30 | u64(bh) << 35 | u64(bd) << 38 | u64(linear) << 41 | u64(linear ? stride / 4 : 0) << 42;
        auto& l = layouts[key];
        if (!l) l = std::make_shared<Layout>(linear ? Layout::pitch(w, h, bpp, stride) : Layout::block_linear(w, h, bpp, bh, bd));
        return l;
    }
    Surface color_target(Channel& c, u32 i) {
        const u32* r = &c.r3d[0x200 + i * 0x10];
        Surface s;
        s.format = r[4] & 0xff;
        s.cf = color_format(s.format);
        if (!r[4] || !s.cf.bpp) { if (r[4]) c.sys.log_once("graphics: unsupported render target format 0x" + hex(r[4])); return s; }
        if (!c.r3d[0x56e]) s.cf.srgb = false;
        s.bpp = s.cf.bpp;
        bool linear = r[5] >> 12 & 1;
        s.width = std::min(linear ? r[2] / s.bpp : r[2], 0x4000u);
        s.height = std::min(r[3], 0x4000u);
        s.volume = r[5] >> 16 & 1;
        s.layers = std::max(r[6] & 0xffff, 1u);
        s.layer_stride = u64(r[7]) << 2;
        s.layout = layout(s.width, s.height, s.bpp, r[5] >> 4 & 7, r[5] >> 8 & 7, linear, r[2]);
        u64 a = c.addr3d(0x200 + i * 0x10) + (s.volume ? 0 : u64(r[8]) * s.layer_stride);
        u64 bytes = s.volume ? s.layout->z(s.layers - 1) + s.layout->slice : s.layer_stride * (s.layers - 1) + s.layout->size;
        s.base = c.as->span(a, bytes);
        if (!s.base) c.sys.log_once("graphics: render target memory is not usable");
        return s;
    }
    Surface depth_target(Channel& c) {
        Surface s;
        if (!c.r3d[0x54e]) return s;
        s.format = c.r3d[0x3fa] & 0xff;
        s.bpp = depth_bpp(s.format);
        s.width = std::min(c.r3d[0x48a], 0x4000u);
        s.height = std::min(c.r3d[0x48b], 0x4000u);
        s.layers = std::max(c.r3d[0x48c] & 0xffff, 1u);
        s.layer_stride = u64(c.r3d[0x3fc]) << 2;
        if (!s.width || !s.height) return s;
        s.layout = layout(s.width, s.height, s.bpp, c.r3d[0x3fb] >> 4 & 7, c.r3d[0x3fb] >> 8 & 7, false, 0);
        s.base = c.as->span(c.addr3d(0x3f8), s.layer_stride * (s.layers - 1) + s.layout->size);
        if (!s.base) c.sys.log_once("graphics: depth memory is not usable");
        return s;
    }
    void bind_env(Channel& c, Env& e, const Channel::ConstBuf* cb, u32 tex_cb) {
        for (int i = 0; i < 18; i++) {
            e.cb[i] = {};
            if (!cb[i].valid || !cb[i].size) continue;
            const u8* p = c.as->span(cb[i].addr, cb[i].size);
            if (!p) { e.cb_copy[i].resize(cb[i].size); c.as->read(cb[i].addr, e.cb_copy[i].data(), cb[i].size); p = e.cb_copy[i].data(); }
            e.cb[i] = {p, cb[i].size};
        }
        e.textures = &textures;
        e.as = c.as.get();
        e.tex_cb = tex_cb;
        e.y_direction = c.r3d[0x4eb] & 1 ? -1.0f : 1.0f;
        e.problems = nullptr;
    }
    static void samples(Channel& c, u32& sx, u32& sy) {
        static const u8 msx[] = {1, 2, 2, 4, 4, 2, 4, 1, 2, 2, 4, 4}, msy[] = {1, 1, 2, 2, 2, 1, 4, 1, 2, 2, 2, 2};
        u32 m = std::min(c.r3d[0x574] & 15, 11u);
        sx = msx[m]; sy = msy[m];
        if (sx * sy > 8) { sx = 4; sy = 2; }
    }
    bool raster_state(Channel& c, RasterState& s);
    void transform_feedback(Channel& c, size_t stride, size_t first);
    void run_vertices(Channel& c, const Program& p, const std::vector<AttribSource>& attrs, const u32* index, u32 per_instance, u32 instances, u32 id_offset,
                      const std::vector<u16>& slots, std::vector<u32>& out);
    void run_tessellation(Channel& c, const Program* tcs, const Program& tes, const std::vector<u16>& in_slots, const std::vector<u32>& patches, u32 size, const std::vector<u16>& slots);
    void run_geometry(const Program& gs, const std::vector<u16>& in_slots, const std::vector<u32>& lists, u32 size, bool last, const std::vector<u16>& slots);
    void assemble(u32 prim, const u32* remap, const u32* seq, u32 count, bool last);
    void raster(Channel& c, const RasterState& s, Rect area);
    void draw(Channel& c, u32 prim, u32 first, u32 count, bool indexed, const std::vector<u32>* pushed, u32 instances);
    void clear(Channel& c, u32 what);
    void compute(Channel& c, const u32* r, u64 qmd);
};

bool Renderer::Impl::raster_state(Channel& c, RasterState& s) {
    const u32* r = c.r3d;
    samples(c, s.sx, s.sy);
    s.samples = s.sx * s.sy;
    static const u8 gx8[] = {0, 1, 0, 1, 2, 3, 2, 3}, gy8[] = {0, 0, 1, 1, 0, 0, 1, 1};
    for (u32 i = 0; i < s.samples; i++) {
        s.sample_x[i] = s.sample_y[i] = 128;
        if (s.samples > 1) {
            u32 b = r[0x478 + i / 4] >> (8 * (i % 4)) & 255;
            s.sample_x[i] = s32(b & 15) * 16; s.sample_y[i] = s32(b >> 4) * 16;
            s.grid_x[i] = s.samples == 2 ? u8(i) : gx8[i]; s.grid_y[i] = s.samples == 2 ? 0 : gy8[i];
        }
    }
    s.sample_mask = s.samples > 1 ? r[0x3ef] & 0xffff : ~0u;
    u32 ctl = r[0x487];
    s.targets = std::min(ctl & 15, 8u);
    bool any = false;
    for (u32 i = 0; i < s.targets; i++) {
        s.color[i] = color_target(c, ctl >> (4 + 3 * i) & 7);
        u32 m = r[0x680 + (r[0x3e4] ? 0 : i)];
        s.write_mask[i] = s.color[i].base ? (m & 1) | (m >> 3 & 2) | (m >> 6 & 4) | (m >> 9 & 8) : 0;
        any |= s.write_mask[i] != 0;
        BlendState& b = s.blend[i];
        b.on = r[0x4d8 + i] & 1;
        bool own = r[0x4b9] & 1;
        const u32* q = own ? &r[0x780 + i * 8] : &r[0x4cf];
        // Independent blocks are {separate, eq, src, dst, eq a, src a, dst a}; the common one has a gap before the last.
        b.eq[0] = blend_equation(q[1]); b.src[0] = blend_factor(q[2]); b.dst[0] = blend_factor(q[3]);
        if (q[0] & 1) { b.eq[1] = blend_equation(q[4]); b.src[1] = blend_factor(q[5]); b.dst[1] = blend_factor(q[own ? 6 : 7]); }
        else { b.eq[1] = b.eq[0]; b.src[1] = b.src[0]; b.dst[1] = b.dst[0]; }
    }
    for (int i = 0; i < 4; i++) s.blend_color[i] = c.f3d(0x4c7 + u32(i));
    s.logic = r[0x671] & 1;
    s.logic_op = r[0x672] & 15;
    s.depth = depth_target(c);
    s.ztest = r[0x4b3] & 1; s.zwrite = r[0x4ba] & 1; s.stest = r[0x4e0] & 1;
    s.zfunc = compare_index(r[0x4c3]);
    if (s.depth.base && (s.ztest || s.stest)) s.depth_kind = s.depth.format;
    else s.ztest = s.stest = false;
    s.side[0] = {stencil_op(r[0x4e1]), stencil_op(r[0x4e2]), stencil_op(r[0x4e3]), compare_index(r[0x4e4]), r[0x4e5] & 255, r[0x4e6] & 255, r[0x4e7] & 255};
    s.side[1] = r[0x565] & 1 ? StencilSide{stencil_op(r[0x566]), stencil_op(r[0x567]), stencil_op(r[0x568]), compare_index(r[0x569]), r[0x3d5] & 255, r[0x3d7] & 255, r[0x3d6] & 255} : s.side[0];
    s.alpha_test = r[0x4bb] & 1;
    s.alpha_func = compare_index(r[0x4c5]);
    s.alpha_ref = c.f3d(0x4c4);
    s.alpha_to_coverage = s.samples > 1 && (r[0x54f] & 1);
    for (auto& o : s.out_reg) for (auto& x : o) x = -1;
    if (s.fs) {
        int next = 0;
        for (int t = 0; t < 8; t++) for (int k = 0; k < 4; k++) if (s.fs->header[18] >> (t * 4 + k) & 1) s.out_reg[t][k] = s8(std::min(next++, 100));
        if (s.fs->writes_mask) s.mask_reg = next;
        if (s.fs->writes_depth) s.depth_reg = next + 1;
        s.shade = any || s.fs->kills || s.fs->stores || s.fs->writes_depth || s.fs->writes_mask || s.alpha_test;
        if (!s.depth_kind && !any && !s.fs->stores && !r[0x545]) return false;
    } else if (!s.depth_kind && !r[0x545]) return false;
    bool decides = s.fs && (s.fs->kills || s.fs->writes_mask || s.alpha_test || s.alpha_to_coverage);
    s.early = s.depth_kind && s.depth_reg < 0 && !(decides && s.stest) && !(s.fs && s.fs->stores && decides);
    s.early_write = s.early && !decides;
    return true;
}

void Renderer::Impl::run_vertices(Channel& c, const Program& p, const std::vector<AttribSource>& attrs, const u32* index, u32 per_instance, u32 instances, u32 id_offset,
                                  const std::vector<u16>& slots, std::vector<u32>& out) {
    size_t stride = slots.size();
    u32 count = per_instance * instances;
    out.resize(count * stride);
    parallel_for(int((count + kLanes - 1) / kLanes), [&](int chunk, int w) {
        FlushDenormals guard;
        Exec& e = worker(w).exec;
        if (e.in.size() < 256 * kLanes) e.in.resize(256 * kLanes);
        u32 base = u32(chunk) * kLanes, n = std::min(count - base, u32(kLanes));
        for (AttribSource a : attrs) {
            u32* d[4] = {e.input(0, a.slot), e.input(0, a.slot + 1u), e.input(0, a.slot + 2u), e.input(0, a.slot + 3u)};
            u32 first_element = a.element;
            for (u32 i = 0; i < n; i++) {
                u32 v[4], at = base + i;
                if (a.instanced) a.element = first_element + (a.divisor ? (c.instance + at / per_instance) / a.divisor : 0);
                fetch_attrib(a, *c.as, index[at % per_instance], v);
                for (int k = 0; k < 4; k++) d[k][i] = v[k];
            }
        }
        u32 *id = e.input(0, 0x2fc / 4), *inst = e.input(0, 0x2f8 / 4);
        for (u32 i = 0; i < n; i++) { id[i] = index[(base + i) % per_instance] - id_offset; inst[i] = c.instance + (base + i) / per_instance; }
        for (u16 s : slots) std::memset(e.out[s], 0, sizeof e.out[s]);
        e.plain_stage();
        e.start(p, env[0], n == 64 ? ~0ull : (1ull << n) - 1);
        while (!e.run()) e.resume();
        for (size_t k = 0; k < stride; k++) for (u32 i = 0; i < n; i++) out[(base + i) * stride + k] = e.out[slots[k]][i];
    });
}

/// Copies one vertex of an earlier stage into a lane's inputs.
static void load_input(Exec& e, u32 vertex, int lane, const std::vector<u16>& slots, const u32* v) {
    for (size_t k = 0; k < slots.size(); k++) e.input(vertex, slots[k])[lane] = v[k];
}
/// `patches` lists the control points of each patch. Replaces `verts` and `prims` with the tessellated result.
void Renderer::Impl::run_tessellation(Channel& c, const Program* tcs, const Program& tes, const std::vector<u16>& in_slots, const std::vector<u32>& patches, u32 size, const std::vector<u16>& slots) {
    const u32* r = c.r3d;
    constexpr u32 kPatchWords = 33 * 256, kBatch = 64;
    std::vector<u32> result, mem(size_t(kBatch) * kPatchWords);
    std::vector<PrimIndex> made;
    u32 out_verts = tcs ? std::clamp(tcs->header[2] >> 24, 1u, 32u) : size, per_exec = u32(kLanes) / out_verts, count = u32(patches.size()) / size;
    u32 mode = r[0xc8], domain = mode & 3, flags = mode >> 8 & 3;
    size_t in_stride = in_slots.size(), stride = slots.size();
    for (u32 first = 0; first < count; first += kBatch) {
        u32 n = std::min(count - first, kBatch);
        std::fill(mem.begin(), mem.end(), 0);
        for (u32 p = 0; p < n; p++) {                          // default levels, used when no control shader sets them
            u32* patch = &mem[(size_t(p) * 33 + 32) * 256];
            std::memcpy(patch, &r[0xc9], 16);
            std::memcpy(patch + 4, &r[0xcd], 8);
        }
        if (tcs) parallel_for(int((n + per_exec - 1) / per_exec), [&](int chunk, int w) {
            FlushDenormals guard;
            Exec& e = worker(w).exec;
            if (e.in.size() < size_t(size) * 256 * kLanes) e.in.resize(size_t(size) * 256 * kLanes);
            u32 base = u32(chunk) * per_exec, m = std::min(n - base, per_exec), lanes = m * out_verts;
            for (u32 l = 0; l < lanes; l++) {
                u32 p = base + l / out_verts;
                for (u32 v = 0; v < size; v++) { load_input(e, v, int(l), in_slots, &verts[patches[(first + p) * size + v] * in_stride]); e.input(v, 24)[l] = first + p; }
                e.patch_of[l] = p;
                e.sys_invocation[l] = l % out_verts;
            }
            e.plain_stage();
            e.patch_out = mem.data();
            e.start(*tcs, env[1], lanes == 64 ? ~0ull : (1ull << lanes) - 1);
            while (!e.run()) e.resume();
        });
        else for (u32 p = 0; p < n; p++) for (u32 v = 0; v < std::min(size, 32u); v++)
            for (size_t k = 0; k < in_stride; k++) mem[(size_t(p) * 33 + v) * 256 + in_slots[k]] = verts[patches[(first + p) * size + v] * in_stride + k];
        std::vector<TessOutput> shape(n);
        std::vector<u32> owner;
        std::vector<float> uv;
        u32 start = u32(result.size() / std::max<size_t>(stride, 1));
        for (u32 p = 0; p < n; p++) {
            u32* patch = &mem[(size_t(p) * 33 + 32) * 256];
            float outer[4], inner[2];
            std::memcpy(outer, patch, 16);
            std::memcpy(inner, patch + 4, 8);
            for (u32 v = 0; v < 33; v++) mem[(size_t(p) * 33 + v) * 256 + 24] = first + p;
            TessOutput& t = shape[p];
            tessellate(domain, mode >> 4 & 3, !flags, flags, flags & 1, outer, inner, t);
            u32 base = start + u32(owner.size());
            for (size_t i = 0; i + size_t(t.per_prim) <= t.index.size(); i += size_t(t.per_prim)) {
                PrimIndex q{{base + t.index[i], ~0u, ~0u}, base + t.index[i]};
                for (int k = 1; k < t.per_prim; k++) q.v[k] = base + t.index[i + size_t(k)];
                made.push_back(q);
            }
            owner.insert(owner.end(), t.uv.size() / 2, p);
            uv.insert(uv.end(), t.uv.begin(), t.uv.end());
        }
        result.resize(result.size() + owner.size() * stride);
        parallel_for(int((owner.size() + kLanes - 1) / kLanes), [&](int chunk, int w) {
            FlushDenormals guard;
            Exec& e = worker(w).exec;
            if (e.in.size() < 256 * kLanes) e.in.resize(256 * kLanes);
            u32 base = u32(chunk) * kLanes, m = std::min(u32(owner.size()) - base, u32(kLanes));
            for (u32 l = 0; l < m; l++) {
                e.patch_of[l] = owner[base + l];
                e.input(0, 0x2f0 / 4)[l] = std::bit_cast<u32>(uv[(base + l) * 2]);
                e.input(0, 0x2f4 / 4)[l] = std::bit_cast<u32>(uv[(base + l) * 2 + 1]);
            }
            for (u16 s : slots) std::memset(e.out[s], 0, sizeof e.out[s]);
            e.plain_stage();
            e.patch_out = mem.data();
            e.evaluating = true;
            e.start(tes, env[2], m == 64 ? ~0ull : (1ull << m) - 1);
            while (!e.run()) e.resume();
            for (size_t k = 0; k < stride; k++) for (u32 l = 0; l < m; l++) result[(start + base + l) * stride + k] = e.out[slots[k]][l];
        });
        if (result.size() > size_t(1) << 28) break;
    }
    verts.swap(result);
    prims.swap(made);
}

/// Runs the geometry shader on lists of `size` vertices each. Replaces `verts` and `prims`.
void Renderer::Impl::run_geometry(const Program& gs, const std::vector<u16>& in_slots, const std::vector<u32>& lists, u32 size, bool last, const std::vector<u16>& slots) {
    struct Emitted { std::vector<u32> data; std::vector<u32> cuts; u32 count = 0; };
    struct Collect { const std::vector<u16>* slots; Emitted* lane; u32 limit; };
    u32 threads = std::max(gs.header[2] >> 24, 1u), topology = gs.header[3] >> 24 & 15, total = u32(lists.size()) / size * threads;
    size_t in_stride = in_slots.size(), stride = slots.size();
    std::vector<Emitted> emitted(total);
    parallel_for(int((total + kLanes - 1) / kLanes), [&](int chunk, int w) {
        FlushDenormals guard;
        Exec& e = worker(w).exec;
        if (e.in.size() < size_t(size) * 256 * kLanes) e.in.resize(size_t(size) * 256 * kLanes);
        u32 base = u32(chunk) * kLanes, m = std::min(total - base, u32(kLanes));
        for (u32 l = 0; l < m; l++) {
            u32 p = (base + l) / threads;
            for (u32 v = 0; v < size; v++) { load_input(e, v, int(l), in_slots, &verts[lists[p * size + v] * in_stride]); e.input(v, 24)[l] = p; }
            e.sys_invocation[l] = (base + l) % threads;
        }
        for (u16 s : slots) std::memset(e.out[s], 0, sizeof e.out[s]);
        Collect col{&slots, &emitted[base], std::clamp(gs.header[4] & 0xfff, 1u, 1024u)};
        e.plain_stage();
        e.user = &col;
        e.emit = [](Exec& x, u32 lane, bool emit, bool cut) {
            auto& k = *static_cast<Collect*>(x.user);
            Emitted& o = k.lane[lane];
            if (emit && o.count < k.limit) { for (u16 s : *k.slots) o.data.push_back(x.out[s][lane]); o.count++; }
            if (cut) o.cuts.push_back(o.count);
        };
        e.start(gs, env[3], m == 64 ? ~0ull : (1ull << m) - 1);
        while (!e.run()) e.resume();
        e.plain_stage();
    });
    std::vector<u32> result, seq;
    prims.clear();
    for (Emitted& o : emitted) {
        u32 base = u32(result.size() / std::max<size_t>(stride, 1)), begin = 0;
        result.insert(result.end(), o.data.begin(), o.data.end());
        o.cuts.push_back(o.count);
        for (u32 cut : o.cuts) {
            seq.clear();
            for (u32 i = begin; i < cut; i++) seq.push_back(base + i);
            begin = std::max(begin, cut);
            if (!seq.empty()) assemble(topology == 1 ? 0 : topology == 6 ? 3 : 5, nullptr, seq.data(), u32(seq.size()), last);
        }
    }
    verts.swap(result);
}

void Renderer::Impl::assemble(u32 prim, const u32* remap, const u32* seq, u32 count, bool last) {
    auto v = [&](u32 i) { return remap ? remap[seq[i]] : seq[i]; };
    auto tri = [&](u32 a, u32 b, u32 d, u32 p) { prims.push_back({{v(a), v(b), v(d)}, v(p)}); };
    auto line = [&](u32 a, u32 b) { prims.push_back({{v(a), v(b), ~0u}, v(last ? b : a)}); };
    switch (prim) {
    case 0: for (u32 i = 0; i < count; i++) prims.push_back({{v(i), ~0u, ~0u}, v(i)}); break;
    case 1: for (u32 i = 0; i + 1 < count; i += 2) line(i, i + 1); break;
    case 2: case 3: for (u32 i = 0; i + 1 < count; i++) line(i, i + 1); if (prim == 2 && count > 2) line(count - 1, 0); break;
    case 4: for (u32 i = 0; i + 2 < count; i += 3) tri(i, i + 1, i + 2, last ? i + 2 : i); break;
    case 5: for (u32 i = 0; i + 2 < count; i++) if (i & 1) tri(i + 1, i, i + 2, last ? i + 2 : i); else tri(i, i + 1, i + 2, last ? i + 2 : i); break;
    case 6: case 9: for (u32 i = 1; i + 1 < count; i++) tri(0, i, i + 1, prim == 9 ? 0 : last ? i + 1 : i); break;
    case 7: for (u32 i = 0; i + 3 < count; i += 4) { u32 p = last ? i + 3 : i; tri(i, i + 1, i + 2, p); tri(i, i + 2, i + 3, p); } break;
    case 8: for (u32 i = 0; i + 3 < count; i += 2) { u32 p = last ? i + 3 : i; tri(i, i + 1, i + 3, p); tri(i, i + 3, i + 2, p); } break;
    case 10: for (u32 i = 0; i + 3 < count; i += 4) line(i + 1, i + 2); break;
    case 11: for (u32 i = 0; i + 3 < count; i++) line(i + 1, i + 2); break;
    case 12: for (u32 i = 0; i + 5 < count; i += 6) tri(i, i + 2, i + 4, last ? i + 4 : i); break;
    case 13: for (u32 i = 0; i + 5 < count; i += 2) if (i & 2) tri(i + 2, i, i + 4, last ? i + 4 : i); else tri(i, i + 2, i + 4, last ? i + 4 : i); break;
    }
}

void Renderer::Impl::raster(Channel& c, const RasterState& s, Rect area) {
    const u32* r = c.r3d;
    const Program* fs = s.fs;
    size_t nin = fs ? fs->inputs.size() : 0, stride = kVary;
    // Where each fragment input comes from in the vertex data.
    enum { InvW = 256, WinZ, Prim, Front, SpriteS, SpriteT, Zero };
    std::vector<u32> from(nin);
    std::vector<u8> mode(nin);
    for (size_t i = 0; i < nin; i++) {
        u32 sl = fs->inputs[i].slot;
        mode[i] = fs->inputs[i].mode;
        if (sl == 31) from[i] = InvW; else if (sl == 30) from[i] = WinZ; else if (sl == 24) from[i] = Prim; else if (sl == 255) from[i] = Front;
        else if (sl == 184) from[i] = SpriteS; else if (sl == 185) from[i] = SpriteT; else if (sl == 25) from[i] = kLayer; else if (sl == 26) from[i] = kView;
        else if (sl == 28 || sl == 29) from[i] = Zero;
        else from[i] = u32(stride++);
    }
    bool transform = r[0x64b] & 1, last = r[0x5a1] & 1, zero_one = r[0x35f] & 1;
    u32 gc = r[0x64f] >> 11 & 7;
    bool zclip = gc == 3 || gc == 5 || (gc == 0 && !(r[0x64f] & 8));
    u32 clip_mask = r[0x544] & 255;
    bool cull = r[0x646] & 1, ccw = r[0x647] != 0x900;
    if (r[0x4eb] >> 4 & 1) ccw = !ccw;
    u32 cull_face = r[0x648];
    u32 pmode[2] = {r[0x36b], r[0x36c]};
    float off_factor = c.f3d(0x55b), off_units = c.f3d(0x56f), off_clamp = c.f3d(0x61f);
    float unit = s.depth_kind == 0x13 ? 1 / 65535.0f : s.depth_kind == 0x0a || s.depth_kind == 0x19 ? 0x1p-24f : 1 / 16777215.0f;
    bool sized_points = r[0x644] & 1, rect_fill = r[0x44f] >> 1 & 1;
    size_t chunk_size = 512, nchunks = (prims.size() + chunk_size - 1) / chunk_size;
    if (chunks.size() < nchunks) chunks.resize(nchunks);
    const u32* data = verts.data();

    parallel_for(int(nchunks), [&](int ci, int) {
        TriChunk& out = chunks[size_t(ci)];
        out.tris.clear();
        out.planes.clear();
        std::vector<u32> extra;                       // clipped vertices
        auto setup = [&](const ScreenVertex (&v)[3], const u32* prov, u32 id, bool front, Rect box, u32 layer, float z0, float z1, bool offset) {
            s64 x[3], y[3];
            for (int i = 0; i < 3; i++) {
                if (!(std::fabs(v[i].x) < 4e6f && std::fabs(v[i].y) < 4e6f)) return;
                x[i] = std::lrint(v[i].x * 256); y[i] = std::lrint(v[i].y * 256);
            }
            s64 area2 = (x[1] - x[0]) * (y[2] - y[0]) - (x[2] - x[0]) * (y[1] - y[0]);
            if (!area2) return;
            Tri t;
            s64 sg = area2 > 0 ? 1 : -1;
            for (int i = 0; i < 3; i++) {
                int j = (i + 1) % 3;
                t.a[i] = -(y[j] - y[i]) * sg; t.b[i] = (x[j] - x[i]) * sg;
                t.c[i] = -(t.a[i] * x[i] + t.b[i] * y[i]);
                if (!(t.a[i] > 0 || (t.a[i] == 0 && t.b[i] > 0))) t.c[i]--;       // shared edges belong to one side only
            }
            t.box = box;
            t.box.clip(s32(std::min({x[0], x[1], x[2]}) >> 8), s32(std::min({y[0], y[1], y[2]}) >> 8), s32(std::max({x[0], x[1], x[2]}) >> 8) + 1, s32(std::max({y[0], y[1], y[2]}) >> 8) + 1);
            if (t.box.x0 >= t.box.x1 || t.box.y0 >= t.box.y1) return;
            if (rect_fill) {          // the triangle stands for its bounding rectangle
                for (int i = 0; i < 3; i++) t.a[i] = t.b[i] = t.c[i] = 0;
                auto edge = [](s64 p) { return s32((p + 127) >> 8); };
                t.box = box;
                t.box.clip(edge(std::min({x[0], x[1], x[2]})), edge(std::min({y[0], y[1], y[2]})), edge(std::max({x[0], x[1], x[2]})), edge(std::max({y[0], y[1], y[2]})));
                if (t.box.x0 >= t.box.x1 || t.box.y0 >= t.box.y1) return;
            }
            t.x0 = v[0].x; t.y0 = v[0].y;
            double x1 = double(v[1].x) - v[0].x, y1 = double(v[1].y) - v[0].y, x2 = double(v[2].x) - v[0].x, y2 = double(v[2].y) - v[0].y, det = x1 * y2 - x2 * y1;
            if (det == 0) return;
            det = 1 / det;
            auto plane = [&](float a, float b, float d, float* p) {
                double da = double(b) - a, db = double(d) - a;
                p[0] = a; p[1] = float((da * y2 - db * y1) * det); p[2] = float((db * x1 - da * x2) * det);
            };
            float zp[3];
            plane(v[0].z, v[1].z, v[2].z, zp);
            t.z0 = zp[0]; t.zx = zp[1]; t.zy = zp[2];
            if (offset) {
                float m = std::max(std::fabs(t.zx), std::fabs(t.zy)), o = m * off_factor + unit * off_units;
                if (off_clamp > 0) o = std::min(o, off_clamp); else if (off_clamp < 0) o = std::max(o, off_clamp);
                t.z0 += o;
            }
            t.zmin = z0; t.zmax = z1; t.layer = layer; t.front = front;
            t.planes = u32(out.planes.size());
            out.planes.resize(out.planes.size() + nin * 3);
            float* p = out.planes.data() + t.planes;
            for (size_t k = 0; k < nin; k++, p += 3) {
                float a[3];
                switch (from[k]) {
                case InvW: plane(v[0].iw, v[1].iw, v[2].iw, p); continue;
                case WinZ: p[0] = t.z0; p[1] = t.zx; p[2] = t.zy; continue;
                case Prim: std::memcpy(p, &id, 4); continue;
                case Front: { u32 f = front ? ~0u : 0; std::memcpy(p, &f, 4); continue; }
                case Zero: p[0] = p[1] = p[2] = 0; continue;
                case SpriteS: for (int i = 0; i < 3; i++) a[i] = v[i].s; break;
                case SpriteT: for (int i = 0; i < 3; i++) a[i] = v[i].t; break;
                default:
                    if (mode[k] == Program::Flat) { std::memcpy(p, &prov[from[k]], 4); p[1] = p[2] = 0; continue; }
                    for (int i = 0; i < 3; i++) a[i] = F(v[i].v[from[k]]);
                }
                if (mode[k] == Program::Perspective) for (int i = 0; i < 3; i++) a[i] *= v[i].iw;
                plane(a[0], a[1], a[2], p);
            }
            out.tris.push_back(t);
        };
        for (size_t pi = size_t(ci) * chunk_size, pe = std::min(prims.size(), pi + chunk_size); pi < pe; pi++) {
            const PrimIndex& pr = prims[pi];
            const u32* prov = data + pr.prov * stride;
            u32 vp = std::min(prov[kView], 15u);
            const float* vt = reinterpret_cast<const float*>(&r[0x280 + vp * 8]);
            Rect box = area;
            const u32* sc = &r[0x380 + vp * 4];
            if (sc[0] & 1) box.clip(s32(sc[1] & 0xffff), s32(sc[2] & 0xffff), s32(sc[1] >> 16), s32(sc[2] >> 16));
            float n = c.f3d(0x302 + vp * 4), f = c.f3d(0x303 + vp * 4), z0 = std::min(n, f), z1 = std::max(n, f);
            float dmin = z0, dmax = z1;
            if (transform) {
                float hx = std::fabs(vt[0]), hy = std::fabs(vt[1]);
                box.clip(s32(std::clamp(vt[3] - hx, -1e6f, 1e6f)), s32(std::clamp(vt[4] - hy, -1e6f, 1e6f)), s32(std::ceil(std::clamp(vt[3] + hx, -1e6f, 1e6f))), s32(std::ceil(std::clamp(vt[4] + hy, -1e6f, 1e6f))));
            } else { dmin = -INFINITY; dmax = INFINITY; }
            u32 layer = prov[kLayer] & 0xffff;
            if (layer >= std::max(s.targets && s.color[0].base ? s.color[0].layers : 1u, s.depth.base ? s.depth.layers : 1u)) layer = 0;
            auto screen = [&](const u32* v) {
                const float* q = reinterpret_cast<const float*>(v);
                if (!transform) return ScreenVertex{q[0], q[1], q[2], q[3] != 0 ? q[3] : 1.0f, v, 0, 0};
                float iw = 1 / q[3];
                return ScreenVertex{q[0] * iw * vt[0] + vt[3], q[1] * iw * vt[1] + vt[4], q[2] * iw * vt[2] + vt[5], iw, v, 0, 0};
            };
            // Clip distances: positive is inside. Planes are w, near, far, guard band x4, then user planes.
            auto distance = [&](const u32* v, int p) {
                const float* q = reinterpret_cast<const float*>(v);
                switch (p) {
                case 0: return q[3] - 1e-7f;
                case 1: return zclip ? (zero_one ? q[2] : q[2] + q[3]) : 1.0f;
                case 2: return zclip ? q[3] - q[2] : 1.0f;
                case 3: return q[0] + q[3] * 64; case 4: return q[3] * 64 - q[0];
                case 5: return q[1] + q[3] * 64; case 6: return q[3] * 64 - q[1];
                }
                return q[kClip + p - 7];
            };
            int nplanes = clip_mask ? 15 : 7;
            auto outcode = [&](const u32* v) {
                u32 o = 0;
                if (transform) for (int p = 0; p < 7; p++) o |= u32(!(distance(v, p) >= 0)) << p;
                for (int p = 7; p < nplanes; p++) if (clip_mask >> (p - 7) & 1) o |= u32(!(distance(v, p) >= 0)) << p;
                return o;
            };
            auto lerp = [&](const u32* a, const u32* b, float t) {
                size_t at = extra.size();
                extra.resize(at + stride);
                for (size_t k = 0; k < stride; k++) {
                    float x = F(a[k]), y = F(b[k]);
                    extra[at + k] = k == kLayer || k == kView ? a[k] : std::bit_cast<u32>(x + (y - x) * t);
                }
                return at;
            };
            extra.clear();
            extra.reserve(stride * 64);
            if (pr.v[2] != ~0u) {
                const u32* v[3] = {data + pr.v[0] * stride, data + pr.v[1] * stride, data + pr.v[2] * stride};
                u32 oc[3] = {outcode(v[0]), outcode(v[1]), outcode(v[2])};
                if (oc[0] & oc[1] & oc[2]) continue;
                std::vector<const u32*> poly;
                const u32* fixed[3] = {v[0], v[1], v[2]};
                const u32* const* pv = fixed;
                size_t np = 3;
                if (u32 crossing = oc[0] | oc[1] | oc[2]) {
                    poly.assign(v, v + 3);
                    for (int p = 0; p < nplanes && !poly.empty(); p++) {
                        if (!(crossing >> p & 1)) continue;
                        std::vector<const u32*> next;
                        for (size_t i = 0; i < poly.size(); i++) {
                            const u32 *a = poly[i], *b = poly[(i + 1) % poly.size()];
                            float da = distance(a, p), db = distance(b, p);
                            if (da >= 0) next.push_back(a);
                            if ((da >= 0) != (db >= 0) && extra.size() + stride <= extra.capacity()) next.push_back(extra.data() + lerp(a, b, da / (da - db)));
                        }
                        poly.swap(next);
                    }
                    if (poly.size() < 3) continue;
                    pv = poly.data();
                    np = poly.size();
                }
                ScreenVertex sv[16];
                np = std::min<size_t>(np, 16);
                double area2 = 0;
                for (size_t i = 0; i < np; i++) sv[i] = screen(pv[i]);
                for (size_t i = 1; i + 1 < np; i++) area2 += (double(sv[i].x) - sv[0].x) * (double(sv[i + 1].y) - sv[0].y) - (double(sv[i + 1].x) - sv[0].x) * (double(sv[i].y) - sv[0].y);
                bool front = (area2 < 0) == ccw;            // counter-clockwise as seen, with y pointing down
                if (cull && (cull_face == 0x408 || cull_face == (front ? 0x404u : 0x405u))) continue;
                u32 pm = pmode[front ? 0 : 1];
                if (pm == 0x1b01 || pm == 0x1b00) {
                    for (size_t i = 0; i < np; i++) {
                        ScreenVertex a = sv[i], b = pm == 0x1b01 ? sv[(i + 1) % np] : sv[i];
                        float dx = b.x - a.x, dy = b.y - a.y, w = std::max(c.f3d(pm == 0x1b01 ? 0x4ed : 0x546), 1.0f) / 2, ox = 0, oy = 0;
                        if (pm == 0x1b00) { a.x -= w; b.x += w; oy = w; } else if (std::fabs(dx) >= std::fabs(dy)) oy = w; else ox = w;
                        ScreenVertex p0 = a, p1 = b, p2 = b, p3 = a;
                        p0.x -= ox; p0.y -= oy; p1.x -= ox; p1.y -= oy; p2.x += ox; p2.y += oy; p3.x += ox; p3.y += oy;
                        setup({p0, p1, p2}, prov, u32(pi), front, box, layer, dmin, dmax, r[pm == 0x1b01 ? 0x371 : 0x370] & 1);
                        setup({p0, p2, p3}, prov, u32(pi), front, box, layer, dmin, dmax, r[pm == 0x1b01 ? 0x371 : 0x370] & 1);
                    }
                    continue;
                }
                bool offset = r[0x372] & 1;
                for (size_t i = 1; i + 1 < np; i++) setup({sv[0], sv[i], sv[i + 1]}, prov, u32(pi), front, box, layer, dmin, dmax, offset);
            } else if (pr.v[1] != ~0u) {
                const u32 *a = data + pr.v[0] * stride, *b = data + pr.v[1] * stride;
                u32 oa = outcode(a), ob = outcode(b);
                if (oa & ob) continue;
                bool gone = false;
                for (int p = 0; p < nplanes; p++) {
                    if (!((oa | ob) >> p & 1)) continue;
                    float da = distance(a, p), db = distance(b, p);
                    if (da < 0 && db < 0) { gone = true; break; }
                    if (da < 0) a = extra.data() + lerp(a, b, da / (da - db)); else if (db < 0) b = extra.data() + lerp(b, a, db / (db - da));
                }
                if (gone) continue;
                ScreenVertex p = screen(a), q = screen(b);
                float w = std::max(c.f3d(0x4ed), 1.0f) / 2, ox = 0, oy = 0;
                if (std::fabs(q.x - p.x) >= std::fabs(q.y - p.y)) oy = w; else ox = w;
                ScreenVertex p0 = p, p1 = q, p2 = q, p3 = p;
                p0.x -= ox; p0.y -= oy; p1.x -= ox; p1.y -= oy; p2.x += ox; p2.y += oy; p3.x += ox; p3.y += oy;
                setup({p0, p1, p2}, prov, u32(pi), true, box, layer, dmin, dmax, false);
                setup({p0, p2, p3}, prov, u32(pi), true, box, layer, dmin, dmax, false);
            } else {
                const u32* a = data + pr.v[0] * stride;
                if (outcode(a)) continue;
                ScreenVertex p = screen(a);
                float w = std::clamp(sized_points ? F(a[kSize]) : c.f3d(0x546), 1.0f, 2048.0f) / 2;
                ScreenVertex q[4] = {p, p, p, p};
                q[0].x -= w; q[0].y -= w; q[1].x += w; q[1].y -= w; q[2].x += w; q[2].y += w; q[3].x -= w; q[3].y += w;
                q[1].s = q[2].s = 1; q[2].t = q[3].t = 1;
                if (!(r[0x581] & 4)) for (auto& e : q) e.t = 1 - e.t;          // origin at the lower left
                setup({q[0], q[1], q[2]}, prov, u32(pi), true, box, layer, dmin, dmax, false);
                setup({q[0], q[2], q[3]}, prov, u32(pi), true, box, layer, dmin, dmax, false);
            }
        }
        (void)last;
    });

    // Bin triangles into tiles, keeping submission order.
    u32 tw = u32(area.x1 + kTile - 1) / kTile, th = u32(area.y1 + kTile - 1) / kTile;
    tile_count.assign(size_t(tw) * th + 1, 0);
    u64 pixels = 0;
    auto tiles = [&](const Tri& t, auto fn) {
        for (s32 y = t.box.y0 / kTile; y <= (t.box.y1 - 1) / kTile; y++) for (s32 x = t.box.x0 / kTile; x <= (t.box.x1 - 1) / kTile; x++) fn(u32(y) * tw + u32(x));
    };
    for (size_t i = 0; i < nchunks; i++) for (const Tri& t : chunks[i].tris) {
        pixels += u64(t.box.x1 - t.box.x0) * u64(t.box.y1 - t.box.y0);
        tiles(t, [&](u32 k) { tile_count[k + 1]++; });
    }
    for (size_t i = 1; i < tile_count.size(); i++) tile_count[i] += tile_count[i - 1];
    if (!tile_count.back()) return;
    tile_list.resize(tile_count.back());
    std::vector<u32> at(tile_count.begin(), tile_count.end() - 1), work;
    for (size_t i = 0; i < nchunks; i++) for (size_t j = 0; j < chunks[i].tris.size(); j++) tiles(chunks[i].tris[j], [&](u32 k) { tile_list[at[k]++] = u32(i * 65536 + j); });
    for (u32 i = 0; i < tw * th; i++) if (tile_count[i] != tile_count[i + 1]) work.push_back(i);
    std::atomic<u64> passed{0};
    auto shade = [&](int k, int w) {
        FlushDenormals guard;
        TileWorker& tw_ = worker(w);
        tw_.st = &s;
        tw_.passed = 0;
        u32 id = work[size_t(k)];
        tw_.begin_tile(s32(id % tw) * kTile, s32(id / tw) * kTile);
        for (u32 q = tile_count[id]; q < tile_count[id + 1]; q++) {
            const TriChunk& ch = chunks[tile_list[q] >> 16];
            const Tri& t = ch.tris[tile_list[q] & 0xffff];
            tw_.raster(t, ch.planes.data() + t.planes);
        }
        tw_.flush();
        passed += tw_.passed;
    };
    if (pixels < 4096) for (int i = 0; i < int(work.size()); i++) shade(i, 0);     // not worth waking other threads
    else parallel_for(int(work.size()), shade);
    if (r[0x545] & 1) c.samples_passed += passed;
}

void Renderer::Impl::draw(Channel& c, u32 prim, u32 first, u32 count, bool indexed, const std::vector<u32>* pushed, u32 instances) {
    const u32* r = c.r3d;
    if (!count || !((r[0xdf] | r[0x1d1]) & 1)) return;
    next_texture_epoch();
    u64 code = c.addr3d(0x582);
    auto stage = [&](u32 i) -> const Program* { return r[0x800 + i * 16] & 1 ? program(c, code, r[0x801 + i * 16], false) : nullptr; };
    const Program* vs = stage(1);
    if (!vs) return;
    const Program *tes = stage(3), *tcs = tes ? stage(2) : nullptr, *gs = stage(4);
    if (((r[0x830] & 1) && !tes) || (tes && (r[0x820] & 1) && !tcs) || ((r[0x840] & 1) && !gs) || (prim == 14) != (tes != nullptr)) return;
    RasterState s;
    s.fs = stage(5);
    if ((r[0x850] & 1) && !s.fs) return;
    bool capture = r[0x1d1] & 1, visible = raster_state(c, s) && (r[0xdf] & 1);
    if (!visible && !capture) return;
    if (instances > 1) {
        // Stages that pass whole primitives on, or look at their numbers, take instances one at a time.
        bool alone = tes || gs || capture || vs->stores || pushed;
        if (s.fs) for (auto& in : s.fs->inputs) alone |= in.slot == 24;
        u32 most = alone ? 1 : std::max((1u << 17) / count, 1u);
        if (instances > most) {
            u32 start = c.instance;
            for (u32 k = 0; k < instances; k += most) { c.instance = start + k; draw(c, prim, first, count, indexed, pushed, std::min(most, instances - k)); }
            c.instance = start;
            return;
        }
    }

    textures.begin(*c.as, c.addr3d(0x55d), r[0x55f], c.addr3d(0x557), r[0x559], r[0x48d] & 1);
    bind_env(c, env[0], c.cb[0], r[0x982] & 31);
    bind_env(c, env[4], c.cb[4], r[0x982] & 31);
    u32 patch_size = std::clamp(r[0x373], 1u, 32u);
    static const u8 list_size[] = {1, 2, 2, 2, 3, 3, 3, 3, 3, 3, 4, 4, 6, 6, 3};
    u32 gs_size = tes ? ((r[0xc8] >> 8 & 3) == 0 ? 1 : (r[0xc8] & 3) == 0 ? 2 : 3) : list_size[std::min(prim, 14u)];
    if (tes) { bind_env(c, env[1], c.cb[1], r[0x982] & 31); bind_env(c, env[2], c.cb[2], r[0x982] & 31); env[1].patch_vertices = patch_size; env[2].patch_vertices = tcs ? std::max(tcs->header[2] >> 24, 1u) : patch_size; }
    if (gs) { bind_env(c, env[3], c.cb[3], r[0x982] & 31); env[3].patch_vertices = gs_size; }
    s.env = &env[4];

    // Vertex inputs used by the shader
    std::vector<AttribSource> attrs;
    for (u32 i = 0; i < 32; i++) {
        bool used = false;
        for (u16 sl : vs->attr_in) used |= sl >= 32 + i * 4 && sl < 36 + i * 4;
        if (!used) continue;
        AttribSource a;
        a.slot = u16(32 + i * 4);
        std::memcpy(a.value, c.attr_const[i], 16);
        u32 f = i < 32 ? r[0x458 + i] : 0, b = f & 31;
        if (!(f >> 6 & 1) && (r[0x700 + b * 4] >> 12 & 1)) {
            a.constant = false;
            a.stride = r[0x700 + b * 4] & 0xfff;
            u64 start = c.addr3d(0x701 + b * 4);
            a.end = c.addr3d(0x7c0 + b * 2) + 1;
            a.addr = start + (f >> 7 & 0x3fff);
            a.size = f >> 21 & 63; a.type = f >> 27 & 7; a.bgra = f >> 31;
            a.bytes = attr_layout(a.size).bytes;
            a.integer = a.type == 3 || a.type == 4;
            a.instanced = r[0x620 + b] & 1;
            a.element = r[0x50e];
            a.divisor = r[0x703 + b * 4];
            if (a.end > a.addr && a.end - a.addr < 1u << 30) a.host = c.as->span(a.addr, a.end - a.addr);
        } else if (!(f >> 6 & 1)) { a.value[0] = a.value[1] = a.value[2] = 0; a.value[3] = 0x3f800000; }
        attrs.push_back(a);
    }

    // Which vertices are needed, and in what order
    indices.clear();
    unique_index.clear();
    prims.clear();
    bool last = r[0x5a1] & 1;
    std::vector<u32> cuts;
    if (count > 1u << 24) return;
    if (!indexed) {
        unique_index.resize(count);
        indices.resize(count);
        for (u32 i = 0; i < count; i++) { unique_index[i] = first + i; indices[i] = i; }
    } else {
        std::vector<u32> raw(count);
        if (pushed) raw = *pushed;
        else {
            u32 size = 1u << std::min(r[0x5f6], 2u);
            u64 a = c.addr3d(0x5f2) + u64(first) * size, end = c.addr3d(0x5f4) + 1;
            u64 n = a < end ? std::min<u64>(count, (end - a) / size) : 0;
            std::vector<u8> b(count * size);
            c.as->read(a, b.data(), n * size);
            for (u32 i = 0; i < count; i++) raw[i] = size == 1 ? b[i] : size == 2 ? u32(b[i * 2] | b[i * 2 + 1] << 8) : u32(b[i * 4] | b[i * 4 + 1] << 8 | b[i * 4 + 2] << 16) | u32(b[i * 4 + 3]) << 24;
        }
        bool restart = r[0x591] & 1;
        u32 cut = r[0x592], lo = ~0u, hi = 0;
        for (u32 v : raw) if (!restart || v != cut) { lo = std::min(lo, v); hi = std::max(hi, v); }
        if (lo > hi) return;
        bool dense = hi - lo < 1u << 22;
        if (dense && slot_of.size() < hi - lo + 1) { slot_of.resize(hi - lo + 1); slot_epoch.resize(hi - lo + 1); }
        epoch++;
        for (u32 v : raw) {
            if (restart && v == cut) { cuts.push_back(u32(indices.size())); continue; }
            u32 at = u32(unique_index.size());
            if (dense) {
                if (slot_epoch[v - lo] == epoch) { indices.push_back(slot_of[v - lo]); continue; }
                slot_epoch[v - lo] = epoch; slot_of[v - lo] = at;
            }
            unique_index.push_back(v + r[0x50d]);
            indices.push_back(at);
        }
    }
    cuts.push_back(u32(indices.size()));
    std::vector<u16> slots = {28, 29, 30, 31, 27, 25, 26, 176, 177, 178, 179, 180, 181, 182, 183};
    if (s.fs) for (auto& in : s.fs->inputs) {
        u32 sl = in.slot;
        if (sl == 24 || sl == 25 || sl == 26 || (sl >= 28 && sl < 32) || sl == 184 || sl == 185 || sl == 255) continue;
        slots.push_back(in.slot);
    }
    size_t capture_at = slots.size();
    if (capture) for (u32 b = 0; b < 4; b++) for (u32 i = 0; i < std::min(r[0x1c1 + b * 4], 128u); i++) slots.push_back(u8(r[0xa00 + b * 32 + i / 4] >> (i % 4 * 8)));
    const std::vector<u16>& vs_slots = tcs ? tcs->attr_in : tes ? tes->attr_in : gs ? gs->attr_in : slots;
    run_vertices(c, *vs, attrs, unique_index.data(), u32(unique_index.size()), instances, indexed ? r[0x50d] - r[0x446] : 0, vs_slots, verts);
    std::vector<u32> lists;              // vertices of each patch or geometry shader input
    u32 begin = 0;
    for (u32 e : cuts) {
        const u32* q = indices.data() + begin;
        u32 n = e - begin;
        begin = e;
        if (tes) for (u32 i = 0; i + patch_size <= n; i += patch_size) lists.insert(lists.end(), q + i, q + i + patch_size);
        else if (gs && prim >= 10 && prim <= 13) {
            if (prim == 10 || prim == 11) for (u32 i = 0; i + 3 < n; i += prim == 10 ? 4 : 1) lists.insert(lists.end(), q + i, q + i + 4);
            else if (prim == 12) for (u32 i = 0; i + 5 < n; i += 6) lists.insert(lists.end(), q + i, q + i + 6);
            else for (u32 i = 0; i + 5 < n; i += 2) {
                // Strip with adjacency: neighbours come from the surrounding triangles.
                u32 before = i ? i - 2 : 1, after = i + 7 < n ? i + 6 : i + 5;
                if (i & 2) lists.insert(lists.end(), {q[i + 2], q[before], q[i], q[i + 3], q[i + 4], q[after]});
                else lists.insert(lists.end(), {q[i], q[before], q[i + 2], q[after], q[i + 4], q[i + 3]});
            }
        } else if (n) assemble(prim, nullptr, q, n, last);
    }
    if (tes) {
        if (lists.empty()) return;
        run_tessellation(c, tcs, *tes, vs_slots, lists, patch_size, gs ? gs->attr_in : slots);
        lists.clear();
    }
    if (gs) {
        if (lists.empty()) for (auto& p : prims) lists.insert(lists.end(), p.v, p.v + gs_size);
        if (lists.empty()) return;
        run_geometry(*gs, tes ? gs->attr_in : vs_slots, lists, gs_size, last, slots);
    }
    if (prims.empty()) return;
    if (instances > 1) {
        size_t n = prims.size();
        prims.reserve(n * instances);
        for (u32 k = 1; k < instances; k++) for (size_t i = 0; i < n; i++) {
            PrimIndex p = prims[i];
            for (u32* v : {&p.v[0], &p.v[1], &p.v[2], &p.prov}) if (*v != ~0u) *v += k * u32(unique_index.size());
            prims.push_back(p);
        }
    }
    c.prims_generated += prims.size();
    if (capture) transform_feedback(c, slots.size(), capture_at);
    if (!visible) return;

    // Drawable area
    Rect area{0, 0, 0x4000, 0x4000};
    area.clip(s32(r[0x3fd] & 0xffff), s32(r[0x3fe] & 0xffff), s32((r[0x3fd] & 0xffff) + (r[0x3fd] >> 16)), s32((r[0x3fe] & 0xffff) + (r[0x3fe] >> 16)));
    for (u32 i = 0; i < s.targets; i++) if (s.color[i].base) area.clip(0, 0, s32(s.color[i].width / s.sx), s32(s.color[i].height / s.sy));
    if (s.depth_kind) area.clip(0, 0, s32(s.depth.width / s.sx), s32(s.depth.height / s.sy));
    if (area.x0 >= area.x1 || area.y0 >= area.y1) return;
    raster(c, s, area);
}

/// Appends vertex outputs of the assembled primitives to the bound buffers. The captured words of
/// every vertex start at `first`, one buffer after the other.
void Renderer::Impl::transform_feedback(Channel& c, size_t stride, size_t first) {
    u32* r = c.r3d;
    struct Target { u64 addr; u32 size, stride, count; size_t from; bool on; } t[4];
    for (u32 b = 0; b < 4; b++) {
        const u32* q = &r[0xe0 + b * 8];
        t[b] = {u64(q[1] & 0xff) << 32 | q[2], q[3], r[0x1c2 + b * 4], std::min(r[0x1c1 + b * 4], 128u), first, false};
        t[b].on = (q[0] & 1) && t[b].count;
        first += t[b].count;
    }
    for (const PrimIndex& p : prims) {
        u32 n = p.v[1] == ~0u ? 1 : p.v[2] == ~0u ? 2 : 3;
        for (u32 b = 0; b < 4; b++) if (t[b].on && u64(r[0xe4 + b * 8]) + u64(n) * t[b].stride > t[b].size) return;
        for (u32 b = 0; b < 4; b++) if (t[b].on) for (u32 k = 0; k < n; k++) {
            const u32* v = &verts[p.v[k] * stride + t[b].from];
            for (u32 i = 0; i < t[b].count && i * 4 + 4 <= t[b].stride; i++)
                if ((r[0xa00 + b * 32 + i / 4] >> (i % 4 * 8) & 255) != 255) c.as->write32(t[b].addr + r[0xe4 + b * 8] + i * 4, v[i]);
            r[0xe4 + b * 8] += t[b].stride;
        }
        c.prims_captured++;
    }
}

void Renderer::Impl::clear(Channel& c, u32 what) {
    const u32* r = c.r3d;
    next_texture_epoch();
    u32 sx, sy;
    samples(c, sx, sy);
    Rect area{0, 0, 0x4000, 0x4000};
    area.clip(s32(r[0x3fd] & 0xffff), s32(r[0x3fe] & 0xffff), s32((r[0x3fd] & 0xffff) + (r[0x3fd] >> 16)), s32((r[0x3fe] & 0xffff) + (r[0x3fe] >> 16)));
    if ((r[0x43e] >> 8 & 1) && (r[0x380] & 1)) area.clip(s32(r[0x381] & 0xffff), s32(r[0x382] & 0xffff), s32(r[0x381] >> 16), s32(r[0x382] >> 16));
    if (r[0x43e] >> 12 & 1) area.clip(s32(r[0x300] & 0xffff), s32(r[0x301] & 0xffff), s32((r[0x300] & 0xffff) + (r[0x300] >> 16)), s32((r[0x301] & 0xffff) + (r[0x301] >> 16)));
    u32 layer = what >> 10 & 0x7ff;
    auto rows = [&](const Surface& s, auto fn) {
        s32 x0 = area.x0 * s32(sx), x1 = std::min<s32>(area.x1 * s32(sx), s32(s.width)), y0 = area.y0 * s32(sy), y1 = std::min<s32>(area.y1 * s32(sy), s32(s.height));
        if (x0 >= x1 || y0 >= y1 || layer >= s.layers) return;
        u8* base = s.row(layer);
        const Layout& l = *s.layout;
        parallel_for((y1 - y0 + 31) / 32, [&](int k, int) {
            for (s32 y = y0 + k * 32; y < std::min(y1, y0 + k * 32 + 32); y++) { u8* row = base + l.y[size_t(y)]; for (s32 x = x0; x < x1; x++) fn(row + l.x[size_t(x)]); }
        });
    };
    // Surfaces are contiguous in 16-byte pieces, so whole pixels can be written that many at a time.
    auto fill = [&](const Surface& s, const u8* px, u32 bpp) {
        u8 wide[16];
        for (u32 i = 0; i < 16; i++) wide[i] = px[i % bpp];
        s32 x0 = area.x0 * s32(sx), x1 = std::min<s32>(area.x1 * s32(sx), s32(s.width)), y0 = area.y0 * s32(sy), y1 = std::min<s32>(area.y1 * s32(sy), s32(s.height)), n = 16 / s32(bpp);
        if (x0 >= x1 || y0 >= y1 || layer >= s.layers) return;
        u8* base = s.row(layer);
        const Layout& l = *s.layout;
        parallel_for((y1 - y0 + 31) / 32, [&](int k, int) {
            for (s32 y = y0 + k * 32; y < std::min(y1, y0 + k * 32 + 32); y++) {
                u8* row = base + l.y[size_t(y)];
                s32 x = x0;
                for (; x < x1 && x % n; x++) std::memcpy(row + l.x[size_t(x)], px, bpp);
                for (; x + n <= x1; x += n) std::memcpy(row + l.x[size_t(x)], wide, 16);
                for (; x < x1; x++) std::memcpy(row + l.x[size_t(x)], px, bpp);
            }
        });
    };
    if (what & 3) {
        Surface s = depth_target(c);
        if (s.base) {
            float z = quantize(s.format, c.f3d(0x364));
            u8 st = u8(r[0x368]), wm = r[0x43e] & 1 ? u8(r[0x4e7]) : 255;
            u32 kind = s.format;
            bool has_stencil = stencil_ptr(kind, reinterpret_cast<u8*>(&st)) != nullptr;
            if ((what & 1) && (!has_stencil || ((what & 2) && wm == 255)) && s.bpp <= 4) {
                u8 px[8] = {};
                store_depth(kind, px, z);
                if (u8* q = stencil_ptr(kind, px)) *q = st;
                fill(s, px, s.bpp);
            } else rows(s, [=](u8* p) {
                if (what & 1) store_depth(kind, p, z);
                if (what & 2) if (u8* q = stencil_ptr(kind, p)) *q = u8((*q & ~wm) | (st & wm));
            });
        }
    }
    u32 mask = what >> 2 & 15;
    if (mask) {
        u32 i = what >> 6 & 15;
        if (i >= (r[0x487] & 15)) return;
        Surface s = color_target(c, r[0x487] >> (4 + 3 * i) & 7);
        if (!s.base) return;
        float v[4];
        std::memcpy(v, &r[0x360], 16);
        u8 px[16];
        pack_color(s.format, v, px);
        u32 bpp = s.bpp;
        if (mask == 15 || (s.cf.kind > 2 && mask == 7)) {
            if (16 % bpp == 0) fill(s, px, bpp);
            else rows(s, [&px, bpp](u8* p) { std::memcpy(p, px, bpp); });
        } else rows(s, [&](u8* p) { float o[4]; unpack_color(s.format, p, o); for (u32 k = 0; k < 4; k++) if (mask >> k & 1) o[k] = v[k]; pack_color(s.format, o, p); });
    }
}

void Renderer::Impl::compute(Channel& c, const u32* r, u64 qmd) {
    u32 q[64];
    c.as->read(qmd, q, sizeof q);
    auto finish = [&] {
        for (int i = 0; i < 2; i++) {
            if (!(q[6] >> (10 + i) & 1)) continue;
            u64 a = q[23 + i * 3] | u64(q[24 + i * 3] & 0xff) << 32;
            if (q[24 + i * 3] >> 31) c.as->write32(a, q[25 + i * 3]);
            else { u64 v[2] = {q[25 + i * 3], u64(u128(c.sys.kernel.now_ns()) * 384 / 625)}; c.as->write(a, v, 16); }
        }
    };
    next_texture_epoch();
    u64 code = u64(r[0x582] & 0xff) << 32 | r[0x583];
    const Program* p = program(c, code, q[8], true);
    u32 gx = q[12], gy = q[13] & 0xffff, gz = q[13] >> 16;
    if (!p || u64(gx) * gy * gz > 1u << 26) { finish(); return; }
    Env& e = env[0];
    Channel::ConstBuf cb[18];
    for (int i = 0; i < 8; i++) if (q[20] >> i & 1) cb[i] = {q[29 + i * 2] | u64(q[30 + i * 2] & 0xff) << 32, q[30 + i * 2] >> 15, true};
    textures.begin(*c.as, u64(r[0x55d] & 0xff) << 32 | r[0x55e], r[0x55f], u64(r[0x557] & 0xff) << 32 | r[0x558], r[0x559], q[11] >> 30 & 1);
    bind_env(c, e, cb, r[0x982] & 7);
    u32 sx = q[18] >> 16, sy = q[19] & 0xffff, sz = q[19] >> 16, threads = sx * sy * sz, shared = q[17] & 0x3ffff;
    u32 local = (q[45] & 0xffffff) + (q[46] & 0xffffff);
    if (!threads || threads > 4096) { finish(); return; }
    const_cast<Program*>(p)->local_size = std::min(local, 1u << 20);
    u32 contexts = (threads + kLanes - 1) / kLanes;
    std::vector<std::vector<std::unique_ptr<Exec>>> pool(static_cast<size_t>(worker_count()));
    parallel_for(int(gx * gy * gz), [&](int g, int w) {
        FlushDenormals guard;
        auto& ex = pool[size_t(w)];
        while (ex.size() < contexts) ex.push_back(std::make_unique<Exec>());
        std::vector<u8> mem((shared + 15) & ~15u);
        for (u32 k = 0; k < contexts; k++) {
            Exec& x = *ex[k];
            u32 n = std::min(threads - k * kLanes, u32(kLanes));
            x.plain_stage();
            x.start(*p, e, n == 64 ? ~0ull : (1ull << n) - 1);
            x.shared = mem.data();
            x.shared_size = shared;
            for (u32 i = 0; i < u32(kLanes); i++) {
                u32 t = k * kLanes + i;
                x.sys_tid[0][i] = t % sx; x.sys_tid[1][i] = t / sx % sy; x.sys_tid[2][i] = t / (sx * sy);
                x.sys_group[0][i] = u32(g) % gx; x.sys_group[1][i] = u32(g) / gx % gy; x.sys_group[2][i] = u32(g) / (gx * gy);
                x.sys_invocation[i] = t;
            }
        }
        for (bool all = false; !all;) {
            all = true;
            for (u32 k = 0; k < contexts; k++) if (ex[k]->active) all &= ex[k]->run();
            for (u32 k = 0; k < contexts; k++) ex[k]->resume();
        }
    });
    finish();
}

Renderer::Renderer() : impl(new Impl) {}
Renderer::~Renderer() = default;
void Renderer::draw(Channel& c, u32 prim, u32 first, u32 count, bool indexed, const std::vector<u32>* pushed, u32 instances) { impl->draw(c, prim, first, count, indexed, pushed, instances); }
void Renderer::clear(Channel& c, u32 what) { impl->clear(c, what); }
void Renderer::compute(Channel& c, const u32* regs, u64 qmd) { impl->compute(c, regs, qmd); }
} // namespace gpu
