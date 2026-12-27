// Texture descriptors, texel decoding, filtering, and render target pixel formats.
#include "blocks.h"
#include <algorithm>
#include <bit>
#include <cmath>

namespace gpu {
template <class T> static T load(const u8* p) { T v; std::memcpy(&v, p, sizeof v); return v; }
template <class T> static void store(u8* p, T v) { std::memcpy(p, &v, sizeof v); }

float half_to_float(u16 h) {
    u32 s = u32(h & 0x8000) << 16, e = h >> 10 & 31, m = h & 0x3ff;
    if (e == 31) return std::bit_cast<float>(s | 0x7f800000 | m << 13);
    if (e) return std::bit_cast<float>(s | (e + 112) << 23 | m << 13);
    float f = float(m) * 0x1p-24f;
    return s ? -f : f;
}
u16 float_to_half(float f) {
    u32 b = std::bit_cast<u32>(f), s = b >> 16 & 0x8000, a = b & 0x7fffffff;
    if (a > 0x7f800000) return u16(s | 0x7e00);
    if (a >= 0x477ff000) return u16(s | 0x7c00);
    if (a < 0x38800000) return u16(s | u32(std::lrintf(std::fabs(f) * 0x1p24f)));
    u32 r = a - 0x38000000;
    u32 v = r >> 13, rem = r & 0x1fff;
    v += rem > 0x1000 || (rem == 0x1000 && (v & 1));
    return u16(s | v);
}
static float small_float(u32 v, int mant) {      // unsigned 11/10 bit floats
    u32 e = v >> mant, m = v & ((1u << mant) - 1);
    if (e == 31) return m ? NAN : INFINITY;
    return e ? std::ldexp(1.0f + float(m) / float(1 << mant), int(e) - 15) : std::ldexp(float(m), -14 - mant);
}
static u32 to_small_float(float f, int mant) {
    if (!(f > 0)) return f != f ? (31u << mant | 1) : 0;
    u16 h = float_to_half(f);
    return std::min(u32(h) >> (10 - mant), 31u << mant);
}

struct SrgbTables {
    float to_linear[256];
    u8 from_linear[16385];
    SrgbTables() {
        for (int i = 0; i < 256; i++) {
            float c = float(i) / 255;
            to_linear[i] = c <= 0.04045f ? c / 12.92f : std::pow((c + 0.055f) / 1.055f, 2.4f);
        }
        for (int i = 0; i <= 16384; i++) {
            float l = float(i) / 16384, c = l <= 0.0031308f ? l * 12.92f : 1.055f * std::pow(l, 1 / 2.4f) - 0.055f;
            from_linear[i] = u8(c * 255 + 0.5f);
        }
    }
};
static const SrgbTables srgb;
float srgb_to_linear(float c) { return srgb.to_linear[std::clamp(int(c * 255 + 0.5f), 0, 255)]; }
float linear_to_srgb(float l) { return float(srgb.from_linear[int(std::clamp(l, 0.0f, 1.0f) * 16384 + 0.5f)]) / 255; }

// ---- Channel layouts shared by textures and render targets ----
enum Num : u8 { Snorm = 1, Unorm = 2, Sint = 3, Uint = 4, Float = 7 };
static float norm(u32 raw, u32 bits, u32 num) {
    u32 mask = bits == 32 ? ~0u : (1u << bits) - 1;
    switch (num) {
    case Unorm: case 6: return float(double(raw & mask) / mask);
    case Snorm: case 5: { s32 v = s32(raw << (32 - bits)) >> (32 - bits); return std::max(-1.0f, float(double(v) / (mask >> 1))); }
    case Sint: return std::bit_cast<float>(s32(raw << (32 - bits)) >> (32 - bits));
    case Uint: return std::bit_cast<float>(raw & mask);
    }
    return bits == 32 ? std::bit_cast<float>(raw) : bits == 16 ? half_to_float(u16(raw)) : small_float(raw & mask, int(bits) - 5);
}
static u32 denorm(float f, u32 bits, u32 num) {
    u32 mask = bits == 32 ? ~0u : (1u << bits) - 1;
    switch (num) {
    case Unorm: case 6: return u32(double(f > 0 ? std::min(f, 1.0f) : 0) * mask + 0.5);
    case Snorm: case 5: return u32(s32(std::lrint(double(f == f ? std::clamp(f, -1.0f, 1.0f) : 0) * (mask >> 1)))) & mask;
    case Sint: { s32 hi = s32(mask >> 1); return u32(std::clamp(std::bit_cast<s32>(f), -hi - 1, hi)) & mask; }
    case Uint: return std::min(std::bit_cast<u32>(f), mask);
    }
    return bits == 32 ? std::bit_cast<u32>(f) : bits == 16 ? float_to_half(f) : to_small_float(f, int(bits) - 5);
}
/// Bit widths of up to four channels, least significant first.
struct Channels { u8 bytes, n, bits[4]; };
static Channels channels(u32 f) {
    switch (f) {
    case 0x01: return {16, 4, {32, 32, 32, 32}};
    case 0x02: return {12, 3, {32, 32, 32}};
    case 0x03: return {8, 4, {16, 16, 16, 16}};
    case 0x04: return {8, 2, {32, 32}};
    case 0x07: case 0x08: return {4, 4, {8, 8, 8, 8}};
    case 0x09: return {4, 4, {10, 10, 10, 2}};
    case 0x0c: return {4, 2, {16, 16}};
    case 0x0d: return {4, 2, {24, 8}};
    case 0x0e: return {4, 2, {8, 24}};
    case 0x0f: return {4, 1, {32}};
    case 0x12: return {2, 4, {4, 4, 4, 4}};
    case 0x13: return {2, 4, {1, 5, 5, 5}};
    case 0x14: return {2, 4, {5, 5, 5, 1}};
    case 0x15: return {2, 3, {5, 6, 5}};
    case 0x16: return {2, 3, {5, 5, 6}};
    case 0x18: return {2, 2, {8, 8}};
    case 0x1b: return {2, 1, {16}};
    case 0x1d: return {1, 1, {8}};
    case 0x1e: return {1, 2, {4, 4}};
    case 0x21: return {4, 3, {11, 11, 10}};
    }
    return {};
}
static bool wide(const Channels& c) { return c.bits[0] == 32 || c.bits[0] == 16; }
static void unpack(const Channels& c, const u8* p, u32 raw[4]) {
    if (wide(c)) {
        for (u32 i = 0; i < c.n; i++) raw[i] = c.bits[0] == 32 ? load<u32>(p + i * 4) : load<u16>(p + i * 2);
        return;
    }
    u32 w = 0, sh = 0;
    std::memcpy(&w, p, c.bytes);
    for (u32 i = 0; i < c.n; i++) { raw[i] = w >> sh & ((1u << c.bits[i]) - 1); sh += c.bits[i]; }
}
static void repack(const Channels& c, const u32 raw[4], u8* p) {
    if (wide(c)) {
        for (u32 i = 0; i < c.n; i++) if (c.bits[0] == 32) store<u32>(p + i * 4, raw[i]); else store<u16>(p + i * 2, u16(raw[i]));
        return;
    }
    u32 w = 0, sh = 0;
    for (u32 i = 0; i < c.n; i++) { w |= raw[i] << sh; sh += c.bits[i]; }
    std::memcpy(p, &w, c.bytes);
}

// ---- Render target formats ----
struct RtFormat { Channels c; u8 num; bool srgb, bgr, no_alpha, alpha_only; };
static RtFormat rt_format(u32 f) {
    auto mk = [](u32 tex, u8 num, bool srgb = false, bool bgr = false, bool x = false) { return RtFormat{channels(tex), num, srgb, bgr, x, false}; };
    static const u8 order16[] = {Unorm, Snorm, Sint, Uint, Float};
    switch (f) {
    case 0xc0: case 0xc3: return mk(1, Float, false, false, f == 0xc3);
    case 0xc1: case 0xc4: return mk(1, Sint, false, false, f == 0xc4);
    case 0xc2: case 0xc5: return mk(1, Uint, false, false, f == 0xc5);
    case 0xc6: case 0xc7: case 0xc8: case 0xc9: case 0xca: return mk(3, order16[f - 0xc6]);
    case 0xcb: return mk(4, Float); case 0xcc: return mk(4, Sint); case 0xcd: return mk(4, Uint);
    case 0xce: return mk(3, Float, false, false, true);
    case 0xcf: return mk(8, Unorm, false, true); case 0xd0: return mk(8, Unorm, true, true);
    case 0xd1: return mk(9, Unorm); case 0xd2: return mk(9, Uint);
    case 0xd5: return mk(8, Unorm); case 0xd6: return mk(8, Unorm, true); case 0xd7: return mk(8, Snorm);
    case 0xd8: return mk(8, Sint); case 0xd9: return mk(8, Uint);
    case 0xda: case 0xdb: case 0xdc: case 0xdd: case 0xde: return mk(12, order16[f - 0xda]);
    case 0xdf: return mk(9, Unorm, false, true);
    case 0xe0: return mk(0x21, Float);
    case 0xe3: return mk(15, Sint); case 0xe4: return mk(15, Uint); case 0xe5: return mk(15, Float);
    case 0xe6: case 0xfd: case 0xfe: return mk(8, Unorm, false, true, true);
    case 0xe7: return mk(8, Unorm, true, true, true);
    case 0xe8: return mk(0x15, Unorm, false, true); case 0xe9: return mk(0x14, Unorm, false, true);
    case 0xea: return mk(0x18, Unorm); case 0xeb: return mk(0x18, Snorm); case 0xec: return mk(0x18, Sint); case 0xed: return mk(0x18, Uint);
    case 0xee: case 0xef: case 0xf0: case 0xf1: case 0xf2: return mk(0x1b, order16[f - 0xee]);
    case 0xf3: return mk(0x1d, Unorm); case 0xf4: return mk(0x1d, Snorm); case 0xf5: return mk(0x1d, Sint); case 0xf6: return mk(0x1d, Uint);
    case 0xf7: { auto r = mk(0x1d, Unorm); r.alpha_only = true; return r; }
    case 0xf8: case 0xfb: case 0xfc: return mk(0x14, Unorm, false, true, true);
    case 0xf9: return mk(8, Unorm, false, false, true); case 0xfa: return mk(8, Unorm, true, false, true);
    case 0xff: return mk(15, Uint);
    }
    return {};
}
static const std::array<RtFormat, 256> rt_formats = [] { std::array<RtFormat, 256> a{}; for (u32 i = 0; i < 256; i++) a[i] = rt_format(i); return a; }();

ColorFormat color_format(u32 f) {
    const RtFormat& r = rt_formats[f & 0xff];
    ColorFormat c;
    c.bpp = r.c.bytes; c.srgb = r.srgb; c.integer = r.num == Sint || r.num == Uint;
    // 1: four 8-bit unsigned channels, RGBA; 2: BGRA; 3/4: the same without alpha.
    c.kind = r.c.bytes == 4 && r.c.bits[0] == 8 && r.num == Unorm ? (r.bgr ? 2 : 1) + (r.no_alpha ? 2 : 0) : 0;
    return c;
}
void unpack_color(u32 fmt, const u8* p, float out[4]) {
    const RtFormat& r = rt_formats[fmt & 0xff];
    u32 raw[4] = {};
    unpack(r.c, p, raw);
    bool integer = r.num == Sint || r.num == Uint;
    out[0] = out[1] = out[2] = 0;
    out[3] = integer ? std::bit_cast<float>(1u) : 1.0f;
    for (u32 i = 0; i < r.c.n; i++) out[i] = norm(raw[i], r.c.bits[i], r.num);
    if (r.bgr) std::swap(out[0], out[2]);
    if (r.srgb) for (int i = 0; i < 3; i++) out[i] = srgb_to_linear(out[i]);
    if (r.no_alpha) out[3] = integer ? std::bit_cast<float>(1u) : 1.0f;
    if (r.alpha_only) { out[3] = out[0]; out[0] = 0; }
}
void pack_color(u32 fmt, const float in[4], u8* p) {
    const RtFormat& r = rt_formats[fmt & 0xff];
    float c[4] = {in[0], in[1], in[2], in[3]};
    if (r.alpha_only) c[0] = c[3];
    if (r.srgb) for (int i = 0; i < 3; i++) c[i] = linear_to_srgb(c[i]);
    if (r.bgr) std::swap(c[0], c[2]);
    if (r.no_alpha) c[3] = r.num == Sint || r.num == Uint ? std::bit_cast<float>(1u) : 1.0f;
    u32 raw[4];
    for (u32 i = 0; i < r.c.n; i++) raw[i] = denorm(c[i], r.c.bits[i], r.num);
    repack(r.c, raw, p);
}

// ---- Compressed blocks ----
static std::atomic<u32> epoch{1};
void next_texture_epoch() { epoch++; }

static void bc1_colors(const u8* p, bool punch, f4 out[16], bool srgb_) {
    u16 c0 = load<u16>(p), c1 = load<u16>(p + 2);
    auto rgb = [](u16 c) { return f4{float(c >> 11) / 31, float(c >> 5 & 63) / 63, float(c & 31) / 31, 1}; };
    f4 c[4] = {rgb(c0), rgb(c1)};
    if (c0 > c1 || !punch) { c[2] = c[0] * (2 / 3.0f) + c[1] * (1 / 3.0f); c[3] = c[0] * (1 / 3.0f) + c[1] * (2 / 3.0f); }
    else { c[2] = (c[0] + c[1]) * 0.5f; c[3] = f4{0, 0, 0, 0}; }
    if (srgb_) for (auto& e : c) e = f4{srgb_to_linear(e[0]), srgb_to_linear(e[1]), srgb_to_linear(e[2]), e[3]};
    u32 idx = load<u32>(p + 4);
    for (int i = 0; i < 16; i++) out[i] = c[idx >> (2 * i) & 3];
}
static void bc4_values(const u8* p, bool is_signed, float out[16]) {
    float v[8];
    float a = is_signed ? std::max(-1.0f, float(s8(p[0])) / 127) : float(p[0]) / 255;
    float b = is_signed ? std::max(-1.0f, float(s8(p[1])) / 127) : float(p[1]) / 255;
    bool eight = is_signed ? s8(p[0]) > s8(p[1]) : p[0] > p[1];
    v[0] = a; v[1] = b;
    if (eight) for (int i = 1; i < 7; i++) v[i + 1] = (a * float(7 - i) + b * float(i)) / 7;
    else { for (int i = 1; i < 5; i++) v[i + 1] = (a * float(5 - i) + b * float(i)) / 5; v[6] = is_signed ? -1 : 0; v[7] = 1; }
    u64 bits = load<u64>(p) >> 16;
    for (int i = 0; i < 16; i++) out[i] = v[bits >> (3 * i) & 7];
}

// BC7: partition tables are stored as one bit (two subsets) or two bits (three subsets) per texel.
const u16 bptc_partitions[64] = {
    0xcccc, 0x8888, 0xeeee, 0xecc8, 0xc880, 0xfeec, 0xfec8, 0xec80, 0xc800, 0xffec, 0xfe80, 0xe800, 0xffe8, 0xff00, 0xfff0, 0xf000,
    0xf710, 0x008e, 0x7100, 0x08ce, 0x008c, 0x7310, 0x3100, 0x8cce, 0x088c, 0x3110, 0x6666, 0x366c, 0x17e8, 0x0ff0, 0x718e, 0x399c,
    0xaaaa, 0xf0f0, 0x5a5a, 0x33cc, 0x3c3c, 0x55aa, 0x9696, 0xa55a, 0x73ce, 0x13c8, 0x324c, 0x3bdc, 0x6996, 0xc33c, 0x9966, 0x0660,
    0x0272, 0x04e4, 0x4e40, 0x2720, 0xc936, 0x936c, 0x39c6, 0x639c, 0x9336, 0x9cc6, 0x817e, 0xe718, 0xccf0, 0x0fcc, 0x7744, 0xee22};
static const u32 bc7_p3[64] = {
    0xaa685050, 0x6a5a5040, 0x5a5a4200, 0x5450a0a8, 0xa5a50000, 0xa0a05050, 0x5555a0a0, 0x5a5a5050,
    0xaa550000, 0xaa555500, 0xaaaa5500, 0x90909090, 0x94949494, 0xa4a4a4a4, 0xa9a59450, 0x2a0a4250,
    0xa5945040, 0x0a425054, 0xa5a5a500, 0x55a0a0a0, 0xa8a85454, 0x6a6a4040, 0xa4a45000, 0x1a1a0500,
    0x0050a4a4, 0xaaa59090, 0x14696914, 0x69691400, 0xa08585a0, 0xaa821414, 0x50a4a450, 0x6a5a0200,
    0xa9a58000, 0x5090a0a8, 0xa8a09050, 0x24242424, 0x00aa5500, 0x24924924, 0x24499224, 0x50a50a50,
    0x500aa550, 0xaaaa4444, 0x66660000, 0xa5a0a5a0, 0x50a050a0, 0x69286928, 0x44aaaa44, 0x66666600,
    0xaa444444, 0x54a854a8, 0x95809580, 0x96969600, 0xa85454a8, 0x80959580, 0xaa141414, 0x96960000,
    0xaaaa1414, 0xa05050a0, 0xa0a5a5a0, 0x96000000, 0x40804080, 0xa9a8a9a8, 0xaaaaaa44, 0x2a4a5254};
const u8 bptc_anchors[64] = {
    15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 2, 8, 2, 2, 8, 8, 15, 2, 8, 2, 2, 8, 8, 2, 2,
    15, 15, 6, 8, 2, 8, 15, 15, 2, 8, 2, 2, 2, 15, 15, 6, 6, 2, 6, 8, 15, 15, 2, 2, 15, 15, 15, 15, 15, 2, 2, 15};
static const u8 bc7_a3a[64] = {
    3, 3, 15, 15, 8, 3, 15, 15, 8, 8, 6, 6, 6, 5, 3, 3, 3, 3, 8, 15, 3, 3, 6, 10, 5, 8, 8, 6, 8, 5, 15, 15,
    8, 15, 3, 5, 6, 10, 8, 15, 15, 3, 15, 5, 15, 15, 15, 15, 3, 15, 5, 5, 5, 8, 5, 10, 5, 10, 8, 13, 15, 12, 3, 3};
static const u8 bc7_a3b[64] = {
    15, 8, 8, 3, 15, 15, 3, 8, 15, 15, 15, 15, 15, 15, 15, 8, 15, 8, 15, 3, 15, 8, 15, 8, 3, 15, 6, 10, 15, 15, 10, 8,
    15, 3, 15, 10, 10, 8, 9, 10, 6, 15, 8, 15, 3, 6, 6, 8, 15, 3, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 3, 15, 15, 8};
static const u8 weights2[] = {0, 21, 43, 64}, weights3[] = {0, 9, 18, 27, 37, 46, 55, 64},
                weights4[] = {0, 4, 9, 13, 17, 21, 26, 30, 34, 38, 43, 47, 51, 55, 60, 64};
struct BitReader {
    u128 v;
    u32 get(u32 n) { u32 r = u32(v) & ((1u << n) - 1); v >>= n; return r; }
};
float srgb_byte(u32 v) { return srgb.to_linear[v & 255]; }
static void bc7_block(const u8* p, bool srgb_, f4 out[16]) {
    struct Mode { u8 subsets, part, rot, sel, color, alpha, pbits, idx, idx2; };   // pbits: 1 per endpoint, 2 shared
    static const Mode modes[8] = {{3, 4, 0, 0, 4, 0, 1, 3, 0}, {2, 6, 0, 0, 6, 0, 2, 3, 0}, {3, 6, 0, 0, 5, 0, 0, 2, 0}, {2, 6, 0, 0, 7, 0, 1, 2, 0},
                                  {1, 0, 2, 1, 5, 6, 0, 2, 3}, {1, 0, 2, 0, 7, 8, 0, 2, 2}, {1, 0, 0, 0, 7, 7, 1, 4, 0}, {2, 6, 0, 0, 5, 5, 1, 2, 0}};
    BitReader b{load<u128>(p)};
    int mode = p[0] ? std::countr_zero(p[0]) : 8;
    if (mode == 8) { for (int i = 0; i < 16; i++) out[i] = f4{0, 0, 0, 0}; return; }
    const Mode& m = modes[mode];
    b.get(u32(mode) + 1);
    u32 part = b.get(m.part), rot = b.get(m.rot), sel = b.get(m.sel);
    u32 e[6][4], n = m.subsets * 2u;
    for (int c = 0; c < 3; c++) for (u32 i = 0; i < n; i++) e[i][c] = b.get(m.color);
    for (u32 i = 0; i < n; i++) e[i][3] = m.alpha ? b.get(m.alpha) : 255;
    u32 pb[6] = {};
    if (m.pbits == 1) for (u32 i = 0; i < n; i++) pb[i] = b.get(1);
    if (m.pbits == 2) for (u32 i = 0; i < n; i += 2) pb[i] = pb[i + 1] = b.get(1);
    for (u32 i = 0; i < n; i++)
        for (int c = 0; c < 4; c++) {
            u32 bits = c < 3 ? m.color : m.alpha;
            if (!bits) continue;
            u32 v = e[i][c];
            if (m.pbits) { v = v << 1 | pb[i]; bits++; }
            v <<= 8 - bits;
            e[i][c] = v | v >> bits;
        }
    auto subset = [&](int i) { return m.subsets == 1 ? 0u : m.subsets == 2 ? u32(bptc_partitions[part] >> i & 1) : bc7_p3[part] >> (2 * i) & 3; };
    auto anchor = [&](int i) { return i == 0 || (m.subsets == 2 && i == bptc_anchors[part]) || (m.subsets == 3 && (i == bc7_a3a[part] || i == bc7_a3b[part])); };
    u8 i1[16], i2[16];
    for (int i = 0; i < 16; i++) i1[i] = u8(b.get(m.idx - u32(anchor(i))));
    if (m.idx2) for (int i = 0; i < 16; i++) i2[i] = u8(b.get(m.idx2 - u32(i == 0)));
    auto weight = [](u32 bits, u32 i) { return u32(bits == 2 ? weights2[i] : bits == 3 ? weights3[i] : weights4[i]); };
    for (int i = 0; i < 16; i++) {
        u32 s = subset(i) * 2, wc = weight(m.idx, i1[i]), wa = wc;
        if (m.idx2) { wa = weight(m.idx2, i2[i]); if (sel) std::swap(wc, wa); }
        u32 c[4];
        for (int k = 0; k < 4; k++) { u32 w = k < 3 ? wc : wa; c[k] = (e[s][k] * (64 - w) + e[s + 1][k] * w + 32) >> 6; }
        if (rot) std::swap(c[3], c[rot - 1]);
        for (int k = 0; k < 4; k++) out[i][k] = srgb_ && k < 3 ? srgb.to_linear[c[k]] : float(c[k]) / 255;
    }
}

/// Which ASTC block size a format has; zero for other formats.
static std::pair<u32, u32> astc_size(u32 f) {
    static const u8 square[] = {4, 5, 6, 0, 8, 10, 12}, wide[][2] = {{5, 4}, {6, 5}, {8, 6}, {10, 8}, {12, 10}, {8, 5}, {10, 5}, {10, 6}};
    if (f >= 0x40 && f <= 0x46) return {square[f - 0x40], square[f - 0x40]};
    if (f >= 0x50 && f <= 0x57) return {wide[f - 0x50][0], wide[f - 0x50][1]};
    return {0, 0};
}
template <int Texels, int Count> struct BlockCache {
    struct Entry { const u8* src = nullptr; u32 epoch = 0, format = 0; f4 px[Texels]; } entries[Count];
    /// The entry for a block, and whether it already holds the block's texels.
    std::pair<f4*, bool> find(const Texture& t, const u8* p) {
        Entry& b = entries[(reinterpret_cast<uintptr_t>(p) >> 3) % Count];
        u32 e = epoch.load(std::memory_order_relaxed), f = t.format | u32(t.srgb) << 8 | t.comp[0] << 9;
        bool hit = b.src == p && b.epoch == e && b.format == f;
        b.src = p; b.epoch = e; b.format = f;
        return {b.px, hit};
    }
};
static const f4* decoded_block(const Texture& t, const u8* p) {
    if (t.format >= 0x40) {
        static thread_local std::unique_ptr<BlockCache<144, 127>> cache;      // large, and rarely needed
        if (!cache) cache = std::make_unique<BlockCache<144, 127>>();
        auto [px, hit] = cache->find(t, p);
        if (!hit) astc_block(p, t.block_w, t.block_h, t.srgb, px);
        return px;
    }
    static thread_local BlockCache<16, 256> cache;
    auto [px, hit] = cache.find(t, p);
    if (hit) return px;
    bool sn = t.comp[0] == Snorm;
    float v[16];
    switch (t.format) {
    case 0x24: bc1_colors(p, true, px, t.srgb); break;
    case 0x25: { bc1_colors(p + 8, false, px, t.srgb); u64 a = load<u64>(p); for (int i = 0; i < 16; i++) px[i][3] = float(a >> (4 * i) & 15) / 15; break; }
    case 0x26: bc1_colors(p + 8, false, px, t.srgb); bc4_values(p, false, v); for (int i = 0; i < 16; i++) px[i][3] = v[i]; break;
    case 0x27: bc4_values(p, sn, v); for (int i = 0; i < 16; i++) px[i] = f4{v[i], 0, 0, 1}; break;
    case 0x28: { float g[16]; bc4_values(p, sn, v); bc4_values(p + 8, sn, g); for (int i = 0; i < 16; i++) px[i] = f4{v[i], g[i], 0, 1}; break; }
    case 0x06: etc2_block(p, Etc::Rgb, t.srgb, false, px); break;
    case 0x0a: etc2_block(p, Etc::RgbPunch, t.srgb, false, px); break;
    case 0x0b: etc2_block(p, Etc::Rgba, t.srgb, false, px); break;
    case 0x19: etc2_block(p, Etc::R11, false, sn, px); break;
    case 0x1a: etc2_block(p, Etc::Rg11, false, sn, px); break;
    case 0x10: case 0x11: bc6h_block(p, t.format == 0x10, px); break;
    case 0x17: bc7_block(p, t.srgb, px); break;
    default: std::fill_n(px, 16, f4{1, 0, 1, 1});
    }
    return px;
}

// ---- Texels ----
u8* Texture::texel_ptr(u32 level, u32 x, u32 y, u32 z) const {
    const Level& v = levels[level];
    u64 o = v.offset + v.l.x[x] + v.l.y[y];
    if (type == T3D) o += v.l.z(z); else o += z * layer_stride;
    return host + o;
}
/// Channels in storage order, before the view's swizzle.
static bool raw_channels(const Texture& t, const u8* p, u32 out[4]) {
    switch (t.format) {
    case 0x29: { u32 v = load<u32>(p); out[0] = v & 255; out[1] = std::bit_cast<u32>(float(double(v >> 8) / 0xffffff)); return true; }
    case 0x2a: case 0x2b: { u32 v = load<u32>(p); out[0] = std::bit_cast<u32>(float(double(v & 0xffffff) / 0xffffff)); out[1] = v >> 24; return true; }
    case 0x2f: out[0] = load<u32>(p); return true;
    case 0x05: case 0x30: out[0] = load<u32>(p); out[1] = p[4]; return true;
    case 0x3a: out[0] = out[1] = std::bit_cast<u32>(float(load<u16>(p)) / 65535); return true;
    case 0x20: {
        u32 v = load<u32>(p);
        float e = std::ldexp(1.0f, int(v >> 27) - 24);
        for (int i = 0; i < 3; i++) out[i] = std::bit_cast<u32>(float(v >> (9 * i) & 511) * e);
        return true;
    }
    }
    Channels c = channels(t.format);
    if (!c.n) return false;
    unpack(c, p, out);
    for (u32 i = 0; i < c.n; i++) out[i] = std::bit_cast<u32>(norm(out[i], c.bits[i], t.comp[i]));
    return true;
}
static f4 swizzled(const Texture& t, const u32 raw[4]) {
    u4 r;
    for (int i = 0; i < 4; i++) {
        u32 s = t.swizzle[i];
        r[i] = s >= 2 && s <= 5 ? raw[s - 2] : s == 6 ? 1u : s == 7 ? 0x3f800000u : 0u;
    }
    return std::bit_cast<f4>(r);
}
f4 Texture::texel(u32 level, u32 x, u32 y, u32 z) const {
    if (rgba8) {                                  // by far the most common layout
        u32 v = load<u32>(texel_ptr(level, x, y, z));
        f4 c = srgb ? f4{gpu::srgb.to_linear[v & 255], gpu::srgb.to_linear[v >> 8 & 255], gpu::srgb.to_linear[v >> 16 & 255], float(v >> 24) * (1 / 255.0f)}
                    : __builtin_convertvector((u4{v, v >> 8, v >> 16, v >> 24} & 255u), f4) * (1 / 255.0f);
        if (swizzle[0] == 2 && swizzle[1] == 3 && swizzle[2] == 4 && swizzle[3] == 5) return c;
        u32 raw[4];
        std::memcpy(raw, &c, 16);
        return swizzled(*this, raw);
    }
    u32 raw[4] = {0, 0, 0, integer ? 1u : 0x3f800000u};
    if (block_w > 1) {
        const f4* b = decoded_block(*this, texel_ptr(level, x / block_w, y / block_h, z));
        std::memcpy(raw, &b[(y % block_h) * block_w + x % block_w], 16);
    } else if (bytes8) {
        const u8* p = texel_ptr(level, x, y, z);
        for (u32 i = 0; i < bytes8; i++) raw[i] = std::bit_cast<u32>(float(p[i]) * (1 / 255.0f));
        if (srgb) for (u32 i = 0; i < bytes8; i++) raw[i] = std::bit_cast<u32>(gpu::srgb.to_linear[p[i]]);
    } else {
        raw_channels(*this, texel_ptr(level, x, y, z), raw);
        if (srgb) for (int i = 0; i < 3; i++) raw[i] = std::bit_cast<u32>(srgb_to_linear(std::bit_cast<float>(raw[i])));
    }
    return swizzled(*this, raw);
}
bool unpack_storage(const Texture& t, const u8* p, u32 out[4]) {
    out[0] = out[1] = out[2] = 0; out[3] = t.integer ? 1 : 0x3f800000;
    return raw_channels(t, p, out);
}
void pack_storage(const Texture& t, const u32 in[4], u8* p) {
    Channels c = channels(t.format);
    u32 raw[4];
    for (u32 i = 0; i < c.n; i++) raw[i] = denorm(std::bit_cast<float>(in[i]), c.bits[i], t.comp[i]);
    if (c.n) repack(c, raw, p);
}

// ---- Descriptors ----
static u32 fit_tile(u32 shift, u32 unit, u32 dim) {
    while (shift && dim <= unit << (shift - 1)) shift--;
    return shift;
}
static std::unique_ptr<Texture> decode_tic(const std::array<u32, 8>& w) {
    auto t = std::make_unique<Texture>();
    t->format = w[0] & 0x7f;
    for (int i = 0; i < 4; i++) { t->comp[i] = w[0] >> (7 + 3 * i) & 7; t->swizzle[i] = w[0] >> (19 + 3 * i) & 7; }
    u32 version = w[2] >> 21 & 7;
    t->addr = u64(w[2] & 0xff) << 32 | w[1];
    t->type = w[4] >> 23 & 15;
    t->srgb = w[4] >> 22 & 1;
    t->normalized = w[5] >> 31;
    t->width = (w[4] & 0xffff) + 1;
    t->height = (w[5] & 0xffff) + 1;
    u32 depth = (w[5] >> 16 & 0x3fff) + 1;
    t->integer = t->comp[0] == Sint || t->comp[0] == Uint;
    t->min_lod = float(w[7] >> 12 & 0xfff) / 256;
    static const u8 msx[] = {1, 2, 2, 4, 4, 2, 4, 1, 2, 2, 4, 4}, msy[] = {1, 1, 2, 2, 2, 1, 4, 1, 2, 2, 2, 2};
    u32 ms = w[7] >> 8 & 15;
    if (ms < 12) { t->sx = msx[ms]; t->sy = msy[ms]; }
    if (t->type == Texture::T1D || t->type == Texture::A1D || t->type == Texture::Buffer) t->height = 1;
    if (t->type == Texture::T3D) t->depth = depth;
    else if (t->type == Texture::A1D || t->type == Texture::A2D) t->layers = depth;
    else if (t->type == Texture::Cube) t->layers = 6;
    else if (t->type == Texture::ACube) t->layers = depth * 6;
    t->base_layer = (w[4] >> 16 & 7) | (w[2] >> 16 & 31) << 3 | (w[2] >> 29 & 7) << 8;

    static const struct { u8 fmt, bytes; } blocks[] = {{0x24, 8}, {0x25, 16}, {0x26, 16}, {0x27, 8}, {0x28, 16}, {0x17, 16}, {0x10, 16}, {0x11, 16},
                                                       {0x06, 8}, {0x0a, 8}, {0x0b, 16}, {0x19, 8}, {0x1a, 16}};
    t->bpp = channels(t->format).bytes;
    for (auto& b : blocks) if (b.fmt == t->format) { t->bpp = b.bytes; t->block_w = t->block_h = 4; }
    if (auto [bw, bh] = astc_size(t->format); bw) { t->bpp = 16; t->block_w = bw; t->block_h = bh; }
    switch (t->format) {
    case 0x29: case 0x2a: case 0x2b: case 0x2f: case 0x20: t->bpp = 4; t->integer = false; break;
    case 0x05: case 0x30: t->bpp = 8; t->integer = false; break;
    case 0x3a: t->bpp = 2; break;
    }
    if (!t->bpp) return t;
    if (Channels c = channels(t->format); c.n <= 2 && c.n == c.bytes && c.bits[0] == 8 && t->comp[0] == Unorm && (c.n == 1 || t->comp[1] == Unorm) && t->block_w == 1) t->bytes8 = c.n;
    t->rgba8 = t->format == 8 && t->comp[0] == Unorm && t->comp[3] == Unorm;

    if (version == 0) {
        t->width = (((w[3] & 0xffff) << 16) | (w[4] & 0xffff)) + 1;
        t->type = Texture::Buffer;
        if (t->width > 1u << 24) return t;
        t->levels.push_back({t->width, 1, 1, 0, Layout::pitch(t->width, 1, t->bpp, 0)});
        t->bytes = u64(t->width) * t->bpp;
        t->normalized = false;
    } else if (version == 1 || version == 2) {
        u32 pitch = (w[3] & 0xffff) << 5;
        t->levels.push_back({t->width, t->height, 1, 0, Layout::pitch(t->width, t->height, t->bpp, pitch)});
        t->bytes = u64(pitch) * t->height;
    } else {
        u32 th = w[3] >> 3 & 7, td = w[3] >> 6 & 7, tw = w[3] >> 10 & 7, count = (w[3] >> 28) + 1;
        t->base_level = w[7] & 15;
        t->max_level = std::min(w[7] >> 4 & 15, count - 1);
        t->base_level = std::min(t->base_level, t->max_level);
        u64 off = 0;
        for (u32 i = 0; i < count; i++) {
            u32 lw = std::max(t->width * t->sx >> i, 1u), lh = std::max(t->height * t->sy >> i, 1u), ld = std::max(t->depth >> i, 1u);
            u32 bw = (lw + t->block_w - 1) / t->block_w, bh = (lh + t->block_h - 1) / t->block_h;
            u32 h = fit_tile(th, 8, bh), d = fit_tile(td, 1, ld), alloc = bw;
            if (tw) { u32 a = (64u << tw) / t->bpp; if (64 / t->bpp <= bw && (8u << th) <= bh) alloc = (bw + a - 1) & ~(a - 1); }
            Layout l = Layout::block_linear(alloc, bh, t->bpp, h, d);
            u64 size = l.z(((ld + (1u << d) - 1) >> d) << d);
            t->levels.push_back({lw, lh, ld, off, std::move(l)});
            off += size;
        }
        u64 align = 512ull << (fit_tile(th, 8, (t->height * t->sy + t->block_h - 1) / t->block_h) + fit_tile(td, 1, t->depth));
        t->layer_stride = (off + align - 1) & ~(align - 1);
        t->addr += t->base_layer * t->layer_stride;
        t->bytes = t->layer_stride * (t->layers - 1) + off;
    }
    t->ok = t->bytes && t->bytes < 1ull << 31;
    return t;
}

void TextureCache::begin(const AddressSpace& as, u64 tic, u32 tic_max, u64 tsc, u32 tsc_max, bool linked) {
    as_ = &as; tic_ = tic; tic_max_ = tic_max; tsc_ = tsc; tsc_max_ = tsc_max; linked_ = linked;
    tex_.clear();
    smp_.clear();
    if (cache_.size() > 2048) cache_.clear();
}
const Texture& TextureCache::texture(u32 handle) {
    static const Texture none;
    u32 id = handle & 0xfffff;
    std::lock_guard l(lock_);
    auto [it, fresh] = tex_.try_emplace(id, &none);
    if (!fresh || id > tic_max_) return *it->second;
    Key k;
    as_->read(tic_ + id * 32ull, k.w.data(), 32);
    auto& slot = cache_[k];
    if (!slot) slot = decode_tic(k.w);
    Texture& t = *slot;
    if (!t.ok) return none;
    if (t.generation != as_->generation || !t.copy.empty()) {
        t.copy.clear();
        t.host = as_->span(t.addr, t.bytes);
        if (!t.host) { t.copy.resize(t.bytes); as_->read(t.addr, t.copy.data(), t.bytes); t.host = t.copy.data(); }
        t.generation = as_->generation;
    }
    return *(it->second = &t);
}
const Sampler& TextureCache::sampler(u32 handle) {
    u32 id = linked_ ? handle & 0xfffff : handle >> 20;
    std::lock_guard l(lock_);
    auto [it, fresh] = smp_.try_emplace(id);
    Sampler& s = it->second;
    if (!fresh || id > tsc_max_) return s;
    u32 w[8];
    as_->read(tsc_ + id * 32ull, w, 32);
    for (int i = 0; i < 3; i++) s.wrap[i] = w[0] >> (3 * i) & 7;
    s.compare = w[0] >> 9 & 1;
    s.compare_op = w[0] >> 10 & 7;
    s.mag = w[1] & 3; s.min = w[1] >> 4 & 3; s.mip = w[1] >> 6 & 3;
    s.bias = float(s32(w[1] << 7) >> 19) / 256;
    s.min_lod = float(w[2] & 0xfff) / 256;
    s.max_lod = float(w[2] >> 12 & 0xfff) / 256;
    std::memcpy(&s.border, &w[4], 16);
    return s;
}

// ---- Filtering ----
static int wrap(u32 mode, int i, int n) {      // -1 selects the border colour
    if (u32(i) < u32(n)) return i;
    switch (mode) {
    case 0: i %= n; return i < 0 ? i + n : i;
    case 1: { int p = i % (2 * n); if (p < 0) p += 2 * n; return p < n ? p : 2 * n - 1 - p; }
    case 3: case 4: return -1;
    case 5: if (i < 0) i = -1 - i; return std::min(i, n - 1);
    case 6: case 7: if (i < 0) i = -1 - i; return i < n ? i : -1;
    }
    return std::clamp(i, 0, n - 1);
}
static bool compare(u32 op, float a, float b) {
    switch (op) {
    case 0: return false; case 1: return a < b; case 2: return a == b; case 3: return a <= b;
    case 4: return a > b; case 5: return a != b; case 6: return a >= b;
    }
    return true;
}
float cube_face(float x, float y, float z, float& s, float& t) {
    float ax = std::fabs(x), ay = std::fabs(y), az = std::fabs(z), m, u, v;
    int f;
    if (ax >= ay && ax >= az) { f = x < 0; m = ax; u = x < 0 ? z : -z; v = -y; }
    else if (ay >= az) { f = 2 + (y < 0); m = ay; u = x; v = y < 0 ? -z : z; }
    else { f = 4 + (z < 0); m = az; u = z < 0 ? -x : x; v = -y; }
    if (m == 0) m = 1;
    s = u / m * 0.5f + 0.5f;
    t = v / m * 0.5f + 0.5f;
    return float(f);
}
static int ifloor(float f) { return f == f ? int(std::floor(std::clamp(f, -16777216.0f, 16777216.0f))) : 0; }

struct Coords { float x, y, z; u32 layer; };
static Coords resolve(const Texture& t, const SampleArgs& a) {
    Coords c{a.x, a.y, a.z, std::min(a.layer, t.layers - 1)};
    if (t.type == Texture::Cube || t.type == Texture::ACube) {
        u32 f = u32(cube_face(a.x, a.y, a.z, c.x, c.y));
        c.layer = std::min(a.layer * 6 + f, t.layers - 1);
        c.z = 0;
    }
    return c;
}
static f4 sample_level(const Texture& t, const Sampler& s, const SampleArgs& a, const Coords& c, u32 level, bool linear) {
    const Texture::Level& l = t.levels[level];
    int w = int(l.w), h = int(l.h), d = int(l.d);
    bool cube = t.type == Texture::Cube || t.type == Texture::ACube, vol = t.type == Texture::T3D;
    u32 wu = cube ? 2 : s.wrap[0], wv = cube ? 2 : s.wrap[1];
    float x = c.x, y = c.y, z = c.z;
    if (t.normalized) { x *= float(w); y *= float(h); z *= float(d); }
    auto get = [&](int i, int j, int k) -> f4 {
        int xi = wrap(wu, i + a.ox, w), yi = h == 1 && !vol && t.type != Texture::T2D && t.type != Texture::A2D ? 0 : wrap(wv, j + a.oy, h);
        int zi = vol ? wrap(s.wrap[2], k + a.oz, d) : int(c.layer);
        f4 v = (xi | yi | zi) < 0 ? s.border : t.texel(level, u32(xi), u32(yi), u32(zi));
        if (a.compare) { float r = compare(s.compare_op, a.dref, v[0]) ? 1.0f : 0.0f; return f4{r, r, r, 1}; }
        return v;
    };
    if (!linear) return get(ifloor(x), ifloor(y), vol ? ifloor(z) : 0);
    x -= 0.5f; y -= 0.5f;
    int xi = ifloor(x), yi = ifloor(y);
    float fx = x - float(xi), fy = y - float(yi);
    if (!(fx >= 0 && fx <= 1)) fx = 0;
    if (!(fy >= 0 && fy <= 1)) fy = 0;
    if (t.rgba8 && !t.srgb && !vol && !a.compare && h > 1 && t.swizzle[0] == 2 && t.swizzle[1] == 3 && t.swizzle[2] == 4 && t.swizzle[3] == 5) {
        // The usual case: plain RGBA textures.
        int x0 = wrap(wu, xi + a.ox, w), x1 = wrap(wu, xi + 1 + a.ox, w), y0 = wrap(wv, yi + a.oy, h), y1 = wrap(wv, yi + 1 + a.oy, h);
        if ((x0 | x1 | y0 | y1) >= 0) {
            const u8* base = t.texel_ptr(level, 0, 0, c.layer);
            const u8 *r0 = base + l.l.y[size_t(y0)], *r1 = base + l.l.y[size_t(y1)];
            u32 o0 = l.l.x[size_t(x0)], o1 = l.l.x[size_t(x1)];
            auto px = [](const u8* q) { u32 v = load<u32>(q); return __builtin_convertvector((u4{v, v >> 8, v >> 16, v >> 24} & 255u), f4); };
            f4 a0 = px(r0 + o0), a1 = px(r0 + o1), b0 = px(r1 + o0), b1 = px(r1 + o1);
            f4 top = a0 + (a1 - a0) * fx, bot = b0 + (b1 - b0) * fx;
            return (top + (bot - top) * fy) * (1 / 255.0f);
        }
    }
    auto plane = [&](int k) {
        f4 a0 = get(xi, yi, k), a1 = get(xi + 1, yi, k), top = a0 + (a1 - a0) * fx;
        if (h == 1 && fy == 0) return top;
        f4 b0 = get(xi, yi + 1, k), b1 = get(xi + 1, yi + 1, k), bot = b0 + (b1 - b0) * fx;
        return top + (bot - top) * fy;
    };
    if (!vol) return plane(0);
    z -= 0.5f;
    int zi = ifloor(z);
    float fz = z - float(zi);
    f4 p = plane(zi), q = plane(zi + 1);
    return p + (q - p) * fz;
}
f4 sample(const Texture& t, const Sampler& s, const SampleArgs& a) {
    if (!t.ok) return f4{0, 0, 0, 1};
    Coords c = resolve(t, a);
    float lod = std::max(std::clamp(a.lod, s.min_lod, std::max(s.min_lod, s.max_lod)), t.min_lod);
    bool magnify = lod <= 0;
    bool linear = (magnify ? s.mag : s.min) == 2 && !t.integer;
    lod += float(t.base_level);
    if (s.mip < 2 || t.max_level == t.base_level) return sample_level(t, s, a, c, t.base_level, linear);
    lod = std::clamp(lod, float(t.base_level), float(t.max_level));
    if (s.mip == 2 || t.integer) return sample_level(t, s, a, c, std::min(u32(lod + 0.5f), t.max_level), linear);
    u32 l0 = u32(lod);
    float f = lod - float(l0);
    f4 v = sample_level(t, s, a, c, l0, linear);
    if (f == 0 || l0 >= t.max_level) return v;
    return v + (sample_level(t, s, a, c, l0 + 1, linear) - v) * f;
}
f4 gather(const Texture& t, const Sampler& s, const SampleArgs& a, u32 comp) {
    if (!t.ok) return f4{};
    Coords c = resolve(t, a);
    const Texture::Level& l = t.levels[t.base_level];
    bool cube = t.type == Texture::Cube || t.type == Texture::ACube;
    float x = c.x, y = c.y;
    if (t.normalized) { x *= float(l.w); y *= float(l.h); }
    int xi = ifloor(x - 0.5f) + a.ox, yi = ifloor(y - 0.5f) + a.oy;
    static const int dx[] = {0, 1, 1, 0}, dy[] = {1, 1, 0, 0};
    f4 r;
    for (int i = 0; i < 4; i++) {
        int u = wrap(cube ? 2 : s.wrap[0], xi + dx[i], int(l.w)), v = wrap(cube ? 2 : s.wrap[1], yi + dy[i], int(l.h));
        f4 e = (u | v) < 0 ? s.border : t.texel(t.base_level, u32(u), u32(v), c.layer);
        r[i] = a.compare ? (compare(s.compare_op, a.dref, e[0]) ? 1.0f : 0.0f) : e[comp];
    }
    return r;
}
f4 fetch(const Texture& t, int x, int y, int z, u32 layer, int level, u32 ms) {
    if (!t.ok) return f4{};
    level += int(t.base_level);
    if (level < 0 || level > int(t.max_level)) return f4{};
    const Texture::Level& l = t.levels[size_t(level)];
    if (t.sx * t.sy > 1) {
        static const u8 x8[] = {0, 1, 0, 1, 2, 3, 2, 3}, y8[] = {0, 0, 1, 1, 0, 0, 1, 1};
        x = x * int(t.sx) + x8[ms & 7] % int(t.sx); y = y * int(t.sy) + y8[ms & 7] % int(t.sy);
    }
    if (t.type == Texture::T1D || t.type == Texture::A1D || t.type == Texture::Buffer) y = 0;
    if (u32(x) >= l.w || u32(y) >= l.h) return f4{};
    if (t.type == Texture::T3D) { if (u32(z) >= l.d) return f4{}; }
    else if (layer >= t.layers) return f4{};
    return t.texel(u32(level), u32(x), u32(y), t.type == Texture::T3D ? u32(z) : layer);
}
} // namespace gpu
