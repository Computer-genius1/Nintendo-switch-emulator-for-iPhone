#include "shader.h"
#include <algorithm>
#include <bit>
#include <cmath>
#if defined(__x86_64__)
#include <xmmintrin.h>
#endif

namespace gpu {
FlushDenormals::FlushDenormals() {
#if defined(__x86_64__)
    old = _mm_getcsr(); _mm_setcsr(u32(old) | 0x8040);
#elif defined(__aarch64__)
    asm volatile("mrs %0, fpcr" : "=r"(old)); asm volatile("msr fpcr, %0" :: "r"(old | 1u << 24));
#endif
}
FlushDenormals::~FlushDenormals() {
#if defined(__x86_64__)
    _mm_setcsr(u32(old));
#elif defined(__aarch64__)
    asm volatile("msr fpcr, %0" :: "r"(old));
#endif
}

#define LANES _Pragma("clang loop vectorize(assume_safety) interleave(enable)") for (int i = 0; i < kLanes; i++)
static inline float F(u32 v) { return std::bit_cast<float>(v); }
static inline u32 U(float v) { return std::bit_cast<u32>(v); }
static inline float fma1(float a, float b, float c) {
#if defined(__FP_FAST_FMAF) || defined(__aarch64__)
    return __builtin_fmaf(a, b, c);
#else
    return a * b + c;
#endif
}

static void expand(u64 m, u32* k) {
    static const auto table = [] {
        std::array<std::array<u32, 4>, 16> t{};
        for (u32 i = 0; i < 16; i++) for (u32 j = 0; j < 4; j++) t[i][j] = i >> j & 1 ? ~0u : 0;
        return t;
    }();
    for (int i = 0; i < 16; i++) std::memcpy(k + i * 4, table[m >> (4 * i) & 15].data(), 16);
}
static u64 pack(const u8* b) {
    u64 m = 0;
    for (int i = 0; i < 8; i++) { u64 v; std::memcpy(&v, b + i * 8, 8); m |= (v * 0x0102040810204080ull >> 56) << (8 * i); }
    return m;
}
template <class Fn> static inline u64 mask_of(Fn f) {
    alignas(64) u8 b[kLanes];
    LANES b[i] = f(i) ? 1 : 0;
    return pack(b);
}
template <class Fn> static inline void write(Exec& e, u32 d, u64 m, Fn f) {
    u32* o = e.r[d >= 255 ? 256 : d];
    if (!(e.used & ~m)) { LANES o[i] = f(i); return; }
    alignas(64) u32 t[kLanes], k[kLanes];
    LANES t[i] = f(i);
    expand(m, k);
    LANES o[i] = (t[i] & k[i]) | (o[i] & ~k[i]);
}
static inline void write_pred(Exec& e, u32 p, u64 m, u64 v) { if (p != 7) e.p[p] = (e.p[p] & ~m) | (v & m); }
static inline void set_flag(u64& f, u64 m, u64 v) { f = (f & ~m) | (v & m); }
static u32 cbuf(const Exec& e, u32 cb, u32 off) {
    if (cb >= 18) return 0;
    const CbView& v = e.env->cb[cb];
    u32 x = 0;
    if (off + 4 <= v.size) std::memcpy(&x, v.p + off, 4);
    return x;
}
using Tmp = u32[kLanes];
/// Source operand B or C, `hi` selecting the upper word of a 64-bit pair.
static const u32* src(Exec& e, const Insn& in, Insn::Kind k, u32 reg, u32* tmp, bool hi = false, bool dbl = false) {
    if (k == Insn::Reg) return e.r[reg >= 255 ? 255 : reg + hi];
    u32 v = k == Insn::Cbuf ? cbuf(e, in.cb, in.cbo + (hi ? 4 : 0)) : dbl ? (hi ? in.imm : 0) : hi ? u32(s32(in.imm) >> 31) : in.imm;
    LANES tmp[i] = v;
    return tmp;
}
#define SRC_A const u32* a = e.r[in.a]
#define SRC_B alignas(64) Tmp tb; const u32* b = src(e, in, in.bk, in.b, tb)
#define SRC_C alignas(64) Tmp tc; const u32* c = src(e, in, in.ck, in.c, tc)
#define MODS u32 aa = in.and_a, xa = in.xor_a, ab = in.and_b, xb = in.xor_b; (void)aa; (void)xa; (void)ab; (void)xb
#define OP(name) static void name(Exec& e, const Insn& in, u64 m)

static u64 pred_src(const Exec& e, u32 p, bool neg) { return neg ? ~e.p[p] : e.p[p]; }
static u64 bool_op(u32 op, u64 a, u64 b) { return op == 0 ? a & b : op == 1 ? a | b : a ^ b; }
static inline float saturate(float v) { return v > 0 ? (v < 1 ? v : 1.0f) : 0.0f; }

// ---- 32-bit float ----
OP(fadd) {
    SRC_A; SRC_B; MODS;
    if (in.f & 1) write(e, in.d, m, [=](int i) { return U(saturate(F((a[i] & aa) ^ xa) + F((b[i] & ab) ^ xb))); });
    else write(e, in.d, m, [=](int i) { return U(F((a[i] & aa) ^ xa) + F((b[i] & ab) ^ xb)); });
}
OP(fmul) {
    SRC_A; SRC_B; MODS;
    static const float scale[] = {1, 0.5f, 0.25f, 0.125f, 8, 4, 2, 1};
    float s = scale[in.f >> 4 & 7];
    bool sat = in.f & 1, dnz = in.f & 2;
    if (!dnz && s == 1 && !sat) write(e, in.d, m, [=](int i) { return U(F(a[i] ^ xa) * F(b[i])); });
    else write(e, in.d, m, [=](int i) {
        float x = F(a[i] ^ xa), y = F(b[i]), r = x * y * s;
        if (dnz) r = ((x == 0) | (y == 0)) ? 0.0f : r;
        return U(sat ? saturate(r) : r);
    });
}
OP(ffma) {
    SRC_A; SRC_B; SRC_C; MODS;
    u32 xc = in.xor_c;
    bool sat = in.f & 1, dnz = in.f & 2;
    if (!dnz && !sat) write(e, in.d, m, [=](int i) { return U(fma1(F(a[i] ^ xa), F(b[i]), F(c[i] ^ xc))); });
    else write(e, in.d, m, [=](int i) {
        float x = F(a[i] ^ xa), y = F(b[i]), z = F(c[i] ^ xc), r = fma1(x, y, z);
        if (dnz) r = ((x == 0) | (y == 0)) ? z : r;
        return U(sat ? saturate(r) : r);
    });
}
static inline float fmin2(float a, float b) { return a != a ? b : b != b ? a : a < b ? a : b; }
static inline float fmax2(float a, float b) { return a != a ? b : b != b ? a : a > b ? a : b; }
OP(fmnmx) {
    SRC_A; SRC_B; MODS;
    alignas(64) Tmp k;
    expand(pred_src(e, in.f & 7, in.f >> 3 & 1), k);
    const u32* pk = k;
    write(e, in.d, m, [=](int i) {
        float x = F((a[i] & aa) ^ xa), y = F((b[i] & ab) ^ xb);
        return (U(fmin2(x, y)) & pk[i]) | (U(fmax2(x, y)) & ~pk[i]);
    });
}
static u64 fcompare(u32 cond, const u32* a, const u32* b, u32 aa, u32 xa, u32 ab, u32 xb) {
    if (cond == 15) return ~0ull;
    u64 r = 0;
    if (cond & 1) r |= mask_of([=](int i) { return F((a[i] & aa) ^ xa) < F((b[i] & ab) ^ xb); });
    if (cond & 2) r |= mask_of([=](int i) { return F((a[i] & aa) ^ xa) == F((b[i] & ab) ^ xb); });
    if (cond & 4) r |= mask_of([=](int i) { return F((a[i] & aa) ^ xa) > F((b[i] & ab) ^ xb); });
    if (cond & 8) r |= mask_of([=](int i) { float x = F(a[i]), y = F(b[i]); return (x != x) | (y != y); });
    return r;
}
static void set_result(Exec& e, const Insn& in, u64 m, u64 r, bool as_float) {
    alignas(64) Tmp k;
    expand(r, k);
    u32 v = as_float ? 0x3f800000 : ~0u;
    const u32* pk = k;
    write(e, in.d, m, [=](int i) { return pk[i] & v; });
}
OP(fset) {
    SRC_A; SRC_B; MODS;
    u64 r = bool_op(in.bits(0x2d, 2), fcompare(in.bits(0x30, 4), a, b, aa, xa, ab, xb), pred_src(e, in.bits(0x27, 3), in.bits(0x2a, 1)));
    set_result(e, in, m, r, in.bits(0x34, 1));
}
static void setp(Exec& e, const Insn& in, u64 m, u64 cmp) {
    u64 q = pred_src(e, in.bits(0x27, 3), in.bits(0x2a, 1));
    u32 op = in.bits(0x2d, 2);
    u64 r0 = bool_op(op, cmp, q), r1 = bool_op(op, ~cmp, q);
    write_pred(e, in.bits(3, 3), m, r0);
    write_pred(e, in.bits(0, 3), m, r1);
}
OP(fsetp) { SRC_A; SRC_B; MODS; setp(e, in, m, fcompare(in.bits(0x30, 4), a, b, aa, xa, ab, xb)); }
OP(fcmp) {
    SRC_A; SRC_B; SRC_C;
    static const u32 zero[kLanes] = {};
    alignas(64) Tmp k;
    expand(fcompare(in.bits(0x30, 4), c, zero, ~0u, 0, ~0u, 0), k);
    const u32* pk = k;
    write(e, in.d, m, [=](int i) { return (a[i] & pk[i]) | (b[i] & ~pk[i]); });
}
static inline float sin_quadrant(float x, int add) {
    float q = x * 0.636619772f + 12582912.0f;
    int n = int(std::bit_cast<u32>(q) & 3) + add;
    q -= 12582912.0f;
    float r = ((x - q * 1.5703125f) - q * 4.837512969970703e-4f) - q * 7.549789948768648e-8f, z = r * r;
    float s = r + r * z * (-1.6666654611e-1f + z * (8.3321608736e-3f + z * -1.9515295891e-4f));
    float c = 1 - 0.5f * z + z * z * (4.166664568298827e-2f + z * (-1.388731625493765e-3f + z * 2.443315711809948e-5f));
    float v = n & 1 ? c : s;
    return n & 2 ? -v : v;
}
static inline float exp2_1(float x) {
    float y = x < -127.0f ? -127.0f : x > 128.0f ? 128.0f : x;
    float t = y + 12582912.0f;
    s32 n = s32(std::bit_cast<u32>(t)) - 0x4b400000;
    float f = y - (t - 12582912.0f);
    float p = 1 + f * (0.693147181f + f * (0.240226507f + f * (0.0555041087f + f * (0.00961812911f + f * (0.00133335581f + f * (1.54035304e-4f + f * 1.52527338e-5f))))));
    float r = p * std::bit_cast<float>((n / 2 + 127) << 23) * std::bit_cast<float>((n - n / 2 + 127) << 23);
    return x != x ? x : x >= 128.0f ? INFINITY : r;
}
static inline float log2_1(float x) {
    u32 b = std::bit_cast<u32>(x);
    s32 e = s32(b - 0x3f3504f3) >> 23;
    float m = std::bit_cast<float>(b - (u32(e) << 23)), t = (m - 1) / (m + 1), z = t * t;
    float r = float(e) + t * (2.885390082f + z * (0.961796694f + z * (0.577078016f + z * (0.412198583f + z * 0.320598898f))));
    return x == 0 ? -INFINITY : !(x > 0) ? NAN : x == INFINITY ? x : r;
}
OP(mufu) {
    SRC_A; MODS;
    auto run = [&](auto f) {
        if (in.f & 1) write(e, in.d, m, [=](int i) { return U(saturate(f(F((a[i] & aa) ^ xa)))); });
        else write(e, in.d, m, [=](int i) { return U(f(F((a[i] & aa) ^ xa))); });
    };
    switch (in.bits(0x14, 4)) {
    case 0: run([](float x) { return sin_quadrant(x, 1); }); break;
    case 1: run([](float x) { return sin_quadrant(x, 0); }); break;
    case 2: run(exp2_1); break;
    case 3: run(log2_1); break;
    case 4: run([](float x) { return 1.0f / x; }); break;
    case 5: run([](float x) { return 1.0f / __builtin_sqrtf(x); }); break;
    case 8: run([](float x) { return __builtin_sqrtf(x); }); break;
    // Approximations of the upper half of a double; programs refine them.
    case 6: write(e, in.d, m, [=](int i) { return u32(std::bit_cast<u64>(1.0 / std::bit_cast<double>(u64((a[i] & aa) ^ xa) << 32)) >> 32); }); break;
    case 7: write(e, in.d, m, [=](int i) { return u32(std::bit_cast<u64>(1.0 / std::sqrt(std::bit_cast<double>(u64((a[i] & aa) ^ xa) << 32))) >> 32); }); break;
    default: write(e, in.d, m, [](int) { return 0u; });
    }
}
OP(rro) { SRC_B; MODS; write(e, in.d, m, [=](int i) { return (b[i] & ab) ^ xb; }); }
OP(fswzadd) {
    SRC_A; SRC_B;
    u32 ops = in.bits(0x1c, 8);
    write(e, in.d, m, [=](int i) {
        float x = F(a[i]), y = F(b[i]);
        switch (ops >> (2 * (i & 3)) & 3) { case 0: return U(x + y); case 1: return U(x - y); case 2: return U(y - x); }
        return U(y);
    });
}

// ---- 64-bit float ----
static inline double D(u32 lo, u32 hi) { return std::bit_cast<double>(u64(hi) << 32 | lo); }
template <class Fn> static void write_d(Exec& e, u32 d, u64 m, Fn f) {
    alignas(64) u64 t[kLanes];
    for (int i = 0; i < kLanes; i++) t[i] = std::bit_cast<u64>(f(i));
    write(e, d, m, [&](int i) { return u32(t[i]); });
    write(e, d >= 254 ? 255 : d + 1, m, [&](int i) { return u32(t[i] >> 32); });
}
#define DSRC_A const u32 *a = e.r[in.a], *a1 = e.r[in.a >= 254 ? 255 : in.a + 1]
#define DSRC_B alignas(64) Tmp tb, tb1; const u32 *b = src(e, in, in.bk, in.b, tb, false, true), *b1 = src(e, in, in.bk, in.b, tb1, true, true)
#define DSRC_C alignas(64) Tmp tc, tc1; const u32 *c = src(e, in, in.ck, in.c, tc, false, true), *c1 = src(e, in, in.ck, in.c, tc1, true, true)
OP(dadd) { DSRC_A; DSRC_B; MODS; write_d(e, in.d, m, [=](int i) { return D(a[i], (a1[i] & aa) ^ xa) + D(b[i], (b1[i] & ab) ^ xb); }); }
OP(dmul) { DSRC_A; DSRC_B; MODS; write_d(e, in.d, m, [=](int i) { return D(a[i], a1[i] ^ xa) * D(b[i], b1[i]); }); }
OP(dfma) { DSRC_A; DSRC_B; DSRC_C; MODS; u32 xc = in.xor_c; write_d(e, in.d, m, [=](int i) { return std::fma(D(a[i], a1[i] ^ xa), D(b[i], b1[i]), D(c[i], c1[i] ^ xc)); }); }
OP(dmnmx) {
    DSRC_A; DSRC_B; MODS;
    u64 k = pred_src(e, in.bits(0x27, 3), in.bits(0x2a, 1));
    write_d(e, in.d, m, [=](int i) { double x = D(a[i], (a1[i] & aa) ^ xa), y = D(b[i], (b1[i] & ab) ^ xb); return k >> i & 1 ? std::fmin(x, y) : std::fmax(x, y); });
}
static u64 dcompare(Exec& e, const Insn& in) {
    DSRC_A; DSRC_B; MODS;
    u32 cond = in.bits(0x30, 4);
    u64 r = 0;
    for (int i = 0; i < kLanes; i++) {
        double x = D(a[i], (a1[i] & aa) ^ xa), y = D(b[i], (b1[i] & ab) ^ xb);
        r |= u64(cond >> (x < y ? 0 : x == y ? 1 : x > y ? 2 : 3) & 1) << i;
    }
    return r;
}
OP(dset) { set_result(e, in, m, bool_op(in.bits(0x2d, 2), dcompare(e, in), pred_src(e, in.bits(0x27, 3), in.bits(0x2a, 1))), in.bits(0x34, 1)); }
OP(dsetp) { setp(e, in, m, dcompare(e, in)); }

// ---- Integer ----
static void result_flags(Exec& e, const Insn& in, u64 m) {
    const u32* r = e.r[in.d >= 255 ? 256 : in.d];
    set_flag(e.zf, m, mask_of([=](int i) { return r[i] == 0; }));
    set_flag(e.sf, m, mask_of([=](int i) { return s32(r[i]) < 0; }));
}
// f: bit 0 CC, 1 X, 2 SAT, 3 both operands negated ("plus one")
OP(iadd) {
    SRC_A; SRC_B; MODS;
    if (!(in.f & 7)) {
        u32 k = in.f >> 3 & 3;
        write(e, in.d, m, [=](int i) { return (a[i] ^ xa) + (b[i] ^ xb) + k; });
        return;
    }
    alignas(64) Tmp k;
    if (in.f & 2) { expand(e.cf, k); LANES k[i] &= 1; }
    else { u32 v = in.f >> 3 & 3; LANES k[i] = v; }
    const u32* pk = k;
    alignas(64) Tmp x, y;
    LANES { x[i] = a[i] ^ xa; y[i] = b[i] ^ xb; }
    const u32 *px = x, *py = y;
    if (in.f & 1) {
        set_flag(e.cf, m, mask_of([=](int i) { return u64(px[i]) + py[i] + pk[i] > 0xffffffffull; }));
        set_flag(e.of, m, mask_of([=](int i) { s64 v = s64(s32(px[i])) + s32(py[i]) + pk[i]; return v != s32(v); }));
    }
    if (in.f & 4) write(e, in.d, m, [=](int i) { return u32(std::clamp<s64>(s64(s32(px[i])) + s32(py[i]) + pk[i], INT32_MIN, INT32_MAX)); });
    else write(e, in.d, m, [=](int i) { return px[i] + py[i] + pk[i]; });
    if (in.f & 1) result_flags(e, in, m);
}
OP(iscadd) {
    SRC_A; SRC_B; MODS;
    u32 sh = in.bits(0x27, 5), k = in.f >> 3 & 3;
    write(e, in.d, m, [=](int i) { return ((a[i] << sh) ^ xa) + (b[i] ^ xb) + k; });
    if (in.f & 1) result_flags(e, in, m);
}
OP(imul) {       // f: 0 high, 1 signed A, 2 signed B
    SRC_A; SRC_B;
    if (!(in.f & 1)) { write(e, in.d, m, [=](int i) { return a[i] * b[i]; }); return; }
    bool sa = in.f & 2, sb = in.f & 4;
    write(e, in.d, m, [=](int i) {
        s64 x = sa ? s64(s32(a[i])) : s64(a[i]), y = sb ? s64(s32(b[i])) : s64(b[i]);
        return u32(u64(x) * u64(y) >> 32);
    });
}
OP(imad) {       // f: 0 high, 1 signed A, 2 signed B, 3 negate product, 4 negate C
    SRC_A; SRC_B; SRC_C;
    bool hi = in.f & 1, sa = in.f & 2, sb = in.f & 4, np = in.f & 8, nc = in.f & 16;
    write(e, in.d, m, [=](int i) {
        s64 x = sa ? s64(s32(a[i])) : s64(a[i]), y = sb ? s64(s32(b[i])) : s64(b[i]);
        u64 p = u64(x) * u64(y);
        if (np) p = 0 - p;
        u32 r = hi ? u32(p >> 32) : u32(p);
        return nc ? r - c[i] : r + c[i];
    });
}
OP(xmad) {       // f: 0-2 mode, 3 PSL, 4 MRG, 5 signed A, 6 signed B, 7 high A, 8 high B, 9 X, 10 CC
    SRC_A; SRC_B; SRC_C;
    u32 f = in.f, mode = f & 7;
    alignas(64) Tmp k;
    if (f & 512) { expand(e.cf, k); LANES k[i] &= 1; } else LANES k[i] = 0;
    const u32* pk = k;
    alignas(64) Tmp p, q;
    LANES {
        u32 x = f & 128 ? a[i] >> 16 : a[i] & 0xffff, y = f & 256 ? b[i] >> 16 : b[i] & 0xffff;
        if (f & 32) x = u32(s32(x << 16) >> 16);
        if (f & 64) y = u32(s32(y << 16) >> 16);
        u32 r = x * y;
        p[i] = f & 8 ? r << 16 : r;
        u32 z = c[i];
        q[i] = mode == 1 ? z & 0xffff : mode == 2 ? z >> 16 : mode == 4 ? z + (b[i] << 16) : z;
        if (mode == 3) q[i] = z + (x >> 31 ? 0xffff0000u : 0) + (y >> 31 ? 0xffff0000u : 0);
    }
    const u32 *pp = p, *pq = q;
    if (f & 1024) set_flag(e.cf, m, mask_of([=](int i) { return u64(pp[i]) + pq[i] + pk[i] > 0xffffffffull; }));
    bool mrg = f & 16;
    write(e, in.d, m, [=](int i) { u32 r = pp[i] + pq[i] + pk[i]; return mrg ? (r & 0xffff) | b[i] << 16 : r; });
    if (f & 1024) result_flags(e, in, m);
}
OP(imnmx) {
    SRC_A; SRC_B;
    alignas(64) Tmp k;
    expand(pred_src(e, in.bits(0x27, 3), in.bits(0x2a, 1)), k);
    const u32* pk = k;
    if (in.bits(0x30, 1)) write(e, in.d, m, [=](int i) { s32 x = s32(a[i]), y = s32(b[i]); return (u32(x < y ? x : y) & pk[i]) | (u32(x > y ? x : y) & ~pk[i]); });
    else write(e, in.d, m, [=](int i) { u32 x = a[i], y = b[i]; return ((x < y ? x : y) & pk[i]) | ((x > y ? x : y) & ~pk[i]); });
}
static u64 icompare(Exec& e, u32 cond, const u32* a, const u32* b, bool sgn, bool ext) {
    if (cond == 7) return ~0ull;
    if (cond == 0) return 0;
    u32 fl = sgn ? 0x80000000u : 0;
    u64 lt, eq;
    eq = mask_of([=](int i) { return a[i] == b[i]; });
    if (ext) {       // upper half of a 64-bit compare, continuing from flags of the lower half
        u64 below = mask_of([=](int i) { return (a[i] ^ fl) < (b[i] ^ fl); });
        lt = below | (eq & ~e.cf);
        eq &= e.zf;
        lt &= ~eq;
    } else lt = cond & 5 ? mask_of([=](int i) { return (a[i] ^ fl) < (b[i] ^ fl); }) : 0;
    return (cond & 1 ? lt : 0) | (cond & 2 ? eq : 0) | (cond & 4 ? ~(lt | eq) : 0);
}
OP(iset) {
    SRC_A; SRC_B;
    u64 r = bool_op(in.bits(0x2d, 2), icompare(e, in.bits(0x31, 3), a, b, in.bits(0x30, 1), in.bits(0x2b, 1)), pred_src(e, in.bits(0x27, 3), in.bits(0x2a, 1)));
    set_result(e, in, m, r, in.bits(0x2c, 1));
}
OP(isetp) { SRC_A; SRC_B; setp(e, in, m, icompare(e, in.bits(0x31, 3), a, b, in.bits(0x30, 1), in.bits(0x2b, 1))); }
OP(icmp) {
    SRC_A; SRC_B; SRC_C;
    static const u32 zero[kLanes] = {};
    alignas(64) Tmp k;
    expand(icompare(e, in.bits(0x31, 3), c, zero, in.bits(0x30, 1), false), k);
    const u32* pk = k;
    write(e, in.d, m, [=](int i) { return (a[i] & pk[i]) | (b[i] & ~pk[i]); });
}
OP(lop) {       // f: 0-1 op, 2 CC, 3-4 predicate mode, 5-7 predicate
    SRC_A; SRC_B; MODS;
    switch (in.f & 3) {
    case 0: write(e, in.d, m, [=](int i) { return (a[i] ^ xa) & (b[i] ^ xb); }); break;
    case 1: write(e, in.d, m, [=](int i) { return (a[i] ^ xa) | (b[i] ^ xb); }); break;
    case 2: write(e, in.d, m, [=](int i) { return a[i] ^ xa ^ b[i] ^ xb; }); break;
    case 3: write(e, in.d, m, [=](int i) { return b[i] ^ xb; }); break;
    }
    u32 p = in.f >> 5 & 7, mode = in.f >> 3 & 3;
    if (p != 7) {
        const u32* r = e.r[in.d >= 255 ? 256 : in.d];
        u64 z = mask_of([=](int i) { return r[i] == 0; });
        write_pred(e, p, m, mode == 0 ? 0 : mode == 1 ? ~0ull : mode == 2 ? z : ~z);
    }
    if (in.f & 4) result_flags(e, in, m);
}
OP(shl) {
    SRC_A; SRC_B;
    if (in.bits(0x27, 1)) write(e, in.d, m, [=](int i) { return a[i] << (b[i] & 31); });
    else write(e, in.d, m, [=](int i) { return b[i] > 31 ? 0 : a[i] << (b[i] & 31); });
}
OP(shr) {
    SRC_A; SRC_B;
    bool w = in.bits(0x27, 1);
    if (in.bits(0x30, 1)) write(e, in.d, m, [=](int i) { u32 s = w ? b[i] & 31 : b[i] > 31 ? 31 : b[i]; return u32(s32(a[i]) >> s); });
    else write(e, in.d, m, [=](int i) { return !w && b[i] > 31 ? 0 : a[i] >> (b[i] & 31); });
}
// Funnel shifts work on the pair {c:a}. f: 0 left, 1 high half, 2 wrap, 3 signed, 4 64-bit type
OP(shf) {
    SRC_A; SRC_B; const u32* c = e.r[in.c];
    u32 f = in.f;
    write(e, in.d, m, [=](int i) {
        u64 v = u64(c[i]) << 32 | a[i];
        u32 lim = f & 16 ? 64 : 32, s = f & 4 ? b[i] & (lim - 1) : std::min(b[i], lim);
        if (f & 1) { u64 r = s >= 64 ? 0 : v << s; return u32(r >> 32); }
        u64 r = f & 8 ? u64(s64(v) >> std::min(s, 63u)) : s >= 64 ? 0 : v >> s;
        return f & 2 ? u32(r >> 32) : u32(r);
    });
}
OP(popc) { SRC_B; MODS; write(e, in.d, m, [=](int i) { return u32(std::popcount(b[i] ^ xb)); }); }
OP(flo) {
    SRC_B; MODS;
    bool sgn = in.bits(0x30, 1), sh = in.bits(0x29, 1);
    write(e, in.d, m, [=](int i) {
        u32 v = b[i] ^ xb;
        if (sgn && s32(v) < 0) v = ~v;
        if (!v) return ~0u;
        u32 n = 31 - u32(std::countl_zero(v));
        return sh ? 31 - n : n;
    });
}
static inline u32 reverse(u32 v) { return __builtin_bitreverse32(v); }
OP(bfe) {
    SRC_A; SRC_B;
    bool sgn = in.bits(0x30, 1), rev = in.bits(0x28, 1);
    write(e, in.d, m, [=](int i) {
        u32 v = rev ? reverse(a[i]) : a[i], p = b[i] & 255, n = b[i] >> 8 & 255;
        if (!n) return 0u;
        if (p > 31) return sgn ? u32(s32(v) >> 31) : 0u;
        u32 r = v >> p;
        if (n >= 32 - p) return sgn ? u32(s32(v) >> p) : r;
        return sgn ? u32(s32(r << (32 - n)) >> (32 - n)) : r & ((1u << n) - 1);
    });
}
OP(bfi) {
    SRC_A; SRC_B; SRC_C;
    write(e, in.d, m, [=](int i) {
        u32 p = b[i] & 255, n = std::min(b[i] >> 8 & 255, 32u);
        if (p > 31 || !n) return c[i];
        u32 k = (n == 32 ? ~0u : (1u << n) - 1) << p;
        return (a[i] << p & k) | (c[i] & ~k);
    });
}
OP(mov) { SRC_B; write(e, in.d, m, [=](int i) { return b[i]; }); }
OP(sel) {
    SRC_A; SRC_B;
    alignas(64) Tmp k;
    expand(pred_src(e, in.bits(0x27, 3), in.bits(0x2a, 1)), k);
    const u32* pk = k;
    write(e, in.d, m, [=](int i) { return (a[i] & pk[i]) | (b[i] & ~pk[i]); });
}
static u64 pset_value(Exec& e, const Insn& in, u64& other) {
    u64 a = pred_src(e, in.bits(0x0c, 3), in.bits(0x0f, 1)), b = pred_src(e, in.bits(0x1d, 3), in.bits(0x20, 1));
    u64 c = pred_src(e, in.bits(0x27, 3), in.bits(0x2a, 1));
    u64 x = bool_op(in.bits(0x18, 2), a, b);
    other = bool_op(in.bits(0x2d, 2), ~x, c);
    return bool_op(in.bits(0x2d, 2), x, c);
}
OP(pset) { u64 o; u64 r = pset_value(e, in, o); set_result(e, in, m, r, in.bits(0x2c, 1)); }
OP(psetp) { u64 o; u64 r = pset_value(e, in, o); write_pred(e, in.bits(3, 3), m, r); write_pred(e, in.bits(0, 3), m, o); }

// ---- Conversions ----
template <class T> static T clamp_to(double v) {
    if (!(v == v)) return 0;
    constexpr double lo = double(std::numeric_limits<T>::min()), hi = double(std::numeric_limits<T>::max());
    if (v <= lo) return std::numeric_limits<T>::min();
    if (v >= hi) return std::numeric_limits<T>::max();
    return T(v);
}
static double round_mode(double v, u32 mode) {
    switch (mode) { case 0: return std::nearbyint(v); case 1: return std::floor(v); case 2: return std::ceil(v); }
    return std::trunc(v);
}
OP(f2f) {
    u32 ds = in.bits(8, 2), ss = in.bits(10, 2), rnd = in.bits(0x27, 2);
    bool integral = in.bits(0x2a, 1), sat = in.bits(0x32, 1), h1 = in.bits(0x29, 1);
    MODS;
    if (ds == 2 && ss == 2) {
        SRC_B;
        auto run = [&](auto f) {
            write(e, in.d, m, [=](int i) { float v = f(F((b[i] & ab) ^ xb)); return U(sat ? saturate(v) : v); });
        };
        if (!integral) run([](float v) { return v; });
        else if (rnd == 0) run([](float v) { return __builtin_rintf(v); });
        else if (rnd == 1) run([](float v) { return __builtin_floorf(v); });
        else if (rnd == 2) run([](float v) { return __builtin_ceilf(v); });
        else run([](float v) { return __builtin_truncf(v); });
        return;
    }
    alignas(64) Tmp tb, tb1;
    const u32 *b = src(e, in, in.bk, in.b, tb, false, ss == 3), *b1 = src(e, in, in.bk, in.b, tb1, true, ss == 3);
    double v[kLanes];
    for (int i = 0; i < kLanes; i++) {
        double x = ss == 3 ? D(b[i], (b1[i] & ab) ^ xb) : ss == 1 ? double(half_to_float(u16(h1 ? b[i] >> 16 : b[i]))) : double(F((b[i] & ab) ^ xb));
        if (ss == 1) { if (!(ab >> 31)) x = std::fabs(x); if (xb) x = -x; }
        if (integral) x = round_mode(x, rnd);
        if (sat) x = x > 0 ? std::min(x, 1.0) : 0;
        v[i] = x;
    }
    if (ds == 3) write_d(e, in.d, m, [&](int i) { return v[i]; });
    else if (ds == 1) write(e, in.d, m, [&](int i) { return u32(float_to_half(float(v[i]))); });
    else write(e, in.d, m, [&](int i) { return U(float(v[i])); });
}
OP(f2i) {
    u32 ds = in.bits(8, 2), ss = in.bits(10, 2), rnd = in.bits(0x27, 2);
    bool sgn = in.bits(12, 1), h1 = in.bits(0x29, 1);
    MODS;
    if (ss == 2 && ds == 2 && rnd == 3) {
        SRC_B;
        if (sgn) write(e, in.d, m, [=](int i) {
            float v = F((b[i] & ab) ^ xb);
            float c = v > -2147483648.0f ? (v < 2147483520.0f ? v : 2147483520.0f) : -2147483648.0f;
            return v != v ? 0 : v >= 2147483648.0f ? 0x7fffffffu : u32(s32(c));
        });
        else write(e, in.d, m, [=](int i) {
            float v = F((b[i] & ab) ^ xb), c = v > 0 ? (v < 4294967040.0f ? v : 4294967040.0f) : 0;
            return v >= 4294967296.0f ? ~0u : u32(c);
        });
        return;
    }
    alignas(64) Tmp tb, tb1;
    const u32 *b = src(e, in, in.bk, in.b, tb, false, ss == 3), *b1 = src(e, in, in.bk, in.b, tb1, true, ss == 3);
    u64 v[kLanes];
    for (int i = 0; i < kLanes; i++) {
        double x = ss == 3 ? D(b[i], (b1[i] & ab) ^ xb) : ss == 1 ? double(half_to_float(u16(h1 ? b[i] >> 16 : b[i]))) : double(F((b[i] & ab) ^ xb));
        if (ss == 1) { if (!(ab >> 31)) x = std::fabs(x); if (xb) x = -x; }
        x = round_mode(x, rnd);
        switch (ds * 2 + sgn) {
        case 0: v[i] = clamp_to<u8>(x); break;
        case 1: v[i] = u64(s64(clamp_to<s8>(x))); break;
        case 2: v[i] = clamp_to<u16>(x); break;
        case 3: v[i] = u64(s64(clamp_to<s16>(x))); break;
        case 4: v[i] = clamp_to<u32>(x); break;
        case 5: v[i] = u64(s64(clamp_to<s32>(x))); break;
        case 6: v[i] = clamp_to<u64>(x); break;
        case 7: v[i] = u64(clamp_to<s64>(x)); break;
        }
    }
    if (ds == 3) write_d(e, in.d, m, [&](int i) { return std::bit_cast<double>(v[i]); });
    else write(e, in.d, m, [&](int i) { return u32(v[i]); });
}
static s64 extract(u32 lo, u32 hi, u32 size, bool sgn, u32 sel) {
    switch (size) {
    case 0: { u32 v = lo >> (8 * sel); return sgn ? s64(s8(v)) : s64(u8(v)); }
    case 1: { u32 v = lo >> (8 * (sel & 2)); return sgn ? s64(s16(v)) : s64(u16(v)); }
    case 2: return sgn ? s64(s32(lo)) : s64(lo);
    }
    return s64(u64(hi) << 32 | lo);
}
OP(i2f) {
    u32 ds = in.bits(8, 2), ss = in.bits(10, 2), sel = in.bits(0x29, 2);
    bool sgn = in.bits(13, 1), abs = in.bits(0x31, 1), neg = in.bits(0x2d, 1);
    SRC_B;
    if (ds == 2 && ss == 2 && !abs && !neg) {
        if (sgn) write(e, in.d, m, [=](int i) { return U(float(s32(b[i]))); });
        else write(e, in.d, m, [=](int i) { return U(float(b[i])); });
        return;
    }
    alignas(64) Tmp tb1;
    const u32* b1 = ss == 3 ? src(e, in, in.bk, in.b, tb1, true) : b;
    double v[kLanes];
    float vf[kLanes];
    for (int i = 0; i < kLanes; i++) {
        s64 x = extract(b[i], b1[i], ss, sgn, sel);
        if (abs && x < 0) x = s64(0 - u64(x));
        if (neg) x = s64(0 - u64(x));
        bool uns = ss == 3 && !sgn && !neg;
        v[i] = uns ? double(u64(x)) : double(x);
        vf[i] = uns ? float(u64(x)) : float(x);
    }
    if (ds == 3) write_d(e, in.d, m, [&](int i) { return v[i]; });
    else if (ds == 1) write(e, in.d, m, [&](int i) { return u32(float_to_half(vf[i])); });
    else write(e, in.d, m, [&](int i) { return U(vf[i]); });
}
OP(i2i) {
    u32 ds = in.bits(8, 2), ss = in.bits(10, 2), sel = in.bits(0x29, 2);
    bool sd = in.bits(12, 1), sgn = in.bits(13, 1), sat = in.bits(0x32, 1), abs = in.bits(0x31, 1), neg = in.bits(0x2d, 1);
    SRC_B;
    alignas(64) Tmp tb1;
    const u32* b1 = ss == 3 ? src(e, in, in.bk, in.b, tb1, true) : b;
    write(e, in.d, m, [=](int i) {
        s64 x = extract(b[i], b1[i], ss, sgn, sel);
        if (abs && x < 0) x = -x;
        if (neg) x = -x;
        u32 n = 8u << ds;
        if (sat && n < 64) {
            s64 lo = sd ? -(1ll << (n - 1)) : 0, hi = sd ? (1ll << (n - 1)) - 1 : (1ll << n) - 1;
            x = std::clamp(x, lo, hi);
        } else if (n < 32) x = sd ? s64(x << (64 - n)) >> (64 - n) : x & ((1ll << n) - 1);
        return u32(x);
    });
    if (in.bits(0x2f, 1)) result_flags(e, in, m);
}

// ---- Memory ----
template <class Fn> static inline void each(u64 m, Fn f) { for (; m; m &= m - 1) f(std::countr_zero(m)); }
static inline u32 loaded(u32 v, u32 type) { return type == 0 ? u8(v) : type == 1 ? u32(s8(v)) : type == 2 ? u16(v) : type == 3 ? u32(s16(v)) : v; }
static inline u32 type_bytes(u32 type) { return type < 2 ? 1 : type < 4 ? 2 : type == 4 ? 4 : type == 5 ? 8 : 16; }
static inline u32* reg(Exec& e, u32 r) { return e.r[r >= 255 ? 256 : r]; }

OP(ldc) {
    u32 type = in.bits(0x30, 3), base = in.bits(0x14, 16), cb0 = in.bits(0x24, 5), n = type_bytes(type), mode = in.bits(0x2c, 2);
    const u32* a = e.r[in.a];
    if (in.a == 255) {
        for (u32 w = 0; w < std::max(n / 4, 1u); w++) {
            u32 v = loaded(cbuf(e, cb0, base + w * 4 - (type < 4 ? base & 3 : 0)) >> (type < 4 ? 8 * (base & 3) : 0), type);
            write(e, in.d == 255 ? 255 : in.d + w, m, [=](int) { return v; });
        }
        return;
    }
    each(m, [&](int i) {
        u32 ad = a[i], cb = cb0;
        if (mode) { cb += ad >> 16; ad &= 0xffff; }           // indexed or segmented buffers
        ad += base;
        for (u32 w = 0; w < std::max(n / 4, 1u); w++)
            reg(e, in.d == 255 ? 255 : in.d + w)[i] = loaded(cbuf(e, cb, (ad & ~3u) + w * 4) >> (type < 4 ? 8 * (ad & 3) : 0), type);
    });
}
static u64 global_address(Exec& e, const Insn& in, bool wide, int i) {
    u64 base = e.r[in.a][i];
    if (wide && in.a < 254) base |= u64(e.r[in.a + 1][i]) << 32;
    u64 a = base + u64(s64(in.off));
    return wide ? a : u32(a);
}
template <bool Store> static void global(Exec& e, const Insn& in, u64 m, u32 type, bool wide) {
    u32 n = type_bytes(type);
    if (Store) m &= ~(e.helper | e.killed);
    // An overlapping address register pair must be read before it is written.
    u64 addr[kLanes];
    each(m, [&](int i) { addr[i] = global_address(e, in, wide, i); });
    each(m, [&](int i) {
        u32 v[4] = {};
        if (Store) {
            for (u32 w = 0; w < std::max(n / 4, 1u); w++) v[w] = e.r[in.d >= 255 ? 255 : in.d + w][i];
            e.env->as->write(addr[i], v, n);
        } else {
            e.env->as->read(addr[i], v, n);
            for (u32 w = 0; w < std::max(n / 4, 1u); w++) reg(e, in.d >= 255 ? 255 : in.d + w)[i] = loaded(v[w], type);
        }
    });
}
OP(ldg) { global<false>(e, in, m, in.bits(0x30, 3), in.bits(0x2d, 1)); }
OP(stg) { global<true>(e, in, m, in.bits(0x30, 3), in.bits(0x2d, 1)); }
OP(ld) { global<false>(e, in, m, in.bits(0x35, 3), in.bits(0x34, 1)); }
OP(st) { global<true>(e, in, m, in.bits(0x35, 3), in.bits(0x34, 1)); }

template <bool Store> static void local(Exec& e, const Insn& in, u64 m) {
    u32 type = in.bits(0x30, 3), n = type_bytes(type);
    u32 limit = u32(e.local.size() / kLanes * 4);
    const u32* a = e.r[in.a];
    alignas(64) Tmp addr;
    LANES addr[i] = a[i] + u32(in.off);
    each(m, [&](int i) {
        u32 ad = addr[i];
        if (ad >= limit || n > limit - ad) return;
        if (type < 4) {
            u32& word = e.local[(ad / 4) * kLanes + u32(i)];
            u32 sh = 8 * (ad & 3), mask = (n == 1 ? 0xffu : 0xffffu) << sh;
            if (Store) word = (word & ~mask) | (e.r[in.d][i] << sh & mask);
            else reg(e, in.d)[i] = loaded(word >> sh, type);
        } else for (u32 w = 0; w < n / 4; w++) {
            u32& word = e.local[(ad / 4 + w) * kLanes + u32(i)];
            if (Store) word = e.r[in.d >= 255 ? 255 : in.d + w][i]; else reg(e, in.d >= 255 ? 255 : in.d + w)[i] = word;
        }
    });
}
OP(ldl) { local<false>(e, in, m); }
OP(stl) { local<true>(e, in, m); }
template <bool Store> static void shared(Exec& e, const Insn& in, u64 m) {
    u32 type = in.bits(0x30, 3), n = type_bytes(type);
    const u32* a = e.r[in.a];
    alignas(64) Tmp addr;
    LANES addr[i] = a[i] + u32(in.off);
    each(m, [&](int i) {
        u32 ad = addr[i], v[4] = {}, words = std::max(n / 4, 1u);
        bool ok = ad < e.shared_size && n <= e.shared_size - ad;
        if (Store) { for (u32 w = 0; w < words; w++) v[w] = e.r[in.d >= 255 ? 255 : in.d + w][i]; if (ok) std::memcpy(e.shared + ad, v, n); }
        else { if (ok) std::memcpy(v, e.shared + ad, n); for (u32 w = 0; w < words; w++) reg(e, in.d >= 255 ? 255 : in.d + w)[i] = loaded(v[w], type); }
    });
}
OP(lds) { shared<false>(e, in, m); }
OP(sts) { shared<true>(e, in, m); }

template <class T, class S> static T atomic_value(u32 op, T old, T v) {
    switch (op) {
    case 0: return T(old + v);
    case 1: return T(std::min(S(old), S(v)));
    case 2: return T(std::max(S(old), S(v)));
    case 3: return old >= v ? 0 : T(old + 1);
    case 4: return old == 0 || old > v ? v : T(old - 1);
    case 5: return old & v;
    case 6: return old | v;
    case 7: return old ^ v;
    }
    return v;
}
static u32 atomic32(u32* p, u32 op, u32 type, u32 v, u32 expected) {
    u32 old = __atomic_load_n(p, __ATOMIC_RELAXED), n;
    do {
        if (op == 15) { if (old != expected) return old; n = v; }
        else if (type == 3) n = op == 0 ? U(F(old) + F(v)) : op == 1 ? U(fmin2(F(old), F(v))) : op == 2 ? U(fmax2(F(old), F(v))) : v;
        else n = type == 1 ? atomic_value<u32, s32>(op, old, v) : atomic_value<u32, u32>(op, old, v);
    } while (!__atomic_compare_exchange_n(p, &old, n, true, __ATOMIC_SEQ_CST, __ATOMIC_RELAXED));
    return old;
}
static u64 atomic64(u64* p, u32 op, bool sgn, u64 v, u64 expected) {
    u64 old = __atomic_load_n(p, __ATOMIC_RELAXED), n;
    do {
        if (op == 15) { if (old != expected) return old; n = v; }
        else n = sgn ? atomic_value<u64, s64>(op, old, v) : atomic_value<u64, u64>(op, old, v);
    } while (!__atomic_compare_exchange_n(p, &old, n, true, __ATOMIC_SEQ_CST, __ATOMIC_RELAXED));
    return old;
}
/// One atomic on host memory, taking operands from register `b` (compare value first for CAS).
static void atomic_lane(Exec& e, int i, u8* p, u32 op, u32 type, u32 rd, u32 rb) {
    auto r = [&](u32 k) { return e.r[rb >= 255 ? 255 : std::min(rb + k, 255u)][i]; };
    if (type == 2 || type == 5) {
        u64 x = r(0) | u64(r(1)) << 32, y = op == 15 ? r(2) | u64(r(3)) << 32 : 0;
        u64 old = p && !(uintptr_t(p) & 7) ? atomic64(reinterpret_cast<u64*>(p), op, type == 5, op == 15 ? y : x, x) : 0;
        if (rd < 254) { e.r[rd][i] = u32(old); e.r[rd + 1][i] = u32(old >> 32); }
        return;
    }
    u32 x = r(0), y = op == 15 ? r(1) : 0;
    u32 old = p && !(uintptr_t(p) & 3) ? atomic32(reinterpret_cast<u32*>(p), op, type, op == 15 ? y : x, x) : 0;
    if (rd < 255) e.r[rd][i] = old;
}
// f: operation | type << 4 | wide address << 8
OP(atom) {
    each(m & ~(e.helper | e.killed), [&](int i) {
        atomic_lane(e, i, e.env->as->ptr(global_address(e, in, in.f >> 8 & 1, i)), in.f & 15, in.f >> 4 & 7, in.d, in.b);
    });
}
OP(atoms) {
    each(m & ~(e.helper | e.killed), [&](int i) {
        u32 a = e.r[in.a][i] + u32(in.off);
        atomic_lane(e, i, a < e.shared_size && 8 <= e.shared_size - a ? e.shared + a : a + 4 <= e.shared_size && (in.f >> 4 & 7) != 2 ? e.shared + a : nullptr,
                    in.f & 15, in.f >> 4 & 7, in.d, in.b);
    });
}

// ---- Attributes ----
OP(ald) {
    u32 n = in.bits(0x2f, 2) + 1, off = in.bits(20, 10);
    bool out = in.bits(0x20, 1), patch = in.bits(0x1f, 1);
    const u32 *a = e.r[in.a], *v = e.r[in.c];
    if (in.a == 255 && in.c == 255 && !out && !patch && !e.evaluating) {
        for (u32 w = 0; w < n; w++) {
            const u32* s = e.input(0, (off / 4 + w) & 255);
            write(e, in.d == 255 ? 255 : in.d + w, m, [=](int i) { return s[i]; });
        }
        return;
    }
    u32 verts = u32(e.in.size() / (256 * kLanes));
    alignas(64) Tmp ad, vt;
    LANES { ad[i] = a[i] + off; vt[i] = v[i]; }
    each(m, [&](int i) {
        for (u32 w = 0; w < n; w++) {
            u32 slot = (ad[i] / 4 + w) & 255, x = 0;
            if (e.evaluating && out) x = e.input(0, slot)[i];        // position within the patch
            else if (e.patch_out && (out || patch || e.evaluating)) x = e.patch_out[(e.patch_of[i] * 33 + (patch ? 32 : std::min(vt[i], 31u))) * 256 + slot];
            else if (patch) x = e.input(verts - 1, slot)[i];
            else if (vt[i] < verts) x = e.input(vt[i], slot)[i];
            reg(e, in.d >= 255 ? 255 : in.d + w)[i] = x;
        }
    });
}
OP(ast) {
    u32 n = in.bits(0x2f, 2) + 1, off = in.bits(20, 10);
    bool patch = in.bits(0x1f, 1);
    if (in.a == 255 && (!e.patch_out || e.evaluating)) {
        alignas(64) Tmp k;
        expand(m, k);
        for (u32 w = 0; w < n; w++) {
            u32* o = e.out[(off / 4 + w) & 255];
            const u32* s = e.r[in.d >= 255 ? 255 : in.d + w];
            LANES o[i] = (s[i] & k[i]) | (o[i] & ~k[i]);
        }
        return;
    }
    each(m, [&](int i) {
        for (u32 w = 0; w < n; w++) {
            u32 slot = ((e.r[in.a][i] + off) / 4 + w) & 255, x = e.r[in.d >= 255 ? 255 : in.d + w][i];
            if (e.patch_out && !e.evaluating) e.patch_out[(e.patch_of[i] * 33 + (patch ? 32 : e.sys_invocation[i] & 31)) * 256 + slot] = x;
            else e.out[slot][i] = x;
        }
    });
}
OP(al2p) { const u32* a = e.r[in.a]; u32 off = in.bits(0x14, 11); write(e, in.d, m, [=](int i) { return a[i] + off; }); }
OP(isberd) { const u32* a = e.r[in.a]; write(e, in.d, m, [=](int i) { return a[i]; }); }
OP(out_op) {
    u32 op = in.bits(0x27, 2);
    if (e.emit) each(m, [&](int i) { e.emit(e, u32(i), op & 1, op & 2); });
    write(e, in.d, m, [=](int) { return 0u; });
}
OP(ipa) {        // f: attribute word | flat << 8 | multiply << 9 | saturate << 10 | indexed << 11 | offset << 12
    u32 slot = in.f & 255;
    alignas(64) u32 t[kLanes];
    if (in.f & 1 << 11) {
        each(m, [&](int i) {
            u32 s = (slot + e.r[in.a][i] / 4) & 255;
            int k = e.prog->input_index[s];
            t[i] = 0;
            if (k < 0) return;
            const QuadSource& q = e.quad[i / 4];
            const float* pl = q.planes + 3 * k;
            if (e.prog->inputs[size_t(k)].mode == Program::Flat) { std::memcpy(&t[i], pl, 4); return; }
            t[i] = U(pl[0] + pl[1] * (e.fx[i] - q.x0) + pl[2] * (e.fy[i] - q.y0));
        });
    } else if (slot == 28) std::memcpy(t, e.fx, sizeof t);
    else if (slot == 29) std::memcpy(t, e.fy, sizeof t);
    else {
        int k = e.prog->input_index[slot];
        for (int q = 0; q < kLanes / 4; q++) {
            if (!(e.used >> (4 * q) & 15)) break;
            const QuadSource& s = e.quad[q];
            const float* pl = s.planes + 3 * k;
            if (in.f & 256) { u32 v; std::memcpy(&v, pl, 4); for (int j = 0; j < 4; j++) t[q * 4 + j] = v; continue; }
            f4 x, y;
            std::memcpy(&x, &e.fx[q * 4], 16); std::memcpy(&y, &e.fy[q * 4], 16);
            if (in.f & 1 << 12) for (int j = 0; j < 4; j++) {
                u32 o = e.r[in.c][q * 4 + j];
                x[j] += float(s16(o)) / 4096; y[j] += float(s16(o >> 16)) / 4096;
            }
            f4 v = pl[0] + pl[1] * (x - s.x0) + pl[2] * (y - s.y0);
            std::memcpy(&t[q * 4], &v, 16);
        }
    }
    const u32 *pt = t, *b = e.r[in.b];
    bool mul = in.f & 512, sat = in.f & 1024;
    if (!mul && !sat) write(e, in.d, m, [=](int i) { return pt[i]; });
    else write(e, in.d, m, [=](int i) { float v = F(pt[i]); if (mul) v *= F(b[i]); return U(sat ? saturate(v) : v); });
}

// ---- Special registers and cross-thread operations ----
OP(s2r) {
    alignas(64) Tmp t;
    auto fill = [&](auto f) { for (int i = 0; i < kLanes; i++) t[i] = f(i); };
    switch (in.bits(0x14, 8)) {
    case 0x00: fill([](int i) { return u32(i & 31); }); break;
    case 0x02: fill([](int i) { return u32(i / 32); }); break;
    case 0x10: fill([&](int) { return e.env->patch_vertices << 8; }); break;
    case 0x11: std::memcpy(t, e.sys_invocation, sizeof t); break;
    case 0x12: { u32 v = U(e.env->y_direction); fill([=](int) { return v; }); break; }
    case 0x13: { u64 h = e.helper | e.killed; fill([=](int i) { return h >> i & 1 ? ~0u : 0u; }); break; }
    case 0x1d: fill([&](int) { return e.env->patch_vertices << 16; }); break;
    case 0x20: fill([&](int i) { return e.sys_tid[0][i] | e.sys_tid[1][i] << 16 | e.sys_tid[2][i] << 26; }); break;
    case 0x21: case 0x22: case 0x23: std::memcpy(t, e.sys_tid[in.bits(0x14, 8) - 0x21], sizeof t); break;
    case 0x25: case 0x26: case 0x27: std::memcpy(t, e.sys_group[in.bits(0x14, 8) - 0x25], sizeof t); break;
    case 0x38: fill([](int i) { return 1u << (i & 31); }); break;
    case 0x39: fill([](int i) { return (1u << (i & 31)) - 1; }); break;
    case 0x3a: fill([](int i) { return u32((2ull << (i & 31)) - 1); }); break;
    case 0x3b: fill([](int i) { return u32(~((2ull << (i & 31)) - 1)); }); break;
    case 0x3c: fill([](int i) { return ~((1u << (i & 31)) - 1); }); break;
    case 0x50: case 0x51: fill([](int) { return 0u; }); break;
    default: fill([](int) { return 0u; });
    }
    const u32* pt = t;
    write(e, in.d, m, [=](int i) { return pt[i]; });
}
OP(pixld) {
    u32 op = in.bits(0x1f, 3);
    write(e, in.d, m, [&](int i) { return op == 0 ? 1u : op == 1 || op == 2 ? e.coverage[i] : 0u; });
}
OP(vote) {
    u64 v = pred_src(e, in.bits(0x27, 3), in.bits(0x2a, 1)) & m;
    u32 mode = in.bits(0x30, 2);
    u64 r = 0;
    alignas(64) Tmp t;
    for (int h = 0; h < 2; h++) {
        u32 x = u32(v >> (32 * h)), all = u32(m >> (32 * h));
        bool ok = mode == 0 ? x == all : mode == 1 ? x != 0 : x == 0 || x == all;
        if (ok) r |= 0xffffffffull << (32 * h);
        for (int i = 0; i < 32; i++) t[h * 32 + i] = x;
    }
    const u32* pt = t;
    write(e, in.d, m, [=](int i) { return pt[i]; });
    write_pred(e, in.bits(0x2d, 3), m, r);
}
OP(shfl) {
    u32 mode = in.bits(0x1e, 2), type = in.bits(0x1c, 2);
    alignas(64) Tmp t;
    u64 ok = 0;
    for (int i = 0; i < kLanes; i++) {
        u32 idx = type & 1 ? in.bits(0x14, 5) : e.r[in.b][i] & 31, k = type & 2 ? in.bits(0x22, 13) : e.r[in.c][i];
        u32 seg = k >> 8 & 31, lim = k & 31, me = u32(i & 31), lo = me & seg, hi = lo | (lim & ~seg), j;
        switch (mode) {
        case 0: j = lo | (idx & ~seg); break;
        case 1: j = me + idx; break;
        case 2: j = me - idx; break;
        default: j = me ^ idx;
        }
        bool good = mode == 2 ? s32(j) >= s32(lo) : j <= hi;
        t[i] = e.r[in.a][good ? (u32(i) & 32) + (j & 31) : u32(i)];
        ok |= u64(good) << i;
    }
    const u32* pt = t;
    write(e, in.d, m, [=](int i) { return pt[i]; });
    write_pred(e, in.bits(0x30, 3), m, ok);
}
OP(nop) { (void)e; (void)in; (void)m; }

// ---- Textures ----
static u32 texture_handle(Exec& e, const TexOp& t, int i) {
    return t.bindless ? e.r[t.handle][i] : cbuf(e, e.env->tex_cb, t.slot * 4u);
}
float lambda(const Texture& t, const float (&dx)[3], const float (&dy)[3], int dims) {
    float w = t.normalized ? float(t.levels[0].w) : 1, h = t.normalized ? float(t.levels[0].h) : 1, d = t.normalized ? float(t.levels[0].d) : 1;
    float x = dx[0] * w, y = dy[0] * w, a = x * x, b = y * y;
    if (dims > 1) { x = dx[1] * h; y = dy[1] * h; a += x * x; b += y * y; }
    if (dims > 2) { x = dx[2] * d; y = dy[2] * d; a += x * x; b += y * y; }
    float r = std::max(a, b);
    return r > 0 ? 0.5f * log2_1(r) - float(t.base_level) : -16.0f;
}
/// Projects cube directions of a quad onto the face of its first lane, so that differences are meaningful.
static void cube_quad(const float (&c)[3][4], float (&out)[2][4]) {
    float ax = std::fabs(c[0][0]), ay = std::fabs(c[1][0]), az = std::fabs(c[2][0]);
    int m = ax >= ay && ax >= az ? 0 : ay >= az ? 1 : 2, u = m == 0 ? 2 : 0, v = m == 1 ? 2 : 1;
    for (int i = 0; i < 4; i++) { float d = std::max(std::fabs(c[m][i]), 1e-20f) * 2; out[0][i] = c[u][i] / d; out[1][i] = c[v][i] / d; }
}
float implicit_lod(const Texture& t, float (&c)[3][4], int dims, bool cube) {
    float dx[3] = {}, dy[3] = {};
    if (cube) { float uv[2][4]; cube_quad(c, uv); std::memcpy(c, uv, sizeof uv); dims = 2; }
    for (int k = 0; k < dims; k++) { dx[k] = c[k][1] - c[k][0]; dy[k] = c[k][2] - c[k][0]; }
    return lambda(t, dx, dy, dims);
}
OP(tex) {
    const TexOp& t = e.prog->tex[in.f];
    f4 result[kLanes];
    u32 last = 0;
    const Texture* tx = nullptr;
    const Sampler* sm = nullptr;
    const u32* cr[3] = {e.r[t.coord[0]], e.r[t.coord[1]], e.r[t.coord[2]]};
    auto bind = [&](int i) {
        u32 h = texture_handle(e, t, i);
        if (tx && h == last) return;
        tx = &e.env->textures->texture(h);
        sm = &e.env->textures->sampler(h);
        last = h;
    };
    if (!t.bindless) bind(0);
    bool implicit = t.kind == TexOp::Lod || (t.kind == TexOp::Sample && (t.lod_mode == 0 || t.lod_mode == 2));
    float quad_lod = 0;
    int lod_quad = -1;
    each(m, [&](int i) {
        if (t.bindless) bind(i);
        SampleArgs s;
        int ox = 0, oy = 0, oz = 0;
        if (t.has_offset) {
            u32 o = e.r[t.offset][i];
            if (t.kind == TexOp::Gather) { ox = s32(o << 26) >> 26; oy = s32(o << 18) >> 26; }
            else { ox = s32(o << 28) >> 28; oy = s32(o << 24) >> 28; oz = s32(o << 20) >> 28; }
        }
        u32 layer = t.array ? e.r[t.layer][i] & 0xffff : 0;
        if (t.layer_has_offset) { u32 o = e.r[t.layer][i] >> 16; ox = s32(o << 28) >> 28; oy = s32(o << 24) >> 28; oz = s32(o << 20) >> 28; }
        if (t.kind == TexOp::Fetch) {
            int lod = t.lod != 255 ? s32(e.r[t.lod][i]) : 0;
            result[i] = fetch(*tx, s32(cr[0][i]) + ox, (t.dims > 1 ? s32(cr[1][i]) : 0) + oy, (t.dims > 2 ? s32(cr[2][i]) : 0) + oz, layer, lod,
                              t.ms != 255 ? e.r[t.ms][i] : 0);
            return;
        }
        s.x = F(cr[0][i]);
        s.y = t.dims > 1 ? F(cr[1][i]) : 0;
        s.z = t.dims > 2 || t.cube ? F(cr[2][i]) : 0;
        s.layer = layer; s.ox = ox; s.oy = oy; s.oz = oz;
        s.compare = t.compare;
        if (t.compare) s.dref = F(e.r[t.dref][i]);
        if (t.kind == TexOp::Gather) { result[i] = gather(*tx, *sm, s, t.comp); return; }
        if (implicit && tx->ok) {
            if (lod_quad != i / 4 || t.bindless) {
                lod_quad = i / 4;
                float c[3][4];
                for (int k = 0; k < (t.cube ? 3 : t.dims); k++) for (int j = 0; j < 4; j++) c[k][j] = F(cr[k][(i & ~3) + j]);
                quad_lod = implicit_lod(*tx, c, t.dims, t.cube);
            }
            s.lod = quad_lod + sm->bias;
        }
        if (t.kind == TexOp::Grad && tx->ok) {
            float dx[3] = {}, dy[3] = {};
            for (int k = 0; k < std::min<int>(t.dims, 2); k++) { dx[k] = F(e.r[std::min(t.grad + 2 * k, 255)][i]); dy[k] = F(e.r[std::min(t.grad + 2 * k + 1, 255)][i]); }
            s.lod = lambda(*tx, dx, dy, t.dims) + sm->bias;
        }
        if (t.kind == TexOp::Lod) {
            float l = quad_lod;
            result[i] = std::bit_cast<f4>(u4{u32(s32(std::clamp(l, 0.0f, float(tx->max_level)) * 256)), u32(s32(std::clamp(l, -128.0f, 127.0f) * 256)), 0, 0});
            return;
        }
        if (t.lod_mode == 2) s.lod += F(e.r[t.lod][i]);
        if (t.lod_mode == 3) s.lod = F(e.r[t.lod][i]) + sm->bias;
        result[i] = sample(*tx, *sm, s);
    });
    for (int k = 0; k < t.n; k++) {
        u32* o = reg(e, t.out_reg[k]);
        int c = t.out_comp[k];
        each(m, [&](int i) { o[i] = U(result[i][c]); });
    }
}
OP(txq) {
    u32 type = in.bits(0x16, 6), mask = in.bits(0x1f, 4);
    bool bindless = (in.raw >> 48 & 0xfff8) == 0xdf50;
    each(m, [&](int i) {
        u32 h = bindless ? e.r[in.a][i] : cbuf(e, e.env->tex_cb, in.bits(0x24, 13) * 4);
        u32 lod = e.r[bindless ? std::min(in.a + 1, 255) : in.a][i];
        const Texture& t = e.env->textures->texture(h);
        u32 v[4] = {};
        if (t.ok && type == 1) {
            u32 l = lod + t.base_level;
            if (l <= t.max_level) { v[0] = std::max(t.width >> l, 1u); v[1] = std::max(t.height >> l, 1u); v[2] = t.type == Texture::T3D ? std::max(t.depth >> l, 1u) : t.type == Texture::ACube ? t.layers / 6 : t.layers; }
            v[3] = t.max_level - t.base_level + 1;
        } else if (t.ok && type == 2) v[2] = t.sx * t.sy;
        for (u32 k = 0, r = 0; k < 4; k++) if (mask >> k & 1) reg(e, std::min(in.d + r++, 255u))[i] = v[k];
    });
}
/// Surface coordinates; f: target | immediate handle << 4 | raw << 5
static u8* surface(Exec& e, const Insn& in, int i, const Texture*& t) {
    u32 h = in.f & 16 ? cbuf(e, e.env->tex_cb, in.bits(0x24, 13) * 4) : e.r[in.c][i];
    t = &e.env->textures->texture(h);
    if (!t->ok || t->block_w > 1) return nullptr;
    u32 target = in.f >> 1 & 7;
    auto r = [&](u32 k) { return e.r[in.a >= 255 ? 255 : std::min(in.a + k, 255u)][i]; };
    u32 x = r(0), y = target >= 3 ? r(1) : 0, z = target == 2 ? r(1) : target >= 4 ? r(2) : 0;
    const Texture::Level& l = t->levels[t->base_level];
    if (x >= l.w || y >= l.h || z >= (t->type == Texture::T3D ? l.d : t->layers)) return nullptr;
    return t->texel_ptr(t->base_level, x, y, z);
}
OP(suld) {
    u32 type = in.bits(0x14, 3), mask = in.bits(0x14, 4);
    each(m, [&](int i) {
        const Texture* t;
        u32 v[4] = {};
        u8* p = surface(e, in, i, t);
        if (in.f & 32) {
            u32 n = type_bytes(type);
            if (p) std::memcpy(v, p, std::min(n, t->bpp));
            for (u32 w = 0; w < std::max(n / 4, 1u); w++) reg(e, std::min(in.d + w, 255u))[i] = loaded(v[w], type);
        } else {
            if (p) unpack_storage(*t, p, v);
            for (u32 k = 0, r = 0; k < 4; k++) if (mask >> k & 1) reg(e, std::min(in.d + r++, 255u))[i] = v[k];
        }
    });
}
OP(sust) {
    u32 type = in.bits(0x14, 3);
    each(m & ~(e.helper | e.killed), [&](int i) {
        const Texture* t;
        u8* p = surface(e, in, i, t);
        if (!p) return;
        u32 v[4];
        for (u32 k = 0; k < 4; k++) v[k] = e.r[std::min(in.d + k, 255u)][i];
        if (in.f & 32) std::memcpy(p, v, std::min(type_bytes(type), t->bpp)); else pack_storage(*t, v, p);
    });
}
OP(suatom) {
    bool cas = (in.raw >> 48 & 0xffe0) == 0xeac0;
    each(m & ~(e.helper | e.killed), [&](int i) {
        const Texture* t;
        atomic_lane(e, i, surface(e, in, i, t), cas ? 15 : in.bits(0x1d, 4), in.bits(0x24, 3), in.d, in.b);
    });
}

// ---- Control flow ----
void Exec::start(const Program& pr, const Env& en, u64 lanes) {
    prog = &pr; env = &en;
    used = active = lanes;
    killed = waiting = 0;
    uniform = true;
    pc = sp = 0;
    for (auto& q : p) q = 0;
    p[7] = ~0ull;
    cf = zf = sf = of = 0;
    std::memset(r[255], 0, sizeof r[255]);
    if (pr.local_size) local.assign(size_t(pr.local_size / 4 + 4) * kLanes, 0);
}
void Exec::diverge() {
    uniform = false;
    for (int i = 0; i < kLanes; i++) { lane_pc[i] = pc; lane_sp[i] = sp; }
    for (u32 k = 0; k < sp; k++) for (int i = 0; i < kLanes; i++) lane_stack[k][i] = stack[k];
}
bool Exec::converge() {
    u64 m = active & ~waiting;
    if (!m || waiting) return false;
    int f = std::countr_zero(m);
    u32 q = lane_pc[f], s = lane_sp[f];
    bool same = true;
    each(m, [&](int i) { same &= lane_pc[i] == q && lane_sp[i] == s; });
    if (!same) return false;
    for (u32 k = 0; k < s; k++) each(m, [&](int i) { same &= lane_stack[k][i] == lane_stack[k][f]; });
    if (!same) return false;
    for (u32 k = 0; k < s; k++) stack[k] = lane_stack[k][f];
    pc = q; sp = s; uniform = true;
    return true;
}
// Stack entries keep the kind of region in the top four bits.
static u32 region(Flow f) { return u32(f) << 28; }
static Flow closes(Flow f) { return f == Sync ? Ssy : f == Brk ? Pbk : f == Cont ? Pcnt : Pret; }

/// Applies a control instruction to lanes `m`, whose program counter is `pc`.
void Exec::step_flow(const Insn& in, u64 m) {
    each(m, [&](int i) {
        u32 next = pc + 1;
        auto push = [&](Flow kind, u32 to) { if (lane_sp[i] < kStack) lane_stack[lane_sp[i]++][i] = region(kind) | to; };
        switch (in.flow) {
        case Exit: active &= ~(1ull << i); break;
        case Kil: killed |= 1ull << i; break;
        case Bra: next = in.target; break;
        case Brx: {
            s64 t = s64(pc + 1) * 8 + in.off;      // jump tables hold offsets in code bytes
            (void)t;
            u32 bytes = in.bk == Insn::Cbuf ? cbuf(*this, in.cb, in.cbo + r[in.a][i]) : r[in.a][i];
            next = in.target + bytes;
            break;
        }
        case Ssy: case Pbk: case Pcnt: case Pret: push(in.flow, in.target); break;
        case Cal: push(Pret, pc + 1); next = in.target; break;
        case Sync: case Brk: case Cont: case Ret: {
            Flow want = closes(in.flow);
            bool found = false;
            while (lane_sp[i]) {
                u32 t = lane_stack[--lane_sp[i]][i];
                if (t >> 28 == u32(want)) { next = t & 0xfffffff; found = true; break; }
            }
            if (!found) { if (in.flow == Sync) break; active &= ~(1ull << i); }
            break;
        }
        case Bar: waiting |= 1ull << i; break;
        case Plain: break;
        }
        lane_pc[i] = next;
    });
}
static u64 condition_codes(const Exec& e, u32 c) {
    u64 lt = e.sf ^ e.of, z = e.zf;
    switch (c) {
    case 0: return 0;
    case 1: case 9: return lt & ~z;
    case 2: case 10: return z;
    case 3: case 11: return lt | z;
    case 4: case 12: return ~(lt | z);
    case 5: case 13: return ~z;
    case 6: case 14: return ~lt | z;
    }
    return ~0ull;
}
bool Exec::run() {
    const Insn* code = prog->insns.data();
    u32 count = u32(prog->insns.size());
    for (u64 budget = 0; budget < 50000000; budget++) {
        if (!uniform) {
            if (!run_diverged()) return !active;
            continue;
        }
        if (!active) return true;
        if (waiting) return false;
        if (pc >= count) { active = 0; return true; }
        const Insn& in = code[pc];
        u64 m = active;
        if (in.pred != 7 || in.pneg) m &= in.pneg ? ~p[in.pred] : p[in.pred];
        if (in.flow == Plain) { if (m) in.fn(*this, in, m); pc++; continue; }
        if (in.cond != 15) m &= condition_codes(*this, in.cond);
        if (!m) { pc++; continue; }
        if (in.flow == Kil) {
            killed |= m;
            if (!(used & ~(killed | helper))) { active = 0; return true; }     // nothing visible is left
            pc++;
            continue;
        }
        if (m == active) switch (in.flow) {
        case Exit: active = 0; return true;
        case Bra: pc = in.target; continue;
        case Ssy: case Pbk: case Pcnt: case Pret: if (sp < kStack) stack[sp++] = region(in.flow) | in.target; pc++; continue;
        case Cal: if (sp < kStack) stack[sp++] = region(Pret) | (pc + 1); pc = in.target; continue;
        case Sync: case Brk: case Cont: case Ret: {
            Flow want = closes(in.flow);
            bool found = false;
            while (sp && !found) { u32 t = stack[--sp]; if (t >> 28 == u32(want)) { pc = t & 0xfffffff; found = true; } }
            if (!found) { if (in.flow == Sync) pc++; else { active = 0; return true; } }
            continue;
        }
        case Bar: waiting = active; pc++; return false;
        default: break;
        }
        diverge();
        step_flow(in, m);
        each(active & ~m, [&](int i) { lane_pc[i] = pc + 1; });
        if (in.flow == Exit) converge();
    }
    if (env->problems) env->problems->push_back("a shader ran too long and was stopped");
    active = 0;
    return true;
}
/// Threads on different paths: always advance those furthest behind, so that paths meet again.
bool Exec::run_diverged() {
    const Insn* code = prog->insns.data();
    u32 count = u32(prog->insns.size());
    u64 ready = active & ~waiting;
    if (!ready) return false;
    u32 low = ~0u, second = ~0u;
    each(ready, [&](int i) { low = std::min(low, lane_pc[i]); });
    u64 group = 0;
    each(ready, [&](int i) { if (lane_pc[i] == low) group |= 1ull << i; else second = std::min(second, lane_pc[i]); });
    pc = low;
    while (pc < second) {
        if (pc >= count) { active &= ~group; return true; }
        const Insn& in = code[pc];
        u64 m = group;
        if (in.pred != 7 || in.pneg) m &= in.pneg ? ~p[in.pred] : p[in.pred];
        if (in.flow == Plain) { if (m) in.fn(*this, in, m); pc++; continue; }
        if (in.cond != 15) m &= condition_codes(*this, in.cond);
        if (!m) { pc++; continue; }
        u32 at = pc;
        step_flow(in, m);
        each(group & ~m, [&](int i) { lane_pc[i] = at + 1; });
        converge();
        return true;
    }
    each(group, [&](int i) { lane_pc[i] = pc; });
    converge();
    return true;
}

// ---- Decoding ----
namespace {
enum Form : u8 { None, RR, RC, RI, RRC, RCR, RIR, RRcb };   // operand shapes; the last letter is C
struct Pattern { u16 mask, value; InsnFn fn; Form form; u8 kind; };
enum { kInt, kFloat, kDouble, kFadd, kFmul, kFfma, kFset, kFsetp, kFmnmx, kMufu, kRro, kF2f, kIadd, kIscadd, kImul, kImad, kXmad, kLop, kInv,
       kShf, kMov32, kLop32, kFadd32, kIadd32, kFmul32, kImul32, kFfma32, kMem24, kMem32, kAttr, kIpa, kAtom, kAtomCas, kAtoms, kAtomsCas, kRed,
       kTex, kTexB, kTexs, kTlds, kTld4s, kTld, kTldB, kTld4, kTld4B, kTxd, kTxdB, kTmml, kTmmlB, kSurf, kRaw, kDadd, kDmul, kDfma, kDset, kDsetp, kDmnmx };

std::vector<Pattern> make_patterns() {
    std::vector<Pattern> t;
    auto fam = [&](u16 low, InsnFn f, u8 k) {       // register, constant and immediate forms
        t.push_back({0xfff8, u16(0x5c00 | low), f, RR, k});
        t.push_back({0xfff8, u16(0x4c00 | low), f, RC, k});
        t.push_back({0xfef8, u16(0x3800 | low), f, RI, k});
    };
    fam(0x00, bfe, kInt); fam(0x08, popc, kInv); fam(0x10, iadd, kIadd); fam(0x18, iscadd, kIscadd); fam(0x20, imnmx, kInt); fam(0x28, shr, kInt);
    fam(0x30, flo, kInv); fam(0x38, imul, kImul); fam(0x40, lop, kLop); fam(0x48, shl, kInt); fam(0x50, dmnmx, kDmnmx); fam(0x58, fadd, kFadd);
    fam(0x60, fmnmx, kFmnmx); fam(0x68, fmul, kFmul); fam(0x70, dadd, kDadd); fam(0x80, dmul, kDmul); fam(0x90, rro, kRro); fam(0x98, mov, kInt);
    fam(0xa0, sel, kInt); fam(0xa8, f2f, kF2f); fam(0xb0, f2i, kF2f); fam(0xb8, i2f, kInt); fam(0xe0, i2i, kInt);
    auto tri = [&](u16 mask, u16 rr, u16 rc, u16 ri, u16 cc, InsnFn f, u8 k) {
        t.push_back({mask, rr, f, RRC, k}); t.push_back({mask, rc, f, RCR, k}); t.push_back({u16(mask & 0xfeff), ri, f, RIR, k});
        if (cc) t.push_back({mask, cc, f, RRcb, k});
    };
    auto two = [&](u16 mask, u16 rr, u16 rc, u16 ri, InsnFn f, u8 k) {
        t.push_back({mask, rr, f, RR, k}); t.push_back({mask, rc, f, RC, k}); t.push_back({u16(mask & 0xfeff), ri, f, RI, k});
    };
    tri(0xff80, 0x5980, 0x4980, 0x3280, 0x5180, ffma, kFfma);
    tri(0xfff0, 0x5ba0, 0x4ba0, 0x36a0, 0x53a0, fcmp, kFloat);
    two(0xff00, 0x5800, 0x4800, 0x3000, fset, kFset);
    two(0xfff0, 0x5bb0, 0x4bb0, 0x36b0, fsetp, kFsetp);
    two(0xff80, 0x5900, 0x4900, 0x3200, dset, kDset);
    two(0xfff0, 0x5b80, 0x4b80, 0x3680, dsetp, kDsetp);
    tri(0xfff0, 0x5b70, 0x4b70, 0x3670, 0x5370, dfma, kDfma);
    tri(0xff80, 0x5a00, 0x4a00, 0x3400, 0x5200, imad, kImad);
    tri(0xfff0, 0x5b40, 0x4b40, 0x3640, 0x5340, icmp, kInt);
    two(0xfff0, 0x5b50, 0x4b50, 0x3650, iset, kInt);
    two(0xfff0, 0x5b60, 0x4b60, 0x3660, isetp, kInt);
    tri(0xfff8, 0x5bf0, 0x4bf0, 0x36f0, 0x53f0, bfi, kInt);
    t.push_back({0xffc0, 0x5b00, xmad, RRC, kXmad}); t.push_back({0xfe00, 0x4e00, xmad, RCR, kXmad});
    t.push_back({0xffc0, 0x3600, xmad, RIR, kXmad}); t.push_back({0xff80, 0x5100, xmad, RRcb, kXmad});
    t.push_back({0xfff8, 0x5cf8, shf, RR, kShf}); t.push_back({0xfef8, 0x38f8, shf, RI, kShf});
    t.push_back({0xfff8, 0x5bf8, shf, RR, kShf}); t.push_back({0xfef8, 0x36f8, shf, RI, kShf});
    auto one = [&](u16 mask, u16 v, InsnFn f, u8 k = kRaw, Form form = None) { t.push_back({mask, v, f, form, k}); };
    one(0xfff0, 0x0100, mov, kMov32); one(0xfc00, 0x0400, lop, kLop32); one(0xfc00, 0x0800, fadd, kFadd32); one(0xfc00, 0x0c00, ffma, kFfma32);
    one(0xfe00, 0x1c00, iadd, kIadd32); one(0xff00, 0x1e00, fmul, kFmul32); one(0xff00, 0x1f00, imul, kImul32);
    one(0xfff8, 0x5080, mufu, kMufu); one(0xfff8, 0x5088, pset); one(0xfff8, 0x5090, psetp); one(0xfff8, 0x50b0, nop); one(0xfff8, 0x50c8, s2r);
    one(0xfff8, 0x50d8, vote); one(0xfff8, 0x50f8, fswzadd); one(0xfff8, 0xf0c8, s2r); one(0xfff8, 0xf0f0, nop); one(0xfff8, 0xef98, nop);
    one(0xffe0, 0xef60, nop); one(0xfff8, 0xef80, nop); one(0xfff0, 0xe370, nop); one(0xfff0, 0xe380, nop);
    one(0xfff8, 0xef90, ldc); one(0xfff8, 0xef40, ldl, kMem24); one(0xfff8, 0xef48, lds, kMem24); one(0xfff8, 0xef50, stl, kMem24); one(0xfff8, 0xef58, sts, kMem24);
    one(0xfff8, 0xeed0, ldg, kMem24); one(0xfff8, 0xeed8, stg, kMem24); one(0xe000, 0x8000, ld, kMem32); one(0xe000, 0xa000, st, kMem32);
    one(0xfff8, 0xefd8, ald, kAttr); one(0xfff8, 0xeff0, ast, kAttr); one(0xfff8, 0xefa0, al2p); one(0xfff8, 0xefd0, isberd); one(0xff00, 0xe000, ipa, kIpa);
    one(0xff00, 0xed00, atom, kAtom); one(0xfff0, 0xeef0, atom, kAtomCas); one(0xff00, 0xec00, atoms, kAtoms); one(0xffe0, 0xee40, atoms, kAtomsCas);
    one(0xfff8, 0xebf8, atom, kRed); one(0xfff8, 0xefe8, pixld); one(0xfff8, 0xef10, shfl, kAttr);
    one(0xfff8, 0xfbe0, out_op); one(0xfef8, 0xf6e0, out_op); one(0xfff8, 0xebe0, out_op);
    one(0xfe38, 0xc038, tex, kTex); one(0xfff8, 0xdeb8, tex, kTexB); one(0xfe00, 0xd800, tex, kTexs); one(0xfe00, 0xda00, tex, kTlds); one(0xffc0, 0xdf00, tex, kTld4s);
    one(0xff38, 0xdc38, tex, kTld); one(0xff38, 0xdd38, tex, kTldB); one(0xfc38, 0xc838, tex, kTld4); one(0xfff8, 0xdef8, tex, kTld4B);
    one(0xfff8, 0xde38, tex, kTxd); one(0xfff8, 0xde78, tex, kTxdB); one(0xfff8, 0xdf58, tex, kTmml); one(0xfff8, 0xdf60, tex, kTmmlB);
    one(0xfff8, 0xdf48, txq); one(0xfff8, 0xdf50, txq);
    one(0xffe0, 0xeb20, sust, kSurf); one(0xffe0, 0xeb00, suld, kSurf); one(0xffe0, 0xea60, suatom, kSurf); one(0xffe0, 0xeac0, suatom, kSurf);
    return t;
}
struct FlowPattern { u16 mask, value; Flow flow; bool target; };
const FlowPattern flow_patterns[] = {
    {0xfff0, 0xe300, Exit, false}, {0xfff0, 0xe330, Kil, false}, {0xfff0, 0xe240, Bra, true}, {0xfff0, 0xe250, Brx, true}, {0xfff0, 0xe260, Cal, true},
    {0xfff0, 0xe270, Pret, true}, {0xfff0, 0xe320, Ret, false}, {0xfff0, 0xe290, Ssy, true}, {0xfff8, 0xf0f8, Sync, false}, {0xfff0, 0xe2a0, Pbk, true},
    {0xfff0, 0xe340, Brk, false}, {0xfff0, 0xe2b0, Pcnt, true}, {0xfff0, 0xe350, Cont, false}, {0xfff8, 0xf0a8, Bar, false}};

u8 reg_add(u32 r, u32 n) { return u8(r >= 255 ? 255 : std::min(r + n, 255u)); }

/// Texture instructions list their operands in a fixed order; walk through them.
struct Operands { u32 r; u8 take() { u8 v = u8(r); r = reg_add(r, 1); return v; } };
void mask_outputs(TexOp& t, u32 mask, u32 d) {
    for (u8 c = 0; c < 4; c++) if (mask >> c & 1) { t.out_comp[t.n] = c; t.out_reg[t.n] = reg_add(d, t.n); t.n++; }
}
void decode_tex(Insn& in, u8 kind, Program& p) {
    TexOp t;
    Operands a{in.bits(8, 8)}, b{in.bits(20, 8)};
    u32 target = in.bits(0x1d, 2);
    t.slot = u16(in.bits(0x24, 13));
    t.bindless = kind == kTexB || kind == kTldB || kind == kTld4B || kind == kTxdB || kind == kTmmlB;
    auto full_coords = [&] {
        t.array = in.bits(0x1c, 1);
        t.cube = target == 3;
        t.dims = u8(t.cube ? 3 : target + 1);
        if (t.array) t.layer = a.take();
        for (int i = 0; i < t.dims; i++) t.coord[i] = a.take();
    };
    switch (kind) {
    case kTex: case kTexB: {
        full_coords();
        t.lod_mode = u8(in.bits(kind == kTexB ? 0x25 : 0x37, 2));
        t.has_offset = in.bits(kind == kTexB ? 0x24 : 0x36, 1);
        t.compare = in.bits(0x32, 1);
        if (t.bindless) t.handle = b.take();
        if (t.lod_mode >= 2) t.lod = b.take();
        if (t.has_offset) t.offset = b.take();
        if (t.compare) t.dref = b.take();
        mask_outputs(t, in.bits(0x1f, 4), in.d);
        break;
    }
    case kTld: case kTldB:
        t.kind = TexOp::Fetch;
        full_coords();
        t.multisample = in.bits(0x32, 1);
        t.has_offset = in.bits(0x23, 1);
        if (t.bindless) t.handle = b.take();
        if (in.bits(0x37, 1)) t.lod = b.take();
        if (t.has_offset) t.offset = b.take();
        if (t.multisample) t.ms = b.take();
        mask_outputs(t, in.bits(0x1f, 4), in.d);
        break;
    case kTld4: case kTld4B: {
        t.kind = TexOp::Gather;
        full_coords();
        u32 sh = kind == kTld4B ? 0x24 : 0x36;
        t.has_offset = in.bits(sh, 1);
        t.ptp = in.bits(sh + 1, 1);
        t.comp = u8(in.bits(sh + 2, 2));
        t.compare = in.bits(0x32, 1);
        if (t.bindless) t.handle = b.take();
        if (t.ptp) { t.offset = b.take(); b.take(); t.has_offset = true; }
        else if (t.has_offset) t.offset = b.take();
        if (t.compare) t.dref = b.take();
        mask_outputs(t, in.bits(0x1f, 4), in.d);
        break;
    }
    case kTxd: case kTxdB:
        t.kind = TexOp::Grad;
        t.array = in.bits(0x1c, 1);
        t.cube = target == 3;
        t.dims = u8(t.cube ? 3 : target + 1);
        if (t.bindless) t.handle = a.take();
        for (int i = 0; i < t.dims; i++) t.coord[i] = a.take();
        t.layer_has_offset = in.bits(0x23, 1);
        if (t.array || t.layer_has_offset) t.layer = a.take();
        t.grad = u8(b.r);
        mask_outputs(t, in.bits(0x1f, 4), in.d);
        break;
    case kTmml: case kTmmlB:
        t.kind = TexOp::Lod;
        full_coords();
        if (t.bindless) t.handle = b.take();
        mask_outputs(t, in.bits(0x1f, 4), in.d);
        break;
    case kTexs: case kTlds: {
        u32 tg = in.bits(0x35, 4), sel = in.bits(0x32, 3), d1 = in.bits(0x1c, 8);
        u8 a0 = u8(a.r), a1 = reg_add(a.r, 1), b0 = u8(b.r), b1 = reg_add(b.r, 1);
        auto xy = [&](u8 x, u8 y) { t.coord[0] = x; t.coord[1] = y; };
        if (kind == kTexs) switch (tg) {
        case 0: t.dims = 1; t.coord[0] = a0; t.lod_mode = 1; break;
        case 1: xy(a0, b0); break;
        case 2: xy(a0, b0); t.lod_mode = 1; break;
        case 3: xy(a0, a1); t.lod_mode = 3; t.lod = b0; break;
        case 4: xy(a0, a1); t.compare = true; t.dref = b0; break;
        case 5: xy(a0, a1); t.lod_mode = 3; t.lod = b0; t.compare = true; t.dref = b1; break;
        case 6: xy(a0, a1); t.lod_mode = 1; t.compare = true; t.dref = b0; break;
        case 7: case 8: t.array = true; t.layer = a0; xy(a1, b0); t.lod_mode = tg == 8; break;
        case 9: t.array = true; t.layer = a0; xy(a1, b0); t.lod_mode = 1; t.compare = true; t.dref = b1; break;
        case 10: case 11: t.dims = 3; xy(a0, a1); t.coord[2] = b0; t.lod_mode = tg == 11; break;
        case 12: case 13: t.dims = 3; t.cube = true; xy(a0, a1); t.coord[2] = b0; if (tg == 13) { t.lod_mode = 3; t.lod = b1; } break;
        } else {
            t.kind = TexOp::Fetch;
            switch (tg) {
            case 0: t.dims = 1; t.coord[0] = a0; break;
            case 1: t.dims = 1; t.coord[0] = a0; t.lod = b0; break;
            case 2: xy(a0, b0); break;
            case 4: xy(a0, a1); t.has_offset = true; t.offset = b0; break;
            case 5: xy(a0, a1); t.lod = b0; break;
            case 6: xy(a0, a1); t.multisample = true; t.ms = b0; break;
            case 7: t.dims = 3; xy(a0, a1); t.coord[2] = b0; break;
            case 8: t.array = true; t.layer = a0; xy(a1, b0); break;
            case 12: xy(a0, a1); t.lod = b0; t.has_offset = true; t.offset = b1; break;
            }
        }
        static const u8 one[] = {1, 2, 4, 8, 3, 9, 10, 12}, two[] = {7, 11, 13, 14, 15, 0, 0, 0};
        u32 mask = d1 == 255 ? one[sel] : two[sel];
        for (u8 c = 0; c < 4; c++) if (mask >> c & 1) { t.out_comp[t.n] = c; t.out_reg[t.n] = t.n < 2 ? reg_add(in.d, t.n) : reg_add(d1, t.n - 2u); t.n++; }
        break;
    }
    case kTld4s: {
        t.kind = TexOp::Gather;
        t.comp = u8(in.bits(0x34, 2));
        t.has_offset = in.bits(0x33, 1);
        t.compare = in.bits(0x32, 1);
        t.coord[0] = a.take(); 
        if (t.has_offset || t.compare) { t.coord[1] = a.take(); if (t.has_offset) t.offset = b.take(); if (t.compare) t.dref = b.take(); }
        else t.coord[1] = b.take();
        u32 d1 = in.bits(0x1c, 8);
        for (u8 c = 0; c < 4; c++) { t.out_comp[c] = c; t.out_reg[c] = c < 2 ? reg_add(in.d, c) : reg_add(d1, c - 2u); }
        t.n = 4;
        break;
    }
    }
    in.f = u32(p.tex.size());
    p.tex.push_back(t);
}
constexpr u32 kSign = 0x80000000, kAbs = 0x7fffffff;

void decode_fields(Insn& in, const Pattern& pat, Program& p) {
    u64 raw = in.raw;
    auto bit = [&](u32 b) { return u32(raw >> b & 1); };
    in.fn = pat.fn;
    in.d = u8(in.bits(0, 8)); in.a = u8(in.bits(8, 8)); in.b = u8(in.bits(20, 8)); in.c = u8(in.bits(39, 8));
    auto constant = [&](Insn::Kind& k) { k = Insn::Cbuf; in.cb = u8(in.bits(0x22, 5)); in.cbo = u16(in.bits(0x14, 14) * 4); };
    auto immediate = [&] {
        in.bk = Insn::Imm;
        u32 v = in.bits(0x14, 19) | bit(56) << 19;
        bool fl = pat.kind == kFloat || pat.kind == kFadd || pat.kind == kFmul || pat.kind == kFfma || pat.kind == kFset || pat.kind == kFsetp ||
                  pat.kind == kFmnmx || pat.kind == kRro || pat.kind == kF2f || pat.kind == kDadd || pat.kind == kDmul || pat.kind == kDfma ||
                  pat.kind == kDset || pat.kind == kDsetp || pat.kind == kDmnmx;
        in.imm = fl ? v << 12 : u32(s32(v << 12) >> 12);
        if (pat.kind == kXmad) in.imm = in.bits(0x14, 16);
    };
    switch (pat.form) {
    case RC: case RCR: constant(in.bk); break;
    case RI: case RIR: immediate(); break;
    case RRcb: in.b = in.c; constant(in.ck); break;
    default: break;
    }
    auto mod_a = [&](u32 abs, u32 neg) { if (abs) in.and_a = kAbs; if (neg) in.xor_a = kSign; };
    auto mod_b = [&](u32 abs, u32 neg) { if (abs) in.and_b = kAbs; if (neg) in.xor_b = kSign; };
    auto imm32 = [&] { in.bk = Insn::Imm; in.imm = in.bits(0x14, 32); };
    switch (pat.kind) {
    case kFadd: mod_a(bit(0x2e), bit(0x30)); mod_b(bit(0x31), bit(0x2d)); in.f = bit(0x32); break;
    case kDadd: case kDmnmx: mod_a(bit(0x2e), bit(0x30)); mod_b(bit(0x31), bit(0x2d)); break;
    case kFmnmx: mod_a(bit(0x2e), bit(0x30)); mod_b(bit(0x31), bit(0x2d)); in.f = in.bits(0x27, 4); break;
    case kFmul: mod_a(0, bit(0x30)); in.f = bit(0x32) | bit(0x2d) << 1 | in.bits(0x29, 3) << 4; break;
    case kDmul: mod_a(0, bit(0x30)); break;
    case kFfma: mod_a(0, bit(0x30)); in.xor_c = bit(0x31) ? kSign : 0; in.f = bit(0x32) | bit(0x36) << 1; break;
    case kDfma: mod_a(0, bit(0x30)); in.xor_c = bit(0x31) ? kSign : 0; break;
    case kFset: case kDset: mod_a(bit(0x36), bit(0x2b)); mod_b(bit(0x2c), bit(0x35)); break;
    case kFsetp: case kDsetp: mod_a(bit(7), bit(0x2b)); mod_b(bit(0x2c), bit(6)); break;
    case kMufu: mod_a(bit(0x2e), bit(0x30)); in.f = bit(0x32); break;
    case kRro: case kF2f: mod_b(bit(0x31), bit(0x2d)); break;
    case kInv: in.xor_b = bit(0x28) ? ~0u : 0; break;
    case kIadd: case kIscadd: {
        // Negation is inversion plus one; negating both operands encodes a + b + 1.
        bool na = bit(0x31), nb = bit(0x30);
        if (na && nb) in.f = 1 << 3;
        else { in.xor_a = na ? ~0u : 0; in.xor_b = nb ? ~0u : 0; in.f = u32(na || nb) << 3; }
        in.f |= bit(0x2f);
        if (pat.kind == kIadd) in.f |= bit(0x2b) << 1 | bit(0x32) << 2;
        break;
    }
    case kImul: in.f = bit(0x27) | bit(0x28) << 1 | bit(0x29) << 2; break;
    case kImad: in.f = bit(0x36) | bit(0x30) << 1 | bit(0x35) << 2 | bit(0x34) << 3 | bit(0x33) << 4; break;
    case kXmad: {
        bool cb = pat.form == RCR || pat.form == RRcb;
        u32 mode = in.bits(0x32, cb ? 2 : 3), psl = 0, h1b = 0, x = cb ? bit(0x36) : bit(0x26);
        if (pat.form != RRcb) psl = in.bits(pat.form == RCR ? 0x37 : 0x24, 2);
        if (pat.form != RIR) h1b = bit(cb ? 0x34 : 0x23);
        in.f = mode | (psl & 1) << 3 | (psl >> 1) << 4 | bit(0x30) << 5 | bit(0x31) << 6 | bit(0x35) << 7 | h1b << 8 | x << 9 | bit(0x2f) << 10;
        break;
    }
    case kLop: in.xor_a = bit(0x27) ? ~0u : 0; in.xor_b = bit(0x28) ? ~0u : 0; in.f = in.bits(0x29, 2) | bit(0x2f) << 2 | in.bits(0x2c, 2) << 3 | in.bits(0x30, 3) << 5; break;
    case kShf: in.f = u32((raw >> 48 & 0xf00) == 0xb00 || (raw >> 48 & 0xf00) == 0x600) | bit(0x30) << 1 | bit(0x32) << 2 | u32(in.bits(0x25, 2) == 3) << 3 | u32(in.bits(0x25, 2) >= 2) << 4; break;
    case kMov32: imm32(); break;
    case kLop32: imm32(); in.xor_a = bit(0x37) ? ~0u : 0; in.xor_b = bit(0x38) ? ~0u : 0; in.f = in.bits(0x35, 2) | bit(0x34) << 2 | 7 << 5; break;
    case kFadd32: imm32(); mod_a(bit(0x36), bit(0x38)); mod_b(bit(0x39), bit(0x35)); break;
    case kFfma32: imm32(); in.c = in.d; mod_a(0, bit(0x38)); in.xor_c = bit(0x39) ? kSign : 0; in.f = bit(0x37) | bit(0x36) << 1; break;
    case kIadd32: imm32(); in.xor_a = bit(0x38) ? ~0u : 0; in.f = bit(0x34) | bit(0x35) << 1 | bit(0x36) << 2 | bit(0x38) << 3; break;
    case kFmul32: imm32(); in.f = bit(0x37) | bit(0x36) << 1; break;
    case kImul32: imm32(); in.f = bit(0x35) | bit(0x36) << 1 | bit(0x37) << 2; break;
    case kMem24: in.off = s32(in.bits(0x14, 24) << 8) >> 8; break;
    case kMem32: in.off = s32(in.bits(0x14, 32)); break;
    case kAtom: in.off = s32(in.bits(0x1c, 20) << 12) >> 12; in.f = in.bits(0x34, 4) | in.bits(0x31, 3) << 4 | bit(0x30) << 8; break;
    case kAtomCas: in.off = s32(in.bits(0x1c, 20) << 12) >> 12; in.f = 15 | (in.bits(0x31, 3) == 1 ? 2u : 0u) << 4 | bit(0x30) << 8; break;
    case kAtoms: { u32 ty = in.bits(0x1c, 3); in.off = s32(in.bits(0x1e, 22) << 10) >> 8; in.f = in.bits(0x34, 4) | (ty == 3 ? 5 : ty) << 4; break; }
    case kAtomsCas: in.off = s32(in.bits(0x1e, 22) << 10) >> 8; in.f = 15 | (bit(0x34) ? 2u : 0u) << 4; break;
    case kRed: in.b = in.d; in.d = 255; in.off = s32(in.bits(0x1c, 20) << 12) >> 12; in.f = in.bits(0x17, 3) | in.bits(0x14, 3) << 4 | bit(0x30) << 8; break;
    case kSurf: in.f = in.bits(0x20, 4) | bit(0x33) << 4 | bit(0x34) << 5; break;
    case kIpa: {
        u32 mode = in.bits(0x36, 2), slot = in.bits(0x1c, 10) / 4;
        in.f = slot | u32(mode == 2) << 8 | u32((mode & 1) && in.b != 255) << 9 | bit(0x33) << 10 | bit(0x26) << 11 | u32(in.bits(0x34, 2) == 2) << 12;
        break;
    }
    default: if (pat.kind >= kTex && pat.kind <= kTmmlB) decode_tex(in, pat.kind, p);
    }
    if (pat.fn == ldg || pat.fn == ld || pat.fn == tex || pat.fn == txq || pat.fn == suld || pat.fn == atom || pat.fn == suatom) p.reads_memory = true;
    if (pat.fn == stg || pat.fn == st || pat.fn == atom || pat.fn == sust || pat.fn == suatom) p.stores = true;
}
void bad_instruction(Exec& e, const Insn&, u64 m) { e.active &= ~m; if (!e.uniform) return; }

/// Finds how a fragment input is interpolated from the shader header.
Program::Interp header_interp(const Program& p, u32 slot) {
    if (slot < 32) return slot >= 28 ? Program::Linear : Program::Flat;
    if (slot < 192) {
        u32 k = slot - 32, two;
        if (slot < 160) two = p.header[6 + k / 16] >> (2 * (k % 16)) & 3;
        else if (slot >= 168) return Program::Linear;
        else two = p.header[14] >> (2 * ((slot - 160) & 7)) & 3;
        return Program::Interp(two == 0 ? u32(Program::Flat) : two);
    }
    if (slot >= 192 && slot < 232) {
        u32 k = slot - 192;
        u32 two = p.header[15 + k / 16] >> (2 * (k % 16)) & 3;
        return slot < 192 ? Program::Flat : Program::Interp(two == 0 ? u32(Program::Perspective) : two);
    }
    return Program::Flat;
}
} // namespace

const char* op_name(const Insn& in) {
#define N(f) {f, #f}
    static const std::unordered_map<InsnFn, const char*> names = {
        N(bfe), N(popc), N(iadd), N(iscadd), N(imnmx), N(shr), N(flo), N(imul), N(lop), N(shl), N(dmnmx), N(fadd), N(fmnmx), N(fmul), N(dadd), N(dmul),
        N(rro), N(mov), N(sel), N(f2f), N(f2i), N(i2f), N(i2i), N(ffma), N(fcmp), N(fset), N(fsetp), N(dset), N(dsetp), N(dfma), N(imad), N(icmp), N(iset),
        N(isetp), N(bfi), N(xmad), N(shf), N(mufu), N(pset), N(psetp), N(nop), N(s2r), N(vote), N(fswzadd), N(ldc), N(ldl), N(lds), N(stl), N(sts), N(ldg),
        N(stg), N(ld), N(st), N(ald), N(ast), N(al2p), N(isberd), N(ipa), N(atom), N(atoms), N(pixld), N(shfl), N(out_op), N(tex), N(txq), N(sust), N(suld),
        N(suatom)};
#undef N
    auto it = names.find(in.fn);
    return it == names.end() ? "unknown" : it->second;
}

std::unique_ptr<Program> decode_program(const AddressSpace& as, u64 addr, bool compute, u64 segment) {
    static const std::vector<Pattern> patterns = make_patterns();
    static std::atomic<u64> serial{0};
    auto p = std::make_unique<Program>();
    p->serial = ++serial;
    p->addr = addr;
    p->compute = compute;
    std::fill(std::begin(p->input_index), std::end(p->input_index), s16(-1));
    u64 code = addr;
    if (!compute) { as.read(addr, p->header, 80); code += 80; p->local_size = ((p->header[1] & 0xffffff) + (p->header[2] & 0xffffff)) & 0xffffff; }
    if (p->local_size > 1u << 20) { p->problem = "unreasonable shader header"; return p; }
    // Code comes in groups of four words, the first of which only holds scheduling hints.
    // Library routines, called by their absolute place in the code segment, are appended after the program itself.
    u32 first = 0, main_size = 0;
    std::vector<std::pair<u64, u32>> routines;
    std::vector<std::pair<u32, u64>> calls;
    size_t next_call = 0;
    const u64 main_code = code;
    auto address = [&](u32 i) { i -= first; return code + (u64(i / 3) * 4 + i % 3 + 1) * 8; };
    auto index = [&](s64 byte) { s64 w = byte >> 3, g = w >> 2, k = (w & 3) ? (w & 3) - 1 : 0; return first + u32(std::clamp<s64>(g * 3 + k, 0, 1 << 20)); };
    u32 reach = 0, limit = 1u << 16;
    bool indirect = false;
  again:
    for (u32 i = first; i < first + limit; i++) {
        Insn in;
        u64 at = address(i);
        if (!as.ptr(at)) { p->problem = "shader code is not mapped"; return p; }
        as.read(at, &in.raw, 8);
        in.pred = u8(in.bits(16, 3)); in.pneg = in.bits(19, 1);
        u16 top = u16(in.raw >> 48);
        s64 rel = s64(at - code) + 8;
        bool found = false;
        if ((top & 0xfff0) == 0xe220 && !in.bits(5, 1)) {
            in.flow = Cal; in.pred = 7; in.pneg = false;
            calls.push_back({i, segment + in.bits(20, 32)});
            found = true;
        } else for (auto& f : flow_patterns) {
            if ((top & f.mask) != f.value) continue;
            found = true;
            in.flow = f.flow;
            in.a = u8(in.bits(8, 8));
            if (f.flow != Ssy && f.flow != Pbk && f.flow != Pcnt && f.flow != Pret && f.flow != Cal && f.flow != Bar) in.cond = u8(in.bits(0, 5) & 15);
            if (f.flow == Ssy || f.flow == Pbk || f.flow == Pcnt || f.flow == Pret || f.flow == Cal) { in.pred = 7; in.pneg = false; }     // never conditional
            if (f.target) {
                s64 to = rel + (s32(in.bits(20, 24) << 8) >> 8);
                in.target = index(to);
                if (f.flow == Brx) { indirect = true; in.off = s32(to); }
                else reach = std::max(reach, in.target);
            }
            if (f.flow == Kil) p->kills = true;
            if (f.flow == Bar) { if (in.bits(0x20, 8) != 0x80) in.flow = Plain, in.fn = nop; else p->fine_barrier = true; }
            break;
        }
        if (!found) for (auto& pat : patterns) {
            if ((top & pat.mask) != pat.value) continue;
            decode_fields(in, pat, *p);
            found = true;
            break;
        }
        if (!found) {
            in.fn = bad_instruction;
            if (p->problem.empty()) { char s[64]; std::snprintf(s, sizeof s, "unknown shader instruction 0x%016llx", (unsigned long long)in.raw); p->problem = s; }
        }
        p->insns.push_back(in);
        bool ends = in.pred == 7 && !in.pneg && in.cond == 15 && (in.flow == Exit || in.flow == Bra || in.flow == Sync || in.flow == Brk || in.flow == Cont || in.flow == Ret || in.flow == Brx);
        if (ends && i >= reach && (!indirect || (in.flow == Bra && in.target == i))) break;
    }
    if (!main_size) main_size = u32(p->insns.size());
    for (; next_call < calls.size(); next_call++) {
        auto [from, to] = calls[next_call];
        auto known = std::find_if(routines.begin(), routines.end(), [&, t = to](auto& q) { return q.first == t; });
        if (known != routines.end()) { p->insns[from].target = known->second; continue; }
        if (routines.size() == 32) { p->problem = "too many shader routines"; return p; }
        first = reach = u32(p->insns.size());
        code = to;
        routines.push_back({to, first});
        p->insns[from].target = first;
        next_call++;
        goto again;
    }
    if (indirect) p->problem = "shader uses a jump table";
    first = 0;
    code = main_code;
    u64 bytes = address(main_size - 1) + 8 - addr;
    p->code.resize(bytes);
    as.read(addr, p->code.data(), bytes);
    if (!compute) {
        u32 stage = p->header[0] >> 10 & 15;
        auto want = [&](u32 slot) {
            slot &= 255;
            if (p->input_index[slot] >= 0) return;
            p->input_index[slot] = s16(p->inputs.size());
            p->inputs.push_back({u16(slot), header_interp(*p, slot)});
        };
        bool in_used[256] = {}, out_used[256] = {};
        for (Insn& in : p->insns) {
            if (in.fn == ipa) {
                if (in.f & 1 << 11) { for (u32 s = 32; s < 160; s++) if (p->header[6 + (s - 32) / 16] >> (2 * ((s - 32) % 16)) & 3) want(s); }
                else want(in.f & 255);
            }
            if (in.fn == ald || in.fn == ast) {
                bool* u = in.fn == ald ? in_used : out_used;
                if (in.a != 255) for (u32 s = 32; s < 160; s++) u[s] = true;
                for (u32 w = 0; w <= in.bits(0x2f, 2); w++) u[(in.bits(20, 10) / 4 + w) & 255] = true;
            }
        }
        for (Insn& in : p->insns) if (in.fn == ipa && !(in.f & 1 << 11)) {
            int k = p->input_index[in.f & 255];
            if (p->inputs[size_t(k)].mode == Program::Flat) in.f = (in.f & ~512u) | 256;      // shading model overrides the instruction
            else if (in.f & 256) in.f &= ~256u;
        }
        for (u32 s = 0; s < 256; s++) { if (in_used[s]) p->attr_in.push_back(u16(s)); if (out_used[s]) p->attr_out.push_back(u16(s)); }
        if (stage == 5) { p->writes_mask = p->header[19] & 1; p->writes_depth = p->header[19] >> 1 & 1; }
    }
    p->ok = p->problem.empty();
    return p;
}
} // namespace gpu
