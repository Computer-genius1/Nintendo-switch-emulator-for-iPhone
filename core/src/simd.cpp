// AArch64 floating-point, Advanced SIMD and cryptographic instructions.
#include "cpu.h"
#include <algorithm>
#include <cmath>
#include <limits>

namespace a64 {
bool cond(const CpuState& s, u32 cc);

static inline u32 bits(u32 i, int lo, int n) { return (i >> lo) & ((1u << n) - 1); }
static inline s64 sx(u64 v, int n) { return s64(v << (64 - n)) >> (64 - n); }
static inline u64 mask(int n) { return n >= 64 ? ~0ull : (1ull << n) - 1; }
#define RD (i & 31)
#define RN (i >> 5 & 31)
#define RM (i >> 16 & 31)
#define Q (i >> 30 & 1)
#define U (i >> 29 & 1)

/// Element access; `sz` is log2 of the element size in bytes.
static inline u64 get(const V128& v, u32 sz, u32 n) {
    switch (sz) { case 0: return v.b[n]; case 1: return v.h[n]; case 2: return v.s[n]; default: return v.d[n]; }
}
static inline void put(V128& v, u32 sz, u32 n, u64 x) {
    switch (sz) { case 0: v.b[n] = x; break; case 1: v.h[n] = x; break; case 2: v.s[n] = x; break; default: v.d[n] = x; }
}
static inline u64 getx(const V128& v, u32 sz, u32 n, bool uns) {
    u64 e = get(v, sz, n);
    return uns ? e : u64(sx(e, 8 << sz));
}

// ---------------------------------------------------------------- Floating point
template <class T> struct FT;
template <> struct FT<float>  { using B = u32; static constexpr int frac = 23, bias = 127, exp = 255; };
template <> struct FT<double> { using B = u64; static constexpr int frac = 52, bias = 1023, exp = 2047; };
template <class T> using B = typename FT<T>::B;
template <class T> static inline B<T> raw(T v) { B<T> b; std::memcpy(&b, &v, sizeof v); return b; }
template <class T> static inline T fp(B<T> b) { T v; std::memcpy(&v, &b, sizeof v); return v; }
template <class T> static constexpr B<T> kSign = B<T>(1) << (sizeof(T) * 8 - 1);
template <class T> static constexpr B<T> kQuiet = B<T>(1) << (FT<T>::frac - 1);
template <class T> static inline T default_nan() { return fp<T>(B<T>(FT<T>::exp) << FT<T>::frac | kQuiet<T>); }
template <class T> static inline bool snan(T v) { return std::isnan(v) && !(raw(v) & kQuiet<T>); }
template <class T> static inline T quiet(T v) { return fp<T>(raw(v) | kQuiet<T>); }
template <class T> static inline T fneg(T v) { return fp<T>(raw(v) ^ kSign<T>); }
template <class T> static inline T fabs_(T v) { return fp<T>(raw(v) & ~kSign<T>); }
template <class T> [[gnu::noinline]] static T nan2(T a, T b) {
    if (snan(a)) return quiet(a);
    if (snan(b)) return quiet(b);
    return std::isnan(a) ? a : b;
}
template <class T, class F> static inline T op2(T a, T b, F f) {
    T r = f(a, b);
    if (std::isnan(r)) [[unlikely]] return std::isnan(a) || std::isnan(b) ? nan2(a, b) : default_nan<T>();
    return r;
}
template <class T> static T fadd(T a, T b) { return op2(a, b, [](T x, T y) { return x + y; }); }
template <class T> static T fsub(T a, T b) { return op2(a, b, [](T x, T y) { return x - y; }); }
template <class T> static T fmul(T a, T b) { return op2(a, b, [](T x, T y) { return x * y; }); }
template <class T> static T fdiv(T a, T b) { return op2(a, b, [](T x, T y) { return x / y; }); }
template <class T> static bool inf_times_zero(T a, T b) { return (std::isinf(a) && b == 0) || (std::isinf(b) && a == 0); }
template <class T> static T fmulx(T a, T b) {
    if (inf_times_zero(a, b)) return std::signbit(a) != std::signbit(b) ? T(-2) : T(2);
    return fmul(a, b);
}
template <class T> static T fmax(T a, T b) {
    if (std::isnan(a) || std::isnan(b)) return nan2(a, b);
    if (a == 0 && b == 0) return fp<T>(raw(a) & raw(b));
    return a > b ? a : b;
}
template <class T> static T fmin(T a, T b) {
    if (std::isnan(a) || std::isnan(b)) return nan2(a, b);
    if (a == 0 && b == 0) return fp<T>(raw(a) | raw(b));
    return a < b ? a : b;
}
template <class T, class F> static T fnm(T a, T b, F f) {
    bool qa = std::isnan(a) && !snan(a), qb = std::isnan(b) && !snan(b);
    if (qa && !std::isnan(b)) return b;
    if (qb && !std::isnan(a)) return a;
    return f(a, b);
}
template <class T> static T fmaxnm(T a, T b) { return fnm(a, b, fmax<T>); }
template <class T> static T fminnm(T a, T b) { return fnm(a, b, fmin<T>); }
/// acc + a * b with a single rounding.
template <class T> static T fmadd(T acc, T a, T b) {
    T r = std::fma(a, b, acc);
    if (!std::isnan(r)) [[likely]] return r;
    if (snan(acc)) return quiet(acc);
    if (snan(a)) return quiet(a);
    if (snan(b)) return quiet(b);
    if (inf_times_zero(a, b)) return default_nan<T>();
    if (std::isnan(acc)) return acc;
    if (std::isnan(a)) return a;
    if (std::isnan(b)) return b;
    return default_nan<T>();
}
template <class T> static T fsqrt(T a) {
    if (std::isnan(a)) return quiet(a);
    return a < 0 ? default_nan<T>() : std::sqrt(a);
}
template <class T> static T step(T a, T b, T k, bool half) {   // FRECPS / FRSQRTS
    a = fneg(a);
    if (std::isnan(a) || std::isnan(b)) return nan2(a, b);
    if (inf_times_zero(a, b)) return half ? T(1.5) : T(2);
    // (3 - ab) / 2 is evaluated as a fused operation, halving exactly at the end.
    if (!half) return std::fma(a, b, k);
    if (std::fabs(a) < std::fabs(b)) std::swap(a, b);   // halve the larger operand so no bits are lost
    return std::fma(a / 2, b, k / 2);
}
enum Round { Nearest = 0, Plus = 1, Minus = 2, Zero = 3, Away = 4 };
template <class T> static T round_int(T v, int mode) {
    if (std::isnan(v)) return quiet(v);
    T r;
    switch (mode) {
    case Nearest: r = std::nearbyint(v); break;
    case Plus: r = std::ceil(v); break;
    case Minus: r = std::floor(v); break;
    case Zero: r = std::trunc(v); break;
    default: r = std::round(v); break;
    }
    return std::copysign(r, v);
}
template <class T> static u64 to_int(T v, int mode, bool uns, bool w64, int fbits = 0) {
    if (std::isnan(v)) return 0;
    double d = round_int(std::ldexp(double(v), fbits), mode);
    if (uns) {
        if (d <= 0) return 0;
        if (w64) return d >= 18446744073709551616.0 ? ~0ull : u64(d);
        return d >= 4294967296.0 ? 0xffffffffull : u64(d);
    }
    if (w64) return d >= 9223372036854775808.0 ? u64(INT64_MAX) : d < -9223372036854775808.0 ? u64(INT64_MIN) : u64(s64(d));
    return d >= 2147483648.0 ? 0x7fffffffull : d < -2147483648.0 ? 0x80000000ull : u64(u32(s32(d)));
}
template <class T> static T from_int(u64 v, bool uns, bool w64, int fbits = 0) {
    T r = uns ? (w64 ? T(v) : T(u32(v))) : (w64 ? T(s64(v)) : T(s32(v)));
    return fbits ? std::ldexp(r, -fbits) : r;
}
static double s2d(float f) {
    if (std::isnan(f)) { u32 b = raw(f); return fp<double>(u64(b >> 31) << 63 | 0x7ff8ull << 48 | u64(b & 0x3fffff) << 29); }
    return f;
}
static float d2s(double d) {
    if (std::isnan(d)) { u64 b = raw(d); return fp<float>(u32(b >> 63) << 31 | 0x7fc00000u | u32(b >> 29 & 0x3fffff)); }
    return float(d);
}
static float d2s_odd(double d) {   // FCVTXN: round to odd
    if (std::isnan(d)) return d2s(d);
    float f = float(d);
    if (std::isinf(d) || double(f) == d) return f;
    u32 b = raw(f);
    if (std::fabs(double(f)) > std::fabs(d)) b--;   // back to truncation
    return fp<float>(b | 1);
}
static double h2d(u16 h) {
    u32 e = h >> 10 & 31, m = h & 0x3ff;
    u64 s = u64(h >> 15) << 63;
    if (e == 31) return fp<double>(s | 0x7ffull << 52 | (m ? u64(m | 0x200) << 42 : 0));
    double v = e ? std::ldexp(double(m | 0x400), int(e) - 25) : std::ldexp(double(m), -24);
    return fp<double>(raw(v) | s);
}
static u16 d2h(double d) {
    u64 b = raw(d);
    u16 s = b >> 63 << 15;
    if (std::isnan(d)) return s | 0x7e00 | (b >> 42 & 0x1ff);
    d = std::fabs(d);
    if (d >= 65520.0) return s | 0x7c00;
    if (d < std::ldexp(1.0, -14)) return s | u16(std::nearbyint(std::ldexp(d, 24)));
    int e; double m = std::frexp(d, &e);          // d = m * 2^e, m in [0.5, 1)
    u32 r = u32(std::nearbyint(std::ldexp(m, 11)));  // may round up to 2048, which carries correctly
    return s | u16(((e + 14) << 10) + (r - 1024));
}
/// Shared 8-bit estimate tables from the architecture's RecipEstimate / RecipSqrtEstimate.
static u32 recip_est(u32 a) { a = a * 2 + 1; u32 b_ = (1u << 19) / a; return (b_ + 1) / 2; }
static u32 rsqrt_est(u32 a) {
    a = a < 256 ? a * 2 + 1 : ((a >> 1 << 1) + 1) * 2;
    u32 b_ = 512;
    while (a * (b_ + 1) * (b_ + 1) < (1u << 28)) b_++;
    return (b_ + 1) / 2;
}
template <class T> static T frecpe(T v) {
    using I = B<T>; constexpr int F = FT<T>::frac;
    if (std::isnan(v)) return quiet(v);
    I s = raw(v) & kSign<T>;
    if (std::isinf(v)) return fp<T>(s);
    if (v == 0) return fp<T>(s | I(FT<T>::exp) << F);
    if (std::fabs(v) < std::ldexp(T(1), -FT<T>::bias - 1)) return fp<T>(s | I(FT<T>::exp) << F);
    int e = raw(v) >> F & FT<T>::exp;
    I m = raw(v) & ((I(1) << F) - 1);
    if (!e) { if (m >> (F - 1) & 1) m = m << 1; else { e = -1; m = m << 2; } m &= (I(1) << F) - 1; }
    u32 est = recip_est(256 | u32(m >> (F - 8)));
    int re = 2 * FT<T>::bias - 1 - e;
    I rm = I(est & 255) << (F - 8);
    if (re == 0) rm = rm >> 1 | I(1) << (F - 1);
    else if (re == -1) { rm = rm >> 2 | I(1) << (F - 2); re = 0; }
    return fp<T>(s | I(re) << F | rm);
}
template <class T> static T frsqrte(T v) {
    using I = B<T>; constexpr int F = FT<T>::frac;
    if (std::isnan(v)) return quiet(v);
    if (v == 0) return fp<T>((raw(v) & kSign<T>) | I(FT<T>::exp) << F);
    if (v < 0) return default_nan<T>();
    if (std::isinf(v)) return 0;
    int e = raw(v) >> F & FT<T>::exp;
    I m = raw(v) & ((I(1) << F) - 1);
    if (!e) { while (!(m >> (F - 1) & 1)) { m <<= 1; e--; } m = (m << 1) & ((I(1) << F) - 1); }
    u32 idx = (e & 1) ? 128 | u32(m >> (F - 7)) : 256 | u32(m >> (F - 8));
    u32 est = rsqrt_est(idx);
    int re = (3 * FT<T>::bias - 1 - e) / 2;
    return fp<T>(I(re) << F | I(est & 255) << (F - 8));
}
template <class T> static T frecpx(T v) {
    using I = B<T>; constexpr int F = FT<T>::frac;
    if (std::isnan(v)) return quiet(v);
    I e = raw(v) >> F & FT<T>::exp;
    return fp<T>((raw(v) & kSign<T>) | (e ? ~e & I(FT<T>::exp) : I(FT<T>::exp - 1)) << F);
}
static u64 expand_imm(u32 imm8, bool dbl) {
    u64 s = imm8 >> 7, b6 = imm8 >> 6 & 1, lo = imm8 & 0x3f;
    return dbl ? s << 63 | (b6 ? 0xffull : 0x100ull) << 54 | lo << 48 : s << 31 | (b6 ? 0x1full : 0x20ull) << 25 | lo << 19;
}

template <class T> static inline T fr(Cpu& c, u32 r) { T v; std::memcpy(&v, &c.st.v[r], sizeof v); return v; }
template <class T> static inline void fw(Cpu& c, u32 r, T v) { V128 o{}; std::memcpy(&o, &v, sizeof v); c.st.v[r] = o; }

template <class T> static void fp_dp2(Cpu& c, u32 i) {
    T a = fr<T>(c, RN), b = fr<T>(c, RM), r;
    switch (bits(i, 12, 4)) {
    case 0: r = fmul(a, b); break;   case 1: r = fdiv(a, b); break;
    case 2: r = fadd(a, b); break;   case 3: r = fsub(a, b); break;
    case 4: r = fmax(a, b); break;   case 5: r = fmin(a, b); break;
    case 6: r = fmaxnm(a, b); break; case 7: r = fminnm(a, b); break;
    default: r = fneg(fmul(a, b)); break;
    }
    fw(c, RD, r);
}
template <class T> static void fp_dp3(Cpu& c, u32 i) {
    T n = fr<T>(c, RN), m = fr<T>(c, RM), a = fr<T>(c, bits(i, 10, 5));
    bool o1 = i >> 21 & 1, o0 = i >> 15 & 1;
    if (o1) a = fneg(a);
    if (o1 != o0) n = fneg(n);
    fw(c, RD, fmadd(a, n, m));
}
template <class T> static void fp_dp1(Cpu& c, u32 i) {
    T a = fr<T>(c, RN);
    constexpr bool dbl = sizeof(T) == 8;
    u32 op = bits(i, 15, 6), rm = c.st.fpcr >> 22 & 3;
    switch (op) {
    case 0: fw(c, RD, a); break;
    case 1: fw(c, RD, fabs_(a)); break;
    case 2: fw(c, RD, fneg(a)); break;
    case 3: fw(c, RD, fsqrt(a)); break;
    case 4: if constexpr (dbl) fw(c, RD, d2s(a)); break;
    case 5: if constexpr (!dbl) fw(c, RD, s2d(a)); break;
    case 7: fw<u16>(c, RD, d2h(dbl ? double(a) : s2d(a))); break;
    case 12: fw(c, RD, round_int(a, Away)); break;
    case 14: case 15: fw(c, RD, round_int(a, rm)); break;
    default: fw(c, RD, round_int(a, op - 8)); break;
    }
}
static void fcvt_from_half(Cpu& c, u32 i) {
    double d = h2d(c.st.v[RN].h[0]);
    if (bits(i, 15, 2)) fw(c, RD, d); else fw(c, RD, d2s(d));
}
template <class T> static void compare(Cpu& c, T a, T b) {
    c.st.set_nzcv(std::isnan(a) || std::isnan(b) ? 3u << 28 : a == b ? 6u << 28 : a < b ? 8u << 28 : 2u << 28);
}
template <class T> static void fcmp(Cpu& c, u32 i) { compare<T>(c, fr<T>(c, RN), i >> 3 & 1 ? T(0) : fr<T>(c, RM)); }
template <class T> static void fccmp(Cpu& c, u32 i) {
    if (cond(c.st, bits(i, 12, 4))) compare<T>(c, fr<T>(c, RN), fr<T>(c, RM)); else c.st.set_nzcv(i << 28);
}
template <class T> static void fcsel(Cpu& c, u32 i) { fw(c, RD, cond(c.st, bits(i, 12, 4)) ? fr<T>(c, RN) : fr<T>(c, RM)); }
static void fmov_imm(Cpu& c, u32 i) {
    if (i >> 22 & 1) fw<u64>(c, RD, expand_imm(bits(i, 13, 8), true)); else fw<u32>(c, RD, expand_imm(bits(i, 13, 8), false));
}
template <class T> static void fp_int(Cpu& c, u32 i) {   // conversions between FP and integer registers
    bool sf = i >> 31;
    u32 rmode = bits(i, 19, 2), op = bits(i, 16, 3);
    auto wx = [&](u64 v) { c.st.x[RD] = v; c.st.x[31] = 0; };
    if (op == 2 || op == 3) { fw(c, RD, from_int<T>(c.st.x[RN], op & 1, sf)); return; }
    if (op == 4 || op == 5) { wx(to_int(fr<T>(c, RN), Away, op & 1, sf)); return; }
    wx(to_int(fr<T>(c, RN), rmode, op & 1, sf));
}
static void fmov_gen(Cpu& c, u32 i) {
    bool to_fp = i >> 16 & 1, sf = i >> 31, top = bits(i, 22, 2) == 2;
    if (to_fp) {
        if (top) c.st.v[RD].d[1] = c.st.x[RN];
        else if (sf) fw<u64>(c, RD, c.st.x[RN]); else fw<u32>(c, RD, c.st.x[RN]);
    } else {
        c.st.x[RD] = top ? c.st.v[RN].d[1] : sf ? c.st.v[RN].d[0] : c.st.v[RN].s[0];
        c.st.x[31] = 0;
    }
}
template <class T> static void fp_fixed(Cpu& c, u32 i) {
    bool sf = i >> 31, uns = i >> 16 & 1;
    int fb = 64 - bits(i, 10, 6);
    if (i >> 17 & 1) fw(c, RD, from_int<T>(c.st.x[RN], uns, sf, fb));
    else { c.st.x[RD] = to_int(fr<T>(c, RN), Zero, uns, sf, fb); c.st.x[31] = 0; }
}

// ---------------------------------------------------------------- Integer SIMD
static u64 sat(Cpu& c, s128 v, u32 sz, bool uns) {
    int n = 8 << sz;
    s128 lo = uns ? 0 : -(s128(1) << (n - 1)), hi = uns ? (s128(1) << n) - 1 : (s128(1) << (n - 1)) - 1;
    if (v < lo) { c.st.fpsr |= 1u << 27; v = lo; }
    if (v > hi) { c.st.fpsr |= 1u << 27; v = hi; }
    return u64(v) & mask(n);
}
static s128 wide(u64 e, bool uns) { return uns ? s128(e) : s128(s64(e)); }
/// Shift by signed amount (left if positive), optionally rounding and saturating.
[[gnu::always_inline]] static inline u64 shl_var(Cpu& c, u64 e, int sh, u32 sz, bool uns, bool rnd, bool satu) {
    int n = 8 << sz;
    s128 v = wide(e, uns);
    if (sh >= 0) {
        if (!satu) return sh >= n ? 0 : u64(v) << sh & mask(n);
        if (v == 0) return 0;
        return sat(c, sh >= n ? (v < 0 ? -(s128(1) << 100) : s128(1) << 100) : v * (s128(1) << sh), sz, uns);
    }
    sh = std::min(-sh, 100);
    if (rnd) v += s128(1) << (sh - 1);
    return u64(v >> sh) & mask(n);
}
static u64 pmul(u64 a, u64 b, int n) { u64 r = 0; for (int k = 0; k < n; k++) if (b >> k & 1) r ^= a << k; return r; }
static u64 sqdmulh(Cpu& c, u64 a, u64 b, u32 sz, bool rnd) {
    int n = 8 << sz;
    s128 p = s128(s64(a)) * s64(b) * 2;
    if (rnd) p += s128(1) << (n - 1);
    return sat(c, p >> n, sz, false);
}

/// One lane of the integer "three same" group. a and b are extended per U.
[[gnu::always_inline]] static inline u64 int3(Cpu& c, u32 op, bool uns, u32 sz, u64 a, u64 b, u64 d) {
    switch (op) {
    case 0x00: return u64((wide(a, uns) + wide(b, uns)) >> 1);
    case 0x01: return sat(c, wide(a, uns) + wide(b, uns), sz, uns);
    case 0x02: return u64((wide(a, uns) + wide(b, uns) + 1) >> 1);
    case 0x04: return u64((wide(a, uns) - wide(b, uns)) >> 1);
    case 0x05: return sat(c, wide(a, uns) - wide(b, uns), sz, uns);
    case 0x06: return (uns ? a > b : s64(a) > s64(b)) ? ~0ull : 0;
    case 0x07: return (uns ? a >= b : s64(a) >= s64(b)) ? ~0ull : 0;
    case 0x08: return shl_var(c, a, s8(b), sz, uns, false, false);
    case 0x09: return shl_var(c, a, s8(b), sz, uns, false, true);
    case 0x0a: return shl_var(c, a, s8(b), sz, uns, true, false);
    case 0x0b: return shl_var(c, a, s8(b), sz, uns, true, true);
    case 0x0c: case 0x14: return (uns ? a > b : s64(a) > s64(b)) ? a : b;
    case 0x0d: case 0x15: return (uns ? a < b : s64(a) < s64(b)) ? a : b;
    case 0x0e: return (uns ? a > b : s64(a) > s64(b)) ? a - b : b - a;
    case 0x0f: return d + ((uns ? a > b : s64(a) > s64(b)) ? a - b : b - a);
    case 0x10: return uns ? a - b : a + b;
    case 0x11: return (uns ? a == b : (a & b) != 0) ? ~0ull : 0;
    case 0x12: return uns ? d - a * b : d + a * b;
    case 0x13: return uns ? pmul(a, b, 8) : a * b;
    case 0x16: return sqdmulh(c, a, b, sz, uns);
    default: return a + b;   // ADDP
    }
}
static void three_same(Cpu& c, u32 i) {
    u32 op = bits(i, 11, 5), sz = bits(i, 22, 2);
    const V128 n = c.st.v[RN], m = c.st.v[RM], d = c.st.v[RD];
    V128 r{};
    if (op == 3) {
        for (int k = 0; k < (Q ? 2 : 1); k++) {
            u64 a = n.d[k], b = m.d[k], o = d.d[k];
            switch (U << 2 | sz) {
            case 0: r.d[k] = a & b; break;   case 1: r.d[k] = a & ~b; break;
            case 2: r.d[k] = a | b; break;   case 3: r.d[k] = a | ~b; break;
            case 4: r.d[k] = a ^ b; break;   case 5: r.d[k] = (a & o) | (b & ~o); break;   // BSL
            case 6: r.d[k] = (a & b) | (o & ~b); break;                                     // BIT
            case 7: r.d[k] = (a & ~b) | (o & b); break;                                     // BIF
            }
        }
        c.st.v[RD] = r;
        return;
    }
    u32 cnt = (Q ? 16 : 8) >> sz;
    // Only the ops whose upper operand bits matter care about extension; it must match element
    // width for bitwise tests, so CMTST/CMEQ and multiplies use the same rule harmlessly.
    bool uns = op == 0x16 ? false : U;
    if (op == 0x14 || op == 0x15 || op == 0x17) {
        for (u32 k = 0; k < cnt; k++) {
            const V128& s = k < cnt / 2 ? n : m;
            u32 p = (k % (cnt / 2)) * 2;
            put(r, sz, k, int3(c, op, uns, sz, getx(s, sz, p, uns), getx(s, sz, p + 1, uns), 0));
        }
    } else
        for (u32 k = 0; k < cnt; k++)
            put(r, sz, k, int3(c, op, U, sz, getx(n, sz, k, uns), getx(m, sz, k, uns), get(d, sz, k)));
    c.st.v[RD] = r;
}
static void scalar_three_same(Cpu& c, u32 i) {
    u32 op = bits(i, 11, 5), sz = bits(i, 22, 2);
    bool uns = op == 0x16 ? false : U;
    V128 r{};
    put(r, sz, 0, int3(c, op, U, sz, getx(c.st.v[RN], sz, 0, uns), getx(c.st.v[RM], sz, 0, uns), 0));
    c.st.v[RD] = r;
}
template <class T> [[gnu::always_inline]] static inline T fp3(u32 key, T a, T b, T d) {   // key = U:size<1>:opcode<2:0>
    auto t = [](bool v) { return fp<T>(v ? ~B<T>(0) : 0); };
    switch (key) {
    case 0x00: case 0x10: return fmaxnm(a, b);
    case 0x08: case 0x18: return fminnm(a, b);
    case 0x01: return fmadd(d, a, b);
    case 0x09: return fmadd(d, fneg(a), b);
    case 0x02: case 0x12: return fadd(a, b);
    case 0x0a: return fsub(a, b);
    case 0x1a: return fabs_(fsub(a, b));
    case 0x03: return fmulx(a, b);
    case 0x13: return fmul(a, b);
    case 0x04: return t(a == b);
    case 0x14: return t(a >= b);
    case 0x1c: return t(a > b);
    case 0x15: return t(fabs_(a) >= fabs_(b));
    case 0x1d: return t(fabs_(a) > fabs_(b));
    case 0x06: case 0x16: return fmax(a, b);
    case 0x0e: case 0x1e: return fmin(a, b);
    case 0x07: return step(a, b, T(2), false);
    case 0x0f: return step(a, b, T(3), true);
    default: return fdiv(a, b);   // 0x17
    }
}
static inline u32 fp3_key(u32 i) { return U << 4 | (i >> 23 & 1) << 3 | bits(i, 11, 3); }
template <class T, bool scalar> static void fp_three_same(Cpu& c, u32 i) {
    constexpr u32 N = 16 / sizeof(T);
    u32 key = fp3_key(i), cnt = scalar ? 1 : Q ? N : N / 2;
    T a[N], b[N], d[N], r[N] = {};
    std::memcpy(a, &c.st.v[RN], 16); std::memcpy(b, &c.st.v[RM], 16); std::memcpy(d, &c.st.v[RD], 16);
    bool pair = !scalar && (key == 0x10 || key == 0x18 || key == 0x12 || key == 0x16 || key == 0x1e);
    for (u32 k = 0; k < cnt; k++) {
        if (pair) { const T* s = k < cnt / 2 ? a : b; u32 p = (k % (cnt / 2)) * 2; r[k] = fp3<T>(key, s[p], s[p + 1], 0); }
        else r[k] = fp3<T>(key, a[k], b[k], d[k]);
    }
    std::memcpy(&c.st.v[RD], r, 16);
}
static void three_diff(Cpu& c, u32 i) {
    u32 op = bits(i, 12, 4), sz = bits(i, 22, 2);
    const V128 n = c.st.v[RN], m = c.st.v[RM], d = c.st.v[RD];
    V128 r{};
    if (op == 14) {   // PMULL
        if (sz == 0) for (int k = 0; k < 8; k++) r.h[k] = pmul(n.b[k + Q * 8], m.b[k + Q * 8], 8);
        else for (int k = 0; k < 64; k++) if (m.d[Q] >> k & 1) { r.d[0] ^= n.d[Q] << k; if (k) r.d[1] ^= n.d[Q] >> (64 - k); }
        c.st.v[RD] = r;
        return;
    }
    u32 cnt = 8 >> sz, base = Q ? cnt : 0, ws = sz + 1;
    if (op == 4 || op == 6) {   // narrowing high half
        if (Q) r.d[0] = d.d[0];
        for (u32 k = 0; k < cnt; k++) {
            u64 a = get(n, ws, k), b = get(m, ws, k), v = op == 4 ? a + b : a - b;
            if (U) v += 1ull << ((8 << sz) - 1);
            put(r, sz, base + k, v >> (8 << sz));
        }
        c.st.v[RD] = r;
        return;
    }
    for (u32 k = 0; k < cnt; k++) {
        bool uns = U;
        u64 a = op == 1 || op == 3 ? get(n, ws, k) : getx(n, sz, base + k, uns), b = getx(m, sz, base + k, uns), acc = get(d, ws, k), v;
        u64 ad = s64(a) > s64(b) ? a - b : b - a;   // operands fit in 32 bits + sign
        switch (op) {
        case 0: case 1: v = a + b; break;
        case 2: case 3: v = a - b; break;
        case 5: v = acc + ad; break;
        case 7: v = ad; break;
        case 8: v = acc + a * b; break;
        case 10: v = acc - a * b; break;
        case 12: v = a * b; break;
        default: {   // SQDMLAL, SQDMLSL, SQDMULL
            s128 p = s64(sx(sat(c, s128(s64(a)) * s64(b) * 2, ws, false), 8 << ws));
            s128 s = sx(acc, 8 << ws);
            v = op == 13 ? u64(p) : sat(c, op == 9 ? s + p : s - p, ws, false);
        }
        }
        put(r, ws, k, v);
    }
    c.st.v[RD] = r;
}
static void scalar_three_diff(Cpu& c, u32 i) {   // SQDMLAL, SQDMLSL, SQDMULL
    u32 op = bits(i, 12, 4), sz = bits(i, 22, 2), ws = sz + 1;
    s64 a = getx(c.st.v[RN], sz, 0, false), b = getx(c.st.v[RM], sz, 0, false);
    s128 p = sx(sat(c, s128(a) * b * 2, ws, false), 8 << ws), s = sx(get(c.st.v[RD], ws, 0), 8 << ws);
    V128 r{};
    put(r, ws, 0, op == 13 ? u64(p) : sat(c, op == 9 ? s + p : s - p, ws, false));
    c.st.v[RD] = r;
}
template <bool scalar> static void by_element(Cpu& c, u32 i) {
    u32 op = bits(i, 12, 4), sz = bits(i, 22, 2), L = i >> 21 & 1, M = i >> 20 & 1, H = i >> 11 & 1;
    const V128 n = c.st.v[RN], d = c.st.v[RD];
    V128 r{};
    bool isfp = (op & 3) == 1 && op != 13;
    u32 idx, rm = RM;
    if (sz == 1 && !isfp) { idx = H << 2 | L << 1 | M; rm &= 15; }
    else if (sz == 3) idx = H;
    else idx = H << 1 | L;
    const V128 m = c.st.v[rm];
    if (isfp) {
        auto go = [&]<class T>(T) {
            constexpr u32 N = 16 / sizeof(T);
            T a[N], e[N], o[N], q[N] = {};
            std::memcpy(a, &n, 16); std::memcpy(e, &m, 16); std::memcpy(o, &d, 16);
            for (u32 k = 0; k < (scalar ? 1 : Q ? N : N / 2); k++)
                q[k] = op == 1 ? fmadd(o[k], a[k], e[idx]) : op == 5 ? fmadd(o[k], fneg(a[k]), e[idx])
                     : U ? fmulx(a[k], e[idx]) : fmul(a[k], e[idx]);
            std::memcpy(&r, q, 16);
        };
        if (sz == 3) go(double()); else go(float());
        c.st.v[RD] = r;
        return;
    }
    bool lng = op == 2 || op == 3 || op == 6 || op == 7 || op == 10 || op == 11;
    if (lng) {
        u32 cnt = scalar ? 1 : 8 >> sz, base = !scalar && Q ? cnt : 0, ws = sz + 1;
        bool uns = U;
        u64 e = getx(m, sz, idx, uns);
        for (u32 k = 0; k < cnt; k++) {
            u64 a = getx(n, sz, base + k, uns), acc = get(d, ws, k), v;
            if (op & 1) {
                s128 p = sx(sat(c, s128(s64(a)) * s64(e) * 2, ws, false), 8 << ws), s = sx(acc, 8 << ws);
                v = op == 11 ? u64(p) : sat(c, op == 3 ? s + p : s - p, ws, false);
            } else v = op == 2 ? acc + a * e : op == 6 ? acc - a * e : a * e;
            put(r, ws, k, v);
        }
    } else {
        u64 e = getx(m, sz, idx, false);
        for (u32 k = 0; k < (scalar ? 1 : (Q ? 16u : 8u) >> sz); k++) {
            u64 a = getx(n, sz, k, false), acc = get(d, sz, k);
            put(r, sz, k, op == 0 ? acc + a * e : op == 4 ? acc - a * e : op == 8 ? a * e : sqdmulh(c, a, e, sz, op == 13));
        }
    }
    c.st.v[RD] = r;
}

/// Integer two-register miscellaneous, one lane. e is extended per U where relevant.
static u64 misc1(Cpu& c, u32 op, bool u, u32 sz, u64 raw_e, u64 d) {
    int n = 8 << sz;
    s64 s = sx(raw_e, n);
    switch (op) {
    case 0x03:   // SUQADD / USQADD
        return u ? sat(c, s128(raw_e) * 0 + s128(d) + s, sz, true) : sat(c, s128(sx(d, n)) + s128(raw_e), sz, false);
    case 0x04: {
        u64 v = u ? raw_e : (raw_e ^ u64(s >> 1)) & mask(n);
        int lz = v ? __builtin_clzll(v) - (64 - n) : n;
        return u ? lz : lz - 1;
    }
    case 0x07: return sat(c, u ? -s128(s) : s < 0 ? -s128(s) : s128(s), sz, false);
    case 0x08: return (u ? s >= 0 : s > 0) ? ~0ull : 0;
    case 0x09: return (u ? s <= 0 : s == 0) ? ~0ull : 0;
    case 0x0a: return s < 0 ? ~0ull : 0;
    default: return u ? 0 - raw_e : s < 0 ? 0 - raw_e : raw_e;   // ABS / NEG
    }
}
static u64 narrow1(Cpu& c, u32 op, bool u, u32 sz, u64 e) {
    s64 s = sx(e, 16 << sz);
    if (op == 0x12) return u ? sat(c, s, sz, true) : e;
    return u ? sat(c, s128(e), sz, true) : sat(c, s, sz, false);
}
template <class T> static B<T> fmisc1(Cpu& c, u32 key, T v) {   // key = U:size<1>:opcode
    using I = B<T>;
    constexpr bool dbl = sizeof(T) == 8;
    auto t = [](bool b) { return b ? ~I(0) : I(0); };
    auto rnd = [](T x, int m) { return raw(round_int(x, m)); };
    int cur = c.st.fpcr >> 22 & 3;
    switch (key) {
    case 0x2c: return t(v > 0);   case 0x6c: return t(v >= 0);
    case 0x2d: return t(v == 0);  case 0x6d: return t(v <= 0);  case 0x2e: return t(v < 0);
    case 0x2f: return raw(fabs_(v)); case 0x6f: return raw(fneg(v));
    case 0x18: return rnd(v, Nearest); case 0x58: return rnd(v, Away); case 0x38: return rnd(v, Plus);
    case 0x19: return rnd(v, Minus);   case 0x59: case 0x79: return rnd(v, cur); case 0x39: return rnd(v, Zero);
    case 0x1a: case 0x5a: return to_int(v, Nearest, key >> 6, dbl);
    case 0x3a: case 0x7a: return to_int(v, Plus, key >> 6, dbl);
    case 0x1b: case 0x5b: return to_int(v, Minus, key >> 6, dbl);
    case 0x3b: case 0x7b: return to_int(v, Zero, key >> 6, dbl);
    case 0x1c: case 0x5c: return to_int(v, Away, key >> 6, dbl);
    case 0x1d: case 0x5d: return raw(from_int<T>(raw(v), key >> 6, dbl));
    case 0x3d: return raw(frecpe(v));
    case 0x7d: return raw(frsqrte(v));
    case 0x3f: return raw(frecpx(v));
    default: return raw(fsqrt(v));   // 0x7f
    }
}
static u32 urecpe(u32 v) { return v >> 31 ? recip_est(v >> 23) << 23 : ~0u; }
static u32 ursqrte(u32 v) { return v >> 30 ? rsqrt_est(v >> 23) << 23 : ~0u; }

template <bool scalar> static void two_misc(Cpu& c, u32 i) {
    u32 op = bits(i, 12, 5), sz = bits(i, 22, 2);
    const V128 n = c.st.v[RN], d = c.st.v[RD];
    V128 r{};
    u32 bytes = scalar ? 1u << sz : Q ? 16 : 8;
    switch (op) {
    case 0x00: case 0x01: {   // REV64 / REV32 / REV16
        u32 grp = op ? 2 : U ? 4 : 8, es = 1 << sz;
        for (u32 k = 0; k < bytes; k += es) std::memcpy(&r.b[(k & ~(grp - 1)) + (grp - es - (k & (grp - 1)))], &n.b[k], es);
        break;
    }
    case 0x02: case 0x06:     // pairwise add long
        for (u32 k = 0; k < bytes >> (sz + 1); k++)
            put(r, sz + 1, k, getx(n, sz, 2 * k, U) + getx(n, sz, 2 * k + 1, U) + (op == 6 ? get(d, sz + 1, k) : 0));
        break;
    case 0x05:
        for (u32 k = 0; k < bytes; k++) {
            u8 v = n.b[k];
            if (!U) v = __builtin_popcount(v);
            else if (sz == 0) v = ~v;
            else v = (v * 0x0202020202ull & 0x010884422010ull) % 1023;
            r.b[k] = v;
        }
        break;
    case 0x12: case 0x14:     // narrow
        if (scalar) put(r, sz, 0, narrow1(c, op, U, sz, get(n, sz + 1, 0)));
        else {
            if (Q) r.d[0] = d.d[0];
            for (u32 k = 0; k < 8u >> sz; k++) put(r, sz, k + (Q ? 8 >> sz : 0), narrow1(c, op, U, sz, get(n, sz + 1, k)));
        }
        break;
    case 0x13: for (u32 k = 0; k < 8u >> sz; k++) put(r, sz + 1, k, get(n, sz, k + (Q ? 8 >> sz : 0)) << (8 << sz)); break;
    case 0x16:                // FCVTN / FCVTXN
        if (scalar) { r.f[0] = d2s_odd(n.g[0]); break; }
        if (Q) r.d[0] = d.d[0];
        if (sz & 1) for (u32 k = 0; k < 2; k++) r.f[k + Q * 2] = U ? d2s_odd(n.g[k]) : d2s(n.g[k]);
        else for (u32 k = 0; k < 4; k++) r.h[k + Q * 4] = d2h(s2d(n.f[k]));
        break;
    case 0x17:                // FCVTL
        if (sz & 1) for (u32 k = 0; k < 2; k++) r.g[k] = s2d(n.f[k + Q * 2]);
        else for (u32 k = 0; k < 4; k++) r.f[k] = d2s(h2d(n.h[k + Q * 4]));
        break;
    default:
        if (op < 0x0c) { for (u32 k = 0; k < bytes >> sz; k++) put(r, sz, k, misc1(c, op, U, sz, get(n, sz, k), get(d, sz, k))); break; }
        u32 key = U << 6 | (sz & 2) << 4 | op;
        u32 fbytes = scalar ? (sz & 1 ? 8 : 4) : bytes;
        if (key == 0x3c || key == 0x7c) { for (u32 k = 0; k < bytes / 4; k++) r.s[k] = U ? ursqrte(n.s[k]) : urecpe(n.s[k]); }
        else if (sz & 1) for (u32 k = 0; k < fbytes / 8; k++) r.d[k] = fmisc1<double>(c, key, n.g[k]);
        else for (u32 k = 0; k < fbytes / 4; k++) r.s[k] = fmisc1<float>(c, key, n.f[k]);
    }
    c.st.v[RD] = r;
}
static void across(Cpu& c, u32 i) {
    u32 op = bits(i, 12, 5), sz = bits(i, 22, 2), cnt = (Q ? 16 : 8) >> sz;
    const V128 n = c.st.v[RN];
    V128 r{};
    if (op == 0x0c || op == 0x0f) {
        auto f = [&](float a, float b) { bool mn = sz & 2; return op == 0x0c ? (mn ? fminnm(a, b) : fmaxnm(a, b)) : (mn ? fmin(a, b) : fmax(a, b)); };
        r.f[0] = f(f(n.f[0], n.f[1]), f(n.f[2], n.f[3]));
        c.st.v[RD] = r;
        return;
    }
    u64 acc = getx(n, sz, 0, U);
    for (u32 k = 1; k < cnt; k++) {
        u64 e = getx(n, sz, k, U);
        if (op == 0x03 || op == 0x1b) acc += e;
        else if (op == 0x0a) acc = (U ? e > acc : s64(e) > s64(acc)) ? e : acc;
        else acc = (U ? e < acc : s64(e) < s64(acc)) ? e : acc;
    }
    put(r, op == 0x03 ? sz + 1 : sz, 0, acc);
    c.st.v[RD] = r;
}
static void scalar_pair(Cpu& c, u32 i) {
    u32 op = bits(i, 12, 5), sz = bits(i, 22, 2);
    const V128 n = c.st.v[RN];
    V128 r{};
    if (!U) r.d[0] = n.d[0] + n.d[1];
    else {
        u32 key = 0x10 | (sz & 2) << 2 | (op == 0x0c ? 0 : op == 0x0d ? 2 : 6);
        if (sz & 1) r.g[0] = fp3<double>(key, n.g[0], n.g[1], 0); else r.f[0] = fp3<float>(key, n.f[0], n.f[1], 0);
    }
    c.st.v[RD] = r;
}
template <bool scalar> static void shift_imm(Cpu& c, u32 i) {
    u32 op = bits(i, 11, 5), imm = bits(i, 16, 7), sz = 31 - __builtin_clz(imm >> 3);
    int n = 8 << sz, right = 2 * n - int(imm), left = int(imm) - n;
    const V128 s = c.st.v[RN], d = c.st.v[RD];
    V128 r{};
    if (op >= 0x10 && op < 0x14) {   // narrowing right shifts
        if (!scalar && Q) r.d[0] = d.d[0];
        u32 cnt = scalar ? 1 : 8 >> sz, base = !scalar && Q ? cnt : 0;
        bool rnd = op & 1, plain = op < 0x12 && !U, in_uns = op >= 0x12 && U, out_uns = U;
        for (u32 k = 0; k < cnt; k++) {
            s128 v = in_uns || plain ? s128(get(s, sz + 1, k)) : s128(sx(get(s, sz + 1, k), 2 * n));
            if (rnd) v += s128(1) << (right - 1);
            v >>= right;
            put(r, sz, base + k, plain ? u64(v) : sat(c, v, sz, out_uns));
        }
        c.st.v[RD] = r;
        return;
    }
    if (op == 0x14) {
        for (u32 k = 0; k < 8u >> sz; k++) put(r, sz + 1, k, getx(s, sz, k + (Q ? 8 >> sz : 0), U) << left);
        c.st.v[RD] = r;
        return;
    }
    for (u32 k = 0; k < (scalar ? 1 : (Q ? 16u : 8u) >> sz); k++) {
        u64 e = getx(s, sz, k, U), o = get(d, sz, k), v;
        switch (op) {
        case 0x00: v = shl_var(c, e, -right, sz, U, false, false); break;
        case 0x02: v = o + shl_var(c, e, -right, sz, U, false, false); break;
        case 0x04: v = shl_var(c, e, -right, sz, U, true, false); break;
        case 0x06: v = o + shl_var(c, e, -right, sz, U, true, false); break;
        case 0x08: { u64 m = right == n ? 0 : mask(n) >> right; v = (o & ~m) | (right == n ? 0 : (e & mask(n)) >> right); break; }
        case 0x0a: v = U ? (o & mask(left)) | e << left : e << left; break;
        case 0x0c: v = sat(c, s128(s64(getx(s, sz, k, false))) * (s128(1) << left), sz, true); break;
        case 0x0e: v = shl_var(c, e, left, sz, U, false, true); break;
        case 0x1c: v = sz == 3 ? raw(from_int<double>(get(s, sz, k), U, true, right)) : raw(from_int<float>(get(s, sz, k), U, false, right)); break;
        default: v = sz == 3 ? to_int(s.g[k], Zero, U, true, right) : to_int(s.f[k], Zero, U, false, right); break;
        }
        put(r, sz, k, v);
    }
    c.st.v[RD] = r;
}
static void mod_imm(Cpu& c, u32 i) {
    u32 cm = bits(i, 12, 4), op = U, imm8 = bits(i, 16, 3) << 5 | bits(i, 5, 5);
    u64 v;
    auto dup32 = [](u64 x) { return x | x << 32; };
    auto dup16 = [&](u64 x) { return dup32(x | x << 16); };
    if (cm < 8) v = dup32(u64(imm8) << (cm >> 1) * 8);
    else if (cm < 12) v = dup16(u64(imm8) << (cm >> 1 & 1) * 8);
    else if (cm < 14) v = dup32(cm & 1 ? u64(imm8) << 16 | 0xffff : u64(imm8) << 8 | 0xff);
    else if (cm == 14) {
        if (!op) v = imm8 * 0x0101010101010101ull;
        else { v = 0; for (int k = 0; k < 8; k++) if (imm8 >> k & 1) v |= 0xffull << (8 * k); }
    } else v = op ? expand_imm(imm8, true) : dup32(expand_imm(imm8, false));
    V128& d = c.st.v[RD];
    V128 r{};
    for (int k = 0; k < (Q ? 2 : 1); k++) {
        if (cm < 12 && (cm & 1)) r.d[k] = op ? d.d[k] & ~v : d.d[k] | v;   // BIC / ORR
        else r.d[k] = op && cm < 14 ? ~v : v;
    }
    d = r;
}
static void copy(Cpu& c, u32 i) {
    u32 imm5 = bits(i, 16, 5), imm4 = bits(i, 11, 4), sz = __builtin_ctz(imm5), idx = imm5 >> (sz + 1);
    V128& d = c.st.v[RD];
    if (U) { put(d, sz, idx, get(c.st.v[RN], sz, imm4 >> sz)); return; }   // INS (element)
    V128 r{};
    switch (imm4) {
    case 0: case 1: {
        u64 e = imm4 ? c.st.x[RN] : get(c.st.v[RN], sz, idx);
        for (u32 k = 0; k < (Q ? 16u : 8u) >> sz; k++) put(r, sz, k, e);
        d = r;
        break;
    }
    case 3: put(d, sz, idx, c.st.x[RN]); break;
    case 5: { u64 e = getx(c.st.v[RN], sz, idx, false); c.st.x[RD] = Q ? e : u32(e); c.st.x[31] = 0; break; }
    default: c.st.x[RD] = get(c.st.v[RN], sz, idx); c.st.x[31] = 0; break;
    }
}
static void scalar_dup(Cpu& c, u32 i) {
    u32 imm5 = bits(i, 16, 5), sz = __builtin_ctz(imm5);
    V128 r{};
    put(r, sz, 0, get(c.st.v[RN], sz, imm5 >> (sz + 1)));
    c.st.v[RD] = r;
}
static void ext(Cpu& c, u32 i) {
    u32 pos = bits(i, 11, 4), n = Q ? 16 : 8;
    u8 buf[32];
    std::memcpy(buf, &c.st.v[RN], n); std::memcpy(buf + n, &c.st.v[RM], n);
    V128 r{};
    std::memcpy(&r, buf + pos, n);
    c.st.v[RD] = r;
}
static void tbl(Cpu& c, u32 i) {
    u32 regs = bits(i, 13, 2) + 1;
    u8 t[64];
    for (u32 k = 0; k < regs; k++) std::memcpy(t + 16 * k, &c.st.v[(RN + k) & 31], 16);
    const V128 m = c.st.v[RM], d = c.st.v[RD];
    V128 r{};
    for (u32 k = 0; k < (Q ? 16 : 8); k++) r.b[k] = m.b[k] < regs * 16 ? t[m.b[k]] : i >> 12 & 1 ? d.b[k] : 0;
    c.st.v[RD] = r;
}
static void permute(Cpu& c, u32 i) {
    u32 sz = bits(i, 22, 2), op = bits(i, 12, 3), cnt = (Q ? 16 : 8) >> sz, hi = op >> 2;
    const V128 n = c.st.v[RN], m = c.st.v[RM];
    V128 r{};
    for (u32 k = 0; k < cnt; k++) {
        u64 e;
        switch (op & 3) {
        case 1: { u32 p = 2 * k + hi; e = p < cnt ? get(n, sz, p) : get(m, sz, p - cnt); break; }   // UZP
        case 2: e = get(k & 1 ? m : n, sz, (k & ~1u) + hi); break;                                   // TRN
        default: e = get(k & 1 ? m : n, sz, k / 2 + (hi ? cnt / 2 : 0)); break;                      // ZIP
        }
        put(r, sz, k, e);
    }
    c.st.v[RD] = r;
}

// ---------------------------------------------------------------- Cryptography
struct AesTables {
    u8 sbox[256], inv[256];
    AesTables() {   // derive the S-box from GF(2^8) inversion rather than storing it
        u8 p = 1, q = 1;
        do {
            p = p ^ u8(p << 1) ^ (p & 0x80 ? 0x1b : 0);
            q ^= q << 1; q ^= q << 2; q ^= q << 4; if (q & 0x80) q ^= 0x09;
            auto rot = [&](int n) { return u8(q << n | q >> (8 - n)); };
            sbox[p] = q ^ rot(1) ^ rot(2) ^ rot(3) ^ rot(4) ^ 0x63;
        } while (p != 1);
        sbox[0] = 0x63;
        for (int k = 0; k < 256; k++) inv[sbox[k]] = k;
    }
};
static u8 gmul(u8 a, u8 b) { u8 r = 0; while (b) { if (b & 1) r ^= a; a = u8(a << 1) ^ (a & 0x80 ? 0x1b : 0); b >>= 1; } return r; }
static void aes(Cpu& c, u32 i) {
    static const AesTables t;
    const V128 n = c.st.v[RN], d = c.st.v[RD];
    V128 r;
    u32 op = bits(i, 12, 2);
    if (op < 2) for (int k = 0; k < 16; k++) {
        int src = op ? (k - 4 * (k & 3)) & 15 : (k + 4 * (k & 3)) & 15;
        u8 v = n.b[src] ^ d.b[src];
        r.b[k] = op ? t.inv[v] : t.sbox[v];
    } else {
        static const u8 fw_[4] = {2, 3, 1, 1}, bk[4] = {14, 11, 13, 9};
        const u8* m = op == 2 ? fw_ : bk;
        for (int k = 0; k < 16; k++) { r.b[k] = 0; for (int j = 0; j < 4; j++) r.b[k] ^= gmul(n.b[(k & ~3) + j], m[(j - k) & 3]); }
    }
    c.st.v[RD] = r;
}
static inline u32 rol(u32 v, int n) { return v << n | v >> (32 - n); }
static inline u32 ror(u32 v, int n) { return v >> n | v << (32 - n); }
static void sha3reg(Cpu& c, u32 i) {
    V128 d = c.st.v[RD];
    const V128 n = c.st.v[RN], m = c.st.v[RM];
    u32 op = bits(i, 12, 3);
    if (op < 3) {
        u32 y = n.s[0];
        for (int e = 0; e < 4; e++) {
            u32 a = d.s[1], b = d.s[2], k = d.s[3];
            u32 t = op == 0 ? (((b ^ k) & a) ^ k) : op == 1 ? a ^ b ^ k : ((a & b) | ((a | b) & k));
            u32 v = y + rol(d.s[0], 5) + t + m.s[e];
            y = d.s[3]; d.s[3] = d.s[2]; d.s[2] = rol(d.s[1], 30); d.s[1] = d.s[0]; d.s[0] = v;
        }
    } else if (op == 3) {
        V128 r; r.d[0] = d.d[1] ^ d.d[0] ^ m.d[0]; r.d[1] = n.d[0] ^ d.d[1] ^ m.d[1]; d = r;
    } else if (op == 6) {
        const u32 t[4] = {n.s[1], n.s[2], n.s[3], m.s[0]};
        u32 o[4];
        auto s1 = [](u32 v) { return ror(v, 17) ^ ror(v, 19) ^ v >> 10; };
        o[0] = d.s[0] + t[0] + s1(m.s[2]); o[1] = d.s[1] + t[1] + s1(m.s[3]);
        o[2] = d.s[2] + t[2] + s1(o[0]);   o[3] = d.s[3] + t[3] + s1(o[1]);
        std::memcpy(&d, o, 16);
    } else {   // SHA256H / SHA256H2
        V128 x = op == 4 ? d : n, y = op == 4 ? n : d;
        for (int e = 0; e < 4; e++) {
            u32 ch = ((y.s[1] ^ y.s[2]) & y.s[0]) ^ y.s[2], maj = (x.s[0] & x.s[1]) | ((x.s[0] | x.s[1]) & x.s[2]);
            u32 t = y.s[3] + (ror(y.s[0], 6) ^ ror(y.s[0], 11) ^ ror(y.s[0], 25)) + ch + m.s[e];
            u32 nx = t + (ror(x.s[0], 2) ^ ror(x.s[0], 13) ^ ror(x.s[0], 22)) + maj, ny = x.s[3] + t;
            for (int k = 3; k; k--) { x.s[k] = x.s[k - 1]; y.s[k] = y.s[k - 1]; }
            x.s[0] = nx; y.s[0] = ny;
        }
        d = op == 4 ? x : y;
    }
    c.st.v[RD] = d;
}
static void sha2reg(Cpu& c, u32 i) {
    const V128 n = c.st.v[RN];
    V128 d = c.st.v[RD];
    u32 op = bits(i, 12, 2);
    if (op == 0) { d = {}; d.s[0] = rol(n.s[0], 30); }
    else if (op == 1) {
        u32 t[4] = {d.s[0] ^ n.s[1], d.s[1] ^ n.s[2], d.s[2] ^ n.s[3], d.s[3]};
        for (int k = 0; k < 4; k++) d.s[k] = rol(t[k], 1);
        d.s[3] ^= rol(t[0], 2);
    } else {
        auto s0 = [](u32 v) { return ror(v, 7) ^ ror(v, 18) ^ v >> 3; };
        u32 nx[4] = {d.s[1], d.s[2], d.s[3], n.s[0]};
        for (int k = 0; k < 4; k++) d.s[k] += s0(nx[k]);
    }
    c.st.v[RD] = d;
}

// ---------------------------------------------------------------- Decoder
static bool int3_valid(u32 op, bool u, u32 sz, bool q, bool scalar) {
    if (scalar) {
        switch (op) {
        case 0x01: case 0x05: case 0x09: case 0x0b: return true;
        case 0x06: case 0x07: case 0x08: case 0x0a: case 0x10: case 0x11: return sz == 3;
        case 0x16: return sz == 1 || sz == 2;
        }
        return false;
    }
    switch (op) {
    case 0x03: return true;
    case 0x00: case 0x02: case 0x04: case 0x0c: case 0x0d: case 0x0e: case 0x0f: case 0x12: case 0x14: case 0x15: return sz != 3;
    case 0x13: return u ? sz == 0 : sz != 3;
    case 0x16: return sz == 1 || sz == 2;
    case 0x17: if (u) return false; break;
    }
    return sz != 3 || q;
}
static bool fp3_valid(u32 key, bool scalar) {
    if (scalar) switch (key) { case 0x03: case 0x04: case 0x07: case 0x0f: case 0x14: case 0x15: case 0x1a: case 0x1c: case 0x1d: return true; default: return false; }
    switch (key) {
    case 0x05: case 0x0b: case 0x0c: case 0x0d: case 0x11: case 0x19: case 0x1b: case 0x1f: return false;
    }
    return true;
}
static bool misc_valid(u32 op, bool u, u32 sz, bool q, bool scalar) {
    if (op >= 0x0c && op != 0x12 && op != 0x13 && op != 0x14) {
        bool a = sz & 2, dbl = sz & 1;
        u32 key = u << 6 | a << 5 | op;
        if (op == 0x16) return !a && (scalar ? u && dbl : !u || dbl);
        if (op == 0x17) return !scalar && !a && !u;
        if (key == 0x3c || key == 0x7c) return !scalar && !dbl;
        if (!scalar && dbl && !q) return false;
        bool cvt = false;
        switch (key) {
        case 0x2c: case 0x6c: case 0x2d: case 0x6d: case 0x2e: case 0x1a: case 0x5a: case 0x3a: case 0x7a: case 0x1b: case 0x5b:
        case 0x3b: case 0x7b: case 0x1c: case 0x5c: case 0x1d: case 0x5d: case 0x3d: case 0x7d: cvt = true;
        }
        if (cvt) return true;
        if (scalar) return key == 0x3f;
        switch (key) { case 0x2f: case 0x6f: case 0x18: case 0x58: case 0x38: case 0x19: case 0x59: case 0x79: case 0x39: case 0x7f: return true; }
        return false;
    }
    if (scalar) {
        switch (op) {
        case 0x03: case 0x07: return true;
        case 0x08: case 0x09: case 0x0b: return sz == 3;
        case 0x0a: return sz == 3 && !u;
        case 0x12: return sz != 3 && u;
        case 0x14: return sz != 3;
        }
        return false;
    }
    switch (op) {
    case 0x00: return u ? sz < 2 : sz < 3;
    case 0x01: return !u && sz == 0;
    case 0x02: case 0x04: case 0x06: case 0x12: case 0x14: return sz != 3;
    case 0x05: return u ? sz < 2 : sz == 0;
    case 0x13: return u && sz != 3;
    case 0x0a: if (u) return false; break;
    case 0x03: case 0x07: case 0x08: case 0x09: case 0x0b: break;
    default: return false;
    }
    return sz != 3 || q;
}
static bool elem_valid(u32 i, bool scalar) {
    u32 op = bits(i, 12, 4), sz = bits(i, 22, 2), L = i >> 21 & 1;
    bool u = U, q = Q;
    switch (op) {
    case 1: case 5: if (u) return false; [[fallthrough]];
    case 9: return sz == 2 || (sz == 3 && !L && (scalar || q));
    case 0: case 4: return !scalar && u && (sz == 1 || sz == 2);
    case 8: return !scalar && !u && (sz == 1 || sz == 2);
    case 2: case 6: case 10: return !scalar && (sz == 1 || sz == 2);
    case 3: case 7: case 11: case 12: case 13: return !u && (sz == 1 || sz == 2);
    }
    return false;
}
static bool shift_valid(u32 i, bool scalar) {
    u32 op = bits(i, 11, 5), immh = bits(i, 19, 4);
    bool u = U, d = immh >> 3;
    if (!scalar && d && !Q && op != 0x10 && op != 0x11 && op != 0x12 && op != 0x13 && op != 0x14) return false;
    switch (op) {
    case 0x00: case 0x02: case 0x04: case 0x06: return !scalar || d;
    case 0x08: return u && (!scalar || d);
    case 0x0a: return !scalar || d;
    case 0x0c: return u;
    case 0x0e: return true;
    case 0x10: case 0x11: return !d && (!scalar || u);
    case 0x12: case 0x13: return !d;
    case 0x14: return !scalar && !d;
    case 0x1c: case 0x1f: return immh >= 4;
    }
    return false;
}

// ---- Copies of the handlers above for one opcode each ----
// With every field but the registers fixed, the compiler removes the decoding and vectorises the lanes.
constexpr u32 kRegs = 0x001f03ff;
template <Cpu::Handler F, u32 fixed, u32 free = kRegs> static void fix(Cpu& c, u32 i) { [[clang::always_inline]] F(c, (i & free) | fixed); }
constexpr u32 enc_three_same(u32 k) { return 0x0e200400 | (k & 31) << 11 | (k >> 5 & 3) << 22 | (k >> 7 & 1) << 29 | (k >> 8) << 30; }
template <u32... K> static Cpu::Thunk pick_three_same(u32 k, std::integer_sequence<u32, K...>) { static const Cpu::Thunk t[] = {PURE(fix<three_same, enc_three_same(K)>)...}; return t[k]; }
constexpr u32 enc_fp_three_same(u32 k) { return 0x0e20c400 | (k & 7) << 11 | (k >> 3 & 1) << 23 | (k >> 4 & 1) << 29 | (k >> 5 & 1) << 30; }
template <u32... K> static Cpu::Thunk pick_fp_three_same(u32 k, std::integer_sequence<u32, K...>) {
    static const Cpu::Thunk t[] = {PURE(fix<fp_three_same<float, false>, enc_fp_three_same(K)>)..., PURE(fix<fp_three_same<double, false>, enc_fp_three_same(K) | 1 << 22>)...};
    return t[k];
}
constexpr u32 enc_two_misc(u32 k) { return 0x0e200800 | (k & 31) << 12 | (k >> 5 & 3) << 22 | (k >> 7 & 1) << 29 | (k >> 8) << 30; }
template <u32... K> static Cpu::Thunk pick_two_misc(u32 k, std::integer_sequence<u32, K...>) { static const Cpu::Thunk t[] = {PURE(fix<two_misc<false>, enc_two_misc(K)>)...}; return t[k]; }
/// k = Q:U:size:opcode<4:1>; the shift distance below the size's leading bit stays variable.
constexpr u32 enc_shift(u32 k) { return 0x0f000400 | (k & 15) << 12 | (8u << (k >> 4 & 3)) << 16 | (k >> 6 & 1) << 29 | (k >> 7) << 30; }
template <u32... K> static Cpu::Thunk pick_shift_imm(u32 k, std::integer_sequence<u32, K...>) {
    static const Cpu::Thunk t[] = {PURE(fix<shift_imm<false>, enc_shift(K), 0x3ff | ((8u << (K >> 4 & 3)) - 1) << 16>)...};
    return t[k];
}
/// k = Q:double:op, op = FMLA, FMLS, FMUL
constexpr u32 enc_by_element(u32 k) { return 0x0f801000 | (k & 3) << 14 | (k >> 2 & 1) << 22 | (k >> 3) << 30; }
template <u32... K> static Cpu::Thunk pick_by_element(u32 k, std::integer_sequence<u32, K...>) { static const Cpu::Thunk t[] = {PURE(fix<by_element<false>, enc_by_element(K), kRegs | 1 << 21 | 1 << 11>)...}; return t[k]; }
template <u32... K> static Cpu::Thunk pick_fp_dp2(u32 k, std::integer_sequence<u32, K...>) { static const Cpu::Thunk t[] = {PURE(fix<fp_dp2<float>, K << 12>)..., PURE(fix<fp_dp2<double>, K << 12>)...}; return t[k]; }
template <u32... K> static Cpu::Thunk pick_fp_dp1(u32 k, std::integer_sequence<u32, K...>) { static const Cpu::Thunk t[] = {PURE(fix<fp_dp1<float>, K << 15>)..., PURE(fix<fp_dp1<double>, K << 15>)...}; return t[k]; }
/// k = sf:op<2:0> with rmode 0, or 16 + sf:unsigned for rounding towards zero
constexpr u32 enc_fp_int(u32 k) { return k < 16 ? (k >> 3) << 31 | (k & 7) << 16 : (k >> 1 & 1) << 31 | 3 << 19 | (k & 1) << 16; }
template <u32... K> static Cpu::Thunk pick_fp_int(u32 k, std::integer_sequence<u32, K...>) { static const Cpu::Thunk t[] = {PURE(fix<fp_int<float>, enc_fp_int(K)>)..., PURE(fix<fp_int<double>, enc_fp_int(K)>)...}; return t[k]; }
template <class T, bool zero> static void fast_fcmp(Cpu& c, u32 i) {
    T a = fr<T>(c, RN), b = zero ? T(0) : fr<T>(c, RM);
    c.st.n = a < b; c.st.z = a == b; c.st.c = !(a < b); c.st.fv = std::isunordered(a, b);
}
template <bool load_high> static void fast_fmov(Cpu& c, u32 i) {   // whole X registers
    if (load_high) { c.st.x[RD] = c.st.v[RN].d[0]; c.st.x[31] = 0; } else c.st.v[RD] = V128{{c.st.x[RN], 0}};
}
/// k = Q:size: DUP from an integer register, then DUP from an element, UMOV and INS
template <u32 k> static void fast_dup(Cpu& c, u32 i) {
    constexpr u32 sz = k & 3; V128 r{}; u64 e = c.st.x[RN];
    for (u32 n = 0; n < (k >> 2 ? 16u : 8u) >> sz; n++) put(r, sz, n, e);
    c.st.v[RD] = r;
}
template <u32... K> static Cpu::Thunk pick_dup(u32 k, std::integer_sequence<u32, K...>) { static const Cpu::Thunk t[] = {PURE(fast_dup<K>)...}; return t[k]; }
/// k = kind * 8 + Q:size, kind = DUP (element), INS (general), UMOV
constexpr u32 enc_copy(u32 k) { return 0x0e000400 | (k >> 3 == 0 ? 0 : k >> 3 == 1 ? 3 : 7) << 11 | (1u << (k & 3)) << 16 | (k >> 2 & 1) << 30; }
template <u32... K> static Cpu::Thunk pick_copy(u32 k, std::integer_sequence<u32, K...>) {
    static const Cpu::Thunk t[] = {PURE(fix<copy, enc_copy(K), 0x3ff | (0x1f & ~((2u << (K & 3)) - 1)) << 16>)...};
    return t[k];
}
constexpr u32 enc_permute(u32 k) { return 0x0e000800 | (k & 7) << 12 | (k >> 3 & 3) << 22 | (k >> 5) << 30; }
template <u32... K> static Cpu::Thunk pick_permute(u32 k, std::integer_sequence<u32, K...>) { static const Cpu::Thunk t[] = {PURE(fix<permute, enc_permute(K)>)...}; return t[k]; }
template <u32 n> using Upto = std::make_integer_sequence<u32, n>;

static Cpu::Thunk dec_fp(u32 i) {   // scalar floating point, bits 28:24 = 1111x
    u32 type = bits(i, 22, 2);
    bool sf = i >> 31, dbl = type == 1;
#define PICK(f) (dbl ? OP(f<double>) : OP(f<float>))
    if (i >> 29 & 3) return OP(undefined);   // op0 and S must be zero
    if (i >> 24 & 1) return sf || type > 1 ? OP(undefined) : (dbl ? PURE(fp_dp3<double>) : PURE(fp_dp3<float>));
    if (!(i >> 21 & 1)) {
        u32 rmode = bits(i, 19, 2), op = bits(i, 16, 3);
        if (type > 1 || (!sf && !(i >> 15 & 1))) return OP(undefined);
        if ((rmode == 0 && (op == 2 || op == 3)) || (rmode == 3 && op < 2)) return PICK(fp_fixed);
        return OP(undefined);
    }
    if (bits(i, 10, 6) == 0) {
        u32 rmode = bits(i, 19, 2), op = bits(i, 16, 3);
        if (op >= 6) {
            if (rmode == 0 && ((!sf && type == 0) || (sf && type == 1))) return !sf ? PURE(fmov_gen) : op & 1 ? PURE(fast_fmov<false>) : PURE(fast_fmov<true>);
            if (rmode == 1 && sf && type == 2) return OP(fmov_gen);
            return OP(undefined);
        }
        if (type > 1 || (op >= 2 && rmode)) return OP(undefined);
        if (rmode == 0) return pick_fp_int(dbl * 20 + (u32(sf) << 3 | op), Upto<20>());
        if (rmode == 3) return pick_fp_int(dbl * 20 + (16 | u32(sf) << 1 | op), Upto<20>());
        return PICK(fp_int);
    }
    if (sf) return OP(undefined);
    switch (bits(i, 10, 2)) {
    case 1: return type > 1 ? OP(undefined) : PICK(fccmp);
    case 2: return type > 1 || bits(i, 12, 4) > 8 ? OP(undefined) : pick_fp_dp2(dbl * 9 + bits(i, 12, 4), Upto<9>());
    case 3: return type > 1 ? OP(undefined) : dbl ? PURE(fcsel<double>) : PURE(fcsel<float>);
    }
    if (i >> 12 & 1) return type > 1 || RN ? OP(undefined) : PURE(fmov_imm);
    if (i >> 13 & 1) return type > 1 || bits(i, 14, 2) || (i & 7) ? OP(undefined) : i >> 3 & 1 ? (dbl ? PURE(fast_fcmp<double, true>) : PURE(fast_fcmp<float, true>)) : (dbl ? PURE(fast_fcmp<double, false>) : PURE(fast_fcmp<float, false>));
    if (i >> 14 & 1) {
        u32 op = bits(i, 15, 6);
        if (type == 3) return op == 4 || op == 5 ? OP(fcvt_from_half) : OP(undefined);
        if (type > 1 || op > 15 || op == 6 || op == 13 || (op == 4 && !dbl) || (op == 5 && dbl)) return OP(undefined);
        return pick_fp_dp1(dbl * 16 + op, Upto<16>());
    }
    return OP(undefined);
}

Cpu::Thunk decode_simd(u32 i) {
    if ((i & 0x1e000000) == 0x1e000000) {
        if (!(i >> 30 & 1)) return dec_fp(i);
        if (i >> 31) return OP(undefined);
        // Advanced SIMD scalar
        if (!(i >> 24 & 1)) {
            if (i >> 21 & 1) {
                if (i >> 10 & 1) {
                    u32 op = bits(i, 11, 5);
                    if (op >= 0x18) return fp3_valid(fp3_key(i), true) ? (i >> 22 & 1 ? OP(fp_three_same<double, true>) : OP(fp_three_same<float, true>)) : OP(undefined);
                    return int3_valid(op, U, bits(i, 22, 2), true, true) ? OP(scalar_three_same) : OP(undefined);
                }
                if (!(i >> 11 & 1)) {
                    u32 op = bits(i, 12, 4), sz = bits(i, 22, 2);
                    return !U && (op == 9 || op == 11 || op == 13) && (sz == 1 || sz == 2) ? OP(scalar_three_diff) : OP(undefined);
                }
                u32 g = bits(i, 17, 4), op = bits(i, 12, 5), sz = bits(i, 22, 2);
                if (g == 0) return misc_valid(op, U, sz, true, true) ? OP(two_misc<true>) : OP(undefined);
                if (g == 8) {
                    if (!U) return op == 0x1b && sz == 3 ? OP(scalar_pair) : OP(undefined);
                    return op == 0x0c || op == 0x0f || (op == 0x0d && sz < 2) ? OP(scalar_pair) : OP(undefined);
                }
                if (g == 4) return !U && sz == 0 && op < 3 ? OP(sha2reg) : OP(undefined);
                return OP(undefined);
            }
            if ((i & 0x20e08c00) == 0 && bits(i, 12, 3) != 7) return OP(sha3reg);
            if ((i & 0x20e0fc00) == 0x00000400) return bits(i, 16, 4) ? OP(scalar_dup) : OP(undefined);
            return OP(undefined);
        }
        if (!(i >> 10 & 1)) return elem_valid(i, true) ? OP(by_element<true>) : OP(undefined);
        if (!(i >> 23 & 1) && bits(i, 19, 4)) return shift_valid(i, true) ? OP(shift_imm<true>) : OP(undefined);
        return OP(undefined);
    }
    if ((i >> 31) || (i >> 28 & 1)) return OP(undefined);
    if (i >> 24 & 1) {
        if (!(i >> 10 & 1)) {
            if (!elem_valid(i, false)) return OP(undefined);
            u32 op = bits(i, 12, 4);
            bool plain = i >> 23 & 1 && !U && (op == 1 || op == 5 || op == 9);
            return plain ? pick_by_element(Q << 3 | (i >> 22 & 1) << 2 | op >> 2, Upto<16>()) : OP(by_element<false>);
        }
        if (i >> 23 & 1) return OP(undefined);
        if (bits(i, 19, 4)) {
            if (!shift_valid(i, false)) return OP(undefined);
            return i >> 11 & 1 ? OP(shift_imm<false>) : pick_shift_imm(Q << 7 | U << 6 | u32(31 - __builtin_clz(bits(i, 19, 4))) << 4 | bits(i, 12, 4), Upto<256>());
        }
        if (i >> 11 & 1) return OP(undefined);
        return bits(i, 12, 4) == 15 && U && !Q ? OP(undefined) : PURE(mod_imm);
    }
    u32 sz = bits(i, 22, 2);
    if (i >> 21 & 1) {
        if (i >> 10 & 1) {
            u32 op = bits(i, 11, 5);
            if (op >= 0x18) {
                if ((sz & 1) && !Q) return OP(undefined);
                return fp3_valid(fp3_key(i), false) ? pick_fp_three_same((sz & 1) << 6 | (Q) << 5 | (U) << 4 | (sz >> 1) << 3 | (op & 7), Upto<64>()) : OP(undefined);
            }
            return int3_valid(op, U, sz, Q, false) ? pick_three_same(Q << 8 | U << 7 | sz << 5 | op, Upto<512>()) : OP(undefined);
        }
        if (!(i >> 11 & 1)) {
            u32 op = bits(i, 12, 4);
            if (op == 15 || (op == 14 ? U || sz == 1 || sz == 2 : sz == 3)) return OP(undefined);
            if ((op == 9 || op == 11 || op == 13) && (U || sz == 0)) return OP(undefined);
            return OP(three_diff);
        }
        u32 g = bits(i, 17, 4), op = bits(i, 12, 5);
        if (g == 0) return misc_valid(op, U, sz, Q, false) ? pick_two_misc(Q << 8 | U << 7 | sz << 5 | op, Upto<512>()) : OP(undefined);
        if (g == 8) {
            if (op == 0x0c || op == 0x0f) return U && Q && !(sz & 1) ? OP(across) : OP(undefined);
            if (sz == 3 || (sz == 2 && !Q)) return OP(undefined);
            return op == 0x03 || op == 0x0a || op == 0x1a || (op == 0x1b && !U) ? OP(across) : OP(undefined);
        }
        if (g == 4) return !U && Q && sz == 0 && op >= 4 && op < 8 ? OP(aes) : OP(undefined);
        return OP(undefined);
    }
    if (i >> 15 & 1) return OP(undefined);
    if (!(i >> 10 & 1)) {
        if (U) return sz == 0 && (Q || !(i >> 14 & 1)) ? PURE(ext) : OP(undefined);
        if (!(i >> 11 & 1)) return sz == 0 ? OP(tbl) : OP(undefined);
        u32 op = bits(i, 12, 3);
        return (op & 3) == 0 || (sz == 3 && !Q) ? OP(undefined) : pick_permute(Q << 5 | sz << 3 | op, Upto<64>());
    }
    if (sz || !bits(i, 16, 4) ) return OP(undefined);
    u32 imm4 = bits(i, 11, 4), es = __builtin_ctz(bits(i, 16, 5));
    if (U) return Q ? OP(copy) : OP(undefined);
    switch (imm4) {
    case 0: return es == 3 && !Q ? OP(undefined) : pick_copy(Q << 2 | es, Upto<24>());
    case 1: return es == 3 && !Q ? OP(undefined) : pick_dup(Q << 2 | es, Upto<8>());
    case 3: return Q ? pick_copy(8 | Q << 2 | es, Upto<24>()) : OP(undefined);
    case 5: return Q ? (es < 3 ? OP(copy) : OP(undefined)) : (es < 2 ? OP(copy) : OP(undefined));
    case 7: return (es == 3) == bool(Q) ? pick_copy(16 | Q << 2 | es, Upto<24>()) : OP(undefined);
    }
    return OP(undefined);
}
} // namespace a64
