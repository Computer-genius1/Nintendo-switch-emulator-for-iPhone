// Decoders for the ETC2/EAC, BC6H and ASTC texture formats.
#include "blocks.h"
#include <algorithm>
#include <bit>

namespace gpu {
namespace {
u64 be64(const u8* p) { u64 v = 0; for (int i = 0; i < 8; i++) v = v << 8 | p[i]; return v; }
int clamp8(int v) { return std::clamp(v, 0, 255); }
float channel(int v, bool srgb) { return srgb ? srgb_byte(u32(v)) : float(v) / 255; }

// ---- ETC2 ----
constexpr int etc_modifiers[8][2] = {{2, 8}, {5, 17}, {9, 29}, {13, 42}, {18, 60}, {24, 80}, {33, 106}, {47, 183}};
constexpr int etc_distances[8] = {3, 6, 11, 16, 23, 32, 41, 64};
constexpr s8 eac_modifiers[16][8] = {
    {-3, -6, -9, -15, 2, 5, 8, 14}, {-3, -7, -10, -13, 2, 6, 9, 12}, {-2, -5, -8, -13, 1, 4, 7, 12}, {-2, -4, -6, -13, 1, 3, 5, 12},
    {-3, -6, -8, -12, 2, 5, 7, 11}, {-3, -7, -9, -11, 2, 6, 8, 10}, {-4, -7, -8, -11, 3, 6, 7, 10}, {-3, -5, -8, -11, 2, 4, 7, 10},
    {-2, -6, -8, -10, 1, 5, 7, 9}, {-2, -5, -8, -10, 1, 4, 7, 9}, {-2, -4, -8, -10, 1, 3, 7, 9}, {-2, -5, -7, -10, 1, 4, 6, 9},
    {-3, -4, -7, -10, 2, 3, 6, 9}, {-1, -2, -3, -10, 0, 1, 2, 9}, {-4, -6, -8, -9, 3, 5, 7, 8}, {-3, -5, -7, -9, 2, 4, 6, 8}};

void etc2_colors(u64 v, bool punch, bool srgb, f4 out[16]) {
    auto bits = [&](int hi, int n) { return int(v >> (hi - n + 1) & ((1u << n) - 1)); };
    auto x4 = [](int c) { return c << 4 | c; };
    auto x5 = [](int c) { return c << 3 | c >> 2; };
    auto x6 = [](int c) { return c << 2 | c >> 4; };
    auto x7 = [](int c) { return c << 1 | c >> 6; };
    bool diff = v >> 33 & 1, opaque = !punch || diff;
    auto index = [&](int x, int y) { int i = x * 4 + y; return int(v >> (16 + i) & 1) << 1 | int(v >> i & 1); };
    auto put = [&](int x, int y, const int c[3], int add, bool clear) {
        f4& o = out[y * 4 + x];
        if (clear) { o = f4{0, 0, 0, 0}; return; }
        o = f4{channel(clamp8(c[0] + add), srgb), channel(clamp8(c[1] + add), srgb), channel(clamp8(c[2] + add), srgb), 1};
    };
    int base[2][3];
    if (!diff && !punch) {
        for (int c = 0; c < 3; c++) { base[0][c] = x4(bits(63 - c * 8, 4)); base[1][c] = x4(bits(59 - c * 8, 4)); }
    } else {
        int a[3], b[3];
        for (int c = 0; c < 3; c++) { a[c] = bits(63 - c * 8, 5); int d = bits(58 - c * 8, 3); b[c] = a[c] + (d >= 4 ? d - 8 : d); }
        auto out_of_range = [&](int c) { return b[c] < 0 || b[c] > 31; };
        if (out_of_range(0) || out_of_range(1)) {                         // T and H modes: four paint colours
            int c1[3], c2[3], paint[4][3], d;
            bool t_mode = out_of_range(0);
            if (t_mode) {
                c1[0] = x4(bits(60, 2) << 2 | bits(57, 2)); c1[1] = x4(bits(55, 4)); c1[2] = x4(bits(51, 4));
                c2[0] = x4(bits(47, 4)); c2[1] = x4(bits(43, 4)); c2[2] = x4(bits(39, 4));
                d = etc_distances[bits(35, 2) << 1 | bits(32, 1)];
            } else {
                int r1 = bits(62, 4), g1 = bits(58, 3) << 1 | bits(52, 1), b1 = bits(51, 1) << 3 | bits(49, 3);
                int r2 = bits(46, 4), g2 = bits(42, 4), b2 = bits(38, 4);
                int order = (r1 << 8 | g1 << 4 | b1) >= (r2 << 8 | g2 << 4 | b2);
                d = etc_distances[bits(34, 1) << 2 | bits(32, 1) << 1 | order];
                c1[0] = x4(r1); c1[1] = x4(g1); c1[2] = x4(b1); c2[0] = x4(r2); c2[1] = x4(g2); c2[2] = x4(b2);
            }
            for (int c = 0; c < 3; c++) {
                if (t_mode) { paint[0][c] = c1[c]; paint[1][c] = clamp8(c2[c] + d); paint[2][c] = c2[c]; paint[3][c] = clamp8(c2[c] - d); }
                else { paint[0][c] = clamp8(c1[c] + d); paint[1][c] = clamp8(c1[c] - d); paint[2][c] = clamp8(c2[c] + d); paint[3][c] = clamp8(c2[c] - d); }
            }
            for (int y = 0; y < 4; y++) for (int x = 0; x < 4; x++) { int i = index(x, y); put(x, y, paint[i], 0, !opaque && i == 2); }
            return;
        }
        if (out_of_range(2)) {                                            // planar mode
            int o[3] = {x6(bits(62, 6)), x7(bits(56, 1) << 6 | bits(54, 6)), x6(bits(48, 1) << 5 | bits(44, 2) << 3 | bits(41, 3))};
            int h[3] = {x6(bits(38, 5) << 1 | bits(32, 1)), x7(bits(31, 7)), x6(bits(24, 6))};
            int w[3] = {x6(bits(18, 6)), x7(bits(12, 7)), x6(bits(5, 6))};
            for (int y = 0; y < 4; y++)
                for (int x = 0; x < 4; x++) {
                    int c[3];
                    for (int k = 0; k < 3; k++) c[k] = (x * (h[k] - o[k]) + y * (w[k] - o[k]) + 4 * o[k] + 2) >> 2;
                    put(x, y, c, 0, false);
                }
            return;
        }
        for (int c = 0; c < 3; c++) { base[0][c] = x5(a[c]); base[1][c] = x5(b[c]); }
    }
    bool flip = v >> 32 & 1;
    int table[2] = {bits(39, 3), bits(36, 3)};
    for (int y = 0; y < 4; y++)
        for (int x = 0; x < 4; x++) {
            int s = flip ? y >> 1 : x >> 1, i = index(x, y), m = etc_modifiers[table[s]][i & 1];
            if (!opaque && !(i & 1)) m = 0;
            put(x, y, base[s], i & 2 ? -m : m, !opaque && i == 2);
        }
}
template <class F> void eac(const u8* p, F&& put) {
    u64 v = be64(p);
    const s8* m = eac_modifiers[v >> 48 & 15];
    for (int x = 0; x < 4; x++) for (int y = 0; y < 4; y++) put(y * 4 + x, int(v >> 52 & 15), int(m[v >> (45 - 3 * (x * 4 + y)) & 7]));
}
void eac11(const u8* p, bool is_signed, int c, f4 out[16]) {
    eac(p, [&](int i, int mul, int mod) {
        mod *= mul ? mul * 8 : 1;
        if (is_signed) out[i][c] = float(std::clamp(std::max(int(s8(p[0])), -127) * 8 + mod, -1023, 1023)) / 1023;
        else out[i][c] = float(std::clamp(p[0] * 8 + 4 + mod, 0, 2047)) / 2047;
    });
}

struct Bits {
    u128 v;
    u32 get(u32 n) { u32 r = u32(v) & ((1u << n) - 1); v >>= n; return r; }
};

// ---- BC6H ----
// Each field is endpoint/channel, lowest bit and size; a negative size means the bits are reversed.
struct Field { u8 e, c; s8 lo, n; };
enum { R, G, B };
struct Bc6Mode { u8 id, bits, delta[3]; bool two, transformed; Field f[28]; };
constexpr Bc6Mode bc6_modes[] = {
    {0x00, 10, {5, 5, 5}, true, true, {{2,G,4,1},{2,B,4,1},{3,B,4,1},{0,R,0,10},{0,G,0,10},{0,B,0,10},{1,R,0,5},{3,G,4,1},{2,G,0,4},{1,G,0,5},{3,B,0,1},{3,G,0,4},{1,B,0,5},{3,B,1,1},{2,B,0,4},{2,R,0,5},{3,B,2,1},{3,R,0,5},{3,B,3,1}}},
    {0x01, 7, {6, 6, 6}, true, true, {{2,G,5,1},{3,G,4,1},{3,G,5,1},{0,R,0,7},{3,B,0,1},{3,B,1,1},{2,B,4,1},{0,G,0,7},{2,B,5,1},{3,B,2,1},{2,G,4,1},{0,B,0,7},{3,B,3,1},{3,B,5,1},{3,B,4,1},{1,R,0,6},{2,G,0,4},{1,G,0,6},{3,G,0,4},{1,B,0,6},{2,B,0,4},{2,R,0,6},{3,R,0,6}}},
    {0x02, 11, {5, 4, 4}, true, true, {{0,R,0,10},{0,G,0,10},{0,B,0,10},{1,R,0,5},{0,R,10,1},{2,G,0,4},{1,G,0,4},{0,G,10,1},{3,B,0,1},{3,G,0,4},{1,B,0,4},{0,B,10,1},{3,B,1,1},{2,B,0,4},{2,R,0,5},{3,B,2,1},{3,R,0,5},{3,B,3,1}}},
    {0x06, 11, {4, 5, 4}, true, true, {{0,R,0,10},{0,G,0,10},{0,B,0,10},{1,R,0,4},{0,R,10,1},{3,G,4,1},{2,G,0,4},{1,G,0,5},{0,G,10,1},{3,G,0,4},{1,B,0,4},{0,B,10,1},{3,B,1,1},{2,B,0,4},{2,R,0,4},{3,B,0,1},{3,B,2,1},{3,R,0,4},{2,G,4,1},{3,B,3,1}}},
    {0x0a, 11, {4, 4, 5}, true, true, {{0,R,0,10},{0,G,0,10},{0,B,0,10},{1,R,0,4},{0,R,10,1},{2,B,4,1},{2,G,0,4},{1,G,0,4},{0,G,10,1},{3,B,0,1},{3,G,0,4},{1,B,0,5},{0,B,10,1},{2,B,0,4},{2,R,0,4},{3,B,1,1},{3,B,2,1},{3,R,0,4},{3,B,4,1},{3,B,3,1}}},
    {0x0e, 9, {5, 5, 5}, true, true, {{0,R,0,9},{2,B,4,1},{0,G,0,9},{2,G,4,1},{0,B,0,9},{3,B,4,1},{1,R,0,5},{3,G,4,1},{2,G,0,4},{1,G,0,5},{3,B,0,1},{3,G,0,4},{1,B,0,5},{3,B,1,1},{2,B,0,4},{2,R,0,5},{3,B,2,1},{3,R,0,5},{3,B,3,1}}},
    {0x12, 8, {6, 5, 5}, true, true, {{0,R,0,8},{3,G,4,1},{2,B,4,1},{0,G,0,8},{3,B,2,1},{2,G,4,1},{0,B,0,8},{3,B,3,1},{3,B,4,1},{1,R,0,6},{2,G,0,4},{1,G,0,5},{3,B,0,1},{3,G,0,4},{1,B,0,5},{3,B,1,1},{2,B,0,4},{2,R,0,6},{3,R,0,6}}},
    {0x16, 8, {5, 6, 5}, true, true, {{0,R,0,8},{3,B,0,1},{2,B,4,1},{0,G,0,8},{2,G,5,1},{2,G,4,1},{0,B,0,8},{3,G,5,1},{3,B,4,1},{1,R,0,5},{3,G,4,1},{2,G,0,4},{1,G,0,6},{3,G,0,4},{1,B,0,5},{3,B,1,1},{2,B,0,4},{2,R,0,5},{3,B,2,1},{3,R,0,5},{3,B,3,1}}},
    {0x1a, 8, {5, 5, 6}, true, true, {{0,R,0,8},{3,B,1,1},{2,B,4,1},{0,G,0,8},{2,B,5,1},{2,G,4,1},{0,B,0,8},{3,B,5,1},{3,B,4,1},{1,R,0,5},{3,G,4,1},{2,G,0,4},{1,G,0,5},{3,B,0,1},{3,G,0,4},{1,B,0,6},{2,B,0,4},{2,R,0,5},{3,B,2,1},{3,R,0,5},{3,B,3,1}}},
    {0x1e, 6, {6, 6, 6}, true, false, {{0,R,0,6},{3,G,4,1},{3,B,0,1},{3,B,1,1},{2,B,4,1},{0,G,0,6},{2,G,5,1},{2,B,5,1},{3,B,2,1},{2,G,4,1},{0,B,0,6},{3,G,5,1},{3,B,3,1},{3,B,5,1},{3,B,4,1},{1,R,0,6},{2,G,0,4},{1,G,0,6},{3,G,0,4},{1,B,0,6},{2,B,0,4},{2,R,0,6},{3,R,0,6}}},
    {0x03, 10, {10, 10, 10}, false, false, {{0,R,0,10},{0,G,0,10},{0,B,0,10},{1,R,0,10},{1,G,0,10},{1,B,0,10}}},
    {0x07, 11, {9, 9, 9}, false, true, {{0,R,0,10},{0,G,0,10},{0,B,0,10},{1,R,0,9},{0,R,10,1},{1,G,0,9},{0,G,10,1},{1,B,0,9},{0,B,10,1}}},
    {0x0b, 12, {8, 8, 8}, false, true, {{0,R,0,10},{0,G,0,10},{0,B,0,10},{1,R,0,8},{0,R,10,-2},{1,G,0,8},{0,G,10,-2},{1,B,0,8},{0,B,10,-2}}},
    {0x0f, 16, {4, 4, 4}, false, true, {{0,R,0,10},{0,G,0,10},{0,B,0,10},{1,R,0,4},{0,R,10,-6},{1,G,0,4},{0,G,10,-6},{1,B,0,4},{0,B,10,-6}}},
};
int sign_extend(int v, int n) { return int(u32(v) << (32 - n)) >> (32 - n); }
int bc6_unquantize(int v, int bits, bool is_signed) {
    if (!is_signed) return bits >= 15 || !v ? v : v == (1 << bits) - 1 ? 0xffff : ((v << 15) + 0x4000) >> (bits - 1);
    if (bits >= 16 || !v) return v;
    int a = std::abs(v), r = a >= (1 << (bits - 1)) - 1 ? 0x7fff : ((a << 15) + 0x4000) >> (bits - 1);
    return v < 0 ? -r : r;
}

// ---- ASTC ----
// Value ranges a sequence can hold, from smallest to largest: number of bits, plus a trit or a quint.
struct Range { u8 bits, trits, quints; u16 count; };
constexpr Range ranges[21] = {{1, 0, 0, 2}, {0, 1, 0, 3}, {2, 0, 0, 4}, {0, 0, 1, 5}, {1, 1, 0, 6}, {3, 0, 0, 8}, {1, 0, 1, 10}, {2, 1, 0, 12}, {4, 0, 0, 16}, {2, 0, 1, 20}, {3, 1, 0, 24},
                              {5, 0, 0, 32}, {3, 0, 1, 40}, {4, 1, 0, 48}, {6, 0, 0, 64}, {4, 0, 1, 80}, {5, 1, 0, 96}, {7, 0, 0, 128}, {5, 0, 1, 160}, {6, 1, 0, 192}, {8, 0, 0, 256}};
u32 sequence_bits(u32 n, const Range& r) { return n * r.bits + (r.trits ? (n * 8 + 4) / 5 : 0) + (r.quints ? (n * 7 + 2) / 3 : 0); }

/// Reads n values; each comes out as its low bits and its trit or quint.
void read_sequence(Bits b, u32 n, const Range& r, u8* low, u8* digit) {
    for (u32 i = 0; i < n;) {
        u32 left = n - i;
        if (r.trits) {
            static constexpr u8 pieces[5] = {2, 2, 1, 2, 1};
            u32 t = 0, at = 0, m = std::min(left, 5u);
            for (u32 k = 0; k < m; k++) { low[i + k] = u8(b.get(r.bits)); t |= b.get(pieces[k]) << at; at += pieces[k]; }
            u32 c, t4, t3, t2, t1, t0;
            if ((t >> 2 & 7) == 7) { c = (t >> 5 & 7) << 2 | (t & 3); t4 = t3 = 2; }
            else { c = t & 31; if ((t >> 5 & 3) == 3) { t4 = 2; t3 = t >> 7 & 1; } else { t4 = t >> 7 & 1; t3 = t >> 5 & 3; } }
            if ((c & 3) == 3) { t2 = 2; t1 = c >> 4 & 1; t0 = (c >> 3 & 1) << 1 | ((c >> 2 & 1) & ~(c >> 3 & 1)); }
            else if ((c >> 2 & 3) == 3) { t2 = 2; t1 = 2; t0 = c & 3; }
            else { t2 = c >> 4 & 1; t1 = c >> 2 & 3; t0 = (c >> 1 & 1) << 1 | ((c & 1) & ~(c >> 1 & 1)); }
            const u32 d[5] = {t0, t1, t2, t3, t4};
            for (u32 k = 0; k < m; k++) digit[i + k] = u8(d[k]);
            i += m;
        } else if (r.quints) {
            static constexpr u8 pieces[3] = {3, 2, 2};
            u32 q = 0, at = 0, m = std::min(left, 3u);
            for (u32 k = 0; k < m; k++) { low[i + k] = u8(b.get(r.bits)); q |= b.get(pieces[k]) << at; at += pieces[k]; }
            u32 q2, q1, q0;
            if ((q >> 1 & 3) == 3 && !(q >> 5 & 3)) { u32 z = q & 1; q2 = z << 2 | (q >> 4 & 1 & ~z) << 1 | (q >> 3 & 1 & ~z); q1 = q0 = 4; }
            else {
                u32 c;
                if ((q >> 1 & 3) == 3) { q2 = 4; c = (q >> 3 & 3) << 3 | (~(q >> 5) & 3) << 1 | (q & 1); }
                else { q2 = q >> 5 & 3; c = q & 31; }
                if ((c & 7) == 5) { q1 = 4; q0 = c >> 3 & 3; } else { q1 = c >> 3 & 3; q0 = c & 7; }
            }
            const u32 d[3] = {q0, q1, q2};
            for (u32 k = 0; k < m; k++) digit[i + k] = u8(d[k]);
            i += m;
        } else { low[i] = u8(b.get(r.bits)); digit[i++] = 0; }
    }
}
/// Widens a value to `width` bits by repeating its bits.
u32 replicate(u32 v, u32 bits, u32 width) {
    u32 r = 0;
    for (int at = int(width - bits); at > -int(bits); at -= int(bits)) r |= at >= 0 ? v << at : v >> -at;
    return r;
}
u32 color_value(const Range& r, u32 m, u32 d) {
    if (!r.trits && !r.quints) return replicate(m, r.bits, 8);
    u32 a = m & 1 ? 0x1ff : 0, b = 0, c, x = m >> 1;
    if (r.trits) {
        static constexpr u8 k[7] = {0, 204, 93, 44, 22, 11, 5};
        c = k[r.bits];
        switch (r.bits) {
        case 2: b = x * 0x116; break;
        case 3: b = x << 7 | x << 2 | x; break;
        case 4: b = x << 6 | x; break;
        case 5: b = x << 5 | x >> 2; break;
        case 6: b = x << 4 | x >> 4; break;
        }
    } else {
        static constexpr u8 k[6] = {0, 113, 54, 26, 13, 6};
        c = k[r.bits];
        switch (r.bits) {
        case 2: b = x * 0x10c; break;
        case 3: b = x << 7 | x << 1 | x >> 1; break;
        case 4: b = x << 6 | x >> 1; break;
        case 5: b = x << 5 | x >> 3; break;
        }
    }
    u32 t = (d * c + b) ^ a;
    return (a & 0x80) | t >> 2;
}
u32 weight_value(const Range& r, u32 m, u32 d) {
    u32 w;
    if (!r.trits && !r.quints) w = replicate(m, r.bits, 6);
    else if (!r.bits) { static constexpr u8 t3[3] = {0, 32, 63}, t5[5] = {0, 16, 32, 47, 63}; w = r.trits ? t3[d] : t5[d]; }
    else {
        u32 a = m & 1 ? 0x7f : 0, b = 0, c, x = m >> 1;
        if (r.trits) { static constexpr u8 k[4] = {0, 50, 23, 11}; c = k[r.bits]; b = r.bits == 2 ? x * 0x45 : r.bits == 3 ? x << 5 | x : 0; }
        else { static constexpr u8 k[3] = {0, 28, 13}; c = k[r.bits]; b = r.bits == 2 ? x * 0x42 : 0; }
        u32 t = (d * c + b) ^ a;
        w = (a & 0x20) | t >> 2;
    }
    return w > 32 ? w + 1 : w;
}
u32 astc_partition(u32 seed, u32 x, u32 y, u32 count, bool small) {
    if (count == 1) return 0;
    if (small) { x <<= 1; y <<= 1; }
    seed += (count - 1) * 1024;
    u32 n = seed;
    n ^= n >> 15; n -= n << 17; n += n << 7; n += n << 4; n ^= n >> 5; n += n << 16; n ^= n >> 7; n ^= n >> 3; n ^= n << 6; n ^= n >> 17;
    u32 s[8];
    for (int i = 0; i < 8; i++) { s[i] = n >> (4 * i) & 15; s[i] *= s[i]; }
    u32 a = seed & 2 ? 4 : 5, b = count == 3 ? 6 : 5, s1 = seed & 1 ? a : b, s2 = seed & 1 ? b : a;
    static constexpr u8 last[4] = {14, 10, 6, 2};
    u32 best = 0, most = 0;
    for (u32 i = 0; i < count; i++) {
        u32 v = ((s[i * 2] >> s1) * x + (s[i * 2 + 1] >> s2) * y + (n >> last[i])) & 63;
        if (i == 0 || v > most) { best = i; most = v; }
    }
    return best;
}
/// Turns the stored values of one endpoint pair into two RGBA colours. False for the HDR kinds.
bool astc_endpoints(u32 mode, const u8* q, int a[4], int b[4]) {
    int v[8];
    for (int i = 0; i < 8; i++) v[i] = q[i];
    auto set = [](int* o, int r, int g, int bl, int al) { o[0] = clamp8(r); o[1] = clamp8(g); o[2] = clamp8(bl); o[3] = clamp8(al); };
    auto contract = [&](int* o, int r, int g, int bl, int al) { set(o, (r + bl) >> 1, (g + bl) >> 1, bl, al); };
    auto transfer = [](int& d, int& base) { base = base >> 1 | (d & 0x80); d = d >> 1 & 0x3f; if (d & 0x20) d -= 0x40; };
    switch (mode) {
    case 0: set(a, v[0], v[0], v[0], 255); set(b, v[1], v[1], v[1], 255); return true;
    case 1: { int l0 = v[0] >> 2 | (v[1] & 0xc0), l1 = std::min(l0 + (v[1] & 0x3f), 255); set(a, l0, l0, l0, 255); set(b, l1, l1, l1, 255); return true; }
    case 4: set(a, v[0], v[0], v[0], v[2]); set(b, v[1], v[1], v[1], v[3]); return true;
    case 5: transfer(v[1], v[0]); transfer(v[3], v[2]); set(a, v[0], v[0], v[0], v[2]); set(b, v[0] + v[1], v[0] + v[1], v[0] + v[1], v[2] + v[3]); return true;
    case 6: set(a, v[0] * v[3] >> 8, v[1] * v[3] >> 8, v[2] * v[3] >> 8, 255); set(b, v[0], v[1], v[2], 255); return true;
    case 10: set(a, v[0] * v[3] >> 8, v[1] * v[3] >> 8, v[2] * v[3] >> 8, v[4]); set(b, v[0], v[1], v[2], v[5]); return true;
    case 8: case 12: {
        int a0 = mode == 12 ? v[6] : 255, a1 = mode == 12 ? v[7] : 255;
        if (v[1] + v[3] + v[5] >= v[0] + v[2] + v[4]) { set(a, v[0], v[2], v[4], a0); set(b, v[1], v[3], v[5], a1); }
        else { contract(a, v[1], v[3], v[5], a1); contract(b, v[0], v[2], v[4], a0); }
        return true;
    }
    case 9: case 13: {
        transfer(v[1], v[0]); transfer(v[3], v[2]); transfer(v[5], v[4]);
        int a0 = 255, a1 = 255;
        if (mode == 13) { transfer(v[7], v[6]); a0 = v[6]; a1 = v[6] + v[7]; }
        if (v[1] + v[3] + v[5] >= 0) { set(a, v[0], v[2], v[4], a0); set(b, v[0] + v[1], v[2] + v[3], v[4] + v[5], a1); }
        else { contract(a, v[0] + v[1], v[2] + v[3], v[4] + v[5], a1); contract(b, v[0], v[2], v[4], a0); }
        return true;
    }
    }
    return false;
}
bool astc_decode(const u8* p, u32 bw, u32 bh, bool srgb, f4* out) {
    u128 block;
    std::memcpy(&block, p, 16);
    u32 mode = u32(block) & 0x7ff, total = bw * bh;
    if ((mode & 0x1ff) == 0x1fc) {                       // one colour for the whole block
        if (mode & 0x200 || (u32(block) >> 10 & 3) != 3) return false;
        u32 e[4];
        for (int i = 0; i < 4; i++) e[i] = u32(block >> (12 + 13 * i)) & 0x1fff;
        bool none = e[0] == 0x1fff && e[1] == 0x1fff && e[2] == 0x1fff && e[3] == 0x1fff;
        if (!none && (e[0] >= e[1] || e[2] >= e[3])) return false;
        f4 c;
        for (int i = 0; i < 4; i++) { u32 v = u32(block >> (64 + 16 * i)) & 0xffff; c[i] = srgb && i < 3 ? srgb_byte(v >> 8) : float(v) / 65535; }
        std::fill_n(out, total, c);
        return true;
    }
    if ((mode & 15) == 0) return false;
    u32 gw, gh, range, a = mode >> 5 & 3;
    bool dual = mode >> 10 & 1, high = mode >> 9 & 1;
    if (mode & 3) {
        u32 b = mode >> 7 & 3;
        range = (mode & 3) << 1 | (mode >> 4 & 1);
        switch (mode >> 2 & 3) {
        case 0: gw = b + 4; gh = a + 2; break;
        case 1: gw = b + 8; gh = a + 2; break;
        case 2: gw = a + 2; gh = b + 8; break;
        default: if (b & 2) { gw = (b & 1) + 2; gh = a + 2; } else { gw = a + 2; gh = (b & 1) + 6; }
        }
    } else {
        range = (mode >> 2 & 3) << 1 | (mode >> 4 & 1);
        switch (mode >> 7 & 3) {
        case 0: gw = 12; gh = a + 2; break;
        case 1: gw = a + 2; gh = 12; break;
        case 2: gw = a + 6; gh = (mode >> 9 & 3) + 6; dual = high = false; break;
        default: if (a == 0) { gw = 6; gh = 10; } else if (a == 1) { gw = 10; gh = 6; } else return false;
        }
    }
    if (range < 2 || gw > bw || gh > bh) return false;
    const Range& wr = ranges[range - 2 + (high ? 6 : 0)];
    u32 planes = dual ? 2 : 1, weights = gw * gh * planes, wbits = sequence_bits(weights, wr), parts = (u32(block) >> 11 & 3) + 1;
    if (weights > 64 || wbits < 24 || wbits > 96 || (parts == 4 && dual)) return false;

    u32 kind[4], seed = 0, at, below = 128 - wbits;       // `below`: the first bit after the space for colours
    if (parts == 1) { kind[0] = u32(block) >> 13 & 15; at = 17; }
    else {
        seed = u32(block) >> 13 & 0x3ff;
        u32 m = u32(block) >> 23 & 63;
        at = 29;
        if (!(m & 3)) for (u32 i = 0; i < parts; i++) kind[i] = m >> 2;
        else {
            u32 extra = 3 * parts - 4;
            below -= extra;
            m |= (u32(block >> below) & ((1u << extra) - 1)) << 6;
            for (u32 i = 0; i < parts; i++) kind[i] = ((m & 3) - 1 + (m >> (2 + i) & 1)) << 2 | (m >> (2 + parts + 2 * i) & 3);
        }
    }
    u32 second = 4;                                      // channel using the second plane of weights
    if (dual) { below -= 2; second = u32(block >> below) & 3; }
    u32 values = 0;
    for (u32 i = 0; i < parts; i++) values += ((kind[i] >> 2) + 1) * 2;
    if (values > 18 || below < at || below - at < (13 * values + 4) / 5) return false;
    int cr = 20;
    while (cr >= 0 && sequence_bits(values, ranges[cr]) > below - at) cr--;
    if (cr < 4) return false;
    u8 low[64], digit[64], stored[18 + 8] = {};
    u128 colour_bits = block >> at & ((u128(1) << (below - at)) - 1);
    read_sequence({colour_bits}, values, ranges[cr], low, digit);
    for (u32 i = 0; i < values; i++) stored[i] = u8(color_value(ranges[cr], low[i], digit[i]));
    int e[4][2][4];
    for (u32 i = 0, v = 0; i < parts; v += ((kind[i] >> 2) + 1) * 2, i++) if (!astc_endpoints(kind[i], stored + v, e[i][0], e[i][1])) return false;

    u128 reversed = 0;
    for (int i = 0; i < 16; i++) reversed = reversed << 8 | __builtin_bitreverse8(p[i]);
    read_sequence({reversed & ((u128(1) << wbits) - 1)}, weights, wr, low, digit);
    u8 w[2][64 + 16] = {};
    for (u32 i = 0; i < weights; i++) w[i % planes][i / planes] = u8(weight_value(wr, low[i], digit[i]));
    u32 dx = (1024 + bw / 2) / (bw - 1), dy = (1024 + bh / 2) / (bh - 1);
    for (u32 y = 0; y < bh; y++)
        for (u32 x = 0; x < bw; x++) {
            u32 gx = (dx * x * (gw - 1) + 32) >> 6, gy = (dy * y * (gh - 1) + 32) >> 6;
            u32 fx = gx & 15, fy = gy & 15, i = (gy >> 4) * gw + (gx >> 4);
            u32 w11 = (fx * fy + 8) >> 4, w10 = fy - w11, w01 = fx - w11, w00 = 16 - fx - fy + w11;
            u32 t[2] = {};
            for (u32 k = 0; k < planes; k++) t[k] = (w[k][i] * w00 + w[k][i + 1] * w01 + w[k][i + gw] * w10 + w[k][i + gw + 1] * w11 + 8) >> 4;
            const auto& pair = e[astc_partition(seed, x, y, parts, total < 31)];
            f4 c;
            for (u32 k = 0; k < 4; k++) {
                u32 f = t[k == second], lo = u32(pair[0][k]), hi = u32(pair[1][k]);
                lo = lo << 8 | (srgb ? 0x80 : lo); hi = hi << 8 | (srgb ? 0x80 : hi);
                u32 v = (lo * (64 - f) + hi * f + 32) >> 6;
                c[k] = srgb ? (k < 3 ? srgb_byte(v >> 8) : float(v >> 8) / 255) : float(v) / 65535;
            }
            out[y * bw + x] = c;
        }
    return true;
}
} // namespace

void etc2_block(const u8* p, Etc kind, bool srgb, bool is_signed, f4 out[16]) {
    switch (kind) {
    case Etc::Rgb: case Etc::RgbPunch: etc2_colors(be64(p), kind == Etc::RgbPunch, srgb, out); return;
    case Etc::Rgba:
        etc2_colors(be64(p + 8), false, srgb, out);
        eac(p, [&](int i, int mul, int mod) { out[i][3] = float(clamp8(p[0] + mod * mul)) / 255; });
        return;
    case Etc::R11: case Etc::Rg11:
        std::fill_n(out, 16, f4{0, 0, 0, 1});
        eac11(p, is_signed, 0, out);
        if (kind == Etc::Rg11) eac11(p + 8, is_signed, 1, out);
        return;
    }
}

void bc6h_block(const u8* p, bool is_signed, f4 out[16]) {
    Bits b;
    std::memcpy(&b.v, p, 16);
    u32 id = b.get(2);
    if (id > 1) id |= b.get(3) << 2;
    const Bc6Mode* m = nullptr;
    for (auto& e : bc6_modes) if (e.id == id) m = &e;
    std::fill_n(out, 16, f4{0, 0, 0, 1});
    if (!m) return;
    int e[4][3] = {};
    for (auto& f : m->f) {
        if (!f.n) break;
        if (f.n > 0) e[f.e][f.c] |= int(b.get(u32(f.n)) << f.lo);
        else for (int i = -f.n - 1; i >= 0; i--) e[f.e][f.c] |= int(b.get(1) << (f.lo + i));
    }
    u32 part = m->two ? b.get(5) : 0;
    int n = m->two ? 4 : 2;
    for (int c = 0; c < 3; c++) {
        if (is_signed) e[0][c] = sign_extend(e[0][c], m->bits);
        for (int i = 1; i < n; i++) {
            if (is_signed || m->transformed) e[i][c] = sign_extend(e[i][c], m->transformed ? m->delta[c] : m->bits);
            if (m->transformed) { e[i][c] = (e[0][c] + e[i][c]) & ((1 << m->bits) - 1); if (is_signed) e[i][c] = sign_extend(e[i][c], m->bits); }
        }
        for (int i = 0; i < n; i++) e[i][c] = bc6_unquantize(e[i][c], m->bits, is_signed);
    }
    static constexpr u8 w3[] = {0, 9, 18, 27, 37, 46, 55, 64}, w4[] = {0, 4, 9, 13, 17, 21, 26, 30, 34, 38, 43, 47, 51, 55, 60, 64};
    for (int i = 0; i < 16; i++) {
        bool anchor = i == 0 || (m->two && i == bptc_anchors[part]);
        u32 k = b.get((m->two ? 3u : 4u) - anchor), s = m->two ? (bptc_partitions[part] >> i & 1) * 2u : 0;
        int w = m->two ? w3[k] : w4[k];
        for (int c = 0; c < 3; c++) {
            int v = (e[s][c] * (64 - w) + e[s + 1][c] * w + 32) >> 6;
            u16 h = is_signed ? u16(v < 0 ? (-v * 31 >> 5) | 0x8000 : v * 31 >> 5) : u16(v * 31 >> 6);
            out[i][c] = half_to_float(h);
        }
    }
}

void astc_block(const u8* p, u32 bw, u32 bh, bool srgb, f4* out) {
    if (!astc_decode(p, bw, bh, srgb, out)) std::fill_n(out, bw * bh, f4{1, 0, 1, 1});      // what the format asks for
}
} // namespace gpu
