// Deterministic random instruction generator shared by the reference (QEMU) and emulator sides.
#pragma once
#include <stdint.h>
#include <string.h>
#define MEM_BASE 0x10000000ull
#define MEM_SIZE 0x40000ull
#define STACK_BASE 0x20000000ull
typedef struct { uint64_t x[28], sp, nzcv; uint64_t v[32][2]; } State;
typedef struct { uint32_t illegal, pad; State st; } Result_;
static uint64_t rng_s;
static uint64_t rnd(void) { rng_s ^= rng_s << 13; rng_s ^= rng_s >> 7; rng_s ^= rng_s << 17; return rng_s * 0x2545F4914F6CDD1Dull; }
static uint64_t rval(void) {
    static const uint64_t sp[] = {0, 1, ~0ull, 0x7fffffffffffffffull, 0x8000000000000000ull, 0x7fffffff80000000ull, 0x80000000ffffffffull, 0x7f, 0x80, 0x7fff8000ull, 0xffffffffull};
    switch (rnd() % 4) { case 0: return sp[rnd() % 11]; case 1: return rnd() % 130; default: return rnd(); }
}
static uint64_t rfp(void) {
    static const uint32_t f[] = {0, 0x80000000, 0x3f800000, 0xbf800000, 0x7f800000, 0xff800000, 0x7fc00001, 0xffc12345, 0x7f800001, 0xffa00000,
        0x00000001, 0x807fffff, 0x7f7fffff, 0x3f000000, 0xc0200000, 0x4f000000, 0xcf000000, 0x5f000000, 0x40600000, 0x4effffff, 0x00800000, 0x33000001, 0x477fefff, 0x477ff000};
    static const uint64_t d[] = {0, 1ull << 63, 0x3ff0000000000000, 0xbff0000000000000, 0x7ff0000000000000, 0xfff0000000000000, 0x7ff8000000000001, 0xfff8123456789abc,
        0x7ff0000000000001, 0xfff4000000000000, 1, 0x800fffffffffffff, 0x7fefffffffffffff, 0x3fe0000000000000, 0xc004000000000000, 0x43e0000000000000, 0xc3e0000000000000,
        0x41e0000000000000, 0x36a0000000000001, 0x3810000000000000, 0x47efffffe0000000, 0x47effffff0000000, 0x3f10000000000000, 0x40effdffffffffff};
    switch (rnd() % 5) {
    case 0: return d[rnd() % 24];
    case 1: return f[rnd() % 24] | (uint64_t)f[rnd() % 24] << 32;
    case 2: return (rnd() & 0x800fffffffffffffull) | (uint64_t)(1023 - 40 + rnd() % 100) << 52;
    case 3: return (rnd() & 0x807fffff807fffffull) | (uint64_t)(127 - 20 + rnd() % 60) << 23 | (uint64_t)(127 - 20 + rnd() % 60) << 55;
    default: return rnd();
    }
}
static int busy(uint32_t r) { return r >= 28 && r <= 30; }
/// Returns the instruction and fills in the starting state. cls: 0 imm, 1 reg, 2 simd/fp, 3 load/store
static uint32_t gen(uint32_t seed, int cls, State* s) {
    rng_s = (uint64_t)seed * 0x9E3779B97F4A7C15ull + cls * 77 + 1;
    for (int i = 0; i < 8; i++) rnd();
    memset(s, 0, sizeof *s);
    for (int i = 0; i < 28; i++) s->x[i] = rval();
    s->sp = STACK_BASE + 0x8000 + (rnd() % 64) * 16;
    s->nzcv = (rnd() & 15) << 28;
    int fpv = rnd() % 4;
    for (int i = 0; i < 32; i++) for (int j = 0; j < 2; j++) s->v[i][j] = fpv ? rfp() : rval();
    for (;;) {
        uint32_t i = (uint32_t)rnd(), rd = i & 31, rn = i >> 5 & 31, rm = i >> 16 & 31, ra = i >> 10 & 31;
        if (cls != 3 && (busy(rd) || busy(rn) || busy(rm) || busy(ra))) continue;
        if (cls == 0) { i = (i & ~(15u << 25)) | (8u | (rnd() & 1)) << 25; if ((i >> 24 & 31) == 16) continue; }
        else if (cls == 1) i = (i & ~(7u << 25)) | 5u << 25;
        else if (cls == 2) {
            i = (i & ~(7u << 25)) | 7u << 25;
            // Bias towards real encodings: most of the space needs bit 31 clear.
            if (rnd() % 8) i &= ~(1u << 31);
            if (rnd() % 3 == 0) i = (i & ~(0x1fu << 17)) | (rnd() % 2 ? 0x10u : 0x18u) << 17;   // misc / across groups
            if (((i & 0x7e000000) == 0x1e000000 || (i & 0x7f000000) == 0x1f000000) && (i >> 23 & 1) && rnd() % 4) i &= ~(1u << 23);
        } else {
            i = (i & ~((1u << 27) | (1u << 25))) | 1u << 27;
            i = (i & ~(31u << 5)) | 20u << 5;
            if ((i >> 27 & 7) == 3 && !(i >> 24 & 1)) continue;       // literal loads are PC relative
            rd = i & 31; ra = i >> 10 & 31;
            if (busy(rd) || rd == 20) continue;
            int g = i >> 27 & 7;
            if (g == 1 || g == 5) { if (busy(ra) || ra == 20 || ra == rd) continue; }
            if (g == 7 && !(i >> 24 & 1) && (i >> 21 & 1)) i = (i & ~(31u << 16)) | 21u << 16;
            if (g == 1) {
                if (rnd() % 2) i = (i & ~(31u << 16)) | (i >> 23 & 1 ? 21u : 0u) << 16;
                if (!(i >> 26 & 1)) { i |= 31u << 10; if (i >> 21 & 1) i = (i & ~(31u << 10)) | ((rd + 1) % 20) << 10; i = (i & ~(31u << 16)) | (i >> 23 & 1 && rnd() % 8 ? 31u : 22u) << 16; if (rd == 22) continue; }
                else if (busy(i >> 16 & 31)) continue;
            }
            s->x[20] = MEM_BASE + 0x10000 + rnd() % 64;
            if (g == 1 && !(i >> 26 & 1)) s->x[20] &= ~15ull;
            s->x[21] = rnd() % 256;
        }
        return i;
    }
}
