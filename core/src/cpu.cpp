// AArch64 integer, branch, system and load/store instructions.
#include "cpu.h"

static void decode_first(Cpu& c, const Cpu::Op* op, s64 left, u64 pc) {
    const_cast<Cpu::Op*>(op)->fn = a64::decode(op->insn);
    [[clang::musttail]] return op->fn(c, op, left, pc);
}
static void leave_page(Cpu& c, const Cpu::Op*, s64 left, u64 pc) {
    c.st.pc = pc;
    c.left = left - 6;
}

Cpu::Page* Cpu::lookup(u64 page) {
    if (cache_gen_ != mem.code_generation) {
        cache_.clear();
        for (auto& t : tlb) t = {};
        cache_gen_ = mem.code_generation;
    }
    auto& slot = cache_[page];
    if (!slot) {
        const u8* host = mem.fetch_page(page);
        if (!host) { cache_.erase(page); throw GuestFault{st.pc, GuestFault::Fetch}; }
        slot = std::make_unique<Page>();
        for (int i = 0; i < 1024; i++) { slot->ops[i].fn = decode_first; std::memcpy(&slot->ops[i].insn, host + i * 4, 4); }
        slot->ops[1024] = {leave_page, 0};
    }
    tlb[page & 255] = {page, slot.get()};
    return slot.get();
}

s64 Cpu::run(s64 budget) {
    svc = -1;
    left = budget;
    while (left > 0) {
        u64 pc = st.pc;
        if (pc & 3) throw GuestFault{pc, GuestFault::Fetch};
        const Op* op = &lookup(pc >> 12)->ops[(pc & 0xfff) >> 2];
        op->fn(*this, op, left, pc);
        if (svc >= 0) return budget - left;
        if (yielded) { yielded = false; return budget; }
    }
    return budget;
}

void Cpu::step(u32 insn) {
    const Op ops[2] = {{a64::decode(insn), insn}, {leave_page, 0}};
    ops[0].fn(*this, ops, 0, st.pc);
}

namespace a64 {

void undefined(Cpu& c, u32 i) { throw GuestFault{c.st.pc, GuestFault::Undefined, i}; }

static inline u32 bits(u32 i, int lo, int n) { return (i >> lo) & ((1u << n) - 1); }
static inline s64 sx(u64 v, int n) { return s64(v << (64 - n)) >> (64 - n); }
#define RD (i & 31)
#define RN (i >> 5 & 31)
#define RM (i >> 16 & 31)
#define RA (i >> 10 & 31)
#define SF (i >> 31)

static inline void wr(Cpu& c, u32 r, u64 v) { c.st.x[r] = v; c.st.x[31] = 0; }
static inline u64 rsp(Cpu& c, u32 r) { return r == 31 ? c.st.sp : c.st.x[r]; }
static inline void wsp(Cpu& c, u32 r, u64 v) { if (r == 31) c.st.sp = v; else c.st.x[r] = v; }

template <class T> static inline T add_flags(Cpu& c, T a, T b, bool carry) {
    using S = std::make_signed_t<T>;
    T t, r;
    bool c1 = __builtin_add_overflow(a, b, &t), c2 = __builtin_add_overflow(t, T(carry), &r);
    c.st.n = S(r) < 0; c.st.z = r == 0; c.st.c = c1 | c2;
    c.st.fv = S((a ^ r) & (b ^ r)) < 0;
    return r;
}
static inline u64 addsub(Cpu& c, bool sf, bool sub, bool flags, u64 a, u64 b, bool carry) {
    if (sub) b = ~b;
    if (sf) return flags ? add_flags<u64>(c, a, b, carry) : a + b + carry;
    return flags ? add_flags<u32>(c, a, b, carry) : u32(a + b + carry);
}
static inline void logic_flags(Cpu& c, u64 r, bool sf) {
    c.st.n = sf ? r >> 63 : r >> 31 & 1; c.st.z = r == 0; c.st.c = c.st.fv = false;
}

bool cond(const CpuState& s, u32 cc) {
    bool r;
    switch (cc >> 1) {
    case 0: r = s.z; break;
    case 1: r = s.c; break;
    case 2: r = s.n; break;
    case 3: r = s.fv; break;
    case 4: r = s.c && !s.z; break;
    case 5: r = s.n == s.fv; break;
    case 6: r = s.n == s.fv && !s.z; break;
    default: return true;
    }
    return (cc & 1) ? !r : r;
}

/// Expands an N:immr:imms logical immediate. Returns false for reserved encodings.
static bool bitmask_imm(u32 n, u32 immr, u32 imms, bool sf, u64& wmask, u64& tmask) {
    u32 key = n << 6 | (~imms & 0x3f);
    if (key < 2) return false;
    int len = 31 - __builtin_clz(key);
    u32 levels = (1u << len) - 1, s = imms & levels, r = immr & levels, esize = 1u << len;
    if (!sf && n) return false;
    auto ones = [](u32 k) { return k >= 64 ? ~0ull : (1ull << k) - 1; };
    u64 em = ones(esize), welem = ones(s + 1), telem = ones(((s - r) & levels) + 1);
    if (r) welem = (welem >> r | welem << (esize - r)) & em;
    wmask = tmask = 0;
    for (u32 k = 0; k < 64; k += esize) { wmask |= welem << k; tmask |= telem << k; }
    if (!sf) { wmask = u32(wmask); tmask = u32(tmask); }
    return true;
}

// ---- Data processing, immediate ----
static void adr(Cpu& c, u32 i) {
    s64 imm = sx(bits(i, 5, 19) << 2 | bits(i, 29, 2), 21);
    wr(c, RD, SF ? (c.st.pc & ~0xfffull) + (u64(imm) << 12) : c.st.pc + imm);
}
template <bool sf, bool sub, bool flags> static void addsub_imm(Cpu& c, u32 i) {
    u64 imm = u64(bits(i, 10, 12)) << (i >> 22 & 1 ? 12 : 0);
    u64 r = addsub(c, sf, sub, flags, rsp(c, RN), imm, sub);
    if constexpr (flags) wr(c, RD, r); else wsp(c, RD, r);
}
static void logic_imm(Cpu& c, u32 i) {
    u64 w, t;
    if (!bitmask_imm(i >> 22 & 1, bits(i, 16, 6), bits(i, 10, 6), SF, w, t)) undefined(c, i);
    if (w == (SF ? ~0ull : 0xffffffffull)) undefined(c, i);   // an all-ones mask is reserved
    u64 a = c.st.x[RN];
    switch (bits(i, 29, 2)) {
    case 0: wsp(c, RD, a & w); break;
    case 1: wsp(c, RD, SF ? a | w : u32(a | w)); break;
    case 2: wsp(c, RD, SF ? a ^ w : u32(a ^ w)); break;
    case 3: a &= w; logic_flags(c, a, SF); wr(c, RD, a); break;
    }
}
static void movn(Cpu& c, u32 i) { u64 v = ~(u64(bits(i, 5, 16)) << (bits(i, 21, 2) * 16)); wr(c, RD, SF ? v : u32(v)); }
static void movz(Cpu& c, u32 i) { wr(c, RD, u64(bits(i, 5, 16)) << (bits(i, 21, 2) * 16)); }
static void movk(Cpu& c, u32 i) {
    int sh = bits(i, 21, 2) * 16;
    u64 v = (c.st.x[RD] & ~(0xffffull << sh)) | u64(bits(i, 5, 16)) << sh;
    wr(c, RD, SF ? v : u32(v));
}
static void bitfield(Cpu& c, u32 i) {
    u32 immr = bits(i, 16, 6), imms = bits(i, 10, 6), opc = bits(i, 29, 2);
    u64 w, t;
    if ((i >> 22 & 1) != SF || (!SF && ((immr | imms) & 32)) || !bitmask_imm(SF, immr, imms, SF, w, t)) undefined(c, i);
    u64 src = c.st.x[RN];
    if (!SF) src = u32(src);
    u64 rot = !immr ? src : SF ? (src >> immr | src << (64 - immr)) : u32(src >> immr | src << (32 - immr));
    u64 r;
    if (opc == 1) { u64 d = c.st.x[RD], bot = (d & ~w) | (rot & w); r = (d & ~t) | (bot & t); }
    else { u64 top = opc == 0 && (src >> imms & 1) ? ~0ull : 0; r = (top & ~t) | (rot & w & t); }
    wr(c, RD, SF ? r : u32(r));
}
static void extr(Cpu& c, u32 i) {
    u32 s = bits(i, 10, 6);
    u64 n = c.st.x[RN], m = c.st.x[RM];
    if (SF) wr(c, RD, s ? m >> s | n << (64 - s) : m);
    else { if (s & 32) undefined(c, i); wr(c, RD, s ? u32(u32(m) >> s | n << (32 - s)) : u32(m)); }
}

// ---- Branches and system ----
static void b(Cpu& c, u32 i) { c.npc = c.st.pc + sx(u64(i & 0x3ffffff) << 2, 28); }
static void bl(Cpu& c, u32 i) { c.st.x[30] = c.st.pc + 4; b(c, i); }
static inline u64 off19(u32 i) { return sx(u64(bits(i, 5, 19)) << 2, 21); }
static void bcond(Cpu& c, u32 i) { if (cond(c.st, i & 15)) c.npc = c.st.pc + off19(i); }
template <bool nz> static void cbz(Cpu& c, u32 i) {
    u64 v = SF ? c.st.x[RD] : u32(c.st.x[RD]);
    if ((v != 0) == nz) c.npc = c.st.pc + off19(i);
}
template <bool nz> static void tbz(Cpu& c, u32 i) {
    if ((c.st.x[RD] >> (SF << 5 | bits(i, 19, 5)) & 1) == nz) c.npc = c.st.pc + sx(u64(bits(i, 5, 14)) << 2, 16);
}
static void br(Cpu& c, u32 i) {
    u64 t = c.st.x[RN];
    if (bits(i, 21, 2) == 1) c.st.x[30] = c.st.pc + 4;
    c.npc = t;
}
static void svc_op(Cpu& c, u32 i) { c.svc = bits(i, 5, 16); }
static void nop(Cpu&, u32) {}
static void yield_op(Cpu& c, u32) { c.yielded = true; }   // spin-wait hint: let other threads run
static void clrex(Cpu& c, u32) { c.st.excl = false; }
static void mrs(Cpu& c, u32 i) {
    u64 v;
    switch (bits(i, 5, 15)) {   // op0<0>:op1:CRn:CRm:op2
    case 0x5a10: v = c.st.nzcv(); break;
    case 0x5a20: v = c.st.fpcr; break;
    case 0x5a21: v = c.st.fpsr; break;
    case 0x5e82: v = c.st.tpidr; break;
    case 0x5e83: v = c.st.tpidrro; break;
    case 0x5f00: v = 19200000; break;                   // CNTFRQ
    case 0x5f01: case 0x5f02: v = c.tick ? c.tick(c.tick_ctx) : 0; break; // CNTPCT / CNTVCT
    case 0x5801: v = 0x8444c004; break;                 // CTR
    case 0x5807: v = 4; break;                          // DCZID: 64-byte blocks
    default: undefined(c, i);
    }
    wr(c, RD, v);
}
static void msr(Cpu& c, u32 i) {
    u64 v = c.st.x[RD];
    switch (bits(i, 5, 15)) {
    case 0x5a10: c.st.set_nzcv(v); break;
    case 0x5a20: c.st.fpcr = v & 0x07ff9f00; break;
    case 0x5a21: c.st.fpsr = v; break;
    case 0x5e82: c.st.tpidr = v; break;
    default: undefined(c, i);
    }
}
static void sys_op(Cpu& c, u32 i) {
    u32 op = bits(i, 5, 14);   // op1:CRn:CRm:op2
    u64 a = c.st.x[RD];
    switch (op) {
    case 0x1ba1: {             // DC ZVA
        static const u8 zero[64] = {};
        c.mem.write_block(a & ~63ull, zero, 64);
        break;
    }
    case 0x1ba9: c.flush_code(); break;   // IC IVAU
    case 0x1bd1: case 0x1bd9: case 0x1bf1: break;       // DC CVAC / CVAU / CIVAC
    default: undefined(c, i);
    }
}

// ---- Data processing, register ----
static inline u64 shift(u64 v, u32 type, u32 n, bool sf) {
    if (!sf) {
        u32 w = v;
        switch (type) { case 0: return u32(w << n); case 1: return w >> n; case 2: return u32(s32(w) >> n);
                        default: return n ? u32(w >> n | w << (32 - n)) : w; }
    }
    switch (type) { case 0: return v << n; case 1: return v >> n; case 2: return s64(v) >> n;
                    default: return n ? v >> n | v << (64 - n) : v; }
}
static void logic_reg(Cpu& c, u32 i) {
    u64 a = c.st.x[RN], m = shift(c.st.x[RM], bits(i, 22, 2), bits(i, 10, 6), SF);
    if (i >> 21 & 1) m = ~m;
    u32 opc = bits(i, 29, 2);
    u64 r = opc == 1 ? a | m : opc == 2 ? a ^ m : a & m;
    if (!SF) r = u32(r);
    if (opc == 3) logic_flags(c, r, SF);
    wr(c, RD, r);
}
static void mov_reg64(Cpu& c, u32 i) { wr(c, RD, c.st.x[RM]); }
template <bool sf, bool sub, bool flags> static void addsub_reg(Cpu& c, u32 i) {
    u64 m = shift(c.st.x[RM], bits(i, 22, 2), bits(i, 10, 6), sf);
    wr(c, RD, addsub(c, sf, sub, flags, c.st.x[RN], m, sub));
}
static inline u64 extend(u64 v, u32 opt, u32 sh) {
    switch (opt) {
    case 0: v = u8(v); break;       case 1: v = u16(v); break;     case 2: v = u32(v); break;
    case 4: v = s64(s8(v)); break;  case 5: v = s64(s16(v)); break; case 6: v = s64(s32(v)); break;
    }
    return v << sh;
}
static void addsub_ext(Cpu& c, u32 i) {
    bool sub = i >> 30 & 1, flags = i >> 29 & 1;
    u64 r = addsub(c, SF, sub, flags, rsp(c, RN), extend(c.st.x[RM], bits(i, 13, 3), bits(i, 10, 3)), sub);
    if (flags) wr(c, RD, r); else wsp(c, RD, r);
}
static void adc(Cpu& c, u32 i) {
    wr(c, RD, addsub(c, SF, i >> 30 & 1, i >> 29 & 1, c.st.x[RN], c.st.x[RM], c.st.c));
}
static void ccmp(Cpu& c, u32 i) {
    if (!cond(c.st, bits(i, 12, 4))) { c.st.set_nzcv(i << 28); return; }
    bool sub = i >> 30 & 1;
    addsub(c, SF, sub, true, c.st.x[RN], (i >> 11 & 1) ? RM : c.st.x[RM], sub);
}
static void csel(Cpu& c, u32 i) {
    u64 r;
    if (cond(c.st, bits(i, 12, 4))) r = c.st.x[RN];
    else {
        r = c.st.x[RM];
        if (i >> 30 & 1) r = ~r;
        if (i >> 10 & 1) r++;
    }
    wr(c, RD, SF ? r : u32(r));
}
static u32 crc(u32 acc, u64 v, int bytes, u32 poly) {
    for (int k = 0; k < bytes; k++) {
        acc ^= u8(v >> (8 * k));
        for (int j = 0; j < 8; j++) acc = acc >> 1 ^ (acc & 1 ? poly : 0);
    }
    return acc;
}
static void dp2(Cpu& c, u32 i) {
    u64 a = c.st.x[RN], m = c.st.x[RM], r;
    u32 op = bits(i, 10, 6);
    switch (op) {
    case 2: r = SF ? (m ? a / m : 0) : (u32(m) ? u32(a) / u32(m) : 0); break;
    case 3:
        if (SF) r = !m ? 0 : m == ~0ull ? 0 - a : u64(s64(a) / s64(m));
        else r = !u32(m) ? 0 : u32(m) == ~0u ? u32(0 - u32(a)) : u32(s32(a) / s32(m));
        break;
    case 8: case 9: case 10: case 11: r = shift(a, op & 3, m & (SF ? 63 : 31), SF); break;
    default: r = crc(a, m, 1 << (op & 3), op & 4 ? 0x82F63B78 : 0xEDB88320); break;
    }
    wr(c, RD, r);
}
static u64 rbit(u64 v) {
    v = (v >> 1 & 0x5555555555555555) | (v & 0x5555555555555555) << 1;
    v = (v >> 2 & 0x3333333333333333) | (v & 0x3333333333333333) << 2;
    v = (v >> 4 & 0x0f0f0f0f0f0f0f0f) | (v & 0x0f0f0f0f0f0f0f0f) << 4;
    return __builtin_bswap64(v);
}
static void dp1(Cpu& c, u32 i) {
    u64 a = c.st.x[RN], r;
    if (!SF) a = u32(a);
    auto rev16 = [](u64 v) { return (v >> 8 & 0x00ff00ff00ff00ff) | (v & 0x00ff00ff00ff00ff) << 8; };
    auto clz = [&](u64 v) -> u64 { return SF ? (v ? __builtin_clzll(v) : 64) : (u32(v) ? __builtin_clz(v) : 32); };
    switch (bits(i, 10, 6)) {
    case 0: r = SF ? rbit(a) : rbit(a) >> 32; break;
    case 1: r = rev16(a); break;
    case 2: r = SF ? __builtin_bswap64(a) >> 32 | __builtin_bswap64(a) << 32 : __builtin_bswap32(a); break;
    case 3: r = __builtin_bswap64(a); break;
    case 4: r = clz(a); break;
    default: r = clz(SF ? a ^ u64(s64(a) >> 1) : u32(a) ^ u32(s32(a) >> 1)) - 1; break;
    }
    wr(c, RD, r);
}
static void dp3(Cpu& c, u32 i) {
    u64 n = c.st.x[RN], m = c.st.x[RM], a = c.st.x[RA], r;
    bool neg = i >> 15 & 1;
    switch (bits(i, 21, 3)) {
    case 0: r = neg ? a - n * m : a + n * m; if (!SF) r = u32(r); break;
    case 1: { u64 p = s64(s32(n)) * s64(s32(m)); r = neg ? a - p : a + p; break; }
    case 2: r = u64(s128(s64(n)) * s64(m) >> 64); break;
    case 5: { u64 p = u64(u32(n)) * u32(m); r = neg ? a - p : a + p; break; }
    default: r = u128(n) * m >> 64; break;
    }
    wr(c, RD, r);
}

// ---- Loads and stores ----
// `kind` is size<1:0>:opc<1:0> for integer registers.
static inline void ldst(Cpu& c, u32 kind, u32 rt, u64 a) {
    Memory& m = c.mem;
    u64* x = c.st.x;
    switch (kind) {
    case 0x0: m.write<u8>(a, x[rt]); break;
    case 0x4: m.write<u16>(a, x[rt]); break;
    case 0x8: m.write<u32>(a, x[rt]); break;
    case 0xc: m.write<u64>(a, x[rt]); break;
    case 0x1: wr(c, rt, m.read<u8>(a)); break;
    case 0x5: wr(c, rt, m.read<u16>(a)); break;
    case 0x9: wr(c, rt, m.read<u32>(a)); break;
    case 0xd: wr(c, rt, m.read<u64>(a)); break;
    case 0x2: wr(c, rt, s64(s8(m.read<u8>(a)))); break;
    case 0x3: wr(c, rt, u32(s32(s8(m.read<u8>(a))))); break;
    case 0x6: wr(c, rt, s64(s16(m.read<u16>(a)))); break;
    case 0x7: wr(c, rt, u32(s32(s16(m.read<u16>(a))))); break;
    case 0xa: wr(c, rt, s64(s32(m.read<u32>(a)))); break;
    default: break;   // PRFM
    }
}
static inline void vldst(Cpu& c, u32 scale, bool load, u32 rt, u64 a) {
    V128& v = c.st.v[rt];
    Memory& m = c.mem;
    if (load) {
        V128 r{};
        switch (scale) {
        case 0: r.b[0] = m.read<u8>(a); break;   case 1: r.h[0] = m.read<u16>(a); break;
        case 2: r.s[0] = m.read<u32>(a); break;  case 3: r.d[0] = m.read<u64>(a); break;
        default: r = m.read<V128>(a); break;
        }
        v = r;
    } else switch (scale) {
        case 0: m.write(a, v.b[0]); break; case 1: m.write(a, v.h[0]); break;
        case 2: m.write(a, v.s[0]); break; case 3: m.write(a, v.d[0]); break;
        default: m.write(a, v); break;
    }
}
static inline u32 vscale(u32 i) { return bits(i, 30, 2) | (i >> 21 & 4); }

template <u32 kind> static void ldst_uimm(Cpu& c, u32 i) { ldst(c, kind, RD, rsp(c, RN) + (u64(bits(i, 10, 12)) << (kind >> 2))); }
static void vldst_uimm(Cpu& c, u32 i) {
    u32 s = vscale(i);
    vldst(c, s, i >> 22 & 1, RD, rsp(c, RN) + (u64(bits(i, 10, 12)) << s));
}
template <bool vec> static void ldst_imm9(Cpu& c, u32 i) {   // unscaled, post-, unprivileged, pre-index
    s64 off = sx(bits(i, 12, 9), 9);
    u32 mode = bits(i, 10, 2);
    u64 base = rsp(c, RN), a = mode == 1 ? base : base + off;
    if constexpr (vec) vldst(c, vscale(i), i >> 22 & 1, RD, a);
    else ldst(c, bits(i, 30, 2) << 2 | bits(i, 22, 2), RD, a);
    if (mode & 1) wsp(c, RN, base + off);
}
template <bool vec> static void ldst_reg(Cpu& c, u32 i) {
    u32 s = vec ? vscale(i) : bits(i, 30, 2);
    u64 a = rsp(c, RN) + extend(c.st.x[RM], bits(i, 13, 3), i >> 12 & 1 ? s : 0);
    if constexpr (vec) vldst(c, s, i >> 22 & 1, RD, a);
    else ldst(c, bits(i, 30, 2) << 2 | bits(i, 22, 2), RD, a);
}
static void ldr_lit(Cpu& c, u32 i) {
    static const u32 kinds[] = {0x9, 0xd, 0xa, 0xe};
    ldst(c, kinds[bits(i, 30, 2)], RD, c.st.pc + off19(i));
}
static void vldr_lit(Cpu& c, u32 i) { vldst(c, 2 + bits(i, 30, 2), true, RD, c.st.pc + off19(i)); }
static void ldp(Cpu& c, u32 i) {
    u32 opc = bits(i, 30, 2), mode = bits(i, 23, 2);
    bool vec = i >> 26 & 1, load = i >> 22 & 1;
    u32 scale = vec ? 2 + opc : opc == 2 ? 3 : 2;
    s64 off = u64(sx(bits(i, 15, 7), 7)) << scale;
    u64 base = rsp(c, RN), a = mode == 1 ? base : base + off, sz = 1ull << scale;
    u32 rt = RD, rt2 = RA;
    Memory& m = c.mem;
    if (vec) {
        if (load) {
            V128 p[2] = {};
            if (scale == 4) { p[0] = m.read<V128>(a); p[1] = m.read<V128>(a + 16); }
            else if (scale == 3) { p[0].d[0] = m.read<u64>(a); p[1].d[0] = m.read<u64>(a + 8); }
            else { p[0].s[0] = m.read<u32>(a); p[1].s[0] = m.read<u32>(a + 4); }
            c.st.v[rt] = p[0]; c.st.v[rt2] = p[1];
        } else { vldst(c, scale, false, rt, a); vldst(c, scale, false, rt2, a + sz); }
    } else if (scale == 3) {
        if (load) { u64 p = m.read<u64>(a), q = m.read<u64>(a + 8); wr(c, rt, p); wr(c, rt2, q); }
        else { m.write<u64>(a, c.st.x[rt]); m.write<u64>(a + 8, c.st.x[rt2]); }
    } else {
        if (load) {
            u64 p = m.read<u32>(a), q = m.read<u32>(a + 4);
            if (opc == 1) { p = s64(s32(p)); q = s64(s32(q)); }
            wr(c, rt, p); wr(c, rt2, q);
        } else { m.write<u32>(a, c.st.x[rt]); m.write<u32>(a + 4, c.st.x[rt2]); }
    }
    if (mode & 1) wsp(c, RN, base + off);
}
static u64 read_sized(Memory& m, u32 sz, u64 a) {
    switch (sz) { case 0: return m.read<u8>(a); case 1: return m.read<u16>(a); case 2: return m.read<u32>(a); default: return m.read<u64>(a); }
}
static void write_sized(Memory& m, u32 sz, u64 a, u64 v) {
    switch (sz) { case 0: m.write<u8>(a, v); break; case 1: m.write<u16>(a, v); break; case 2: m.write<u32>(a, v); break; default: m.write<u64>(a, v); }
}
// Guest threads are scheduled cooperatively on one host thread, so checking that the
// value is unchanged (plus clearing the monitor on every switch) is sufficient.
static void ldst_excl(Cpu& c, u32 i) {
    u32 sz = bits(i, 30, 2);
    bool load = i >> 22 & 1, pair = i >> 21 & 1, ordered = i >> 23 & 1;
    u64 a = rsp(c, RN);
    CpuState& s = c.st;
    if (ordered) {   // LDAR / STLR
        if (load) wr(c, RD, read_sized(c.mem, sz, a)); else write_sized(c.mem, sz, a, s.x[RD]);
        return;
    }
    if (load) {
        s.excl_val[0] = read_sized(c.mem, sz, a);
        s.excl_val[1] = pair ? read_sized(c.mem, sz, a + (1 << sz)) : 0;
        s.excl = true; s.excl_addr = a;
        u64 v1 = s.excl_val[1];
        wr(c, RD, s.excl_val[0]);
        if (pair) wr(c, RA, v1);
        return;
    }
    bool ok = s.excl && s.excl_addr == a && read_sized(c.mem, sz, a) == s.excl_val[0] &&
              (!pair || read_sized(c.mem, sz, a + (1 << sz)) == s.excl_val[1]);
    s.excl = false;
    if (ok) {
        u64 v0 = s.x[RD], v1 = s.x[RA];
        if (pair && sz == 3) { u64 p[2] = {v0, v1}; c.mem.write_block(a, p, 16); }
        else { write_sized(c.mem, sz, a, v0); if (pair) write_sized(c.mem, sz, a + (1 << sz), v1); }
    }
    wr(c, RM, !ok);
}
static void vldst_multi(Cpu& c, u32 i) {
    static const u8 regs[16] = {4, 0, 4, 0, 3, 0, 3, 1, 2, 0, 2}, sel[16] = {4, 0, 1, 0, 3, 0, 1, 1, 2, 0, 1};
    u32 op = bits(i, 12, 4), size = bits(i, 10, 2), q = i >> 30 & 1, n = regs[op], stride = sel[op];
    if (!n || (stride > 1 && size == 3 && !q)) undefined(c, i);
    bool load = i >> 22 & 1;
    u32 total = (q ? 16 : 8) * n, es = 1 << size;
    u64 a = rsp(c, RN);
    u8 buf[64];
    V128 r[4] = {};
    if (load) c.mem.read_block(a, buf, total);
    else for (u32 k = 0; k < n; k++) r[k] = c.st.v[(RD + k) & 31];
    for (u32 off = 0, e = 0; off < total; off += es, e++) {
        u32 reg = stride == 1 ? off / (q ? 16 : 8) : e % stride;
        u32 pos = stride == 1 ? off % (q ? 16 : 8) : e / stride * es;
        if (load) std::memcpy(&r[reg].b[pos], buf + off, es); else std::memcpy(buf + off, &r[reg].b[pos], es);
    }
    if (load) for (u32 k = 0; k < n; k++) c.st.v[(RD + k) & 31] = r[k];
    else c.mem.write_block(a, buf, total);
    if (i >> 23 & 1) wsp(c, RN, a + (RM == 31 ? total : c.st.x[RM]));
}
static void vldst_single(Cpu& c, u32 i) {
    u32 op = bits(i, 13, 3), S = i >> 12 & 1, size = bits(i, 10, 2), q = i >> 30 & 1;
    u32 n = ((op & 1) << 1 | (i >> 21 & 1)) + 1, scale = op >> 1, idx = 0;
    bool load = i >> 22 & 1, rep = false;
    switch (scale) {
    case 0: idx = q << 3 | S << 2 | size; break;
    case 1: if (size & 1) undefined(c, i); idx = q << 2 | S << 1 | size >> 1; break;
    case 2:
        if (size & 2) undefined(c, i);
        if (size & 1) { if (S) undefined(c, i); idx = q; scale = 3; } else idx = q << 1 | S;
        break;
    default: if (!load || S) undefined(c, i); scale = size; rep = true;
    }
    u32 es = 1 << scale;
    u64 a = rsp(c, RN);
    u8 buf[32];
    if (load) {
        c.mem.read_block(a, buf, es * n);
        for (u32 k = 0; k < n; k++) {
            V128& v = c.st.v[(RD + k) & 31];
            if (rep) { v = {}; for (u32 p = 0; p < (q ? 16u : 8u); p += es) std::memcpy(&v.b[p], buf + k * es, es); }
            else std::memcpy(&v.b[idx * es], buf + k * es, es);
        }
    } else {
        for (u32 k = 0; k < n; k++) std::memcpy(buf + k * es, &c.st.v[(RD + k) & 31].b[idx * es], es);
        c.mem.write_block(a, buf, es * n);
    }
    if (i >> 23 & 1) wsp(c, RN, a + (RM == 31 ? es * n : c.st.x[RM]));
}

// ---- Decoder ----
static Cpu::Thunk dec_imm(u32 i) {
    switch (bits(i, 23, 3)) {
    case 0: case 1: return OP(adr);
    case 2: {
        static const Cpu::Thunk t[] = {
            OP(addsub_imm<0,0,0>), OP(addsub_imm<0,0,1>), OP(addsub_imm<0,1,0>), OP(addsub_imm<0,1,1>),
            OP(addsub_imm<1,0,0>), OP(addsub_imm<1,0,1>), OP(addsub_imm<1,1,0>), OP(addsub_imm<1,1,1>)};
        return t[i >> 29];
    }
    case 4: return OP(logic_imm);
    case 5:
        if (!SF && (i >> 22 & 1)) break;
        switch (bits(i, 29, 2)) { case 0: return OP(movn); case 2: return OP(movz); case 3: return OP(movk); }
        break;
    case 6: if (bits(i, 29, 2) != 3) return OP(bitfield); break;
    case 7: if (bits(i, 29, 2) == 0 && !(i >> 21 & 1) && (i >> 22 & 1) == SF) return OP(extr); break;
    }
    return OP(undefined);
}
static Cpu::Thunk dec_branch(u32 i) {
    if ((i & 0x7c000000) == 0x14000000) return SF ? CTL(bl) : CTL(b);
    if ((i & 0x7e000000) == 0x34000000) return i >> 24 & 1 ? CTL(cbz<true>) : CTL(cbz<false>);
    if ((i & 0x7e000000) == 0x36000000) return i >> 24 & 1 ? CTL(tbz<true>) : CTL(tbz<false>);
    if ((i & 0xff000010) == 0x54000000) return CTL(bcond);
    if ((i & 0xffe0001f) == 0xd4000001) return STOP(svc_op);
    if ((i & 0xff9ffc1f) == 0xd61f0000 && bits(i, 21, 2) != 3) return CTL(br);
    if ((i & 0xfffff01f) == 0xd503201f) {   // hints; WFE/WFI/YIELD give up the time slice
        u32 h = bits(i, 5, 7);
        return h >= 1 && h <= 3 ? STOP(yield_op) : OP(nop);
    }
    if ((i & 0xfffff0ff) == 0xd503305f) return OP(clrex);
    if ((i & 0xfffff01f) == 0xd503301f) return OP(nop);   // DSB, DMB, ISB
    if ((i & 0xfff00000) == 0xd5300000) return OP(mrs);
    if ((i & 0xfff00000) == 0xd5100000) return OP(msr);
    if ((i & 0xfff80000) == 0xd5080000) return STOP(sys_op);
    return OP(undefined);
}
template <u32... K> static Cpu::Thunk uimm_table(u32 k, std::integer_sequence<u32, K...>) {
    static const Cpu::Thunk t[] = {OP(ldst_uimm<K>)...};
    return t[k];
}
static Cpu::Thunk dec_ldst(u32 i) {
    bool vec = i >> 26 & 1;
    u32 size = bits(i, 30, 2), opc = bits(i, 22, 2);
    switch (bits(i, 27, 3)) {
    case 1:
        if (!vec) {
            if (i >> 24 & 1) break;
            bool pair = i >> 21 & 1;
            if (i >> 23 & 1) { if (pair || !(i >> 15 & 1) || RM != 31) break; }
            else if (pair && size < 2) break;
            return OP(ldst_excl);
        }
        if (SF) break;
        if (!(i >> 24 & 1)) {
            if ((i >> 21 & 1) || (!(i >> 23 & 1) && RM)) break;
            return OP(vldst_multi);
        }
        if (!(i >> 23 & 1) && RM) break;
        return OP(vldst_single);
    case 3:
        if (i >> 24 & 1) break;
        if (vec) return size == 3 ? OP(undefined) : OP(vldr_lit);
        return OP(ldr_lit);
    case 5:
        if (size == 3 || (!vec && size == 1 && (!(i >> 22 & 1) || bits(i, 23, 2) == 0))) break;
        return OP(ldp);
    case 7: {
        if (vec ? (opc >> 1 && size) : (size == 3 && opc == 3) || (size == 2 && opc == 3)) break;
        bool prfm = !vec && size == 3 && opc == 2;
        if (i >> 24 & 1) return vec ? OP(vldst_uimm) : uimm_table(size << 2 | opc, std::make_integer_sequence<u32, 16>());
        if (i >> 21 & 1) {
            if (bits(i, 10, 2) != 2 || !(i >> 14 & 1)) break;
            return vec ? OP(ldst_reg<true>) : OP(ldst_reg<false>);
        }
        u32 mode = bits(i, 10, 2);
        if ((prfm && mode) || (vec && mode == 2)) break;
        return vec ? OP(ldst_imm9<true>) : OP(ldst_imm9<false>);
    }
    }
    return OP(undefined);
}
static Cpu::Thunk dec_reg(u32 i) {
    if (!(i >> 28 & 1)) {
        if (!SF && (i >> 15 & 1) && !((i >> 24 & 1) && (i >> 21 & 1))) return OP(undefined);
        if (!(i >> 24 & 1)) return (i & 0xffe0ffe0) == 0xaa0003e0 ? OP(mov_reg64) : OP(logic_reg);
        if (!(i >> 21 & 1)) {
            if (bits(i, 22, 2) == 3) return OP(undefined);
            static const Cpu::Thunk t[] = {
                OP(addsub_reg<0,0,0>), OP(addsub_reg<0,0,1>), OP(addsub_reg<0,1,0>), OP(addsub_reg<0,1,1>),
                OP(addsub_reg<1,0,0>), OP(addsub_reg<1,0,1>), OP(addsub_reg<1,1,0>), OP(addsub_reg<1,1,1>)};
            return t[i >> 29];
        }
        return bits(i, 22, 2) || bits(i, 10, 3) > 4 ? OP(undefined) : OP(addsub_ext);
    }
    if (i >> 24 & 1) {
        u32 op = bits(i, 21, 3), o0 = i >> 15 & 1;
        if (bits(i, 29, 2) || (op && !SF)) return OP(undefined);
        if (op == 3 || op == 4 || op == 7 || ((op == 2 || op == 6) && o0)) return OP(undefined);
        return OP(dp3);
    }
    switch (bits(i, 21, 3)) {
    case 0: return bits(i, 10, 6) ? OP(undefined) : OP(adc);
    case 2: return (i >> 29 & 1) && !(i & 0x410) ? OP(ccmp) : OP(undefined);
    case 4: return (i >> 29 & 1) || (i >> 11 & 1) ? OP(undefined) : OP(csel);
    case 6: {
        if (i >> 29 & 1) return OP(undefined);
        u32 op = bits(i, 10, 6);
        if (i >> 30 & 1) return RM || op > 5 || (op == 3 && !SF) ? OP(undefined) : OP(dp1);
        if (op == 2 || op == 3 || (op >= 8 && op < 12)) return OP(dp2);
        if (op >= 16 && op < 24) return ((op & 3) == 3) == SF ? OP(dp2) : OP(undefined);
        return OP(undefined);
    }
    }
    return OP(undefined);
}

Cpu::Thunk decode(u32 i) {
    switch (i >> 25 & 15) {
    case 8: case 9: return dec_imm(i);
    case 10: case 11: return dec_branch(i);
    case 4: case 6: case 12: case 14: return dec_ldst(i);
    case 5: case 13: return dec_reg(i);
    case 7: case 15: return decode_simd(i);
    default: return OP(undefined);
    }
}
} // namespace a64
