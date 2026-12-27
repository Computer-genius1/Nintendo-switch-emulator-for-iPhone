#pragma once
#include "common.h"
#include "memory.h"
#include <memory>
#include <unordered_map>

union V128 {
    u64 d[2]; u32 s[4]; u16 h[8]; u8 b[16];
    float f[4]; double g[2];
};

/// Architectural register state of one guest thread.
struct CpuState {
    u64 x[32] = {};   // x[31] is the zero register and always reads 0
    u64 sp = 0, pc = 0;
    V128 v[32] = {};
    bool n = false, z = false, c = false, fv = false;
    u32 fpcr = 0, fpsr = 0;
    u64 tpidr = 0, tpidrro = 0;
    bool excl = false;            // exclusive monitor
    u64 excl_addr = 0, excl_val[2] = {};
    u32 nzcv() const { return u32(n) << 31 | u32(z) << 30 | u32(c) << 29 | u32(fv) << 28; }
    void set_nzcv(u32 f) { n = f >> 31 & 1; z = f >> 30 & 1; c = f >> 29 & 1; fv = f >> 28 & 1; }
};

/// ARMv8.0-A AArch64 interpreter. Each page of code is decoded once into an array of
/// handlers; every handler tail-calls the next one, so there is no central dispatch loop.
class Cpu {
public:
    struct Op;
    /// Executes *op, located at pc, and continues with its successor while `left` lasts.
    using Thunk = void (*)(Cpu&, const Op* op, s64 left, u64 pc);
    struct Op { Thunk fn; u32 insn; };
    using Handler = void (*)(Cpu&, u32);   // semantics of one instruction

    explicit Cpu(Memory& m) : mem(m) {}

    /// Runs roughly `budget` instructions; stops early on SVC or a yield hint.
    /// Returns the approximate number executed. Throws GuestFault.
    s64 run(s64 budget);
    /// Executes a single instruction word as if it were located at st.pc (for tests).
    void step(u32 insn);

    CpuState st;
    Memory& mem;
    u64 npc = 0;             // branch target, set by control-flow handlers
    int svc = -1;            // pending system call number, or -1
    u64 (*tick)(void*) = nullptr; // system counter source (19.2 MHz)
    void* tick_ctx = nullptr;
    s64 left = 0;            // remaining budget, stored by handlers on the way out
    bool yielded = false;

    void flush_code() { mem.code_generation++; }

    struct Page { Op ops[1025]; };   // the extra entry leaves the page
    struct Tlb { u64 page = ~0ull; Page* ops = nullptr; } tlb[256];

private:
    Page* lookup(u64 page);
    std::unordered_map<u64, std::unique_ptr<Page>> cache_;
    u64 cache_gen_ = 0;
};

namespace a64 {
Cpu::Thunk decode(u32 insn);
Cpu::Thunk decode_pair(u32 insn, u32 next);
Cpu::Thunk decode_simd(u32 insn);
[[noreturn]] void undefined(Cpu& c, u32 i);

/// Straight-line instruction.
template <Cpu::Handler F> void seq(Cpu& c, const Cpu::Op* op, s64 left, u64 pc) {
    c.st.pc = pc;
    F(c, op->insn);
    [[clang::musttail]] return op[1].fn(c, op + 1, left, pc + 4);
}
/// Straight-line instruction that can neither fault nor read its own address.
template <Cpu::Handler F> void pure(Cpu& c, const Cpu::Op* op, s64 left, u64 pc) {
    F(c, op->insn);
    [[clang::musttail]] return op[1].fn(c, op + 1, left, pc + 4);
}
/// Instruction that may branch. The budget is only charged here, at an average block length.
template <Cpu::Handler F> void ctl(Cpu& c, const Cpu::Op* op, s64 left, u64 pc) {
    c.st.pc = pc;
    c.npc = pc + 4;
    F(c, op->insn);
    pc = c.npc;
    left -= 6;
    const Cpu::Tlb& t = c.tlb[pc >> 12 & 255];
    if (left > 0 && t.page == pc >> 12 && !(pc & 3)) [[likely]] {
        op = &t.ops->ops[(pc & 0xfff) >> 2];
        [[clang::musttail]] return op->fn(c, op, left, pc);
    }
    c.st.pc = pc;
    c.left = left;
}
/// Instruction after which control returns to the kernel.
template <Cpu::Handler F> void stop(Cpu& c, const Cpu::Op* op, s64 left, u64 pc) {
    c.st.pc = pc;
    F(c, op->insn);
    c.st.pc = pc + 4;
    c.left = left;
}
#define OP(...) (&seq<__VA_ARGS__>)
#define PURE(...) (&pure<__VA_ARGS__>)
#define CTL(...) (&ctl<__VA_ARGS__>)
#define STOP(...) (&stop<__VA_ARGS__>)
}
