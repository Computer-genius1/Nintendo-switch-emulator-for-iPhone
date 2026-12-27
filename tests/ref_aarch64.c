// Runs under qemu-aarch64 (or on real hardware) and records reference results.
#define _GNU_SOURCE
#include "difftest.h"
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <ucontext.h>
struct Ctx { State in, out; uint64_t save[13], fsave[8], illegal; } ctx __attribute__((aligned(16)));
void run_one(struct Ctx*, void* code);
extern char ret_point[];
__asm__(R"(
.global run_one, ret_point
run_one:
  add x9, x0, #1504
  stp x19, x20, [x9]; stp x21, x22, [x9, #16]; stp x23, x24, [x9, #32]; stp x25, x26, [x9, #48]
  stp x27, x28, [x9, #64]; stp x29, x30, [x9, #80]; mov x10, sp; str x10, [x9, #96]
  stp d8, d9, [x9, #104]; stp d10, d11, [x9, #120]; stp d12, d13, [x9, #136]; stp d14, d15, [x9, #152]
  mov x28, x0; mov x29, x1
  add x9, x28, #240
  ldp q0, q1, [x9], #32; ldp q2, q3, [x9], #32; ldp q4, q5, [x9], #32; ldp q6, q7, [x9], #32
  ldp q8, q9, [x9], #32; ldp q10, q11, [x9], #32; ldp q12, q13, [x9], #32; ldp q14, q15, [x9], #32
  ldp q16, q17, [x9], #32; ldp q18, q19, [x9], #32; ldp q20, q21, [x9], #32; ldp q22, q23, [x9], #32
  ldp q24, q25, [x9], #32; ldp q26, q27, [x9], #32; ldp q28, q29, [x9], #32; ldp q30, q31, [x9], #32
  ldp x10, x11, [x28, #224]; mov sp, x10; msr nzcv, x11
  ldp x0, x1, [x28]; ldp x2, x3, [x28, #16]; ldp x4, x5, [x28, #32]; ldp x6, x7, [x28, #48]
  ldp x8, x9, [x28, #64]; ldp x10, x11, [x28, #80]; ldp x12, x13, [x28, #96]; ldp x14, x15, [x28, #112]
  ldp x16, x17, [x28, #128]; ldp x18, x19, [x28, #144]; ldp x20, x21, [x28, #160]; ldp x22, x23, [x28, #176]
  ldp x24, x25, [x28, #192]; ldp x26, x27, [x28, #208]
  clrex
  adr x30, ret_point
  br x29
ret_point:
  add x28, x28, #752
  stp x0, x1, [x28]; stp x2, x3, [x28, #16]; stp x4, x5, [x28, #32]; stp x6, x7, [x28, #48]
  stp x8, x9, [x28, #64]; stp x10, x11, [x28, #80]; stp x12, x13, [x28, #96]; stp x14, x15, [x28, #112]
  stp x16, x17, [x28, #128]; stp x18, x19, [x28, #144]; stp x20, x21, [x28, #160]; stp x22, x23, [x28, #176]
  stp x24, x25, [x28, #192]; stp x26, x27, [x28, #208]
  mov x10, sp; mrs x11, nzcv; stp x10, x11, [x28, #224]
  add x9, x28, #240
  stp q0, q1, [x9], #32; stp q2, q3, [x9], #32; stp q4, q5, [x9], #32; stp q6, q7, [x9], #32
  stp q8, q9, [x9], #32; stp q10, q11, [x9], #32; stp q12, q13, [x9], #32; stp q14, q15, [x9], #32
  stp q16, q17, [x9], #32; stp q18, q19, [x9], #32; stp q20, q21, [x9], #32; stp q22, q23, [x9], #32
  stp q24, q25, [x9], #32; stp q26, q27, [x9], #32; stp q28, q29, [x9], #32; stp q30, q31, [x9], #32
  add x9, x28, #752
  ldp x19, x20, [x9]; ldp x21, x22, [x9, #16]; ldp x23, x24, [x9, #32]; ldp x25, x26, [x9, #48]
  ldp x27, x28, [x9, #64]; ldp x29, x30, [x9, #80]; ldr x10, [x9, #96]; mov sp, x10
  ldp d8, d9, [x9, #104]; ldp d10, d11, [x9, #120]; ldp d12, d13, [x9, #136]; ldp d14, d15, [x9, #152]
  ret
)");
static void on_ill(int sig, siginfo_t* si, void* uc) {
    (void)si;
    ctx.illegal = sig == SIGILL ? 1 : 2;
    ((ucontext_t*)uc)->uc_mcontext.pc = (uint64_t)ret_point;
}
int main(int argc, char** argv) {
    (void)argc;
    int cls = atoi(argv[1]); uint32_t start = atoi(argv[2]), n = atoi(argv[3]);
    _Static_assert(sizeof(State) == 752 && __builtin_offsetof(struct Ctx, save) == 1504, "layout");
    uint8_t* mem = mmap((void*)MEM_BASE, MEM_SIZE, 3, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0);
    mmap((void*)STACK_BASE, 0x10000, 3, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0);
    rng_s = 1234; for (uint64_t i = 0; i < MEM_SIZE; i += 8) *(uint64_t*)(mem + i) = rnd();
    uint32_t* code = mmap(0, n * 8ul, 7, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    for (uint32_t i = 0; i < n; i++) { State s; code[2 * i] = gen(start + i, cls, &s); code[2 * i + 1] = 0xd61f03c0; }
    __builtin___clear_cache((char*)code, (char*)(code + 2 * n));
    stack_t ss = {.ss_sp = malloc(65536), .ss_size = 65536}; sigaltstack(&ss, 0);
    struct sigaction sa = {.sa_sigaction = on_ill, .sa_flags = SA_SIGINFO | SA_ONSTACK | SA_NODEFER};
    sigaction(SIGILL, &sa, 0); sigaction(SIGSEGV, &sa, 0); sigaction(SIGBUS, &sa, 0);
    FILE* f = fopen(argv[4], "wb"); static char buf[1 << 20]; setvbuf(f, buf, _IOFBF, sizeof buf);
    for (uint32_t i = 0; i < n; i++) {
        gen(start + i, cls, &ctx.in);
        ctx.illegal = 0;
        run_one(&ctx, code + 2 * i);
        Result_ r = {(uint32_t)ctx.illegal, 0, ctx.out};
        fwrite(&r, sizeof r, 1, f);
    }
    fwrite(mem, 1, MEM_SIZE, f);
    return fclose(f);
}
