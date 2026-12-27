// Compares the interpreter against reference results produced by ref_aarch64.
#include "../core/src/cpu.h"
#include "difftest.h"
#include <cstdlib>
#include <map>
int main(int, char** argv) {
    int cls = atoi(argv[1]); u32 start = atoi(argv[2]), n = atoi(argv[3]);
    FILE* f = fopen(argv[4], "rb");
    if (!f) return 2;
    Memory mem;
    u8* data = mem.alloc_backing(MEM_SIZE);
    mem.map(MEM_BASE, MEM_SIZE, data, Memory::Heap, Memory::RW);
    mem.map(STACK_BASE, 0x10000, mem.alloc_backing(0x10000), Memory::Heap, Memory::RW);
    rng_s = 1234; for (u64 i = 0; i < MEM_SIZE; i += 8) *(u64*)(data + i) = rnd();
    Cpu cpu(mem);
    u32 bad = 0, ill = 0; std::map<u32, int> shown;
    for (u32 i = 0; i < n; i++) {
        Result_ r; State in;
        if (fread(&r, sizeof r, 1, f) != 1) { puts("short reference file"); return 2; }
        u32 insn = gen(start + i, cls, &in);
        CpuState s{};
        std::memcpy(s.x, in.x, sizeof in.x); s.sp = in.sp; s.set_nzcv(in.nzcv); std::memcpy(s.v, in.v, sizeof in.v);
        cpu.st = s;
        u32 illegal = 0;
        try { cpu.step(insn); } catch (GuestFault& e) { illegal = e.kind == GuestFault::Undefined ? 1 : 2; }
        State out{};
        std::memcpy(out.x, cpu.st.x, sizeof out.x); out.sp = cpu.st.sp; out.nzcv = cpu.st.nzcv(); std::memcpy(out.v, cpu.st.v, sizeof out.v);
        ill += r.illegal != 0;
        bool ok = illegal == r.illegal && (illegal || !std::memcmp(&out, &r.st, sizeof out));
        if (ok) continue;
        bad++;
        if (shown[insn & 0xff20fc00]++ || shown.size() > 25) continue;
        printf("seed %u insn %08x: illegal ref=%u emu=%u\n", start + i, insn, r.illegal, illegal);
        if (illegal || r.illegal) continue;
        for (int k = 0; k < 28; k++) if (out.x[k] != r.st.x[k]) printf("   x%d ref %016llx emu %016llx\n", k, (long long)r.st.x[k], (long long)out.x[k]);
        if (out.sp != r.st.sp) puts("   sp differs");
        if (out.nzcv != r.st.nzcv) printf("   nzcv ref %llx emu %llx\n", (long long)r.st.nzcv, (long long)out.nzcv);
        for (int k = 0; k < 32; k++) if (std::memcmp(out.v[k], r.st.v[k], 16))
            printf("   v%d ref %016llx_%016llx emu %016llx_%016llx  n=%016llx_%016llx m=%016llx_%016llx d=%016llx_%016llx\n", k, (long long)r.st.v[k][1], (long long)r.st.v[k][0],
                (long long)out.v[k][1], (long long)out.v[k][0], (long long)in.v[insn >> 5 & 31][1], (long long)in.v[insn >> 5 & 31][0],
                (long long)in.v[insn >> 16 & 31][1], (long long)in.v[insn >> 16 & 31][0], (long long)in.v[k][1], (long long)in.v[k][0]);
    }
    std::string m(MEM_SIZE, 0);
    bool memok = fread(m.data(), 1, MEM_SIZE, f) == MEM_SIZE && !std::memcmp(m.data(), data, MEM_SIZE);
    printf("class %d: %u tests, %u valid, %u mismatches, memory %s\n", cls, n, n - ill, bad, memok ? "ok" : "DIFFERS");
    return bad || !memok;
}
