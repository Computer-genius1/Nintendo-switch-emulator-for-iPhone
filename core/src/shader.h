#pragma once
// Interpreter for Maxwell shader programs. Runs 64 threads at once, each instruction over all lanes.
#include "texture.h"
#include <string>

namespace gpu {
constexpr int kLanes = 64;
struct Exec;
struct Insn;
using InsnFn = void (*)(Exec&, const Insn&, u64 mask);

enum Flow : u8 { Plain, Exit, Bra, Brx, Kil, Ssy, Pbk, Pcnt, Pret, Cal, Sync, Brk, Cont, Ret, Bar };

struct TexOp {
    enum Kind : u8 { Sample, Fetch, Gather, Grad, Lod } kind = Sample;
    u8 dims = 2, comp = 0, lod_mode = 0;          // lod_mode: 0 automatic, 1 zero, 2 bias, 3 explicit
    bool cube = false, array = false, compare = false, multisample = false, ptp = false;
    u8 coord[3] = {255, 255, 255}, layer = 255, lod = 255, offset = 255, dref = 255, handle = 255, grad = 255, ms = 255;
    bool has_offset = false, bindless = false, layer_has_offset = false;
    u16 slot = 0;
    u8 n = 0, out_comp[4] = {}, out_reg[4] = {};
};
struct Insn {
    InsnFn fn = nullptr;
    u64 raw = 0;
    Flow flow = Plain;
    u8 pred = 7, cond = 15;
    bool pneg = false;
    u8 d = 255, a = 255, b = 255, c = 255;
    enum Kind : u8 { Reg, Cbuf, Imm } bk = Reg, ck = Reg;
    u8 cb = 0;
    u16 cbo = 0;
    u32 imm = 0;
    s32 off = 0;
    u32 target = 0;
    u32 and_a = ~0u, xor_a = 0, and_b = ~0u, xor_b = 0, xor_c = 0;
    u32 f = 0;            // operation specific
    u32 bits(u32 p, u32 n) const { return u32(raw >> p) & (n == 32 ? ~0u : (1u << n) - 1); }
};
struct Program {
    std::vector<u8> code;         // copy used to notice changes
    u64 addr = 0, serial = 0;     // `serial` is never used twice
    u32 header[20] = {};
    bool compute = false, ok = false;
    std::string problem;
    std::vector<Insn> insns;
    std::vector<TexOp> tex;
    u32 local_size = 0;
    bool kills = false, writes_depth = false, writes_mask = false, stores = false, reads_memory = false, fine_barrier = false;
    // Fragment inputs: one plane per attribute word that is read.
    enum Interp : u8 { Unused, Flat, Perspective, Linear };
    struct Input { u16 slot; Interp mode; };
    std::vector<Input> inputs;
    s16 input_index[256];
    std::vector<u16> attr_in, attr_out;       // words read / written by vertex stages
};
/// Decodes a program at a GPU address; `segment` is where the code segment starts. `header` tells whether it starts with a graphics shader header.
std::unique_ptr<Program> decode_program(const AddressSpace& as, u64 addr, bool compute, u64 segment);

/// Level of detail for a 2x2 quad of coordinates, or for given gradients. The first may change `c`.
float implicit_lod(const Texture& t, float (&c)[3][4], int dims, bool cube);
float lambda(const Texture& t, const float (&dx)[3], const float (&dy)[3], int dims);
/// Name of the interpreter function behind an instruction.
const char* op_name(const Insn& in);

struct CbView { const u8* p = nullptr; u32 size = 0; };
/// Resources shared by all threads of a draw or dispatch.
struct Env {
    CbView cb[18];
    std::vector<u8> cb_copy[18];
    TextureCache* textures = nullptr;
    AddressSpace* as = nullptr;
    u32 tex_cb = 0;
    // compute
    u32 group_size[3] = {1, 1, 1}, groups[3] = {1, 1, 1};
    float y_direction = 1;
    u32 patch_vertices = 0;
    std::vector<std::string>* problems = nullptr;
};
/// What fragment lanes need from the triangle they belong to, shared by a 2x2 quad.
struct QuadSource { float x0, y0; const float* planes; };

struct Exec {
    alignas(64) u32 r[260][kLanes];
    alignas(64) u32 out[256][kLanes];
    alignas(64) float fx[kLanes], fy[kLanes];
    QuadSource quad[kLanes / 4];
    u64 p[8];
    u64 cf, zf, sf, of;
    const Program* prog = nullptr;
    const Env* env = nullptr;
    u64 used = 0;          // lanes holding a thread
    u64 active = 0;        // threads that have not finished
    u64 helper = 0;        // threads whose memory writes are dropped
    u64 killed = 0;
    u64 waiting = 0;       // threads stopped at a barrier
    bool uniform = true;
    u32 pc = 0, sp = 0;
    static constexpr u32 kStack = 32;
    u32 stack[kStack];
    u32 lane_pc[kLanes], lane_sp[kLanes], lane_stack[kStack][kLanes];
    std::vector<u32> in;            // attribute inputs [vertex][word][lane]
    std::vector<u32> local;         // [word][lane]
    u8* shared = nullptr; u32 shared_size = 0;
    u32 sys_primitive[kLanes], sys_invocation[kLanes], sys_tid[3][kLanes], sys_group[3][kLanes];
    u32 coverage[kLanes];
    // Hooks for stages that emit vertices or share patch outputs.
    void (*emit)(Exec&, u32 lane, bool emit, bool cut) = nullptr;
    bool evaluating = false;        // tessellation evaluation: control points are read from patch_out
    u32* patch_out = nullptr;       // tessellation control: [patch][vertex 0..32][word]
    u32 patch_of[kLanes];
    void* user = nullptr;

    u32* input(u32 vertex, u32 word) { return &in[(size_t(vertex) * 256 + word) * kLanes]; }
    void start(const Program& p, const Env& e, u64 lanes);
    /// Runs until all threads finish (true) or wait at a barrier (false).
    bool run();
    void resume() { waiting = 0; }
    void plain_stage() { helper = 0; emit = nullptr; evaluating = false; patch_out = nullptr; user = nullptr; }
private:
    void step_flow(const Insn& in, u64 m);
    void diverge();
    bool converge();
    bool run_diverged();
};
/// Flushes denormal results to zero while shaders run, as the GPU does.
struct FlushDenormals { FlushDenormals(); ~FlushDenormals(); u64 old; };
} // namespace gpu
