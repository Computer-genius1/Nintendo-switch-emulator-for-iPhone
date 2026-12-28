#pragma once
#include "gpu.h"

namespace gpu {
/// Draw calls and compute jobs, executed on the CPU.
struct Renderer {
    explicit Renderer(System& sys);
    ~Renderer();
    void draw(Channel& c, u32 prim, u32 first, u32 count, bool indexed, const std::vector<u32>* pushed = nullptr, u32 instances = 1);
    void clear(Channel& c, u32 what);
    void compute(Channel& c, const u32* regs, u64 qmd);
    /// The host CPU is about to touch memory that may hold results of the graphics chip.
    void access(Channel& c, u64 addr, u64 bytes, bool write);
    void sync();
    void counts();
    void finish(Channel& c);          // a submission ends; the program can look at memory now
    struct Impl;
    std::unique_ptr<Impl> impl;
private:
    System& sys_;
};
} // namespace gpu
