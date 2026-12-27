#pragma once
#include "gpu.h"

namespace gpu {
/// Draw calls and compute jobs, executed on the CPU.
struct Renderer {
    Renderer();
    ~Renderer();
    void draw(Channel& c, u32 prim, u32 first, u32 count, bool indexed, const std::vector<u32>* pushed = nullptr, u32 instances = 1);
    void clear(Channel& c, u32 what);
    void compute(Channel& c, const u32* regs, u64 qmd);
    struct Impl;
    std::unique_ptr<Impl> impl;
};
} // namespace gpu
