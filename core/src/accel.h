#pragma once
// Drawing with the host's graphics chip. Results are kept in textures and written to guest memory when something needs them,
// at the latest when a submission ends. Every operation may be declined; it is then done in software.
#include "render_state.h"

namespace gpu {
struct Area { s32 x0, y0, x1, y1; };
struct AccelDraw {
    Channel& c;
    const RasterState& s;
    const Env& env;                       // of the pixel shader
    const std::vector<PrimIndex>& prims;
    const std::vector<u32>& verts;
    u32 stride;                           // words for each vertex
    Area area;
    bool picks_layer;                     // the vertex stages choose a layer or viewport
};
struct Accel {
    virtual ~Accel() = default;
    virtual bool draw(const AccelDraw& d) = 0;
    virtual bool clear_color(const Surface& s, u32 layer, Area a, u32 mask, const float value[4]) = 0;
    virtual bool clear_depth(const Surface& s, u32 layer, Area a, bool depth, float z, bool stencil, u8 value, u8 write) = 0;
    /// The CPU is about to read or write a piece of memory (host address).
    virtual void access(const u8* p, u64 bytes, bool write) = 0;
    /// Brings all of guest memory up to date and assumes nothing about it afterwards.
    virtual void sync() = 0;
    /// Adds finished occlusion counts to the channel they belong to.
    virtual void counts() = 0;
};
/// Null when there is no usable graphics chip.
std::unique_ptr<Accel> make_accel(System& sys);
u64 hash_bytes(const u8* p, u64 n);
} // namespace gpu
