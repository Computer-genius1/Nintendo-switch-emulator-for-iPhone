#pragma once
// Translates pixel shader programs to the Metal shading language. Portable, so that tests can run it anywhere.
#include "shader.h"

namespace gpu {
/// A texture a program samples: a descriptor slot, seen as a certain shape.
struct MslTexture {
    u16 slot = 0;
    u8 dims = 2;
    bool cube = false, array = false, compare = false;
    bool sampled = false;                 // false when it is only read by texel or asked for its size
    bool offset_levels = false;           // sampled with texel offsets at a computed level; exact only without mipmaps
    bool operator==(const MslTexture& o) const { return slot == o.slot && dims == o.dims && cube == o.cube && array == o.array && compare == o.compare; }
};
enum : u8 { kTexInteger = 1, kTexUnnormalized = 2, kTexBias = 4 };
/// Everything outside the program itself that changes the generated code.
struct MslKey {
    u8 target[8] = {};                    // 0 not written, 1 float, 2 signed, 3 unsigned
    bool dual = false;                    // second colour goes to the blender
    u8 alpha_func = 7;
    bool clip = false;                    // user clip planes
    u8 shape = 0;                         // 0 triangles, 1 lines, 2 points
    std::vector<u8> tex;                  // flags for each texture, in order of MslProgram::textures
};
struct MslProgram {
    bool ok = false;
    std::string problem, source;
    std::vector<MslTexture> textures;
    u32 cb_bytes[18] = {};                // how much of each constant buffer is read
    bool cb_dynamic[18] = {};             // read at computed addresses
    u32 instructions = 0;
};
/// Where the vertex function finds input k of the program: word kVary + n of a vertex, for the n-th input not built in.
bool msl_builtin_input(u32 slot);
/// Generates vertex function `vmain` and fragment function `fmain`; `fs` may be null for depth-only drawing.
MslProgram translate_fragment(const Program* fs, const s8 (*out_reg)[4], int depth_reg, int mask_reg, const MslKey& key);

/// Parameters shared with the generated code; keep in step with the text in msl.cpp.
struct MslUniforms {
    float scale[2], offset[2];            // window position to clip space
    float viewport[6];                    // guest viewport scale and translation
    float z_add, line, point, alpha_ref, y_direction;
    u32 stride, flags, layer, view;       // flags: 1 vertices are in window coordinates, 2 depth is 0..w, 4 sprites count from below, 8..15 << 8 enabled clip planes
    u32 cb_size[18];
    float tex[32][4];                     // coordinate scale, level bias
    u32 size[32][4];                      // width, height, depth or layers, levels
};
} // namespace gpu
