#pragma once
// Fixed-function tessellator: turns tessellation levels into points on a patch and their connectivity.
#include "common.h"
#include <vector>
namespace gpu {
struct TessOutput {
    std::vector<float> uv;            // two per point
    std::vector<u32> index;           // 1, 2 or 3 per primitive
    int per_prim = 3;
};
/// `domain`: 0 isolines, 1 triangles, 2 quads. `spacing`: 0 equal, 1 odd, 2 even. Coordinates and topology follow the OpenGL rules.
void tessellate(u32 domain, u32 spacing, bool points, bool connected, bool cw, const float outer[4], const float inner[2], TessOutput& out);
}
