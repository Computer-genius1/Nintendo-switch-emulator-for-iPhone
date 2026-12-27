#pragma once
#include "gpu.h"
#include <mutex>

namespace gpu {
typedef float f4 __attribute__((ext_vector_type(4)));
typedef u32 u4 __attribute__((ext_vector_type(4)));

/// A decoded texture descriptor, ready for sampling.
struct Texture {
    enum Type { T1D, T2D, T3D, Cube, A1D, A2D, Buffer, T2DNoMip, ACube };
    struct Level { u32 w, h, d; u64 offset; Layout l; };
    bool ok = false, normalized = true, srgb = false, integer = false, rgba8 = false;
    u32 type = T2D, format = 0, comp[4] = {}, swizzle[4] = {}, bpp = 4, block_w = 1, block_h = 1;
    u32 bytes8 = 0;                     // set for formats of one or two plain bytes
    u32 width = 1, height = 1, depth = 1, layers = 1;
    u32 base_level = 0, max_level = 0, base_layer = 0, sx = 1, sy = 1;
    float min_lod = 0;
    u64 addr = 0, layer_stride = 0, bytes = 0;
    std::vector<Level> levels;
    u8* host = nullptr;                 // whole surface, contiguous
    std::vector<u8> copy;               // used when guest pages are scattered
    u32 generation = 0;

    /// Reads one texel (in-range coordinates); integer formats return raw bits.
    f4 texel(u32 level, u32 x, u32 y, u32 z) const;
    u8* texel_ptr(u32 level, u32 x, u32 y, u32 z) const;
};
struct Sampler {
    u32 wrap[3] = {}, compare_op = 0, mag = 1, min = 1, mip = 1;
    bool compare = false, srgb = true;
    float bias = 0, min_lod = 0, max_lod = 0;
    f4 border = {};
};
/// Coordinates for one sample; array layer and cube face selection are resolved inside.
struct SampleArgs {
    float x = 0, y = 0, z = 0, dref = 0, lod = 0;
    u32 layer = 0;
    int ox = 0, oy = 0, oz = 0;
    bool compare = false;
};
f4 sample(const Texture& t, const Sampler& s, const SampleArgs& a);
f4 gather(const Texture& t, const Sampler& s, const SampleArgs& a, u32 comp);
f4 fetch(const Texture& t, int x, int y, int z, u32 layer, int level, u32 ms = 0);
float cube_face(float x, float y, float z, float& s, float& t);    // returns the face index

/// Descriptor pools of one draw, with a cache of decoded descriptors.
class TextureCache {
public:
    void begin(const AddressSpace& as, u64 tic, u32 tic_max, u64 tsc, u32 tsc_max, bool linked);
    const Texture& texture(u32 handle);
    const Sampler& sampler(u32 handle);
private:
    const AddressSpace* as_ = nullptr;
    u64 tic_ = 0, tsc_ = 0;
    u32 tic_max_ = 0, tsc_max_ = 0;
    bool linked_ = false;
    std::mutex lock_;
    std::unordered_map<u32, const Texture*> tex_;
    std::unordered_map<u32, Sampler> smp_;
    struct Key { std::array<u32, 8> w; bool operator==(const Key&) const = default; };
    struct Hash { size_t operator()(const Key& k) const { u64 h = 1469598103934665603ull; for (u32 x : k.w) h = (h ^ x) * 1099511628211ull; return h ^ h >> 32; } };
    std::unordered_map<Key, std::unique_ptr<Texture>, Hash> cache_;
};
bool unpack_storage(const Texture& t, const u8* p, u32 out[4]);
void pack_storage(const Texture& t, const u32 in[4], u8* p);
void next_texture_epoch();      // decoded block caches become stale
float half_to_float(u16 h);
u16 float_to_half(float f);
} // namespace gpu
