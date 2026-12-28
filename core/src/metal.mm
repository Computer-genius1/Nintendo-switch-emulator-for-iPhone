// Drawing with Apple's graphics chips. Vertices arrive processed; Metal rasterises, shades, tests and blends.
// Render targets live in textures between draws. Guest memory and textures are kept in step by address range:
// a texture is trusted until the clock moves (the program may have run) or something writes to its range,
// and is then compared by hash with guest memory.
#import <Metal/Metal.h>
#include "accel.h"
#include "msl.h"
#include "system.h"
#include <map>
#include <set>
#include <unordered_map>

namespace gpu {
namespace {
struct Decline { const char* why; };          // thrown to let the software renderer do a draw
/// Keeps a message for as long as a Decline may need it.
const char* reason(const std::string& s) { static std::set<std::string> kept; return kept.insert(s).first->c_str(); }
struct Format { MTLPixelFormat pf = MTLPixelFormatInvalid; u8 kind = 1; bool blends = true; };     // kind: 1 float, 2 signed, 3 unsigned

Format target_format(const Surface& s) {
    bool srgb = s.cf.srgb;
    switch (s.format) {
    case 0xc0: return {MTLPixelFormatRGBA32Float, 1, false}; case 0xc1: return {MTLPixelFormatRGBA32Sint, 2, false}; case 0xc2: return {MTLPixelFormatRGBA32Uint, 3, false};
    case 0xc6: return {MTLPixelFormatRGBA16Unorm}; case 0xc7: return {MTLPixelFormatRGBA16Snorm}; case 0xc8: return {MTLPixelFormatRGBA16Sint, 2, false};
    case 0xc9: return {MTLPixelFormatRGBA16Uint, 3, false}; case 0xca: return {MTLPixelFormatRGBA16Float};
    case 0xcb: return {MTLPixelFormatRG32Float, 1, false}; case 0xcc: return {MTLPixelFormatRG32Sint, 2, false}; case 0xcd: return {MTLPixelFormatRG32Uint, 3, false};
    case 0xcf: case 0xe6: case 0xfd: case 0xfe: return {MTLPixelFormatBGRA8Unorm};
    case 0xd0: case 0xe7: return {srgb ? MTLPixelFormatBGRA8Unorm_sRGB : MTLPixelFormatBGRA8Unorm};
    case 0xd1: return {MTLPixelFormatRGB10A2Unorm}; case 0xd2: return {MTLPixelFormatRGB10A2Uint, 3, false};
    case 0xd5: case 0xf9: return {MTLPixelFormatRGBA8Unorm};
    case 0xd6: case 0xfa: return {srgb ? MTLPixelFormatRGBA8Unorm_sRGB : MTLPixelFormatRGBA8Unorm};
    case 0xd7: return {MTLPixelFormatRGBA8Snorm}; case 0xd8: return {MTLPixelFormatRGBA8Sint, 2, false}; case 0xd9: return {MTLPixelFormatRGBA8Uint, 3, false};
    case 0xda: return {MTLPixelFormatRG16Unorm}; case 0xdb: return {MTLPixelFormatRG16Snorm}; case 0xdc: return {MTLPixelFormatRG16Sint, 2, false};
    case 0xdd: return {MTLPixelFormatRG16Uint, 3, false}; case 0xde: return {MTLPixelFormatRG16Float};
    case 0xdf: return {MTLPixelFormatBGR10A2Unorm}; case 0xe0: return {MTLPixelFormatRG11B10Float};
    case 0xe3: return {MTLPixelFormatR32Sint, 2, false}; case 0xe4: case 0xff: return {MTLPixelFormatR32Uint, 3, false}; case 0xe5: return {MTLPixelFormatR32Float, 1, false};
    case 0xea: return {MTLPixelFormatRG8Unorm}; case 0xeb: return {MTLPixelFormatRG8Snorm}; case 0xec: return {MTLPixelFormatRG8Sint, 2, false}; case 0xed: return {MTLPixelFormatRG8Uint, 3, false};
    case 0xee: return {MTLPixelFormatR16Unorm}; case 0xef: return {MTLPixelFormatR16Snorm}; case 0xf0: return {MTLPixelFormatR16Sint, 2, false};
    case 0xf1: return {MTLPixelFormatR16Uint, 3, false}; case 0xf2: return {MTLPixelFormatR16Float};
    case 0xf3: return {MTLPixelFormatR8Unorm}; case 0xf4: return {MTLPixelFormatR8Snorm}; case 0xf5: return {MTLPixelFormatR8Sint, 2, false}; case 0xf6: return {MTLPixelFormatR8Uint, 3, false};
    }
    return {};
}
Format depth_format(u32 kind) {
    switch (kind) {
    case 0x13: return {MTLPixelFormatDepth16Unorm};
    case 0x0a: case 0x15: case 0x18: return {MTLPixelFormatDepth32Float};
    case 0x14: case 0x16: case 0x19: case 0x1d: case 0x1f: return {MTLPixelFormatDepth32Float_Stencil8};
    }
    return {};
}
/// The same bits as a texture descriptor describes, for looking at a render target without copying it.
MTLPixelFormat view_format(const Texture& t) {
    if (t.block_w > 1) return MTLPixelFormatInvalid;
    u32 c = t.comp[0];             // 1 snorm, 2 unorm, 3 sint, 4 uint, 7 float
    if (c == 3 || (t.integer && c != 4)) return MTLPixelFormatInvalid;
    auto pick = [&](MTLPixelFormat un, MTLPixelFormat sn, MTLPixelFormat ui, MTLPixelFormat fl) { return c == 2 ? un : c == 1 ? sn : c == 4 ? ui : c == 7 ? fl : MTLPixelFormatInvalid; };
    constexpr MTLPixelFormat no = MTLPixelFormatInvalid;
    if (t.srgb && t.format != 8) return no;
    switch (t.format) {
    case 0x01: return pick(no, no, MTLPixelFormatRGBA32Uint, MTLPixelFormatRGBA32Float);
    case 0x03: return pick(MTLPixelFormatRGBA16Unorm, MTLPixelFormatRGBA16Snorm, MTLPixelFormatRGBA16Uint, MTLPixelFormatRGBA16Float);
    case 0x04: return pick(no, no, MTLPixelFormatRG32Uint, MTLPixelFormatRG32Float);
    case 0x08: return pick(t.srgb ? MTLPixelFormatRGBA8Unorm_sRGB : MTLPixelFormatRGBA8Unorm, MTLPixelFormatRGBA8Snorm, MTLPixelFormatRGBA8Uint, no);
    case 0x09: return pick(MTLPixelFormatRGB10A2Unorm, no, MTLPixelFormatRGB10A2Uint, no);
    case 0x0c: return pick(MTLPixelFormatRG16Unorm, MTLPixelFormatRG16Snorm, MTLPixelFormatRG16Uint, MTLPixelFormatRG16Float);
    case 0x0f: return pick(no, no, MTLPixelFormatR32Uint, MTLPixelFormatR32Float);
    case 0x18: return pick(MTLPixelFormatRG8Unorm, MTLPixelFormatRG8Snorm, MTLPixelFormatRG8Uint, no);
    case 0x1b: return pick(MTLPixelFormatR16Unorm, MTLPixelFormatR16Snorm, MTLPixelFormatR16Uint, MTLPixelFormatR16Float);
    case 0x1d: return pick(MTLPixelFormatR8Unorm, MTLPixelFormatR8Snorm, MTLPixelFormatR8Uint, no);
    case 0x21: return pick(no, no, no, MTLPixelFormatRG11B10Float);
    }
    return no;
}

struct Slice {
    u64 seen = 0, hash = 0;                   // clock when last known to match, and the memory it matched
    bool valid = false, dirty = false;        // dirty: newer than guest memory
    bool clear_color = false, clear_depth = false, clear_stencil = false;      // cleared, but not yet in the texture
};
struct Target {
    Surface s;
    Format f;
    bool is_depth = false, has_stencil = false;
    id<MTLTexture> tex = nil;
    std::vector<Slice> slices;
    MTLClearColor color = {};
    double depth = 0;
    u32 stencil = 0;
    u64 last = 0;
    std::map<std::string, id<MTLTexture>> views;
    const u8* lo(u32 l) const { return s.base + l * s.layer_stride; }
    u64 bytes() const { return s.layout->size; }
};
struct CachedTexture { id<MTLTexture> tex = nil; const u8* lo = nullptr; u64 bytes = 0, seen = 0, hash = 0, last = 0, cost = 0; bool valid = false; };
struct Attachment { Target* t = nullptr; u32 layer = 0; bool operator==(const Attachment&) const = default; };
struct Pass { Attachment color[8], depth; bool operator==(const Pass&) const = default; };
struct Function { MslProgram m; id<MTLFunction> vs = nil, fs = nil; u64 id = 0; };

/// What all channels share: the device and everything compiled for it.
struct Chip {
    id<MTLDevice> dev = nil;
    id<MTLCommandQueue> queue = nil;
    bool filters_float32 = false, border_colors = false;
    std::unordered_map<std::string, std::unique_ptr<Function>> functions, by_source;
    std::unordered_map<std::string, id<MTLRenderPipelineState>> pipelines;
    std::unordered_map<std::string, id<MTLDepthStencilState>> depth_states;
    std::unordered_map<std::string, id<MTLSamplerState>> samplers;
    id<MTLLibrary> clears = nil;
    u64 next_id = 0;

    static MTLCompileOptions* options() {
        MTLCompileOptions* o = [MTLCompileOptions new];
        o.languageVersion = MTLLanguageVersion2_4;
        o.fastMathEnabled = NO;               // programs depend on infinities and NaN
        return o;
    }
    Chip() {
        dev = MTLCreateSystemDefaultDevice();
        if (!dev) return;
        queue = [dev newCommandQueue];
        filters_float32 = dev.supports32BitFloatFiltering;
        border_colors = [dev supportsFamily:MTLGPUFamilyApple7] || [dev supportsFamily:MTLGPUFamilyMac2];
        NSError* e = nil;
        clears = [dev newLibraryWithSource:@"#include <metal_stdlib>\nusing namespace metal;\n"
            "vertex float4 cv(uint i [[vertex_id]], constant float& z [[buffer(0)]]) { float2 p = float2(float((i << 1) & 2u), float(i & 2u)); return float4(p * 2.0f - 1.0f, z, 1.0f); }\n"
            "fragment float4 c1(constant float4& c [[buffer(0)]]) { return c; }\nfragment int4 c2(constant int4& c [[buffer(0)]]) { return c; }\nfragment uint4 c3(constant uint4& c [[buffer(0)]]) { return c; }\n"
                                   options:options() error:&e];
        if (!clears) dev = nil;
    }
};
Chip& chip() { static Chip c; return c; }

template <class T> void append(std::string& s, const T& v) { s.append(reinterpret_cast<const char*>(&v), sizeof v); }

struct MetalAccel final : Accel {
    System& sys;
    Chip& gpu = chip();
    bool broken = false;
    u64 clock = 1, submission = 0;
    std::vector<std::unique_ptr<Target>> targets;
    std::unordered_map<std::string, CachedTexture> textures;
    // A window of memory known to overlap nothing cached; most writes are constants that fall into one.
    const u8 *safe_lo = nullptr, *safe_hi = nullptr;

    id<MTLCommandBuffer> cmd = nil;
    id<MTLRenderCommandEncoder> enc = nil;
    Pass pass;
    std::vector<id<MTLCommandBuffer>> flying;
    struct Chunk { id<MTLBuffer> buf; u64 used; };
    std::vector<Chunk> ring;
    size_t ring_at = 0;
    u64 ring_bytes = 0;
    id<MTLBuffer> visible = nil;
    u32 visible_used = 0;
    std::vector<Channel*> visible_owner;

    explicit MetalAccel(System& s) : sys(s) { visible = [gpu.dev newBufferWithLength:kCounts * 8 options:MTLResourceStorageModeShared]; }
    ~MetalAccel() override { @autoreleasepool { try { end_pass(); if (cmd) { [cmd commit]; flying.push_back(cmd); cmd = nil; } for (id<MTLCommandBuffer> c : flying) [c waitUntilCompleted]; } catch (...) {} } }
    static constexpr u32 kCounts = 4096;

    // ---- Command buffers ----
    id<MTLCommandBuffer> commands() { if (!cmd) cmd = [gpu.queue commandBuffer]; return cmd; }
    void end_pass() { if (enc) { [enc endEncoding]; enc = nil; pass = {}; } }
    void wait() {
        end_pass();
        if (cmd) { [cmd commit]; flying.push_back(cmd); cmd = nil; }
        for (id<MTLCommandBuffer> c : flying) {
            [c waitUntilCompleted];
            if (c.status != MTLCommandBufferStatusError) continue;
            // iOS refuses work from an app that has just left the screen; anything else is a real problem.
            if (c.error && c.error.code == MTLCommandBufferErrorNotPermitted) sys.log_once("graphics chip: not available in the background");
            else if (!broken) {
                broken = true;
                sys.log(std::string("graphics chip: ") + (c.error ? c.error.localizedDescription.UTF8String : "failed") + "; drawing in software from now on");
            }
        }
        flying.clear();
        for (u32 i = 0; i < visible_used; i++) visible_owner[i]->samples_passed += static_cast<const u64*>(visible.contents)[i];
        visible_used = 0;
        visible_owner.clear();
        ring_at = 0;
        ring_bytes = 0;
        for (auto& c : ring) c.used = 0;
    }
    struct Place { id<MTLBuffer> buf; u64 at; u8* p; };
    /// Memory for the current command buffer, reused once the chip is done.
    Place scratch(u64 bytes) {
        bytes = (bytes + 255) & ~255ull;
        ring_bytes += bytes;
        for (;; ring_at++) {
            if (ring_at == ring.size()) {
                id<MTLBuffer> b = [gpu.dev newBufferWithLength:std::max<u64>(bytes, 8 << 20) options:MTLResourceStorageModeShared];
                if (!b) throw Decline{"out of graphics memory"};
                ring.push_back({b, 0});
            }
            Chunk& c = ring[ring_at];
            if (c.used + bytes > c.buf.length) continue;
            Place r{c.buf, c.used, static_cast<u8*>(c.buf.contents) + c.used};
            c.used += bytes;
            return r;
        }
    }
    Place scratch(const void* data, u64 bytes) { Place r = scratch(bytes); std::memcpy(r.p, data, bytes); return r; }

    // ---- Keeping memory and textures in step ----
    static bool overlap(const u8* a, u64 n, const u8* b, u64 m) { return a < b + m && b < a + n; }
    void touched(const u8* p, u64 n) {
        for (auto& t : targets) for (u32 l = 0; l < t->slices.size(); l++) if (!t->slices[l].dirty && overlap(p, n, t->lo(l), t->bytes())) t->slices[l].seen = 0;
        for (auto& [k, t] : textures) if (overlap(p, n, t.lo, t.bytes)) t.seen = 0;
    }
    /// Writes back results that overlap a range, except those of one slice.
    void flush(const u8* p, u64 n, const Target* except = nullptr, u32 except_layer = 0) {
        std::vector<Attachment> list;
        for (auto& t : targets) for (u32 l = 0; l < t->slices.size(); l++)
            if (t->slices[l].dirty && !(t.get() == except && l == except_layer) && overlap(p, n, t->lo(l), t->bytes())) list.push_back({t.get(), l});
        write_back(list);
    }
    void flush_all() {
        std::vector<Attachment> list;
        for (auto& t : targets) for (u32 l = 0; l < t->slices.size(); l++) if (t->slices[l].dirty) list.push_back({t.get(), l});
        write_back(list);
    }
    void write_back(const std::vector<Attachment>& list) {
        if (list.empty()) return;
        struct Copy { Attachment a; Place color, stencil; u32 pitch; };
        std::vector<Copy> copies;
        for (auto& a : list) settle(*a.t, a.layer);
        end_pass();
        id<MTLBlitCommandEncoder> b = [commands() blitCommandEncoder];
        for (auto& a : list) {
            const Target& t = *a.t;
            u32 w = t.s.width, h = t.s.height, px = t.is_depth ? (t.f.pf == MTLPixelFormatDepth16Unorm ? 2 : 4) : t.s.bpp;
            Copy c{a, {}, {}, w * px};
            c.color = scratch(u64(c.pitch) * h);
            [b copyFromTexture:t.tex sourceSlice:a.layer sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(w, h, 1)
                      toBuffer:c.color.buf destinationOffset:c.color.at destinationBytesPerRow:c.pitch destinationBytesPerImage:u64(c.pitch) * h
                       options:t.has_stencil ? MTLBlitOptionDepthFromDepthStencil : MTLBlitOptionNone];
            if (t.has_stencil) {
                c.stencil = scratch(u64(w) * h);
                [b copyFromTexture:t.tex sourceSlice:a.layer sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(w, h, 1)
                          toBuffer:c.stencil.buf destinationOffset:c.stencil.at destinationBytesPerRow:w destinationBytesPerImage:u64(w) * h options:MTLBlitOptionStencilFromDepthStencil];
            }
            copies.push_back(c);
        }
        [b endEncoding];
        wait();
        for (auto& c : copies) {
            Target& t = *c.a.t;
            Slice& sl = t.slices[c.a.layer];
            if (!broken) {
                store(t, c.a.layer, c.color.p, c.pitch, c.stencil.p);
                touched(t.lo(c.a.layer), t.bytes());
            }
            sl.dirty = false;
            sl.hash = hash_bytes(t.lo(c.a.layer), t.bytes());
            sl.valid = !broken;
            sl.seen = clock;
        }
    }
    /// Moves rows between guest memory and a plain copy, sixteen bytes at a time where they are neighbours.
    template <bool ToGuest> static void rows(const Surface& s, u8* base, u8* plain, u32 pitch) {
        const Layout& l = *s.layout;
        u32 bpp = s.bpp, run = 16 / bpp;
        parallel_for(int((s.height + 31) / 32), [&](int k, int) {
            for (u32 y = u32(k) * 32; y < std::min(s.height, u32(k) * 32 + 32); y++) {
                u8 *g = base + l.y[y], *q = plain + u64(y) * pitch;
                u32 x = 0;
                for (; x + run <= s.width; x += run) if (ToGuest) std::memcpy(g + l.x[x], q + x * bpp, 16); else std::memcpy(q + x * bpp, g + l.x[x], 16);
                for (; x < s.width; x++) if (ToGuest) std::memcpy(g + l.x[x], q + x * bpp, bpp); else std::memcpy(q + x * bpp, g + l.x[x], bpp);
            }
        });
    }
    static float depth_scale(u32 kind) { return kind == 0x0a || kind == 0x19 || kind == 0x1e || kind == 0x1f ? 0.0f : 16777215.0f; }
    void store(Target& t, u32 layer, u8* plain, u32 pitch, const u8* stencil) {
        u8* base = const_cast<u8*>(t.lo(layer));
        if (!t.is_depth || t.f.pf == MTLPixelFormatDepth16Unorm) {
            if (t.s.cf.kind > 2) parallel_for(int(t.s.height), [&](int y, int) { u32* p = reinterpret_cast<u32*>(plain + u64(y) * pitch); for (u32 x = 0; x < t.s.width; x++) p[x] |= 0xff000000u; });
            rows<true>(t.s, base, plain, pitch);
            return;
        }
        const Layout& l = *t.s.layout;
        u32 kind = t.s.format;
        double scale = double(depth_scale(kind));
        parallel_for(int(t.s.height), [&](int y, int) {
            const float* z = reinterpret_cast<const float*>(plain + u64(y) * pitch);
            u8* row = base + l.y[size_t(y)];
            for (u32 x = 0; x < t.s.width; x++) {
                u8* p = row + l.x[x];
                store_depth(kind, p, scale > 0 ? float(std::lrint(double(z[x]) * scale)) : z[x]);
                if (stencil) if (u8* q = stencil_ptr(kind, p)) *q = stencil[u64(y) * t.s.width + x];
            }
        });
    }
    void upload(Target& t, u32 layer) {
        u32 w = t.s.width, h = t.s.height;
        u8* base = const_cast<u8*>(t.lo(layer));
        bool plain = !t.is_depth || t.f.pf == MTLPixelFormatDepth16Unorm;
        u32 pitch = w * (plain ? t.s.bpp : 4);
        Place a = scratch(u64(pitch) * h), st{};
        if (plain) {
            rows<false>(t.s, base, a.p, pitch);
            if (t.s.cf.kind > 2) parallel_for(int(h), [&](int y, int) { u32* p = reinterpret_cast<u32*>(a.p + u64(y) * pitch); for (u32 x = 0; x < w; x++) p[x] |= 0xff000000u; });
        } else {
            if (t.has_stencil) st = scratch(u64(w) * h);
            const Layout& l = *t.s.layout;
            u32 kind = t.s.format;
            float scale = depth_scale(kind);
            parallel_for(int(h), [&](int y, int) {
                float* z = reinterpret_cast<float*>(a.p + u64(y) * pitch);
                u8* row = base + l.y[size_t(y)];
                for (u32 x = 0; x < w; x++) {
                    u8* p = row + l.x[x];
                    float v = load_depth(kind, p);
                    z[x] = scale > 0 ? v / scale : v;
                    if (st.p) st.p[u64(y) * w + x] = *stencil_ptr(kind, p);
                }
            });
        }
        end_pass();
        id<MTLBlitCommandEncoder> b = [commands() blitCommandEncoder];
        [b copyFromBuffer:a.buf sourceOffset:a.at sourceBytesPerRow:pitch sourceBytesPerImage:u64(pitch) * h sourceSize:MTLSizeMake(w, h, 1)
                toTexture:t.tex destinationSlice:layer destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0) options:t.has_stencil ? MTLBlitOptionDepthFromDepthStencil : MTLBlitOptionNone];
        if (st.p) [b copyFromBuffer:st.buf sourceOffset:st.at sourceBytesPerRow:w sourceBytesPerImage:u64(w) * h sourceSize:MTLSizeMake(w, h, 1)
                toTexture:t.tex destinationSlice:layer destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0) options:MTLBlitOptionStencilFromDepthStencil];
        [b endEncoding];
    }
    /// The cached form of a render target; nothing about its contents yet.
    Target& target(const Surface& s, bool depth) {
        if (s.volume) throw Decline{"rendering into a 3D texture"};
        if (!s.width || !s.height || s.width > 16384 || s.height > 16384 || s.layers > 2048) throw Decline{"render target size"};
        Format f = depth ? depth_format(s.format) : target_format(s);
        if (f.pf == MTLPixelFormatInvalid) throw Decline{"render target format"};
        for (auto& t : targets) if (t->s.base == s.base && t->is_depth == depth && t->f.pf == f.pf && t->s.format == s.format && t->s.width == s.width && t->s.height == s.height && t->s.layers == s.layers &&
                                    t->s.layer_stride == s.layer_stride && t->s.layout == s.layout) { t->last = submission; return *t; }
        auto t = std::make_unique<Target>();
        t->s = s; t->f = f; t->is_depth = depth; t->last = submission;
        t->has_stencil = f.pf == MTLPixelFormatDepth32Float_Stencil8;
        MTLTextureDescriptor* d = [MTLTextureDescriptor new];
        d.textureType = MTLTextureType2DArray;
        d.pixelFormat = f.pf; d.width = s.width; d.height = s.height; d.arrayLength = s.layers;
        d.storageMode = MTLStorageModePrivate;
        d.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead | (depth ? 0 : MTLTextureUsagePixelFormatView);
        t->tex = [gpu.dev newTextureWithDescriptor:d];
        if (!t->tex) throw Decline{"out of graphics memory"};
        t->slices.resize(s.layers);
        safe_lo = safe_hi = nullptr;
        targets.push_back(std::move(t));
        return *targets.back();
    }
    /// Makes one slice hold what guest memory holds. With `replaced` everything is about to be overwritten.
    void ready(Target& t, u32 layer, bool replaced = false) {
        Slice& s = t.slices[layer];
        if (s.dirty) return;
        if (s.seen != clock) {
            flush(t.lo(layer), t.bytes(), &t, layer);
            u64 h = hash_bytes(t.lo(layer), t.bytes());
            if (!s.valid || h != s.hash) { if (!replaced) upload(t, layer); s.valid = true; s.hash = h; }
            s.seen = clock;
        } else if (!s.valid && !replaced) { upload(t, layer); s.valid = true; }
    }
    void wrote(Target& t, u32 layer) {
        Slice& s = t.slices[layer];
        if (s.dirty) return;
        flush(t.lo(layer), t.bytes(), &t, layer);        // two views of the same memory: only one may be newer
        s.dirty = true;
        touched(t.lo(layer), t.bytes());
    }
    /// Carries out a clear that was put off.
    void settle(Target& t, u32 layer) {
        Slice& s = t.slices[layer];
        if (!s.clear_color && !s.clear_depth && !s.clear_stencil) return;
        Pass p;
        if (t.is_depth) p.depth = {&t, layer}; else p.color[0] = {&t, layer};
        begin(p);
        end_pass();
    }
    void begin(const Pass& p) {
        if (enc && pass == p) return;
        end_pass();
        MTLRenderPassDescriptor* d = [MTLRenderPassDescriptor renderPassDescriptor];
        for (u32 i = 0; i < 8; i++) if (Target* t = p.color[i].t) {
            Slice& s = t->slices[p.color[i].layer];
            MTLRenderPassColorAttachmentDescriptor* a = d.colorAttachments[i];
            a.texture = t->tex; a.slice = p.color[i].layer;
            a.loadAction = s.clear_color ? MTLLoadActionClear : MTLLoadActionLoad;
            a.clearColor = t->color;
            a.storeAction = MTLStoreActionStore;
            s.clear_color = false;
        }
        if (Target* t = p.depth.t) {
            Slice& s = t->slices[p.depth.layer];
            d.depthAttachment.texture = t->tex; d.depthAttachment.slice = p.depth.layer;
            d.depthAttachment.loadAction = s.clear_depth ? MTLLoadActionClear : MTLLoadActionLoad;
            d.depthAttachment.clearDepth = t->depth;
            d.depthAttachment.storeAction = MTLStoreActionStore;
            if (t->has_stencil) {
                d.stencilAttachment.texture = t->tex; d.stencilAttachment.slice = p.depth.layer;
                d.stencilAttachment.loadAction = s.clear_stencil ? MTLLoadActionClear : MTLLoadActionLoad;
                d.stencilAttachment.clearStencil = t->stencil;
                d.stencilAttachment.storeAction = MTLStoreActionStore;
            }
            s.clear_depth = s.clear_stencil = false;
        }
        d.visibilityResultBuffer = visible;
        enc = [commands() renderCommandEncoderWithDescriptor:d];
        if (!enc) throw Decline{"render pass"};
        pass = p;
    }
    bool attached(const Target& t, u32 layer) const {
        for (auto& a : pass.color) if (a.t == &t && a.layer == layer) return true;
        return pass.depth.t == &t && pass.depth.layer == layer;
    }

    // ---- Textures ----
    static MTLTextureType shape(const MslTexture& u) {
        return u.cube ? (u.array ? MTLTextureTypeCubeArray : MTLTextureTypeCube) : u.dims == 3 ? MTLTextureType3D : u.array ? MTLTextureType2DArray : MTLTextureType2D;
    }
    /// A render target seen as a texture, when the descriptor means exactly the same pixels.
    id<MTLTexture> alias(const Texture& t, const MslTexture& use, const Pass& next) {
        if (use.compare || use.cube || use.dims == 3 || t.max_level != 0 || t.layers != 1 || t.type == Texture::T3D || t.type == Texture::Buffer || t.levels.empty()) return nil;
        MTLPixelFormat pf = view_format(t);
        if (pf == MTLPixelFormatInvalid) return nil;
        const Texture::Level& l = t.levels[0];
        for (auto& q : targets) {
            if (q->is_depth || q->s.bpp != t.bpp || q->s.width != l.w || q->s.height != l.h || t.host < q->s.base) continue;
            u64 off = u64(t.host - q->s.base), layer = q->s.layer_stride ? off / q->s.layer_stride : 0;
            if (layer >= q->slices.size() || off != layer * q->s.layer_stride) continue;
            const Layout& m = *q->s.layout;
            if (m.x.back() != l.l.x[l.w - 1] || m.y.back() != l.l.y[l.h - 1] || (l.h > 9 && m.y[9] != l.l.y[9])) continue;
            for (auto& a : next.color) if (a.t == q.get() && a.layer == layer) return nil;         // sampled while being drawn to: needs a copy
            ready(*q, u32(layer));
            settle(*q, u32(layer));
            if (attached(*q, u32(layer))) end_pass();
            q->last = submission;
            std::string key;
            append(key, pf); append(key, t.swizzle); append(key, layer); append(key, use.array);
            id<MTLTexture> __strong& v = q->views[key];
            if (!v) {
                auto sw = [&](int i) { u32 s = t.swizzle[i]; return s >= 2 && s <= 5 ? MTLTextureSwizzle(MTLTextureSwizzleRed + (s - 2)) : s >= 6 ? MTLTextureSwizzleOne : MTLTextureSwizzleZero; };
                v = [q->tex newTextureViewWithPixelFormat:pf textureType:shape(use) levels:NSMakeRange(0, 1) slices:NSMakeRange(layer, 1) swizzle:MTLTextureSwizzleChannelsMake(sw(0), sw(1), sw(2), sw(3))];
            }
            return v;
        }
        return nil;
    }
    id<MTLTexture> texture(const Texture& t, const MslTexture& use, bool linear, const Pass& next) {
        bool solid = use.dims == 3 && !use.cube;
        if (t.ok) {
            if (t.sx * t.sy > 1) throw Decline{"multisample texture"};
            if (solid != (t.type == Texture::T3D)) throw Decline{"texture of another shape than the shader expects"};
            if (use.cube && (t.layers % 6 || t.width != t.height)) throw Decline{"texture of another shape than the shader expects"};
            if (id<MTLTexture> v = alias(t, use, next)) return v;
        }
        enum { Bytes, BytesSrgb, Half, Full, Whole, Depth } how = Half;
        auto num = [&](u32 n) { for (u32 i = 0; i < 4; i++) if (t.comp[i] != n) return false; return true; };
        if (use.compare) how = Depth;
        else if (t.integer) how = Whole;
        else switch (t.format) {
        case 0x01: case 0x02: case 0x04: case 0x0f: case 0x05: case 0x29: case 0x2a: case 0x2b: case 0x2f: case 0x30: case 0x3a: how = Full; break;
        case 0x03: case 0x0c: case 0x1b: how = t.comp[0] == 7 ? Half : Full; break;
        case 0x08: case 0x12: case 0x13: case 0x14: case 0x15: case 0x16: case 0x18: case 0x1d: case 0x1e: how = num(2) || t.rgba8 || t.bytes8 ? Bytes : Half; break;
        case 0x24: case 0x25: case 0x26: case 0x17: case 0x06: case 0x0a: case 0x0b: how = Bytes; break;
        default: if (t.format >= 0x40) how = Bytes;
        }
        if (how == Bytes && t.srgb) how = BytesSrgb;
        if (how == Full && linear && !gpu.filters_float32) how = Half;
        u32 b = t.ok ? t.base_level : 0, levels = t.ok ? t.max_level - b + 1 : 1, layers = t.ok ? t.layers : use.cube ? 6 : 1;
        auto level = [&](u32 i) { return t.ok ? MTLSizeMake(t.levels[b + i].w, t.levels[b + i].h, t.levels[b + i].d) : MTLSizeMake(1, 1, 1); };
        MTLSize top = level(0);
        if (top.width > 16384 || top.height > 16384 || layers > 2048 || top.depth > 2048) throw Decline{"texture size"};
        std::string key;
        append(key, t.ok); append(key, t.host); append(key, t.format); append(key, t.comp); append(key, t.swizzle); append(key, t.srgb); append(key, t.type); append(key, top); append(key, b); append(key, levels);
        append(key, layers); append(key, t.bytes); append(key, t.layer_stride); append(key, how); append(key, shape(use));
        if (t.ok) { const Layout& l = t.levels[b].l; append(key, l.size); append(key, l.y.back()); append(key, l.bd); }
        CachedTexture& c = textures[key];
        c.last = submission;
        if (c.valid && c.seen == clock) return c.tex;
        if (t.ok) flush(t.host, t.bytes);
        u64 h = t.ok ? hash_bytes(t.host, t.bytes) : 0;
        if (c.valid && h == c.hash) { c.seen = clock; return c.tex; }
        static const MTLPixelFormat formats[] = {MTLPixelFormatRGBA8Unorm, MTLPixelFormatRGBA8Unorm_sRGB, MTLPixelFormatRGBA16Float, MTLPixelFormatRGBA32Float, MTLPixelFormatRGBA32Uint, MTLPixelFormatDepth32Float};
        static const u32 sizes[] = {4, 4, 8, 16, 16, 4};
        u32 px = sizes[how];
        // A new texture even when only the contents changed: draws already recorded may use the old one.
        MTLTextureDescriptor* d = [MTLTextureDescriptor new];
        d.textureType = shape(use);
        d.pixelFormat = formats[how];
        d.width = top.width; d.height = top.height; d.depth = solid ? top.depth : 1;
        d.arrayLength = use.cube ? (use.array ? layers / 6 : 1) : use.array ? layers : 1;
        NSUInteger most = 1;
        for (NSUInteger m = std::max({top.width, top.height, solid ? top.depth : 1}); m > 1; m >>= 1) most++;
        levels = std::min(levels, u32(most));
        d.mipmapLevelCount = levels;
        d.storageMode = MTLStorageModePrivate;
        d.usage = MTLTextureUsageShaderRead;
        id<MTLTexture> tex = [gpu.dev newTextureWithDescriptor:d];
        if (!tex) throw Decline{"out of graphics memory"};
        u32 slices = solid ? 1 : use.cube ? (use.array ? layers : 6) : use.array ? layers : 1;
        struct Piece { Place at; u32 level, slice; MTLSize size; };
        std::vector<Piece> pieces;
        c.cost = 0;
        bool identity = t.swizzle[0] == 2 && t.swizzle[1] == 3 && t.swizzle[2] == 4 && t.swizzle[3] == 5;
        next_texture_epoch();                  // decoded blocks of earlier contents must not be reused
        for (u32 l = 0; l < levels; l++) for (u32 s = 0; s < slices; s++) {
            MTLSize z = level(l);
            if (!solid) z.depth = 1;
            Piece p{scratch(u64(z.width) * z.height * z.depth * px), l, s, z};
            c.cost += u64(z.width) * z.height * z.depth * px;
            if (!t.ok) { float none[4] = {0, 0, 0, 1}; if (how == Bytes) { u32 v = 0xff000000u; std::memcpy(p.at.p, &v, 4); } else if (how == Half) { u16 v[4] = {0, 0, 0, 0x3c00}; std::memcpy(p.at.p, v, 8); } else std::memcpy(p.at.p, none, px); }
            else parallel_for(int(z.height * z.depth), [&](int row, int) {
                u32 y = u32(row) % u32(z.height), k = solid ? u32(row) / u32(z.height) : s;
                u8* out = p.at.p + u64(row) * z.width * px;
                if (t.rgba8 && identity && how <= BytesSrgb) {
                    const Layout& m = t.levels[b + l].l;
                    const u8* in = t.texel_ptr(b + l, 0, 0, k) + m.y[y];
                    for (u32 x = 0; x < z.width; x++) std::memcpy(out + x * 4, in + m.x[x], 4);
                    return;
                }
                for (u32 x = 0; x < z.width; x++) {
                    f4 v = t.texel(b + l, x, y, k);
                    u8* o = out + x * px;
                    switch (how) {
                    case Bytes: case BytesSrgb: {
                        auto q = [](float f) { return u8((f > 0 ? std::min(f, 1.0f) : 0.0f) * 255 + 0.5f); };
                        bool sr = how == BytesSrgb;
                        o[0] = q(sr ? linear_to_srgb(v[0]) : v[0]); o[1] = q(sr ? linear_to_srgb(v[1]) : v[1]); o[2] = q(sr ? linear_to_srgb(v[2]) : v[2]); o[3] = q(v[3]);
                        break;
                    }
                    case Half: { u16 q[4]; for (int i = 0; i < 4; i++) q[i] = float_to_half(v[i]); std::memcpy(o, q, 8); break; }
                    case Full: case Whole: std::memcpy(o, &v, 16); break;
                    case Depth: { float q = v[0]; std::memcpy(o, &q, 4); break; }
                    }
                }
            });
            pieces.push_back(p);
        }
        end_pass();
        id<MTLBlitCommandEncoder> bl = [commands() blitCommandEncoder];
        for (auto& p : pieces)
            [bl copyFromBuffer:p.at.buf sourceOffset:p.at.at sourceBytesPerRow:p.size.width * px sourceBytesPerImage:p.size.width * p.size.height * px sourceSize:p.size
                     toTexture:tex destinationSlice:p.slice destinationLevel:p.level destinationOrigin:MTLOriginMake(0, 0, 0)];
        [bl endEncoding];
        c.tex = tex; c.lo = t.ok ? t.host : nullptr; c.bytes = t.ok ? t.bytes : 0; c.hash = h; c.seen = clock; c.valid = true;
        safe_lo = safe_hi = nullptr;
        return tex;
    }
    id<MTLSamplerState> sampler(const Sampler& s, const Texture& t, bool compare) {
        MTLSamplerDescriptor* d = [MTLSamplerDescriptor new];
        auto wrap = [&](u32 w) {
            switch (w) {
            case 0: return MTLSamplerAddressModeRepeat; case 1: return MTLSamplerAddressModeMirrorRepeat;
            case 3: case 4: {
                const f4& b = s.border;
                if (!gpu.border_colors) throw Decline{"texture border"};
                bool dark = b[0] == 0 && b[1] == 0 && b[2] == 0;
                if (dark && b[3] == 0) d.borderColor = MTLSamplerBorderColorTransparentBlack;
                else if (dark && b[3] == 1) d.borderColor = MTLSamplerBorderColorOpaqueBlack;
                else if (b[0] == 1 && b[1] == 1 && b[2] == 1 && b[3] == 1) d.borderColor = MTLSamplerBorderColorOpaqueWhite;
                else throw Decline{"texture border colour"};
                return MTLSamplerAddressModeClampToBorderColor;
            }
            case 5: return MTLSamplerAddressModeMirrorClampToEdge;
            case 6: case 7: throw Decline{"texture border"};
            }
            return MTLSamplerAddressModeClampToEdge;
        };
        bool cube = t.type == Texture::Cube || t.type == Texture::ACube;
        d.sAddressMode = cube ? MTLSamplerAddressModeClampToEdge : wrap(s.wrap[0]);
        d.tAddressMode = cube ? MTLSamplerAddressModeClampToEdge : wrap(s.wrap[1]);
        d.rAddressMode = t.type == Texture::T3D ? wrap(s.wrap[2]) : MTLSamplerAddressModeClampToEdge;
        d.magFilter = s.mag == 2 && !t.integer ? MTLSamplerMinMagFilterLinear : MTLSamplerMinMagFilterNearest;
        d.minFilter = s.min == 2 && !t.integer ? MTLSamplerMinMagFilterLinear : MTLSamplerMinMagFilterNearest;
        d.mipFilter = s.mip < 2 ? MTLSamplerMipFilterNotMipmapped : s.mip == 3 && !t.integer ? MTLSamplerMipFilterLinear : MTLSamplerMipFilterNearest;
        d.lodMinClamp = std::max(s.min_lod, t.min_lod);
        d.lodMaxClamp = std::max({s.max_lod, s.min_lod, t.min_lod});
        if (compare) d.compareFunction = MTLCompareFunction(s.compare_op & 7);
        std::string key;
        append(key, d.sAddressMode); append(key, d.tAddressMode); append(key, d.rAddressMode); append(key, d.magFilter); append(key, d.minFilter); append(key, d.mipFilter);
        append(key, d.lodMinClamp); append(key, d.lodMaxClamp); append(key, d.compareFunction); append(key, d.borderColor);
        id<MTLSamplerState> __strong& r = gpu.samplers[key];
        if (!r) r = [gpu.dev newSamplerStateWithDescriptor:d];
        return r;
    }

    // ---- Shaders and pipelines ----
    Function& function(const RasterState& s, const Program* fs, const MslKey& k) {
        std::string key;
        append(key, fs ? fs->serial : 0); append(key, k.target); append(key, k.dual); append(key, k.alpha_func); append(key, k.clip); append(key, k.shape);
        key.append(k.tex.begin(), k.tex.end());
        auto& slot = gpu.functions[key];
        if (slot) return *slot;
        slot = std::make_unique<Function>();
        Function& f = *slot;
        f.m = translate_fragment(fs, s.out_reg, fs ? s.depth_reg : -1, fs ? s.mask_reg : -1, k);
        f.id = ++gpu.next_id;
        if (!f.m.ok) return f;
        NSError* e = nil;
        id<MTLLibrary> lib = [gpu.dev newLibraryWithSource:[NSString stringWithUTF8String:f.m.source.c_str()] options:Chip::options() error:&e];
        if (!lib) {
            f.m.ok = false;
            f.m.problem = "Metal rejected a shader";
            sys.log(std::string("graphics chip: ") + (e ? e.localizedDescription.UTF8String : "no reason given"));
            return f;
        }
        f.vs = [lib newFunctionWithName:@"vmain"];
        f.fs = [lib newFunctionWithName:@"fmain"];
        return f;
    }
    id<MTLRenderPipelineState> pipeline(MTLRenderPipelineDescriptor* d, const std::string& key) {
        id<MTLRenderPipelineState> __strong& p = gpu.pipelines[key];
        if (!p) {
            NSError* e = nil;
            p = [gpu.dev newRenderPipelineStateWithDescriptor:d error:&e];
            if (!p) { sys.log_once(std::string("graphics chip: ") + (e ? e.localizedDescription.UTF8String : "pipeline")); throw Decline{"pipeline"}; }
        }
        return p;
    }
    static void describe(const Pass& p, MTLRenderPipelineDescriptor* d, std::string& key) {
        for (u32 i = 0; i < 8; i++) { MTLPixelFormat pf = p.color[i].t ? p.color[i].t->f.pf : MTLPixelFormatInvalid; d.colorAttachments[i].pixelFormat = pf; append(key, pf); }
        MTLPixelFormat z = p.depth.t ? p.depth.t->f.pf : MTLPixelFormatInvalid;
        d.depthAttachmentPixelFormat = z;
        d.stencilAttachmentPixelFormat = p.depth.t && p.depth.t->has_stencil ? z : MTLPixelFormatInvalid;
        append(key, z);
    }
    id<MTLDepthStencilState> depth_state(bool test, u32 func, bool write, bool stencil, const StencilSide& a, const StencilSide& b) {
        std::string key;
        append(key, test); append(key, func); append(key, write); append(key, stencil);
        if (stencil) for (const StencilSide* q : {&a, &b}) { append(key, q->fail); append(key, q->zfail); append(key, q->zpass); append(key, q->func); append(key, q->mask); append(key, q->write); }
        id<MTLDepthStencilState> __strong& r = gpu.depth_states[key];
        if (r) return r;
        MTLDepthStencilDescriptor* d = [MTLDepthStencilDescriptor new];
        d.depthCompareFunction = test ? MTLCompareFunction(func & 7) : MTLCompareFunctionAlways;
        d.depthWriteEnabled = test && write;
        auto side = [](const StencilSide& s) {
            MTLStencilDescriptor* q = [MTLStencilDescriptor new];
            auto op = [](u32 v) { return MTLStencilOperation(v >= 1 && v <= 8 ? v - 1 : 0); };
            q.stencilCompareFunction = MTLCompareFunction(s.func & 7);
            q.stencilFailureOperation = op(s.fail); q.depthFailureOperation = op(s.zfail); q.depthStencilPassOperation = op(s.zpass);
            q.readMask = s.mask; q.writeMask = s.write;
            return q;
        };
        if (stencil) { d.frontFaceStencil = side(a); d.backFaceStencil = side(b); }
        return r = [gpu.dev newDepthStencilStateWithDescriptor:d];
    }
    static MTLBlendFactor factor(u32 f, bool alpha) {
        switch (f) {
        case 1: return MTLBlendFactorZero; case 3: return MTLBlendFactorSourceColor; case 4: return MTLBlendFactorOneMinusSourceColor;
        case 5: return MTLBlendFactorSourceAlpha; case 6: return MTLBlendFactorOneMinusSourceAlpha; case 7: return MTLBlendFactorDestinationAlpha; case 8: return MTLBlendFactorOneMinusDestinationAlpha;
        case 9: return MTLBlendFactorDestinationColor; case 10: return MTLBlendFactorOneMinusDestinationColor; case 11: return MTLBlendFactorSourceAlphaSaturated;
        case 16: return MTLBlendFactorSource1Color; case 17: return MTLBlendFactorOneMinusSource1Color; case 18: return MTLBlendFactorSource1Alpha; case 19: return MTLBlendFactorOneMinusSource1Alpha;
        case 20: return alpha ? MTLBlendFactorBlendAlpha : MTLBlendFactorBlendColor; case 21: return alpha ? MTLBlendFactorOneMinusBlendAlpha : MTLBlendFactorOneMinusBlendColor;
        case 22: return MTLBlendFactorBlendAlpha; case 23: return MTLBlendFactorOneMinusBlendAlpha;
        }
        return MTLBlendFactorOne;
    }
    static MTLBlendOperation equation(u32 e) { return e == 2 ? MTLBlendOperationSubtract : e == 3 ? MTLBlendOperationReverseSubtract : e == 4 ? MTLBlendOperationMin : e == 5 ? MTLBlendOperationMax : MTLBlendOperationAdd; }

    // ---- Operations ----
    template <class Fn> bool attempt(const char* what, Fn f) {
        if (broken) return false;
        @autoreleasepool {
            try { f(); return !broken; }
            catch (const Decline& d) { sys.log_once(std::string("graphics chip: ") + what + " done in software: " + d.why); }
        }
        return false;
    }
    void run(const AccelDraw& d);
    bool draw(const AccelDraw& d) override { return attempt("draw", [&] { run(d); }); }
    bool clear_color(const Surface& s, u32 layer, Area a, u32 mask, const float value[4]) override {
        return attempt("clear", [&] {
            Target& t = target(s, false);
            if (a.x0 >= a.x1 || a.y0 >= a.y1) return;
            bool no_alpha = s.cf.kind > 2;
            u32 raw[4];
            std::memcpy(raw, value, 16);
            if (no_alpha) { mask &= 7; raw[3] = 0x3f800000; }
            bool all = a.x0 == 0 && a.y0 == 0 && a.x1 == s32(s.width) && a.y1 == s32(s.height) && (mask == 15 || (no_alpha && mask == 7));
            if (all) {
                ready(t, layer, true);
                if (attached(t, layer)) end_pass();
                auto v = [&](int i) { return t.f.kind == 1 ? double(std::bit_cast<float>(raw[i])) : t.f.kind == 2 ? double(s32(raw[i])) : double(raw[i]); };
                for (u32 l = 0; l < t.slices.size(); l++) if (l != layer) settle(t, l);
                t.color = MTLClearColorMake(v(0), v(1), v(2), v(3));
                t.slices[layer].clear_color = true;
            } else {
                ready(t, layer);
                Pass p;
                p.color[0] = {&t, layer};
                begin(p);
                MTLRenderPipelineDescriptor* q = [MTLRenderPipelineDescriptor new];
                std::string key = "clear";
                describe(p, q, key);
                q.vertexFunction = [gpu.clears newFunctionWithName:@"cv"];
                q.fragmentFunction = [gpu.clears newFunctionWithName:t.f.kind == 1 ? @"c1" : t.f.kind == 2 ? @"c2" : @"c3"];
                q.colorAttachments[0].writeMask = write_mask(mask);
                append(key, mask);
                float z = 0;
                [enc setRenderPipelineState:pipeline(q, key)];
                rectangle(a, s);
                [enc setDepthStencilState:depth_state(false, 7, false, false, {}, {})];
                [enc setVertexBytes:&z length:4 atIndex:0];
                [enc setFragmentBytes:raw length:16 atIndex:0];
                [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            }
            wrote(t, layer);
        });
    }
    static MTLColorWriteMask write_mask(u32 m) {
        return (m & 1 ? MTLColorWriteMaskRed : 0) | (m & 2 ? MTLColorWriteMaskGreen : 0) | (m & 4 ? MTLColorWriteMaskBlue : 0) | (m & 8 ? MTLColorWriteMaskAlpha : 0);
    }
    void rectangle(Area a, const Surface& s) {
        [enc setViewport:MTLViewport{0, 0, double(s.width), double(s.height), 0, 1}];
        [enc setScissorRect:MTLScissorRect{NSUInteger(a.x0), NSUInteger(a.y0), NSUInteger(a.x1 - a.x0), NSUInteger(a.y1 - a.y0)}];
        [enc setCullMode:MTLCullModeNone];
        [enc setDepthClipMode:MTLDepthClipModeClip];
        [enc setDepthBias:0 slopeScale:0 clamp:0];
        [enc setVisibilityResultMode:MTLVisibilityResultModeDisabled offset:0];
    }
    bool clear_depth(const Surface& s, u32 layer, Area a, bool depth, float z, bool stencil, u8 value, u8 write) override {
        return attempt("clear", [&] {
            Target& t = target(s, true);
            stencil &= t.has_stencil;
            if (a.x0 >= a.x1 || a.y0 >= a.y1 || (!depth && !stencil)) return;
            bool full = a.x0 == 0 && a.y0 == 0 && a.x1 == s32(s.width) && a.y1 == s32(s.height);
            z = std::clamp(z, 0.0f, 1.0f);
            if (depth_scale(s.format) > 0 && s.format != 0x13) z = std::nearbyintf(z * 16777215.0f) / 16777215.0f;
            if (full && (!stencil || write == 255)) {
                ready(t, layer, depth && (stencil || !t.has_stencil));
                if (attached(t, layer)) end_pass();
                for (u32 l = 0; l < t.slices.size(); l++) if (l != layer) settle(t, l);
                if (depth) { t.depth = double(z); t.slices[layer].clear_depth = true; }
                if (stencil) { t.stencil = value; t.slices[layer].clear_stencil = true; }
            } else {
                ready(t, layer);
                Pass p;
                p.depth = {&t, layer};
                begin(p);
                MTLRenderPipelineDescriptor* q = [MTLRenderPipelineDescriptor new];
                std::string key = "clear";
                describe(p, q, key);
                q.vertexFunction = [gpu.clears newFunctionWithName:@"cv"];
                [enc setRenderPipelineState:pipeline(q, key)];
                rectangle(a, s);
                StencilSide side{3, 3, 3, 7, value, 255, write};
                [enc setDepthStencilState:depth_state(true, 7, depth, stencil, side, side)];
                [enc setStencilReferenceValue:value];
                [enc setVertexBytes:&z length:4 atIndex:0];
                [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            }
            wrote(t, layer);
        });
    }
    void access(const u8* p, u64 n, bool write) override {
        if (p >= safe_lo && p + n <= safe_hi) return;
        bool any = false;
        const u8 *lo = reinterpret_cast<const u8*>(uintptr_t(p) & ~uintptr_t(65535)), *hi = std::max(lo + 65536, p + n);
        for (auto& t : targets) any |= overlap(lo, u64(hi - lo), t->s.base, t->s.bytes());
        for (auto& [k, t] : textures) any |= overlap(lo, u64(hi - lo), t.lo, t.bytes);
        if (!any) { safe_lo = lo; safe_hi = hi; return; }
        attempt("copy", [&] { flush(p, n); });
        if (write) touched(p, n);
    }
    void sync() override {
        attempt("copy", [&] {
            flush_all();
            wait();
        });
        clock++;
        submission++;
        if (submission % 64) return;
        // Forget what has not been used for a while, sooner when there is a lot of it.
        u64 total = 0;
        for (auto& [k, t] : textures) total += t.cost;
        u64 age = total > 384u << 20 ? 8 : 600;
        std::erase_if(textures, [&](auto& e) { return e.second.last + age < submission; });
        std::erase_if(targets, [&](auto& t) { return t->last + 600 < submission; });
        if (ring.size() > 8) ring.resize(8);
    }
    void counts() override { if (visible_used) attempt("count", [&] { wait(); }); }
};

void MetalAccel::run(const AccelDraw& d) {
    const RasterState& s = d.s;
    const u32* r = d.c.r3d;
    if (d.prims.empty()) return;
    if (ring_bytes > 256u << 20) wait();
    if (s.samples > 1) throw Decline{"multisampling"};
    if (s.logic) throw Decline{"logic operations"};
    if (s.fs && s.shade && s.fs->stores) throw Decline{"pixel shader writes to memory"};
    if (r[0x44f] >> 1 & 1) throw Decline{"rectangle filling"};
    bool tri = d.prims[0].v[2] != ~0u, line = !tri && d.prims[0].v[1] != ~0u;
    if (tri && (r[0x36b] != 0x1b02 || r[0x36c] != 0x1b02)) throw Decline{"wireframe"};
    auto word = [&](u32 vertex, u32 w) { return d.verts[size_t(vertex) * d.stride + w]; };
    u32 view = 0, layer = 0;
    if (d.picks_layer) {
        view = std::min(word(d.prims[0].prov, kView), 15u); layer = word(d.prims[0].prov, kLayer) & 0xffff;
        for (auto& p : d.prims) if (std::min(word(p.prov, kView), 15u) != view || (word(p.prov, kLayer) & 0xffff) != layer) throw Decline{"several layers in one draw"};
    }
    if (line) for (auto& p : d.prims) for (int i = 0; i < 2; i++) if (!(std::bit_cast<float>(word(p.v[i], 3)) > 1e-6f)) throw Decline{"line behind the viewer"};

    // ---- What is drawn to ----
    Pass p;
    MslKey key;
    bool any = false, blending = false;
    for (u32 i = 0; i < s.targets; i++) {
        if (!s.color[i].base) continue;
        Target& t = target(s.color[i], false);
        u32 l = layer < s.color[i].layers ? layer : 0;
        for (u32 k = 0; k < i; k++) if (p.color[k].t == &t && p.color[k].layer == l) throw Decline{"one target bound twice"};
        p.color[i] = {&t, l};
        any = true;
        bool has = false;
        for (int c = 0; c < 4; c++) has |= s.out_reg[i][c] >= 0;
        if (s.write_mask[i] && s.shade && has) key.target[i] = t.f.kind;
        if (key.target[i] && s.blend[i].on && t.f.kind == 1) { blending = true; if (!t.f.blends) throw Decline{"blending into 32-bit floats"}; }
    }
    if (blending) for (int k = 0; k < 2; k++) for (u32 f : {s.blend[0].src[k], s.blend[0].dst[k]}) key.dual |= f >= 16 && f <= 19;
    if (key.dual) {
        for (u32 i = 1; i < s.targets; i++) if (s.write_mask[i] && s.color[i].base) throw Decline{"dual source blending with several targets"};
        key.target[1] = 1;
    }
    if (s.depth.base && s.depth.width >= u32(d.area.x1) && s.depth.height >= u32(d.area.y1)) {
        if (s.depth_kind || depth_format(s.depth.format).pf != MTLPixelFormatInvalid) { p.depth = {&target(s.depth, true), layer < s.depth.layers ? layer : 0}; any = true; }
    } else if (s.depth_kind) throw Decline{"depth buffer size"};
    if (!any) throw Decline{"nothing to draw to"};
    if (s.stest && !p.depth.t->has_stencil) throw Decline{"stencil test without stencil"};

    // ---- Area, viewport and depth range ----
    Area a = d.area;
    auto clip = [&](float x0, float y0, float x1, float y1) {
        a.x0 = std::max(a.x0, s32(std::clamp(x0, 0.0f, 1e6f))); a.y0 = std::max(a.y0, s32(std::clamp(y0, 0.0f, 1e6f)));
        a.x1 = std::min(a.x1, s32(std::clamp(x1, 0.0f, 1e6f))); a.y1 = std::min(a.y1, s32(std::clamp(y1, 0.0f, 1e6f)));
    };
    const u32* sc = &r[0x380 + view * 4];
    if (sc[0] & 1) clip(float(sc[1] & 0xffff), float(sc[2] & 0xffff), float(sc[1] >> 16), float(sc[2] >> 16));
    bool transform = r[0x64b] & 1, zero_one = r[0x35f] & 1;
    MslUniforms u{};
    for (u32 i = 0; i < 6; i++) u.viewport[i] = d.c.f3d(0x280 + view * 8 + i);
    double zn = 0, zf = 1;
    if (transform) {
        float hx = std::fabs(u.viewport[0]), hy = std::fabs(u.viewport[1]);
        clip(u.viewport[3] - hx, u.viewport[4] - hy, std::ceil(u.viewport[3] + hx), std::ceil(u.viewport[4] + hy));
        zf = double(u.viewport[5]) + u.viewport[2];
        zn = zero_one ? double(u.viewport[5]) : double(u.viewport[5]) - u.viewport[2];
        auto fits = [](double z) { return z >= -1e-6 && z <= 1 + 1e-6; };
        if (!fits(zn) || !fits(zf)) {
            if (s.depth_kind || (s.fs && s.fs->input_index[30] >= 0)) throw Decline{"depth range beyond 0 to 1"};
            zn = 0; zf = 1;
        }
        zn = std::clamp(zn, 0.0, 1.0); zf = std::clamp(zf, 0.0, 1.0);
    }
    if (a.x0 >= a.x1 || a.y0 >= a.y1) return;
    u32 w = 1u << 30, h = 1u << 30;
    for (auto& c : p.color) if (c.t) { w = std::min(w, c.t->s.width); h = std::min(h, c.t->s.height); }
    if (p.depth.t) { w = std::min(w, p.depth.t->s.width); h = std::min(h, p.depth.t->s.height); }
    u.scale[0] = 2.0f / float(w); u.offset[0] = -1; u.scale[1] = -2.0f / float(h); u.offset[1] = 1;
    u32 gc = r[0x64f] >> 11 & 7;
    bool zclip = gc == 3 || gc == 5 || (gc == 0 && !(r[0x64f] & 8));
    if (tri && (r[0x372] & 1) && zf != zn) {
        float unit = s.depth_kind == 0x13 ? 1 / 65535.0f : s.depth_kind == 0x0a || s.depth_kind == 0x19 ? 0x1p-24f : 1 / 16777215.0f;
        u.z_add = float(double(unit * d.c.f3d(0x56f)) / (zf - zn));
    }
    u.line = std::max(d.c.f3d(0x4ed), 1.0f);
    u.point = r[0x644] & 1 ? -1.0f : d.c.f3d(0x546);
    u.alpha_ref = s.alpha_ref;
    u.y_direction = d.env.y_direction;
    u.stride = d.stride;
    u.flags = u32(!transform) | u32(zero_one) << 1 | u32(!(r[0x581] & 4)) << 2 | (r[0x544] & 255) << 8;
    u.layer = layer; u.view = view;
    key.clip = r[0x544] & 255;
    key.shape = tri ? 0 : line ? 1 : 2;
    if (s.alpha_test && s.shade) key.alpha_func = u8(s.alpha_func & 7);

    // ---- Shader and its resources ----
    const Program* fs = s.shade ? s.fs : nullptr;
    if (fs && (fs->writes_depth && !p.depth.t)) throw Decline{"shader depth without a depth buffer"};
    Function* f = &function(s, fs, key);
    if (!f->m.ok) throw Decline{reason(f->m.problem)};
    id<MTLTexture> tex[31];
    id<MTLSamplerState> smp[16];
    size_t nt = f->m.textures.size();
    if (nt) {
        key.tex.assign(nt, 0);
        bool special = false;
        for (size_t i = 0; i < nt; i++) {
            const MslTexture& q = f->m.textures[i];
            u32 handle = 0;
            const CbView& cb = d.env.cb[std::min(d.env.tex_cb, 17u)];
            if (q.slot * 4u + 4 <= cb.size) std::memcpy(&handle, cb.p + q.slot * 4u, 4);
            const Texture& t = d.env.textures->texture(handle);
            const Sampler& sm = d.env.textures->sampler(handle);
            u.tex[i][0] = u.tex[i][1] = u.tex[i][2] = 1;
            if (t.ok) {
                const Texture::Level& l = t.levels[t.base_level];
                u.size[i][0] = std::max(t.width >> t.base_level, 1u); u.size[i][1] = std::max(t.height >> t.base_level, 1u);
                u.size[i][2] = t.type == Texture::T3D ? l.d : t.type == Texture::ACube ? t.layers / 6 : t.layers;
                u.size[i][3] = t.max_level - t.base_level + 1;
                if (t.integer) key.tex[i] |= kTexInteger;
                if (!t.normalized) { key.tex[i] |= kTexUnnormalized; u.tex[i][0] = 1 / float(l.w); u.tex[i][1] = 1 / float(l.h); }
                if (q.sampled && sm.bias != 0) { key.tex[i] |= kTexBias; u.tex[i][3] = sm.bias; }
                if (q.offset_levels && t.max_level != t.base_level && sm.mip >= 2) throw Decline{"texel offsets between mipmaps"};
            }
            special |= key.tex[i] != 0;
            tex[i] = texture(t, q, q.sampled && (sm.mag == 2 || sm.min == 2), p);
            smp[i < 16 ? i : 15] = q.sampled ? sampler(sm, t, q.compare) : nil;
        }
        if (special) {
            f = &function(s, fs, key);
            if (!f->m.ok) throw Decline{reason(f->m.problem)};
        }
    }

    // ---- Pipeline ----
    MTLRenderPipelineDescriptor* q = [MTLRenderPipelineDescriptor new];
    std::string pk;
    append(pk, f->id);
    describe(p, q, pk);
    q.vertexFunction = f->vs;
    q.fragmentFunction = fs ? f->fs : nil;
    for (u32 i = 0; i < 8; i++) {
        if (!p.color[i].t) continue;
        MTLRenderPipelineColorAttachmentDescriptor* c = q.colorAttachments[i];
        u32 m = key.target[i] ? s.write_mask[i] & (p.color[i].t->s.cf.kind > 2 ? 7u : 15u) : 0;
        c.writeMask = write_mask(m);
        append(pk, m);
        const BlendState& b = s.blend[i];
        bool on = b.on && key.target[i] && p.color[i].t->f.kind == 1;
        append(pk, on);
        if (!on) continue;
        c.blendingEnabled = YES;
        c.rgbBlendOperation = equation(b.eq[0]); c.alphaBlendOperation = equation(b.eq[1]);
        c.sourceRGBBlendFactor = factor(b.src[0], false); c.destinationRGBBlendFactor = factor(b.dst[0], false);
        c.sourceAlphaBlendFactor = factor(b.src[1], true); c.destinationAlphaBlendFactor = factor(b.dst[1], true);
        append(pk, b.eq); append(pk, b.src); append(pk, b.dst);
    }
    id<MTLRenderPipelineState> pso = pipeline(q, pk);

    // ---- Draw ----
    for (auto& c : p.color) if (c.t) ready(*c.t, c.layer);
    if (p.depth.t) ready(*p.depth.t, p.depth.layer);
    bool count = r[0x545] & 1;
    if (count && visible_used == kCounts) wait();
    begin(p);
    [enc setRenderPipelineState:pso];
    [enc setViewport:MTLViewport{0, 0, double(w), double(h), zn, zf}];
    [enc setScissorRect:MTLScissorRect{NSUInteger(a.x0), NSUInteger(a.y0), NSUInteger(a.x1 - a.x0), NSUInteger(a.y1 - a.y0)}];
    bool ccw = r[0x647] != 0x900;
    if (r[0x4eb] >> 4 & 1) ccw = !ccw;
    [enc setFrontFacingWinding:ccw ? MTLWindingCounterClockwise : MTLWindingClockwise];
    bool cull = tri && (r[0x646] & 1);
    if (cull && r[0x648] == 0x408) return;
    [enc setCullMode:!cull ? MTLCullModeNone : r[0x648] == 0x404 ? MTLCullModeFront : MTLCullModeBack];
    [enc setDepthClipMode:zclip && transform ? MTLDepthClipModeClip : MTLDepthClipModeClamp];
    if (tri && (r[0x372] & 1)) [enc setDepthBias:0 slopeScale:d.c.f3d(0x55b) clamp:d.c.f3d(0x61f)]; else [enc setDepthBias:0 slopeScale:0 clamp:0];
    [enc setDepthStencilState:depth_state(s.ztest, s.zfunc, s.zwrite, s.stest, s.side[0], tri ? s.side[1] : s.side[0])];
    if (s.stest) [enc setStencilFrontReferenceValue:s.side[0].ref backReferenceValue:tri ? s.side[1].ref : s.side[0].ref];
    if (blending) [enc setBlendColorRed:s.blend_color[0] green:s.blend_color[1] blue:s.blend_color[2] alpha:s.blend_color[3]];
    if (count) { [enc setVisibilityResultMode:MTLVisibilityResultModeCounting offset:visible_used * 8]; visible_used++; visible_owner.push_back(&d.c); }
    else [enc setVisibilityResultMode:MTLVisibilityResultModeDisabled offset:0];
    for (u32 i = 0; i < 18; i++) {
        if (!f->m.cb_bytes[i] && !f->m.cb_dynamic[i]) continue;
        const CbView& cb = d.env.cb[i];
        u32 need = std::max(f->m.cb_bytes[i], f->m.cb_dynamic[i] ? cb.size + 16 : 4), have = std::min(need, cb.size);
        Place at = scratch(need);
        if (have) std::memcpy(at.p, cb.p, have);
        std::memset(at.p + have, 0, need - have);
        u.cb_size[i] = cb.size & ~3u;
        [enc setFragmentBuffer:at.buf offset:at.at atIndex:i + 1];
    }
    Place v = scratch(d.verts.data(), d.verts.size() * 4), pr = scratch(d.prims.data(), d.prims.size() * sizeof(PrimIndex)), un = scratch(&u, sizeof u);
    [enc setVertexBuffer:v.buf offset:v.at atIndex:0];
    [enc setVertexBuffer:pr.buf offset:pr.at atIndex:1];
    [enc setVertexBuffer:un.buf offset:un.at atIndex:2];
    [enc setFragmentBuffer:un.buf offset:un.at atIndex:0];
    for (size_t i = 0; i < nt; i++) { [enc setFragmentTexture:tex[i] atIndex:i]; if (f->m.textures[i].sampled) [enc setFragmentSamplerState:smp[i] atIndex:i]; }
    [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:d.prims.size() * (tri ? 3 : 6)];
    // Marking a target as written can write back another view of the same memory, which ends the pass; the draw is already in it.
    std::vector<Attachment> written;
    for (u32 i = 0; i < 8; i++) if (p.color[i].t && key.target[i] && s.write_mask[i]) written.push_back(p.color[i]);
    if (p.depth.t && ((s.ztest && s.zwrite) || s.stest)) written.push_back(p.depth);
    for (auto& x : written) wrote(*x.t, x.layer);
}
} // namespace

std::unique_ptr<Accel> make_accel(System& sys) {
    @autoreleasepool {
        if (!chip().dev) return nullptr;
        sys.log_once(std::string("graphics chip: ") + chip().dev.name.UTF8String);
        return std::make_unique<MetalAccel>(sys);
    }
}
} // namespace gpu
