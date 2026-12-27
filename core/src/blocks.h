#pragma once
#include "texture.h"

namespace gpu {
/// Decoders for compressed blocks. Texels come out row by row; colours are linear when `srgb` is set.
enum class Etc { Rgb, RgbPunch, Rgba, R11, Rg11 };
void etc2_block(const u8* p, Etc kind, bool srgb, bool is_signed, f4 out[16]);
void bc6h_block(const u8* p, bool is_signed, f4 out[16]);
void astc_block(const u8* p, u32 bw, u32 bh, bool srgb, f4* out);      // blocks of up to 12x12
extern const u16 bptc_partitions[64];                                  // two-subset shapes, one bit per texel
extern const u8 bptc_anchors[64];
float srgb_byte(u32 v);
} // namespace gpu
