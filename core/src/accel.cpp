#include "accel.h"
#include "system.h"

namespace gpu {
u64 hash_bytes(const u8* p, u64 n) {
    constexpr u64 k = 0x9e3779b97f4a7c15ull, block = 256 << 10;
    auto part = [](const u8* q, u64 len) {
        u64 h[4] = {len, k, k << 1, k << 2}, w[4];
        for (; len >= 32; q += 32, len -= 32) {
            std::memcpy(w, q, 32);
            for (int i = 0; i < 4; i++) { h[i] = (h[i] ^ w[i]) * k; h[i] ^= h[i] >> 29; }
        }
        if (len) { std::memset(w, 0, 32); std::memcpy(w, q, len); for (int i = 0; i < 4; i++) { h[i] = (h[i] ^ w[i]) * k; h[i] ^= h[i] >> 29; } }
        u64 r = 0;
        for (u64 x : h) { r = (r ^ x) * k; r ^= r >> 32; }
        return r;
    };
    if (n <= block) return part(p, n);
    std::vector<u64> parts((n + block - 1) / block);
    parallel_for(int(parts.size()), [&](int i, int) { u64 at = u64(i) * block; parts[size_t(i)] = part(p + at, std::min(block, n - at)); });
    return part(reinterpret_cast<const u8*>(parts.data()), parts.size() * 8);
}
#ifndef __APPLE__
std::unique_ptr<Accel> make_accel(System&) { return nullptr; }
#endif
} // namespace gpu
