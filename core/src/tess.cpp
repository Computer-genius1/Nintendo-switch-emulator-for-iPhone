#include "tess.h"
#include <algorithm>
#include <cmath>

namespace gpu {
namespace {
int segments(float level, u32 spacing) {
    level = std::min(level, spacing == 1 ? 63.0f : 64.0f);
    if (spacing == 1) { int n = int(std::ceil(std::max(level, 1.0f))); return n | 1; }
    if (spacing == 2) { int n = int(std::ceil(std::max(level, 2.0f))); return (n + 1) & ~1; }
    return int(std::ceil(std::max(level, 1.0f)));
}
/// Positions of the n + 1 points along an edge. Fractional spacing has two shorter segments, next to the ends.
std::vector<float> positions(int n, float level, u32 spacing) {
    std::vector<float> p(size_t(n) + 1);
    float f = std::clamp(level, 1.0f, float(n));
    if (spacing == 0 || n < 3 || f >= float(n)) { for (int i = 0; i <= n; i++) p[size_t(i)] = float(i) / float(n); return p; }
    float whole = 1 / f, part = (1 - float(n - 2) * whole) / 2;
    if (part < 0) { part = 0; whole = 1 / float(n - 2); }
    for (int i = 1; i < n; i++) p[size_t(i)] = part + float(i - 1) * whole;
    p[size_t(n)] = 1;
    return p;
}
struct Builder {
    TessOutput& o;
    bool cw;
    u32 point(float u, float v) { o.uv.push_back(u); o.uv.push_back(v); return u32(o.uv.size() / 2 - 1); }
    void tri(u32 a, u32 b, u32 c) {
        if (a == b || b == c || a == c) return;
        if (cw) std::swap(b, c);
        o.index.insert(o.index.end(), {a, b, c});
    }
    /// Fills the band between two lines of points; `a` lies to the right of `b` when walking along them.
    void stitch(const std::vector<u32>& a, const std::vector<u32>& b) {
        size_t i = 0, j = 0, n = a.size() - 1, m = b.size() - 1;
        while (i < n || j < m) {
            // Advance on whichever side is further behind.
            bool on_a = j == m || (i < n && (2 * i + 1) * m <= (2 * j + 1) * n);
            if (on_a) { tri(a[i], a[i + 1], b[j]); i++; } else { tri(a[i], b[j + 1], b[j]); j++; }
        }
    }
};
void triangles(Builder& b, u32 spacing, const float outer[4], const float inner[2]) {
    int m[3] = {segments(outer[0], spacing), segments(outer[1], spacing), segments(outer[2], spacing)}, n = segments(inner[0], spacing);
    float level = inner[0];
    // Edge i is where coordinate i is zero; edges run counter-clockwise: 0 from v to w, 1 from w to u, 2 from u to v.
    static const float corner[3][2] = {{1, 0}, {0, 1}, {0, 0}};
    if (n == 1 && (m[0] > 1 || m[1] > 1 || m[2] > 1)) { n = spacing == 1 ? 3 : 2; level = 1.001f; }
    u32 c[3];
    for (int i = 0; i < 3; i++) c[i] = b.point(corner[i][0], corner[i][1]);
    std::vector<u32> outside[3];
    for (int e = 0; e < 3; e++) {
        int from = (e + 1) % 3, to = (e + 2) % 3;
        auto p = positions(m[e], outer[e], spacing);
        outside[e].push_back(c[from]);
        for (int i = 1; i < m[e]; i++) { float t = p[size_t(i)]; outside[e].push_back(b.point(corner[from][0] * (1 - t) + corner[to][0] * t, corner[from][1] * (1 - t) + corner[to][1] * t)); }
        outside[e].push_back(c[to]);
    }
    if (n == 1) { b.tri(c[0], c[1], c[2]); return; }
    auto pos = positions(n, level, spacing);
    for (int k = 1; n - 2 * k >= 0; k++) {
        int left = n - 2 * k;
        std::vector<u32> ring[3];
        float d = pos[size_t(k)];
        if (left == 0) { u32 mid = b.point(1 / 3.0f, 1 / 3.0f); for (auto& r : ring) r = {mid}; }
        else {
            float q[3][2];
            for (int i = 0; i < 3; i++) for (int j = 0; j < 2; j++) q[i][j] = i == j ? 1 - d * 4 / 3 : d * 2 / 3;
            u32 rc[3];
            for (int i = 0; i < 3; i++) rc[i] = b.point(q[i][0], q[i][1]);
            for (int e = 0; e < 3; e++) {
                int from = (e + 1) % 3, to = (e + 2) % 3;
                ring[e].push_back(rc[from]);
                for (int i = 1; i < left; i++) {
                    float t = (pos[size_t(k + i)] - d) / (pos[size_t(n - k)] - d);
                    ring[e].push_back(b.point(q[from][0] * (1 - t) + q[to][0] * t, q[from][1] * (1 - t) + q[to][1] * t));
                }
                ring[e].push_back(rc[to]);
            }
        }
        for (int e = 0; e < 3; e++) { b.stitch(outside[e], ring[e]); outside[e] = ring[e]; }
        if (left == 1) b.tri(ring[2][0], ring[0][0], ring[1][0]);
    }
}
void quads(Builder& b, u32 spacing, const float outer[4], const float inner[2]) {
    int o[4], n[2];
    float level[2] = {inner[0], inner[1]};
    bool plain = true;
    for (int i = 0; i < 4; i++) { o[i] = segments(outer[i], spacing); plain &= o[i] == 1; }
    for (int i = 0; i < 2; i++) { n[i] = segments(inner[i], spacing); plain &= n[i] == 1; }
    u32 c[4] = {b.point(0, 0), b.point(1, 0), b.point(1, 1), b.point(0, 1)};
    if (plain) { b.tri(c[0], c[1], c[2]); b.tri(c[0], c[2], c[3]); return; }
    for (int i = 0; i < 2; i++) if (n[i] == 1) { n[i] = spacing == 1 ? 3 : 2; level[i] = 1.001f; }
    auto pu = positions(n[0], level[0], spacing), pv = positions(n[1], level[1], spacing);
    int w = n[0] - 1, h = n[1] - 1;
    std::vector<u32> grid;
    for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) grid.push_back(b.point(pu[size_t(x) + 1], pv[size_t(y) + 1]));
    auto g = [&](int x, int y) { return grid[size_t(y * w + x)]; };
    for (int y = 0; y + 1 < h; y++) for (int x = 0; x + 1 < w; x++) { b.tri(g(x, y), g(x + 1, y), g(x + 1, y + 1)); b.tri(g(x, y), g(x + 1, y + 1), g(x, y + 1)); }
    // Sides counter-clockwise: bottom (v = 0), right, top, left.
    static const int level_of[4] = {1, 2, 3, 0};
    for (int s = 0; s < 4; s++) {
        int m = o[level_of[s]];
        auto p = positions(m, outer[level_of[s]], spacing);
        std::vector<u32> a{c[s]}, in;
        for (int i = 1; i < m; i++) {
            float t = p[size_t(i)];
            a.push_back(s == 0 ? b.point(t, 0) : s == 1 ? b.point(1, t) : s == 2 ? b.point(1 - t, 1) : b.point(0, 1 - t));
        }
        a.push_back(c[(s + 1) & 3]);
        if (s == 0) for (int x = 0; x < w; x++) in.push_back(g(x, 0));
        if (s == 1) for (int y = 0; y < h; y++) in.push_back(g(w - 1, y));
        if (s == 2) for (int x = w - 1; x >= 0; x--) in.push_back(g(x, h - 1));
        if (s == 3) for (int y = h - 1; y >= 0; y--) in.push_back(g(0, y));
        b.stitch(a, in);
    }
}
} // namespace

void tessellate(u32 domain, u32 spacing, bool points, bool connected, bool cw, const float outer[4], const float inner[2], TessOutput& out) {
    out.uv.clear();
    out.index.clear();
    int need = domain == 0 ? 2 : domain == 1 ? 3 : 4;
    for (int i = 0; i < need; i++) if (!(outer[i] > 0)) return;           // culled, also for NaN
    out.per_prim = points ? 1 : domain == 0 ? 2 : 3;
    Builder b{out, cw};
    if (domain == 0) {
        int lines = segments(outer[0], 0), n = segments(outer[1], spacing);
        auto p = positions(n, outer[1], spacing);
        for (int l = 0; l < lines; l++) for (int i = 0; i <= n; i++) {
            u32 k = b.point(p[size_t(i)], float(l) / float(lines));
            if (i && !points && connected) { out.index.push_back(k - 1); out.index.push_back(k); }
        }
        if (!connected) points = true;
    } else if (domain == 1) triangles(b, spacing, outer, inner);
    else quads(b, spacing, outer, inner);
    if (points) {
        out.per_prim = 1;
        out.index.resize(out.uv.size() / 2);
        for (size_t i = 0; i < out.index.size(); i++) out.index[i] = u32(i);
    }
}
} // namespace gpu
