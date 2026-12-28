// Compares translated pixel shaders with the interpreter while a program draws. The generated Metal source is compiled
// as C++ against tests/metal_shim. The pixels of a 2x2 block run as four coroutines, so that derivatives work.
#include "msl.h"
#include "render_state.h"
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#include <fstream>
#include <map>
#include <mutex>
#include <sstream>
#include <ucontext.h>
#include <unistd.h>
#include "metal_shim/metal_stdlib"
#undef thread
#undef constant
#undef device
using namespace gpu;

namespace {
struct Shader { MslProgram m; MslKey key; void (*run)(Context&) = nullptr; u64 serial = 0; std::atomic<u64> pixels{0}, wrong{0}, groups{0}; std::string example; };
std::mutex lock;
std::map<std::string, std::unique_ptr<Shader>> shaders;

u32 constant_word(const Env& e, u32 cb, u32 off) { u32 v = 0; if (off + 4 <= e.cb[cb].size) std::memcpy(&v, e.cb[cb].p + off, 4); return v; }

std::string adapter(const Program& p, const Shader& s) {
    std::ostringstream o;
    o << "thread_local Context* now;\nextern \"C\" void run(Context& c) {\n    now = &c;\n    FIn in{};\n";
    u32 count[4] = {};
    for (size_t i = 0; i < p.inputs.size(); i++) {
        u32 sl = p.inputs[i].slot;
        if (sl == 24) o << "    in.prim = c.in[" << i << "];\n";
        if (sl == 184 || sl == 185) o << "    in.sprite." << (sl == 184 ? 'x' : 'y') << " = as_type<float>(c.in[" << i << "]);\n";
        if (msl_builtin_input(sl)) continue;
        u32 m = std::max<u32>(p.inputs[i].mode, 1), n = count[m]++;
        o << "    in." << "?fpl"[m] << n / 4 << '.' << "xyzw"[n % 4] << " = as_type<" << (m == 1 ? "uint" : "float") << ">(c.in[" << i << "]);\n";
    }
    bool any = false;
    for (u8 t : s.key.target) any |= t != 0;
    o << (any ? "    FOut o = " : "    ") << "fmain(in, float4(c.pos[0], c.pos[1], c.pos[2], c.pos[3]), c.front, *static_cast<const U*>(c.uniforms)";
    for (int i = 0; i < 18; i++) if (s.m.cb_bytes[i] || s.m.cb_dynamic[i]) o << ", c.cb[" << i << "]";
    for (size_t i = 0; i < s.m.textures.size(); i++) { o << ", {c.tex[" << i << "]}"; if (s.m.textures[i].sampled) o << ", sampler()"; }
    o << ");\n";
    for (int t = 0; t < 8; t++) if (s.key.target[t]) o << "    std::memcpy(c.out[" << t << "], &o.c" << t << ", 16);\n";
    o << "}\n";
    return o.str();
}
Shader& shader(const RasterState& s, const Env& e, const std::vector<u8>* flags) {
    std::string id = std::to_string(s.fs->serial);
    MslKey key;
    for (u32 t = 0; t < 8; t++) if (s.out_reg[t][0] >= 0 || s.out_reg[t][1] >= 0 || s.out_reg[t][2] >= 0 || s.out_reg[t][3] >= 0) key.target[t] = 1;
    if (flags) { key.tex = *flags; for (u8 f : *flags) id += char('a' + f); }
    else id += '?';
    auto& q = shaders[id];
    if (q) return *q;
    q = std::make_unique<Shader>();
    q->key = key;
    q->serial = s.fs->serial;
    q->m = translate_fragment(s.fs, s.out_reg, -1, -1, key);
    if (!q->m.ok || !flags) return *q;
    (void)e;
    const char* dir = std::getenv("SHADER_DIR");
    std::string base = std::string(dir ? dir : "/tmp") + "/shader_" + std::to_string(getpid()) + "_" + id, text = q->m.source;
    size_t a = text.find("vertex VOut vmain"), b = text.find("struct FOut", a);
    if (b == std::string::npos) b = text.find("fragment ", a);
    std::ofstream(base + ".cpp") << "#include <type_traits>\n" << text.substr(0, a) << text.substr(b) << adapter(*s.fs, *q);
    if (dir) std::ofstream(base + ".metal") << text;
    std::string cmd = std::string(SHIM_COMPILER) + " -std=c++20 -O1 -shared -fPIC -w -ffp-contract=off -I" METAL_SHIM " -o " + base + ".so " + base + ".cpp";
    if (std::system(cmd.c_str())) { q->m.ok = false; q->m.problem = "DOES NOT COMPILE"; }
    else if (void* h = dlopen((base + ".so").c_str(), RTLD_NOW)) q->run = reinterpret_cast<void (*)(Context&)>(dlsym(h, "run"));
    if (!dir) { unlink((base + ".cpp").c_str()); unlink((base + ".so").c_str()); }
    return *q;
}

// ---- Four pixels at a time ----
struct Block {
    ucontext_t main, lane[4];
    std::vector<char> stack[4];
    Context c[4];
    bool done[4];
    u32 shared[2][4], turn[4], at = 0;
    const Env* env;
    void (*run)(Context&);
};
thread_local Block block;
void next_lane() {
    Block& b = block;
    u32 from = b.at;
    for (u32 k = 1; k <= 4; k++) { u32 n = (from + k) & 3; if (!b.done[n]) { b.at = n; if (n != from) swapcontext(&b.lane[from], &b.lane[n]); return; } }
    setcontext(&b.main);
}
void exchange(Context& c, uint v, uint (&all)[4]) {
    Block& b = block;
    u32 t = b.turn[c.lane]++ & 1;
    b.shared[t][c.lane] = v;
    next_lane();
    std::memcpy(all, b.shared[t], 16);
}
void sample_texture(Context& c, const Request& r, uint* out) {
    const Env& e = *block.env;
    u32 h = u32(reinterpret_cast<uintptr_t>(r.texture));
    const Texture& t = e.textures->texture(h);
    const Sampler& s = e.textures->sampler(h);
    f4 v{};
    if (r.kind == 6) v = fetch(t, r.texel[0], r.texel[1], r.texel[2], u32(r.layer), r.lod);
    else {
        SampleArgs a;
        float q[3] = {r.c[0], r.c[1], r.c[2]};
        if (!t.normalized && t.ok) { q[0] *= float(t.levels[0].w); q[1] *= float(t.levels[0].h); }
        a.x = q[0]; a.y = q[1]; a.z = q[2]; a.layer = u32(r.layer); a.compare = r.compare; a.dref = r.ref;
        float lod = 0;
        if (r.kind == 0 || r.kind == 2 || r.kind == 7) {
            float k[3][4];
            for (int i = 0; i < 3; i++) { u32 all[4]; exchange(c, std::bit_cast<u32>(q[i]), all); for (int j = 0; j < 4; j++) k[i][j] = std::bit_cast<float>(all[j]); }
            if (t.ok) lod = implicit_lod(t, k, r.dims, r.cube);
        }
        if (r.kind == 5) v = gather(t, s, a, u32(r.comp));
        else if (r.kind == 7) v = f4{std::min(std::max(lod, 0.0f), float(t.max_level)), lod, 0, 0};
        else {
            a.lod = r.kind == 0 || r.kind == 2 ? lod : r.kind == 3 ? r.value : 0;
            if (r.kind == 2) a.lod += r.value;
            if (r.kind == 4 && t.ok) { float dx[3] = {r.dx[0], r.dx[1]}, dy[3] = {r.dy[0], r.dy[1]}; a.lod = lambda(t, dx, dy, r.dims); }
            v = sample(t, s, a);
        }
    }
    std::memcpy(out, &v, 16);
}
void enter() { Block& b = block; b.run(b.c[b.at]); b.done[b.at] = true; next_lane(); }

bool same(u32 a, u32 b) {
    if (a == b) return true;
    float x = std::bit_cast<float>(a), y = std::bit_cast<float>(b);
    if (x != x || y != y) return x != x && y != y;
    return std::fabs(x - y) <= 2e-3f * std::max(1.0f, std::fabs(x));
}
void check(const RasterState& s, const Exec& e) {
    const Env& env = *s.env;
    Shader* sh;
    std::vector<u32> handles;
    MslUniforms u{};
    {
        std::lock_guard l(lock);
        Shader& first = shader(s, env, nullptr);
        if (!first.m.ok) return;
        std::vector<u8> flags;
        for (size_t i = 0; i < first.m.textures.size(); i++) {
            u32 h = constant_word(env, env.tex_cb, first.m.textures[i].slot * 4u);
            const Texture& t = env.textures->texture(h);
            handles.push_back(h);
            u8 f = 0;
            u.tex[i][0] = u.tex[i][1] = u.tex[i][2] = 1;
            if (t.ok) {
                u32 b = t.base_level;
                u.size[i][0] = std::max(t.width >> b, 1u); u.size[i][1] = std::max(t.height >> b, 1u);
                u.size[i][2] = t.type == Texture::T3D ? std::max(t.depth >> b, 1u) : t.type == Texture::ACube ? t.layers / 6 : t.layers;
                u.size[i][3] = t.max_level - b + 1;
                if (t.integer) f |= kTexInteger;
                if (!t.normalized) { f |= kTexUnnormalized; u.tex[i][0] = 1 / float(t.levels[0].w); u.tex[i][1] = 1 / float(t.levels[0].h); }
                if ((u.tex[i][3] = env.textures->sampler(h).bias) != 0) f |= kTexBias;
            }
            flags.push_back(f);
        }
        sh = &shader(s, env, &flags);
    }
    if (!sh->run) return;
    u64 g = sh->groups++;
    if (g > 64 && g % 61) return;
    Block& b = block;
    b.env = &env; b.run = sh->run;
    static thread_local std::vector<u32> cbs[18];
    for (int i = 0; i < 18; i++) {
        if (!sh->m.cb_bytes[i] && !sh->m.cb_dynamic[i]) continue;
        cbs[i].assign(16400, 0);
        if (env.cb[i].size) std::memcpy(cbs[i].data(), env.cb[i].p, env.cb[i].size);
        u.cb_size[i] = env.cb[i].size;
    }
    u.y_direction = env.y_direction;
    const Program& p = *s.fs;
    for (int q = 0; q < kLanes / 4 && (e.used >> (4 * q) & 15); q++) {
        std::vector<u32> in[4];
        u32 layer = 0;
        for (u32 l = 0; l < 4; l++) {
            Context& c = b.c[l];
            c = {};
            in[l].resize(p.inputs.size() + 1);
            c.pos[0] = e.fx[q * 4 + int(l)]; c.pos[1] = e.fy[q * 4 + int(l)];
            for (size_t k = 0; k < p.inputs.size(); k++) {
                const float* pl = e.quad[q].planes + 3 * k;
                u32 sl = p.inputs[k].slot;
                float v = pl[0] + pl[1] * (c.pos[0] - e.quad[q].x0) + pl[2] * (c.pos[1] - e.quad[q].y0);
                if (p.inputs[k].mode == Program::Flat || sl == 24 || sl == 255) std::memcpy(&in[l][k], pl, 4); else in[l][k] = std::bit_cast<u32>(v);
                if (sl == 30) c.pos[2] = v;
                if (sl == 31) c.pos[3] = v;
                if (sl == 255) c.front = in[l][k];
                if (sl == 25) layer = in[l][k];
            }
            c.in = in[l].data();
            c.lane = l;
            c.helper = e.helper >> (q * 4 + int(l)) & 1;
            c.uniforms = &u;
            for (int i = 0; i < 18; i++) c.cb[i] = cbs[i].data();
            for (size_t i = 0; i < handles.size(); i++) c.tex[i] = reinterpret_cast<const void*>(uintptr_t(handles[i]));
            c.sample = sample_texture; c.exchange = exchange;
            b.done[l] = false; b.turn[l] = 0;
            if (b.stack[l].empty()) b.stack[l].resize(256 << 10);
            getcontext(&b.lane[l]);
            b.lane[l].uc_stack.ss_sp = b.stack[l].data(); b.lane[l].uc_stack.ss_size = b.stack[l].size();
            makecontext(&b.lane[l], enter, 0);
        }
        u.layer = layer;
        b.at = 0;
        swapcontext(&b.main, &b.lane[0]);
        for (u32 l = 0; l < 4; l++) {
            int i = q * 4 + int(l);
            if (e.helper >> i & 1) continue;
            bool gone = e.killed >> i & 1;
            sh->pixels++;
            bool bad = gone != b.c[l].discarded;
            u32 want = 0, got = 0; int where = -1;
            if (!gone && !bad) for (int t = 0; t < 8 && !bad; t++) for (int k = 0; k < 4 && !bad; k++) {
                if (s.out_reg[t][k] < 0) continue;
                want = e.r[s.out_reg[t][k]][i]; got = b.c[l].out[t][k];
                if (!same(want, got)) { bad = true; where = t * 4 + k; }
            }
            if (!bad) continue;
            if (!sh->wrong++) {
                std::lock_guard g2(lock);
                char m[200];
                std::snprintf(m, sizeof m, "pixel %g,%g %s output %d: %08x (%g), expected %08x (%g)", double(b.c[l].pos[0]), double(b.c[l].pos[1]), where < 0 ? "discard differs," : "", where,
                              got, double(std::bit_cast<float>(got)), want, double(std::bit_cast<float>(want)));
                sh->example = m;
            }
        }
    }
}
struct Install {
    Install() {
        check_shading = check;
        // Drawing depth alone needs no pixel shader; the interpreter is not involved.
        s8 none[8][4];
        std::memset(none, -1, sizeof none);
        for (u8 shape = 0; shape < 3; shape++) { MslKey k; k.shape = shape; if (!translate_fragment(nullptr, none, -1, -1, k).ok) std::printf("SHADERS depth only: not translated\n"); }
    }
    ~Install() {
        u64 good = 0, bad = 0, refused = 0, pixels = 0;
        for (auto& [id, s] : shaders) {
            if (id.back() == '?' && s->m.ok) continue;       // only used to list the textures
            if (!s->m.ok) { refused++; std::printf("SHADER %s not translated: %s\n", id.c_str(), s->m.problem.c_str()); continue; }
            pixels += s->pixels;
            if (s->wrong * 500 > s->pixels) { bad++; std::printf("SHADER %s differs in %llu of %llu pixels: %s\n", id.c_str(), (unsigned long long)s->wrong, (unsigned long long)s->pixels, s->example.c_str()); }
            else good++;
        }
        std::printf("SHADERS same=%llu different=%llu untranslated=%llu pixels=%llu\n", (unsigned long long)good, (unsigned long long)bad, (unsigned long long)refused, (unsigned long long)pixels);
    }
} install;
} // namespace
