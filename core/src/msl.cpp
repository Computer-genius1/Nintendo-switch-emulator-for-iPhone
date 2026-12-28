// Pixel shaders as Metal source. Each instruction becomes a statement on 32-bit registers, with the same results
// as the interpreter in shader.cpp. Whatever cannot be expressed is reported, and the draw is done in software.
#include "msl.h"
#include <algorithm>
#include <cstdarg>
#include <cstdio>
#include <map>
#include <set>
#include <stdexcept>
#include <string_view>

namespace gpu {
namespace {
const char* const prelude = R"(#include <metal_stdlib>
using namespace metal;
struct U {
    float scale[2], offset[2]; float viewport[6]; float z_add, line, point, alpha_ref, y_direction;
    uint stride, flags, layer, view; uint cb_size[18]; float tex[32][4]; uint size[32][4];
};
struct Prim { uint v[3]; uint prov; };
static inline float F(uint v) { return as_type<float>(v); }
static inline uint B(float v) { return as_type<uint>(v); }
static inline float sat(float v) { return v > 0.0f ? (v < 1.0f ? v : 1.0f) : 0.0f; }
static inline float fmin2(float a, float b) { return isnan(a) ? b : isnan(b) ? a : a < b ? a : b; }
static inline float fmax2(float a, float b) { return isnan(a) ? b : isnan(b) ? a : a > b ? a : b; }
static inline bool fcompare(uint c, float a, float b) {
    return ((c & 1u) && a < b) || ((c & 2u) && a == b) || ((c & 4u) && a > b) || ((c & 8u) && (isnan(a) || isnan(b)));
}
static inline bool ucompare(uint c, uint a, uint b) { return ((c & 1u) && a < b) || ((c & 2u) && a == b) || ((c & 4u) && a > b); }
static inline bool xcompare(uint c, uint a, uint b, bool cf, bool zf) {
    bool lt = a < b || (a == b && !cf), eq = a == b && zf;
    lt = lt && !eq;
    return ((c & 1u) && lt) || ((c & 2u) && eq) || ((c & 4u) && !(lt || eq));
}
static inline uint fswz(uint ops, uint lane, float a, float b) {
    uint o = ops >> (2u * lane) & 3u;
    return B(o == 0u ? a + b : o == 1u ? a - b : o == 2u ? b - a : b);
}
static inline uint carry(uint a, uint b, uint k) { return uint((ulong(a) + ulong(b) + ulong(k)) >> 32); }
static inline bool overflow(uint a, uint b, uint k) { long v = long(int(a)) + long(int(b)) + long(k); return v != long(int(v)); }
static inline uint addsat(uint a, uint b, uint k) { long v = long(int(a)) + long(int(b)) + long(k); return v > 2147483647L ? 0x7fffffffu : v < -2147483648L ? 0x80000000u : uint(v); }
static inline ulong mul64(uint a, uint b, bool sa, bool sb) { return (sa ? ulong(long(int(a))) : ulong(a)) * (sb ? ulong(long(int(b))) : ulong(b)); }
static inline uint mulhi2(uint a, uint b, bool sa, bool sb) { return uint(mul64(a, b, sa, sb) >> 32); }
static inline uint madhi(uint a, uint b, bool sa, bool sb, bool neg) { ulong p = mul64(a, b, sa, sb); return uint((neg ? 0ul - p : p) >> 32); }
static inline uint shl2(uint a, uint b) { return b > 31u ? 0u : a << (b & 31u); }
static inline uint shr2(uint a, uint b) { return b > 31u ? 0u : a >> (b & 31u); }
static inline uint funnel(uint lo, uint hi, uint s, uint f) {
    ulong v = ulong(hi) << 32 | ulong(lo);
    uint lim = (f & 16u) ? 64u : 32u;
    s = (f & 4u) ? s & (lim - 1u) : min(s, lim);
    if (f & 1u) return s >= 64u ? 0u : uint((v << s) >> 32);
    ulong r = (f & 8u) ? ulong(long(v) >> min(s, 63u)) : s >= 64u ? 0ul : v >> s;
    return (f & 2u) ? uint(r >> 32) : uint(r);
}
static inline uint flo(uint v, bool sgn, bool sh) {
    if (sgn && int(v) < 0) v = ~v;
    if (v == 0u) return ~0u;
    uint n = 31u - clz(v);
    return sh ? 31u - n : n;
}
static inline uint bfe(uint v, uint b, bool sgn) {
    uint p = b & 255u, n = b >> 8 & 255u;
    if (n == 0u) return 0u;
    if (p > 31u) return sgn ? uint(int(v) >> 31) : 0u;
    uint r = v >> p;
    if (n >= 32u - p) return sgn ? uint(int(v) >> p) : r;
    return sgn ? uint(int(r << (32u - n)) >> (32u - n)) : r & ((1u << n) - 1u);
}
static inline uint bfi(uint a, uint b, uint c) {
    uint p = b & 255u, n = min(b >> 8 & 255u, 32u);
    if (p > 31u || n == 0u) return c;
    uint k = (n == 32u ? ~0u : (1u << n) - 1u) << p;
    return ((a << p) & k) | (c & ~k);
}
static inline float half2float(uint v) { return float(as_type<half>(ushort(v))); }
static inline uint float2half(float v) { return uint(as_type<ushort>(half(v))); }
static inline uint to_unsigned(float v, float hi) { return !(v > 0.0f) ? 0u : v >= hi + (hi > 65535.0f ? 0.0f : 1.0f) ? (hi > 65535.0f ? ~0u : uint(hi)) : min(uint(v), hi > 65535.0f ? ~0u : uint(hi)); }
static inline uint to_signed(float v, float lo, float hi) {
    if (isnan(v)) return 0u;
    if (hi > 65535.0f) return v <= -2147483648.0f ? 0x80000000u : v >= 2147483648.0f ? 0x7fffffffu : uint(int(v));
    return uint(int(clamp(v, lo, hi)));
}
static inline uint extract(uint v, uint size, bool sgn, uint sel) {
    if (size == 0u) { v >>= 8u * sel; return sgn ? uint(int(v << 24) >> 24) : v & 255u; }
    if (size == 1u) { v >>= 8u * (sel & 2u); return sgn ? uint(int(v << 16) >> 16) : v & 65535u; }
    return v;
}
static inline float int2float(uint v, bool sgn, bool ab, bool neg) {
    bool m = sgn && int(v) < 0;
    float f = float(m ? 0u - v : v);
    return v != 0u && ((m && !ab) != neg) ? -f : f;
}
static inline uint int2int(uint v, bool sgn, bool ab, bool neg, uint bits, bool sd, bool st) {
    long x = sgn ? long(int(v)) : long(v);
    if (ab && x < 0L) x = -x;
    if (neg) x = -x;
    if (st) { long lo = sd ? -(1L << (bits - 1u)) : 0L, hi = sd ? (1L << (bits - 1u)) - 1L : (1L << bits) - 1L; x = x < lo ? lo : x > hi ? hi : x; }
    uint r = uint(x);
    if (bits < 32u && !st) r = sd ? uint(int(r << (32u - bits)) >> (32u - bits)) : r & ((1u << bits) - 1u);
    return r;
}
)";
struct Unsupported : std::runtime_error { using runtime_error::runtime_error; };
std::string str(const char* f, ...) __attribute__((format(printf, 1, 2)));
std::string str(const char* f, ...) {
    va_list a, b;
    va_start(a, f);
    va_copy(b, a);
    std::string s(size_t(std::vsnprintf(nullptr, 0, f, a)), 0);
    std::vsnprintf(s.data(), s.size() + 1, f, b);
    va_end(a); va_end(b);
    return s;
}
std::string hexu(u32 v) { return str(v < 10 ? "%uu" : "0x%xu", v); }
#define C(s) (s).c_str()

struct Writer {
    const Program& p;
    const MslKey& key;
    MslProgram& out;
    std::string s;
    std::set<u32> regs;
    std::map<u32, std::string> inputs;          // input index -> expression
    bool uses_local = false;

    void line(const std::string& t) { s += "    " + t + "\n"; }
    std::string R(u32 r) { if (r >= 255) return "0u"; regs.insert(r); return str("r%u", r); }
    static std::string P(u32 n, bool neg) { return n == 7 ? (neg ? "false" : "true") : str("%sp%u", neg ? "!" : "", n); }
    std::string cb(u32 n, u32 off) {
        if (n >= 18 || off >= 0x10000) return "0u";
        out.cb_bytes[n] = std::max(out.cb_bytes[n], off + 4);
        return str("c%u[%u]", n, off / 4);
    }
    /// A word of a constant buffer at a computed byte address.
    std::string cb_at(u32 n, const std::string& at) {
        if (n >= 18) return "0u";
        out.cb_dynamic[n] = true;
        return str("(%s < u.cb_size[%u] ? c%u[(%s) >> 2] : 0u)", C(at), n, n, C(at));
    }
    std::string operand(const Insn& in, Insn::Kind k, u32 reg) { return k == Insn::Reg ? R(reg) : k == Insn::Cbuf ? cb(in.cb, in.cbo) : hexu(in.imm); }
    std::string A(const Insn& in) { return R(in.a); }
    std::string Bb(const Insn& in) { return operand(in, in.bk, in.b); }
    std::string Cc(const Insn& in) { return operand(in, in.ck, in.c); }
    static std::string mod(std::string v, u32 a, u32 x) {
        if (a != ~0u) v = str("(%s & %s)", C(v), C(hexu(a)));
        if (x) v = str("(%s ^ %s)", C(v), C(hexu(x)));
        return v;
    }
    static std::string f(const std::string& v) { return "F(" + v + ")"; }
    std::string ma(const Insn& in) { return mod(A(in), in.and_a, in.xor_a); }
    std::string mb(const Insn& in) { return mod(Bb(in), in.and_b, in.xor_b); }
    void set(u32 d, const std::string& v) { if (d < 255) line(R(d) + " = " + v + ";"); }
    void setf(u32 d, const std::string& v, bool sat = false) { set(d, sat ? "B(sat(" + v + "))" : "B(" + v + ")"); }
    static std::string boolean(u32 op, const std::string& a, const std::string& b) { return "(" + a + (op == 0 ? " && " : op == 1 ? " || " : " != ") + b + ")"; }
    static std::string qualifier(const Insn& in) { return P(in.bits(0x27, 3), in.bits(0x2a, 1)); }
    void set_result(const Insn& in, const std::string& c, bool as_float) { set(in.d, c + (as_float ? " ? 0x3f800000u : 0u" : " ? ~0u : 0u")); }
    void set_preds(u32 a, u32 b, const std::string& va, const std::string& vb) {
        line("{ bool x = " + va + ", y = " + vb + ";" + (a != 7 ? str(" p%u = x;", a) : "") + (b != 7 ? str(" p%u = y;", b) : "") + " }");
    }
    void setp(const Insn& in, const std::string& c) {
        u32 op = in.bits(0x2d, 2);
        set_preds(in.bits(3, 3), in.bits(0, 3), boolean(op, "(" + c + ")", qualifier(in)), boolean(op, "!(" + c + ")", qualifier(in)));
    }
    std::string fcomp(const Insn& in, const std::string& a, const std::string& b) {
        u32 c = in.bits(0x30, 4);
        return c == 15 ? "true" : str("fcompare(%uu, %s, %s)", c, C(f(a)), C(f(b)));
    }
    std::string icomp(const Insn& in, const std::string& a, const std::string& b, bool ext) {
        u32 c = in.bits(0x31, 3), fl = in.bits(0x30, 1) ? 0x80000000u : 0;
        if (c == 7) return "true";
        if (c == 0) return "false";
        return str("%s(%uu, %s, %s%s)", ext ? "xcompare" : "ucompare", c, C(mod(a, ~0u, fl)), C(mod(b, ~0u, fl)), ext ? ", cf, zf" : "");
    }
    void result_flags(const std::string& r) { line("zf = " + r + " == 0u; sf = int(" + r + ") < 0;"); }

    void emit(const Insn& in, std::string_view op);
    void texture(const Insn& in);
    void query(const Insn& in);
    void interpolate(const Insn& in);
    u32 use(const TexOp& t, bool sampled);
    void body();
    std::string program(const s8 (*out_reg)[4], int depth_reg, int mask_reg);
};

u32 Writer::use(const TexOp& t, bool sampled) {
    MslTexture m;
    m.slot = t.slot; m.dims = t.dims == 1 ? 2 : t.dims; m.cube = t.cube; m.array = t.array; m.compare = t.compare;
    auto& v = out.textures;
    size_t i = size_t(std::find(v.begin(), v.end(), m) - v.begin());
    if (i == v.size()) v.push_back(m);
    if (i >= 31) throw Unsupported("too many textures");
    v[i].sampled |= sampled;
    return u32(i);
}
void Writer::texture(const Insn& in) {
    const TexOp& t = p.tex[in.f];
    if (t.bindless) throw Unsupported("textures chosen at run time");
    if (t.multisample) throw Unsupported("multisample textures");
    if (t.ptp) throw Unsupported("gather with separate offsets");
    u32 k = use(t, t.kind != TexOp::Fetch);
    u8 fl = k < key.tex.size() ? key.tex[k] : 0;
    bool whole = fl & kTexInteger, flat = !t.cube && t.dims < 3;
    std::string tex = str("t%u", k), smp = str("s%u", k), sz = str("u.size[%u]", k), sc = str("u.tex[%u]", k);
    std::string layer = t.array ? str("min(%s & 0xffffu, %s[2] - 1u)", C(R(t.layer)), C(sz)) : "", at = t.array ? ", " + layer : "";
    auto nibble = [&](const std::string& r, u32 lo, u32 bits) { return str("(int(%s << %u) >> %u)", C(r), 32 - lo - bits, 32 - bits); };
    std::string ox, oy, oz;
    if (t.has_offset) {
        std::string o = R(t.offset);
        if (t.kind == TexOp::Gather) { ox = nibble(o, 0, 6); oy = nibble(o, 8, 6); }
        else { ox = nibble(o, 0, 4); oy = nibble(o, 4, 4); oz = nibble(o, 8, 4); }
    } else if (t.layer_has_offset) { std::string o = R(t.layer); ox = nibble(o, 16, 4); oy = nibble(o, 20, 4); oz = nibble(o, 24, 4); }
    std::string value;
    const char* cast = whole ? "" : "as_type<uint4>";
    line("{");
    if (t.kind == TexOp::Fetch) {
        auto coord = [&](int i, const std::string& o) { return str("int(%s)%s", C(R(t.coord[i])), o.empty() ? "" : C(" + " + o)); };
        line(str("int x = %s, y = %s, z = %s; uint l = %s;", C(coord(0, ox)), t.dims > 1 ? C(coord(1, oy)) : "0", t.dims > 2 ? C(coord(2, oz)) : "0", t.lod != 255 ? C(R(t.lod)) : "0u"));
        line(str("bool in = l < %s[3] && uint(x) < max(%s[0] >> l, 1u) && uint(y) < max(%s[1] >> l, 1u)%s%s;", C(sz), C(sz), C(sz),
                 t.dims > 2 ? C(str(" && uint(z) < max(%s[2] >> l, 1u)", C(sz))) : "", t.array ? C(str(" && (%s & 0xffffu) < %s[2]", C(R(t.layer)), C(sz))) : ""));
        std::string read = t.dims > 2 ? str("%s.read(uint3(uint(x), uint(y), uint(z)), l)", C(tex)) : str("%s.read(uint2(uint(x), uint(y))%s, l)", C(tex), C(at));
        line(str("uint4 v = uint4(0u); if (in) v = %s(%s);", cast, C(read)));
    } else {
        std::string uv;
        auto coord = [&](int i, const std::string& o) {
            std::string c = f(R(t.coord[i]));
            if (fl & kTexUnnormalized) c += str(" * %s[%d]", C(sc), i);
            if (!o.empty()) c += str(" + float(%s) / float(%s[%d])", C(o), C(sz), i);
            return c;
        };
        if (t.cube || t.dims > 2) uv = str("float3(%s, %s, %s)", C(coord(0, t.cube ? "" : ox)), C(coord(1, t.cube ? "" : oy)), C(coord(2, t.cube ? "" : oz)));
        else if (t.dims == 1) uv = "float2(" + coord(0, ox) + ", 0.5f)";
        else uv = "float2(" + coord(0, ox) + ", " + coord(1, oy) + ")";
        std::string bias = fl & kTexBias ? str(" + %s[3]", C(sc)) : "";
        if (!ox.empty() && t.kind != TexOp::Gather && t.lod_mode != 1) out.textures[k].offset_levels = true;
        if (t.kind == TexOp::Gather) {
            static const char* const comps[] = {"x", "y", "z", "w"};
            if (t.compare) line(str("uint4 v = as_type<uint4>(%s.gather_compare(%s, %s%s, %s));", C(tex), C(smp), C(uv), C(at), C(f(R(t.dref)))));
            else line(str("uint4 v = %s(%s.gather(%s, %s%s%s, component::%s));", cast, C(tex), C(smp), C(uv), C(at), flat ? ", int2(0)" : "", comps[t.comp]));
        } else if (t.kind == TexOp::Lod) {
            line(str("float2 q = float2(%s.calculate_clamped_lod(%s, %s), %s.calculate_unclamped_lod(%s, %s));", C(tex), C(smp), C(uv), C(tex), C(smp), C(uv)));
            line(str("uint4 v = uint4(uint(int(clamp(q.x, 0.0f, float(%s[3] - 1u)) * 256.0f)), uint(int(clamp(q.y, -128.0f, 127.0f) * 256.0f)), 0u, 0u);", C(sz)));
        } else {
            std::string how;
            if (t.kind == TexOp::Grad) {
                auto d = [&](u32 i) { return f(R(std::min(t.grad + i, 255u))); };
                if (t.cube || t.dims > 2) throw Unsupported("explicit gradients of cube or 3D textures");
                if (t.compare) throw Unsupported("comparison with explicit gradients");
                std::string sx = fl & kTexUnnormalized ? str(" * %s[0]", C(sc)) : "", sy = fl & kTexUnnormalized ? str(" * %s[1]", C(sc)) : "";
                if (!bias.empty()) throw Unsupported("explicit gradients with a sampler bias");
                how = t.dims == 1 ? str(", gradient2d(float2(%s%s, 0.0f), float2(%s%s, 0.0f))", C(d(0)), C(sx), C(d(1)), C(sx))
                                  : str(", gradient2d(float2(%s%s, %s%s), float2(%s%s, %s%s))", C(d(0)), C(sx), C(d(2)), C(sy), C(d(1)), C(sx), C(d(3)), C(sy));
            } else if (t.lod_mode == 1) how = ", level(0.0f)";
            else if (t.lod_mode == 2) how = ", bias(" + f(R(t.lod)) + bias + ")";
            else if (t.lod_mode == 3) how = ", level(" + f(R(t.lod)) + bias + ")";
            else if (!bias.empty()) how = ", bias(0.0f" + bias + ")";
            if (t.compare) line(str("float q = %s.sample_compare(%s, %s%s, %s%s); uint4 v = uint4(B(q), B(q), B(q), 0x3f800000u);", C(tex), C(smp), C(uv), C(at), C(f(R(t.dref))), C(how)));
            else line(str("uint4 v = %s(%s.sample(%s, %s%s%s));", cast, C(tex), C(smp), C(uv), C(at), C(how)));
        }
    }
    for (int i = 0; i < t.n; i++) set(t.out_reg[i], str("v.%c", "xyzw"[t.out_comp[i]]));
    line("}");
}
void Writer::query(const Insn& in) {
    u32 type = in.bits(0x16, 6), mask = in.bits(0x1f, 4);
    if ((in.raw >> 48 & 0xfff8) == 0xdf50) throw Unsupported("textures chosen at run time");
    if (type != 1) throw Unsupported("texture query");
    TexOp t;
    t.slot = u16(in.bits(0x24, 13));
    // The shape does not matter; reuse one the program samples with.
    for (auto& o : p.tex) if (!o.bindless && o.slot == t.slot) { t = o; break; }
    u32 k = use(t, false);
    std::string sz = str("u.size[%u]", k), z = t.dims == 3 && !t.cube ? str("max(%s[2] >> l, 1u)", C(sz)) : str("%s[2]", C(sz));
    line(str("{ uint l = %s; bool in = l < %s[3];", C(R(in.a)), C(sz)));
    line(str("uint4 v = uint4(in ? max(%s[0] >> l, 1u) : 0u, in ? max(%s[1] >> l, 1u) : 0u, in ? %s : 0u, %s[3]);", C(sz), C(sz), C(z), C(sz)));
    for (u32 c = 0, r = 0; c < 4; c++) if (mask >> c & 1) set(std::min(in.d + r++, 255u), str("v.%c", "xyzw"[c]));
    line("}");
}
void Writer::interpolate(const Insn& in) {
    if (in.f & (1u << 11 | 1u << 12)) throw Unsupported("inputs read at computed places");
    u32 slot = in.f & 255;
    std::string v;                      // as a float expression, or raw bits when `raw`
    bool raw = false;
    if (slot == 28) v = "pos.x"; else if (slot == 29) v = "pos.y"; else if (slot == 30) v = "pos.z"; else if (slot == 31) v = "pos.w";
    else {
        int k = p.input_index[slot];
        if (k < 0) v = "0.0f";
        else { v = inputs.at(u32(k)); raw = p.inputs[size_t(k)].mode == Program::Flat || slot == 24 || slot == 255 || slot == 25 || slot == 26; }
    }
    bool mul = in.f & 512, sat = in.f & 1024;
    if (!mul && !sat) { set(in.d, raw ? v : "B(" + v + ")"); return; }
    if (raw) v = f(v);
    if (mul) v += " * " + f(R(in.b));
    setf(in.d, v, sat);
}
void Writer::emit(const Insn& in, std::string_view op) {
    u32 d = in.d;
    bool sat = in.f & 1, dnz = in.f & 2;
    auto is = [&](std::string_view n) { return op == n; };
    if (is("nop")) return;
    if (is("mov")) return set(d, Bb(in));
    if (is("fadd")) return setf(d, f(ma(in)) + " + " + f(mb(in)), sat);
    if (is("fmul")) {
        static const char* const scale[] = {"", " * 0.5f", " * 0.25f", " * 0.125f", " * 8.0f", " * 4.0f", " * 2.0f", ""};
        std::string x = f(mod(A(in), ~0u, in.xor_a)), y = f(Bb(in)), r = x + " * " + y + scale[in.f >> 4 & 7];
        if (dnz) r = str("(%s == 0.0f || %s == 0.0f ? 0.0f : %s)", C(x), C(y), C(r));
        return setf(d, r, sat);
    }
    if (is("ffma")) {
        std::string x = f(mod(A(in), ~0u, in.xor_a)), y = f(Bb(in)), z = f(mod(Cc(in), ~0u, in.xor_c)), r = "fma(" + x + ", " + y + ", " + z + ")";
        if (dnz) r = str("(%s == 0.0f || %s == 0.0f ? %s : %s)", C(x), C(y), C(z), C(r));
        return setf(d, r, sat);
    }
    if (is("fmnmx")) { std::string x = f(ma(in)), y = f(mb(in)); return setf(d, str("%s ? fmin2(%s, %s) : fmax2(%s, %s)", C(P(in.f & 7, in.f >> 3 & 1)), C(x), C(y), C(x), C(y))); }
    if (is("fset")) return set_result(in, boolean(in.bits(0x2d, 2), fcomp(in, ma(in), mb(in)), qualifier(in)), in.bits(0x34, 1));
    if (is("fsetp")) return setp(in, fcomp(in, ma(in), mb(in)));
    if (is("fcmp")) return set(d, fcomp(in, Cc(in), "0u") + " ? " + A(in) + " : " + Bb(in));
    if (is("mufu")) {
        std::string x = f(ma(in)), r;
        switch (in.bits(0x14, 4)) {
        case 0: r = "cos(" + x + ")"; break; case 1: r = "sin(" + x + ")"; break; case 2: r = "exp2(" + x + ")"; break; case 3: r = "log2(" + x + ")"; break;
        case 4: r = "1.0f / " + x; break; case 5: r = "1.0f / sqrt(" + x + ")"; break; case 8: r = "sqrt(" + x + ")"; break;
        default: throw Unsupported("double precision");
        }
        return setf(d, r, in.f & 1);
    }
    if (is("rro")) return set(d, mb(in));
    if (is("fswzadd")) return set(d, str("fswz(%s, lane, %s, %s)", C(hexu(in.bits(0x1c, 8))), C(f(A(in))), C(f(Bb(in)))));
    if (is("iadd")) {
        std::string a = mod(A(in), ~0u, in.xor_a), b = mod(Bb(in), ~0u, in.xor_b), k = in.f & 2 ? "(cf ? 1u : 0u)" : str("%uu", in.f >> 3 & 3);
        if (!(in.f & 7)) return set(d, a + " + " + b + (k == "0u" ? "" : " + " + k));
        line(str("{ uint x = %s, y = %s, k = %s, r = %s;", C(a), C(b), C(k), in.f & 4 ? "addsat(x, y, k)" : "x + y + k"));
        set(d, "r");
        if (in.f & 1) { line("cf = carry(x, y, k) != 0u; of = overflow(x, y, k);"); result_flags("r"); }
        return line("}");
    }
    if (is("iscadd")) {
        u32 k = in.f >> 3 & 3;
        line(str("{ uint r = %s + %s%s;", C(mod(str("(%s << %u)", C(A(in)), in.bits(0x27, 5)), ~0u, in.xor_a)), C(mod(Bb(in), ~0u, in.xor_b)), k ? C(str(" + %uu", k)) : ""));
        set(d, "r");
        if (in.f & 1) result_flags("r");
        return line("}");
    }
    if (is("imul")) return set(d, in.f & 1 ? str("mulhi2(%s, %s, %s, %s)", C(A(in)), C(Bb(in)), in.f & 2 ? "true" : "false", in.f & 4 ? "true" : "false") : A(in) + " * " + Bb(in));
    if (is("imad")) {
        std::string m = in.f & 1 ? str("madhi(%s, %s, %s, %s, %s)", C(A(in)), C(Bb(in)), in.f & 2 ? "true" : "false", in.f & 4 ? "true" : "false", in.f & 8 ? "true" : "false")
                                 : str("%s(%s * %s)", in.f & 8 ? "0u - " : "", C(A(in)), C(Bb(in)));
        return set(d, m + (in.f & 16 ? " - " : " + ") + Cc(in));
    }
    if (is("xmad")) {
        u32 fl = in.f, mode = fl & 7;
        std::string b = Bb(in);
        auto part = [&](const std::string& v, bool hi, bool sgn) { return sgn ? str("uint(int(%s%s) >> 16)", C(v), hi ? "" : " << 16") : hi ? "(" + v + " >> 16)" : "(" + v + " & 0xffffu)"; };
        line(str("{ uint b = %s, x = %s, y = %s, z = %s;", C(b), C(part(A(in), fl & 128, fl & 32)), C(part("b", fl & 256, fl & 64)), C(Cc(in))));
        const char* q = mode == 1 ? "z & 0xffffu" : mode == 2 ? "z >> 16" : mode == 4 ? "z + (b << 16)" : mode == 3 ? "z + ((x >> 31) ? 0xffff0000u : 0u) + ((y >> 31) ? 0xffff0000u : 0u)" : "z";
        line(str("uint m = x * y%s, q = %s, k = %s, r = m + q + k;", fl & 8 ? " << 16" : "", q, fl & 512 ? "(cf ? 1u : 0u)" : "0u"));
        if (fl & 1024) line("cf = carry(m, q, k) != 0u;");
        if (fl & 16) line("r = (r & 0xffffu) | b << 16;");
        set(d, "r");
        if (fl & 1024) result_flags("r");
        return line("}");
    }
    if (is("imnmx")) {
        const char* c = in.bits(0x30, 1) ? "int" : "uint";
        return set(d, str("uint(%s ? min(%s(%s), %s(%s)) : max(%s(%s), %s(%s)))", C(qualifier(in)), c, C(A(in)), c, C(Bb(in)), c, C(A(in)), c, C(Bb(in))));
    }
    if (is("iset")) return set_result(in, boolean(in.bits(0x2d, 2), icomp(in, A(in), Bb(in), in.bits(0x2b, 1)), qualifier(in)), in.bits(0x2c, 1));
    if (is("isetp")) return setp(in, icomp(in, A(in), Bb(in), in.bits(0x2b, 1)));
    if (is("icmp")) return set(d, icomp(in, Cc(in), "0u", false) + " ? " + A(in) + " : " + Bb(in));
    if (is("lop")) {
        std::string a = mod(A(in), ~0u, in.xor_a), b = mod(Bb(in), ~0u, in.xor_b);
        static const char* const ops[] = {" & ", " | ", " ^ "};
        std::string r = (in.f & 3) == 3 ? b : a + ops[in.f & 3] + b;
        u32 pr = in.f >> 5 & 7, mode = in.f >> 3 & 3;
        if (pr == 7 && !(in.f & 4)) return set(d, r);
        line("{ uint r = " + r + ";");
        set(d, "r");
        if (pr != 7) line(str("p%u = %s;", pr, mode == 0 ? "false" : mode == 1 ? "true" : mode == 2 ? "r == 0u" : "r != 0u"));
        if (in.f & 4) result_flags("r");
        return line("}");
    }
    if (is("shl")) return set(d, in.bits(0x27, 1) ? A(in) + " << (" + Bb(in) + " & 31u)" : "shl2(" + A(in) + ", " + Bb(in) + ")");
    if (is("shr")) {
        bool w = in.bits(0x27, 1);
        if (in.bits(0x30, 1)) return set(d, str("uint(int(%s) >> %s)", C(A(in)), C(w ? "(" + Bb(in) + " & 31u)" : "min(" + Bb(in) + ", 31u)")));
        return set(d, w ? A(in) + " >> (" + Bb(in) + " & 31u)" : "shr2(" + A(in) + ", " + Bb(in) + ")");
    }
    if (is("shf")) return set(d, str("funnel(%s, %s, %s, %s)", C(A(in)), C(R(in.c)), C(Bb(in)), C(hexu(in.f))));
    if (is("popc")) return set(d, "popcount(" + mod(Bb(in), ~0u, in.xor_b) + ")");
    if (is("flo")) return set(d, str("flo(%s, %s, %s)", C(mod(Bb(in), ~0u, in.xor_b)), in.bits(0x30, 1) ? "true" : "false", in.bits(0x29, 1) ? "true" : "false"));
    if (is("bfe")) return set(d, str("bfe(%s, %s, %s)", C(in.bits(0x28, 1) ? "reverse_bits(" + A(in) + ")" : A(in)), C(Bb(in)), in.bits(0x30, 1) ? "true" : "false"));
    if (is("bfi")) return set(d, "bfi(" + A(in) + ", " + Bb(in) + ", " + Cc(in) + ")");
    if (is("sel")) return set(d, qualifier(in) + " ? " + A(in) + " : " + Bb(in));
    if (is("pset") || is("psetp")) {
        std::string x = boolean(in.bits(0x18, 2), P(in.bits(0x0c, 3), in.bits(0x0f, 1)), P(in.bits(0x1d, 3), in.bits(0x20, 1))), q = qualifier(in);
        u32 o = in.bits(0x2d, 2);
        if (is("pset")) return set_result(in, boolean(o, x, q), in.bits(0x2c, 1));
        return set_preds(in.bits(3, 3), in.bits(0, 3), boolean(o, x, q), boolean(o, "!" + x, q));
    }
    if (is("f2f") || is("f2i")) {
        u32 ds = in.bits(8, 2), ss = in.bits(10, 2), rnd = in.bits(0x27, 2);
        if (ds == 3 || ss == 3) throw Unsupported("double precision");
        std::string x;
        if (ss == 1) {
            x = "half2float(" + Bb(in) + (in.bits(0x29, 1) ? " >> 16)" : " & 0xffffu)");
            if (!(in.and_b >> 31)) x = "fabs(" + x + ")";
            if (in.xor_b) x = "-" + x;
        } else x = f(mb(in));
        static const char* const round[] = {"rint", "floor", "ceil", "trunc"};
        if (is("f2i") || in.bits(0x2a, 1)) x = std::string(round[rnd]) + "(" + x + ")";
        if (is("f2f")) {
            if (in.bits(0x32, 1)) x = "sat(" + x + ")";
            return set(d, (ds == 1 ? "float2half(" : "B(") + x + ")");
        }
        static const char* const hi[] = {"255.0f", "65535.0f", "4294967296.0f"}, *const lim[] = {"-128.0f, 127.0f", "-32768.0f, 32767.0f", "-2147483648.0f, 2147483648.0f"};
        return set(d, in.bits(12, 1) ? str("to_signed(%s, %s)", C(x), lim[ds]) : str("to_unsigned(%s, %s)", C(x), hi[ds]));
    }
    if (is("i2f") || is("i2i")) {
        u32 ds = in.bits(8, 2), ss = in.bits(10, 2), sel = in.bits(0x29, 2);
        bool sgn = in.bits(13, 1), ab = in.bits(0x31, 1), neg = in.bits(0x2d, 1);
        if (ss == 3 || (is("i2f") && ds == 3)) throw Unsupported("64-bit conversion");
        std::string v = str("extract(%s, %uu, %s, %uu)", C(Bb(in)), ss, sgn ? "true" : "false", sel);
        auto b = [](bool q) { return q ? "true" : "false"; };
        if (is("i2f")) { v = str("int2float(%s, %s, %s, %s)", C(v), b(sgn), b(ab), b(neg)); return set(d, (ds == 1 ? "float2half(" : "B(") + v + ")"); }
        line(str("{ uint r = int2int(%s, %s, %s, %s, %uu, %s, %s);", C(v), b(sgn), b(ab), b(neg), 8u << std::min(ds, 2u), b(in.bits(12, 1)), b(ds < 3 && in.bits(0x32, 1))));
        set(d, "r");
        if (in.bits(0x2f, 1)) result_flags("r");
        return line("}");
    }
    if (is("ldc")) {
        u32 type = in.bits(0x30, 3), base = in.bits(0x14, 16), n = in.bits(0x24, 5), words = type == 5 ? 2 : type == 6 ? 4 : 1;
        if (type < 4) throw Unsupported("small constants");
        if (in.a == 255) { for (u32 w = 0; w < words; w++) set(d == 255 ? 255 : d + w, cb(n, base + w * 4)); return; }
        if (in.bits(0x2c, 2)) throw Unsupported("constant buffers chosen at run time");
        line(str("{ uint at = (%s + %s) & ~3u;", C(A(in)), C(hexu(base))));
        for (u32 w = 0; w < words; w++) line(str("uint v%u = %s;", w, C(cb_at(n, str("at + %uu", w * 4)))));
        for (u32 w = 0; w < words; w++) set(d == 255 ? 255 : d + w, str("v%u", w));
        return line("}");
    }
    if (is("ldl") || is("stl")) {
        u32 type = in.bits(0x30, 3), words = type == 5 ? 2 : type == 6 ? 4 : 1, size = p.local_size / 4 + 4;
        if (type < 4 || size > 2048) throw Unsupported("local memory");
        uses_local = true;
        line(str("{ uint at = (%s + %s) >> 2; if (at < %uu) {", C(A(in)), C(hexu(u32(in.off))), size - words));
        for (u32 w = 0; w < words; w++) {
            u32 r = d == 255 ? 255 : d + w;
            if (is("stl")) line(str("local[at + %uu] = %s;", w, C(R(r)))); else if (r < 255) line(str("uint v%u = local[at + %uu];", w, w));
        }
        if (is("ldl")) for (u32 w = 0; w < words; w++) if (d != 255) set(d + w, str("v%u", w));
        return line("} }");
    }
    if (is("ipa")) return interpolate(in);
    if (is("tex")) return texture(in);
    if (is("txq")) return query(in);
    if (is("pixld")) return set(d, in.bits(0x1f, 3) < 3 ? "1u" : "0u");
    if (is("al2p")) return set(d, A(in) + " + " + hexu(in.bits(0x14, 11)));
    if (is("s2r")) switch (in.bits(0x14, 8)) {
        case 0x12: return set(d, "B(u.y_direction)");
        case 0x13: return set(d, "killed || simd_is_helper_thread() ? ~0u : 0u");
        case 0x10: case 0x1d: case 0x50: case 0x51: return set(d, "0u");
        default: throw Unsupported("special register");
    }
    if (is("shfl")) {
        // Between pixels of one 2x2 block only: find which neighbour every position reads.
        u32 mode = in.bits(0x1e, 2), type = in.bits(0x1c, 2);
        if (type != 3) throw Unsupported("shuffle");
        u32 idx = in.bits(0x14, 5), k = in.bits(0x22, 13), seg = k >> 8 & 31, lim = k & 31, from[4] = {};
        for (u32 me = 0; me < 32; me++) {
            u32 lo = me & seg, hi = lo | (lim & ~seg), j = mode == 0 ? lo | (idx & ~seg) : mode == 1 ? me + idx : mode == 2 ? me - idx : me ^ idx;
            bool good = mode == 2 ? s32(j) >= s32(lo) : j <= hi;
            if (!good || j >> 2 != me >> 2 || (me >= 4 && from[me & 3] != (j & 3))) throw Unsupported("shuffle");
            if (me < 4) from[me] = j & 3;
        }
        std::string v = A(in);
        if (from[0] == from[1] && from[1] == from[2] && from[2] == from[3]) v = str("quad_broadcast(%s, ushort(%u))", C(v), from[0]);
        else if ((from[1] ^ 1) == from[0] && (from[2] ^ 2) == from[0] && (from[3] ^ 3) == from[0]) v = str("quad_shuffle_xor(%s, ushort(%u))", C(v), from[0]);
        else throw Unsupported("shuffle");
        if (in.bits(0x30, 3) != 7) line(str("p%u = true;", in.bits(0x30, 3)));
        return set(d, v);
    }
    throw Unsupported("instruction " + std::string(op));
}

const char* const conditions[] = {"false", "((sf != of) && !zf)", "zf", "((sf != of) || zf)", "!((sf != of) || zf)", "!zf", "((sf == of) || zf)", "true"};

/// Follows every path, resolving the stack of pending joins, and lays the result out as guarded blocks and loops.
void Writer::body() {
    if (p.insns.empty()) return;          // only depth is drawn
    struct Node { u32 pc = 0, stack = 0; int next = -1, jump = -1, preds = 0; bool leader = false; };      // -1 is the end of the program
    std::vector<Node> nodes;
    std::map<std::pair<u32, u32>, int> known;
    std::vector<std::vector<u32>> stacks;
    std::map<std::vector<u32>, u32> stack_id;
    auto stack = [&](const std::vector<u32>& v) { auto [it, fresh] = stack_id.try_emplace(v, u32(stacks.size())); if (fresh) stacks.push_back(v); return it->second; };
    auto node = [&](u32 pc, u32 st) {
        if (pc >= p.insns.size()) return -1;
        auto [it, fresh] = known.try_emplace({pc, st}, int(nodes.size()));
        if (fresh) { nodes.push_back({}); nodes.back().pc = pc; nodes.back().stack = st; }
        if (nodes.size() > 20000) throw Unsupported("very long program");
        return it->second;
    };
    auto conditional = [](const Insn& in) { return in.pred != 7 || in.pneg || in.cond < 15; };
    node(0, stack({}));
    for (size_t i = 0; i < nodes.size(); i++) {
        u32 pc = nodes[i].pc, st = nodes[i].stack;
        const Insn& in = p.insns[pc];
        std::vector<u32> v = stacks[st];
        int next = -1, jump = -1;
        bool jumps = false;
        auto push = [&](Flow k, u32 to) { if (v.size() < Exec::kStack) v.push_back(u32(k) << 28 | to); };
        switch (in.flow) {
        case Plain: case Kil: case Bar: next = node(pc + 1, st); break;
        case Exit: jumps = true; break;
        case Bra: jumps = true; jump = node(in.target, st); break;
        case Ssy: case Pbk: case Pcnt: case Pret: push(in.flow, in.target); next = node(pc + 1, stack(v)); break;
        case Cal: push(Pret, pc + 1); next = node(in.target, stack(v)); break;
        case Sync: case Brk: case Cont: case Ret: {
            Flow want = in.flow == Sync ? Ssy : in.flow == Brk ? Pbk : in.flow == Cont ? Pcnt : Pret;
            u32 to = ~0u;
            while (!v.empty()) { u32 t = v.back(); v.pop_back(); if (t >> 28 == u32(want)) { to = t & 0xfffffff; break; } }
            jumps = true;
            if (to != ~0u) jump = node(to, stack(v)); else if (in.flow == Sync) jump = node(pc + 1, stack(v));
            break;
        }
        case Brx: throw Unsupported("jump table");
        }
        if (jumps) { if (conditional(in)) next = node(pc + 1, st); else { next = jump; jump = -2; } }
        else jump = -2;                 // -2: no second way out
        nodes[i].next = next; nodes[i].jump = jump;
    }
    // Program order keeps loops in one piece. Copies of a routine follow the place that called them.
    std::vector<int> order(nodes.size()), place(nodes.size());
    for (size_t i = 0; i < order.size(); i++) order[i] = int(i);
    bool calls = false;
    for (auto& in : p.insns) calls |= in.flow == Cal;
    if (!calls) std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return nodes[size_t(a)].pc < nodes[size_t(b)].pc; });
    else {
        std::vector<int> post, st = {0};
        std::vector<u8> seen(nodes.size());
        while (!st.empty()) {
            int i = st.back();
            if (seen[size_t(i)] == 2) { st.pop_back(); continue; }
            if (seen[size_t(i)] == 1) { seen[size_t(i)] = 2; post.push_back(i); st.pop_back(); continue; }
            seen[size_t(i)] = 1;
            for (int t : {nodes[size_t(i)].next, nodes[size_t(i)].jump}) if (t >= 0 && !seen[size_t(t)]) st.push_back(t);
        }
        order.assign(post.rbegin(), post.rend());
    }
    for (size_t i = 0; i < order.size(); i++) place[size_t(order[i])] = int(i);
    nodes[0].leader = true;
    for (size_t i = 0; i < nodes.size(); i++) {
        const Node& n = nodes[i];
        if (n.jump != -2 && n.jump >= 0) nodes[size_t(n.jump)].leader = true;
        if (n.next >= 0 && (n.jump != -2 || place[size_t(n.next)] != place[i] + 1)) nodes[size_t(n.next)].leader = true;
    }
    std::vector<int> starts;                       // positions where blocks begin
    std::vector<int> block_at(order.size());
    for (size_t i = 0; i < order.size(); i++) {
        if (nodes[size_t(order[i])].leader || i == 0) starts.push_back(int(i));
        else { const Node& before = nodes[size_t(order[i - 1])]; if (before.jump != -2 || before.next != order[i]) starts.push_back(int(i)); }
        block_at[i] = int(starts.size()) - 1;
    }
    int nb = int(starts.size());
    auto block = [&](int n) { return n < 0 ? nb : block_at[size_t(place[size_t(n)])]; };
    struct Block { int first, last, next, jump; };
    std::vector<Block> blocks;
    for (int b = 0; b < nb; b++) {
        int first = starts[size_t(b)], last = (b + 1 < nb ? starts[size_t(b) + 1] : int(order.size())) - 1;
        const Node& n = nodes[size_t(order[size_t(last)])];
        blocks.push_back({first, last, block(n.next), n.jump == -2 ? -1 : block(n.jump)});
    }
    // Loops: from the target of each backward jump to its last source, widened until they nest.
    std::vector<std::pair<int, int>> loops;
    for (int b = 0; b < nb; b++) for (int t : {blocks[size_t(b)].next, blocks[size_t(b)].jump}) if (t >= 0 && t <= b) loops.push_back({t, b});
    for (bool again = true; again;) {
        again = false;
        std::sort(loops.begin(), loops.end(), [](auto a, auto b) { return a.first != b.first ? a.first < b.first : a.second > b.second; });
        for (size_t i = 0; i < loops.size() && !again; i++) for (size_t j = i + 1; j < loops.size() && !again; j++) {
            if (loops[i].first == loops[j].first) { loops.erase(loops.begin() + long(j)); again = true; }
            else if (loops[j].first <= loops[i].second && loops[j].second > loops[i].second) { loops[i].second = loops[j].second; again = true; }
        }
    }
    int pending = -1;                 // furthest block some earlier jump may be heading for
    bool stateful = nb > 1;
    if (stateful) line("uint go = 0u;");
    std::vector<bool> exact(size_t(nb), true);           // loops only entered at the top by backward jumps
    std::vector<int> irregular;
    for (auto& l : loops) for (int b = l.first; b <= l.second; b++) for (int t : {blocks[size_t(b)].next, blocks[size_t(b)].jump})
        if (t >= 0 && t <= b && t > l.first) {
            bool inner = false;
            for (auto& m : loops) inner |= m.first == t && m.second >= b;
            if (!inner) for (int k = l.first; k <= l.second; k++) exact[size_t(k)] = false;
        }
    for (int b = 0; b < nb; b++) {
        const Block& k = blocks[size_t(b)];
        for (auto& l : loops) if (l.first == b) {
            line("do {");
        }
        bool guard = b > 0 && (pending > b || !exact[size_t(b)]);
        if (guard) line(str("if (go == %du) {", b));
        for (int i = k.first; i <= k.last; i++) {
            const Insn& in = p.insns[nodes[size_t(order[size_t(i)])].pc];
            out.instructions++;
            std::string when;
            if (in.pred != 7 || in.pneg) when = P(in.pred, in.pneg);
            if (in.flow != Plain && in.cond < 15) when = when.empty() ? conditions[in.cond & 7] : when + " && " + conditions[in.cond & 7];
            if (in.flow == Plain || in.flow == Kil) {
                std::string before = std::move(s);
                s.clear();
                if (in.flow == Kil) line("discard_fragment(); killed = true;"); else emit(in, op_name(in));
                std::string text = std::move(s);
                s = std::move(before);
                if (text.empty()) continue;
                if (when.empty()) s += text; else { line("if (" + when + ") {"); s += text; line("}"); }
            } else if (i == k.last && k.jump >= 0) line(str("go = %s ? %du : %du;", C(when), k.jump, k.next));
        }
        if (k.jump < 0 && stateful) line(str("go = %du;", k.next));
        if (guard) line("}");
        if (k.jump >= 0) pending = std::max({pending, k.jump, k.next}); else pending = std::max(pending, k.next);
        for (size_t i = loops.size(); i-- > 0;) if (loops[i].second == b) line(str("} while (go >= %du && go <= %du);", loops[i].first, loops[i].second));
    }
}

std::string Writer::program(const s8 (*out_reg)[4], int depth_reg, int mask_reg) {
    // Inputs are packed four to a vector for each kind of interpolation.
    u32 count[4] = {}, word = 15;
    std::string vs, fields;
    static const char group[] = "?fpl";
    for (size_t i = 0; i < p.inputs.size(); i++) {
        u32 slot = p.inputs[i].slot;
        if (slot == 24) { inputs[u32(i)] = "in.prim"; continue; }
        if (slot == 25) { inputs[u32(i)] = "u.layer"; continue; }
        if (slot == 26) { inputs[u32(i)] = "u.view"; continue; }
        if (slot == 255) { inputs[u32(i)] = "(front ? ~0u : 0u)"; continue; }
        if (slot == 184 || slot == 185) { inputs[u32(i)] = slot == 184 ? "in.sprite.x" : "in.sprite.y"; continue; }
        if (slot >= 28 && slot < 32) { inputs[u32(i)] = "0.0f"; continue; }
        u32 m = std::max<u32>(p.inputs[i].mode, 1), n = count[m]++;
        std::string at = str("%c%u.%c", group[m], n / 4, "xyzw"[n % 4]);
        inputs[u32(i)] = m == Program::Perspective ? "PERSPECTIVE(in." + at + ")" : "in." + at;
        vs += str("    o.%s = %s;\n", C(at), m == Program::Flat ? C(str("prov[%u]", word)) : C(str("F(v[%u])", word)));
        word++;
    }
    static const char* const how[] = {"", "flat", "center_perspective", "center_no_perspective"};
    u32 vectors = 3;
    for (u32 m = 1; m < 4; m++) for (u32 k = 0; k * 4 < count[m]; k++, vectors++) fields += str("    %s %c%u [[user(%c%u), %s]];\n", m == 1 ? "uint4" : "float4", group[m], k, group[m], k, how[m]);
    if (vectors > 28) throw Unsupported("too many inputs");
    fields += "    uint prim [[user(prim), flat]];\n    float2 sprite [[user(sprite), center_no_perspective]];\n";
    for (u32 m = 1; m < 4; m++) for (u32 k = count[m]; k % 4; k++) vs += str("    o.%c%u.%c = %s;\n", group[m], k / 4, "xyzw"[k % 4], m == 1 ? "0u" : "0.0f");
    body();
    std::string text = prelude;
    text += "#ifndef PERSPECTIVE\n#define PERSPECTIVE(v) ((v) * pos.w)\n#endif\n";
    text += "struct VOut {\n    float4 pos [[position]];\n" + std::string(key.clip ? "    float clip [[clip_distance]] [8];\n" : "") + fields + "};\nstruct FIn {\n" + fields + "};\n";
    text += "vertex VOut vmain(uint vid [[vertex_id]], device const uint* V [[buffer(0)]], device const Prim* P [[buffer(1)]], constant U& u [[buffer(2)]]) {\n    VOut o;\n";
    // Lines and points are drawn as two triangles.
    if (key.shape == 0) text += "    uint pi = vid / 3u; uint vi = P[pi].v[vid % 3u];\n";
    else if (key.shape == 1) text += "    uint pi = vid / 6u, k = vid % 6u; k = k < 3u ? k : k == 3u ? 0u : k - 2u; uint vi = P[pi].v[k == 1u || k == 2u ? 1u : 0u];\n";
    else text += "    uint pi = vid / 6u, k = vid % 6u; k = k < 3u ? k : k == 3u ? 0u : k - 2u; uint vi = P[pi].v[0];\n";
    text += "    device const uint* v = V + vi * u.stride; device const uint* prov = V + P[pi].prov * u.stride; (void)prov;\n"
            "    float4 q = float4(F(v[0]), F(v[1]), F(v[2]), F(v[3]));\n"
            "    if (u.flags & 1u) { float w = q.w != 0.0f ? 1.0f / q.w : 1.0f; q = float4(q.xyz * w, w); }\n"
            "    else { q.x = q.x * u.viewport[0] + q.w * u.viewport[3]; q.y = q.y * u.viewport[1] + q.w * u.viewport[4]; if (!(u.flags & 2u)) q.z = (q.z + q.w) * 0.5f; }\n"
            "    if (u.z_add != 0.0f) { float z = q.z + u.z_add * q.w; q.z = q.z <= q.w ? min(z, q.w) : z; }\n    o.sprite = float2(0.0f);\n";
    if (key.shape == 1)
        text += "    { device const uint* a = V + P[pi].v[0] * u.stride; device const uint* b = V + P[pi].v[1] * u.stride;\n"
                "      float2 d = float2(F(b[0]), F(b[1])) / F(b[3]) - float2(F(a[0]), F(a[1])) / F(a[3]); if (u.flags & 1u) d = float2(F(b[0]) - F(a[0]), F(b[1]) - F(a[1])); else d *= float2(u.viewport[0], u.viewport[1]);\n"
                "      float side = (k >= 2u ? 0.5f : -0.5f) * u.line * q.w; if (fabs(d.x) >= fabs(d.y)) q.y += side; else q.x += side; }\n";
    if (key.shape == 2)
        text += "    { float w = 0.5f * clamp(u.point < 0.0f ? F(v[4]) : u.point, 1.0f, 2048.0f) * q.w; bool r = k == 1u || k == 2u, d = k >= 2u;\n"
                "      q.x += r ? w : -w; q.y += d ? w : -w; o.sprite = float2(r ? 1.0f : 0.0f, d != ((u.flags & 4u) != 0u) ? 1.0f : 0.0f); }\n";
    text += "    o.pos = float4(q.x * u.scale[0] + q.w * u.offset[0], q.y * u.scale[1] + q.w * u.offset[1], q.z, q.w);\n    o.prim = pi;\n";
    if (key.clip) text += "    for (uint i = 0u; i < 8u; i++) o.clip[i] = (u.flags >> (8u + i) & 1u) ? F(v[7u + i]) : 1.0f;\n";
    text += vs + "    return o;\n}\n";

    std::string ret, tail;
    for (int t = 0; t < 8; t++) {
        if (!key.target[t]) continue;
        static const char* const types[] = {"", "float4", "int4", "uint4"};
        std::string idx = key.dual ? str("color(0), index(%d)", t) : str("color(%d)", t);
        ret += str("    %s c%d [[%s]];\n", types[key.target[t]], t, C(idx));
        std::string v[4];
        for (int c = 0; c < 4; c++) { v[c] = out_reg[t][c] >= 0 ? R(u32(out_reg[t][c])) : "0u"; v[c] = key.target[t] == 1 ? f(v[c]) : key.target[t] == 2 ? "int(" + v[c] + ")" : v[c]; }
        tail += str("    o.c%d = %s(%s, %s, %s, %s);\n", t, types[key.target[t]], C(v[0]), C(v[1]), C(v[2]), C(v[3]));
    }
    if (depth_reg >= 0) { ret += "    float depth [[depth(any)]];\n"; tail += "    o.depth = clamp(" + f(R(u32(depth_reg))) + ", 0.0f, 1.0f);\n"; }
    if (mask_reg >= 0) tail = "    if (!(" + R(u32(mask_reg)) + " & 1u)) discard_fragment();\n" + tail;
    if (key.alpha_func != 7) {
        static const char* const ops[] = {"false", "a < b", "a == b", "a <= b", "a > b", "a != b", "a >= b"};
        std::string a = out_reg[0][3] >= 0 ? f(R(u32(out_reg[0][3]))) : "0.0f";
        tail = "    { float a = " + a + ", b = u.alpha_ref; if (!(" + ops[key.alpha_func] + ")) discard_fragment(); }\n" + tail;
    }
    if (!ret.empty()) text += "struct FOut {\n" + ret + "};\n";
    text += std::string("fragment ") + (ret.empty() ? "void" : "FOut") + " fmain(FIn in [[stage_in]], float4 pos [[position]], bool front_face [[front_facing]], constant U& u [[buffer(0)]]";
    for (u32 i = 0; i < 18; i++) if (out.cb_bytes[i] || out.cb_dynamic[i]) text += str(", constant uint* c%u [[buffer(%u)]]", i, i + 1);
    for (size_t i = 0; i < out.textures.size(); i++) {
        const MslTexture& t = out.textures[i];
        u8 fl = i < key.tex.size() ? key.tex[i] : 0;
        std::string type = t.compare ? "depth" : "texture";
        type += t.cube ? "cube" : t.dims == 3 ? "3d" : "2d";
        if (t.array) type += "_array";
        text += str(", %s<%s> t%zu [[texture(%zu)]]", C(type), fl & kTexInteger ? "uint" : "float", i, i);
        if (t.sampled) text += str(", sampler s%zu [[sampler(%zu)]]", i, i);
    }
    text += ") {\n";
    text += key.shape ? "    bool front = true; (void)front; (void)front_face;\n" : "    bool front = front_face; (void)front;\n";
    text += "    uint lane = (uint(pos.x) & 1u) | (uint(pos.y) & 1u) << 1; (void)lane;\n    bool killed = false; (void)killed;\n    bool cf = false, zf = false, sf = false, of = false; (void)cf; (void)zf; (void)sf; (void)of;\n"
            "    bool p0 = false, p1 = false, p2 = false, p3 = false, p4 = false, p5 = false, p6 = false; (void)p0; (void)p1; (void)p2; (void)p3; (void)p4; (void)p5; (void)p6;\n";
    if (uses_local) text += str("    uint local[%u] = {};\n", p.local_size / 4 + 4);
    for (u32 r : regs) text += str("    uint r%u = 0u;\n", r);
    text += s;
    if (!ret.empty()) text += "    FOut o;\n" + tail + "    return o;\n"; else text += tail;
    return text + "}\n";
}
} // namespace

bool msl_builtin_input(u32 sl) { return sl == 24 || sl == 25 || sl == 26 || (sl >= 28 && sl < 32) || sl == 184 || sl == 185 || sl == 255; }

MslProgram translate_fragment(const Program* fs, const s8 (*out_reg)[4], int depth_reg, int mask_reg, const MslKey& key) {
    MslProgram out;
    static const Program none = [] { Program p; std::fill(std::begin(p.input_index), std::end(p.input_index), s16(-1)); p.ok = true; return p; }();
    try {
        Writer w{fs ? *fs : none, key, out, {}, {}, {}};
        out.source = w.program(out_reg, depth_reg, mask_reg);
        u32 samplers = 0;
        for (auto& t : out.textures) samplers += t.sampled;
        if (samplers && out.textures.size() > 16) throw Unsupported("too many samplers");
        out.ok = true;
    } catch (const Unsupported& e) { out.problem = e.what(); }
    return out;
}
} // namespace gpu
