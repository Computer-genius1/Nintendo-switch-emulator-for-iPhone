// Draws with OpenGL, reads the results back and compares them with known values.
#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <glad/glad.h>
#include <string>
#include <switch.h>
#include <vector>

static int failures, passes;
static void say(const char* f, ...) { char b[400]; va_list a; va_start(a, f); int n = vsnprintf(b, sizeof b, f, a); va_end(a); svcOutputDebugString(b, n < 400 ? n : 399); }
static void check(const char* name, bool ok) {
    GLenum e = glGetError();
    if (e) { say("GL error 0x%x in %s", e, name); ok = false; }
    if (ok) passes++; else failures++;
    say("%s %s", ok ? "PASS" : "FAIL", name);
}
constexpr int N = 64;
static GLuint fbo, color, vao;
struct Px { float c[4]; };
static std::vector<Px> img(N * N);

static GLuint compile(GLenum type, const std::string& src) {
    GLuint s = glCreateShader(type);
    std::string full = "#version 430 core\n" + src;
    const char* p = full.c_str();
    glShaderSource(s, 1, &p, nullptr);
    glCompileShader(s);
    GLint ok;
    glGetShaderiv(s, GL_COMPILE_STATUS, &ok);
    if (!ok) { char l[300]; glGetShaderInfoLog(s, sizeof l, nullptr, l); say("compile: %s", l); }
    return s;
}
static GLuint link(std::vector<GLuint> shaders) {
    GLuint p = glCreateProgram();
    for (GLuint s : shaders) glAttachShader(p, s);
    glLinkProgram(p);
    GLint ok;
    glGetProgramiv(p, GL_LINK_STATUS, &ok);
    if (!ok) { char l[300]; glGetProgramInfoLog(p, sizeof l, nullptr, l); say("link: %s", l); }
    for (GLuint s : shaders) glDeleteShader(s);
    return p;
}
static GLuint program(const std::string& vs, const std::string& fs) { return link({compile(GL_VERTEX_SHADER, vs), compile(GL_FRAGMENT_SHADER, fs)}); }
// A full-screen triangle strip at depth `z`, optionally offset and scaled.
static const char* quad_vs = "uniform vec4 box = vec4(-1,-1,1,1); uniform float z = 0; out vec2 uv; void main() { uv = vec2(gl_VertexID & 1, gl_VertexID >> 1); gl_Position = vec4(mix(box.xy, box.zw, uv), z, 1); }";
static void quad() { glDrawArrays(GL_TRIANGLE_STRIP, 0, 4); }
static void quad(GLuint p, float x0, float y0, float x1, float y1, float z = 0) {
    glUseProgram(p);
    glUniform4f(glGetUniformLocation(p, "box"), x0, y0, x1, y1);
    glUniform1f(glGetUniformLocation(p, "z"), z);
    quad();
}
static void target(GLenum fmt = GL_RGBA8, int samples = 0) {
    GLint bound;
    glGetIntegerv(GL_TEXTURE_BINDING_2D, &bound);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glDeleteFramebuffers(1, &fbo); glDeleteTextures(1, &color);
    glGenTextures(1, &color); glGenFramebuffers(1, &fbo);
    GLenum t = samples ? GL_TEXTURE_2D_MULTISAMPLE : GL_TEXTURE_2D;
    glBindTexture(t, color);
    if (samples) glTexStorage2DMultisample(t, samples, fmt, N, N, GL_TRUE); else glTexStorage2D(t, 1, fmt, N, N);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    glFramebufferTexture(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, color, 0);
    glViewport(0, 0, N, N);
    glClearColor(0, 0, 0, 0);
    glClear(GL_COLOR_BUFFER_BIT);
    if (glIsTexture(GLuint(bound))) glBindTexture(GL_TEXTURE_2D, GLuint(bound));      // still the caller's texture
}
static void read() { glReadPixels(0, 0, N, N, GL_RGBA, GL_FLOAT, img.data()); }
static const Px& at(int x, int y) { return img[size_t(y * N + x)]; }
static bool near(const Px& p, float r, float g, float b, float a, float e = 0.006f) {
    return std::fabs(p.c[0] - r) <= e && std::fabs(p.c[1] - g) <= e && std::fabs(p.c[2] - b) <= e && std::fabs(p.c[3] - a) <= e;
}
static bool all(float r, float g, float b, float a, float e = 0.006f) {
    for (int i = 0; i < N * N; i++) if (!near(img[size_t(i)], r, g, b, a, e)) { auto& p = img[size_t(i)]; say("  (%d,%d) is %g %g %g %g, expected %g %g %g %g", i % N, i / N, p.c[0], p.c[1], p.c[2], p.c[3], r, g, b, a); return false; }
    return true;
}
static bool want(int x, int y, float r, float g, float b, float a, float e = 0.006f) {
    if (near(at(x, y), r, g, b, a, e)) return true;
    auto& p = at(x, y);
    say("  (%d,%d) is %g %g %g %g, expected %g %g %g %g", x, y, p.c[0], p.c[1], p.c[2], p.c[3], r, g, b, a);
    return false;
}
static int count(float r, float g, float b, float a) { int n = 0; for (auto& p : img) n += near(p, r, g, b, a); return n; }

static void test_basics() {
    target();
    glClearColor(0.25f, 0.5f, 0.75f, 1); glClear(GL_COLOR_BUFFER_BIT); read();
    check("clear and read back", all(0.25f, 0.5f, 0.75f, 1));
    GLuint flat = program(quad_vs, "uniform vec4 c = vec4(1); out vec4 o; void main() { o = c; }");
    glUseProgram(flat);
    GLint c = glGetUniformLocation(flat, "c");
    target(); quad(flat, -1, -1, 0, 0); read();
    check("rectangle covers exactly its pixels", count(1, 1, 1, 1) == N * N / 4 && want(0, 0, 1, 1, 1, 1) && want(31, 31, 1, 1, 1, 1) && want(32, 32, 0, 0, 0, 0));
    target(); glEnable(GL_BLEND); glBlendFunc(GL_ONE, GL_ONE); glUniform4f(c, 0.25f, 0.25f, 0.25f, 0.25f);
    {   // a fan of thin triangles must hit every pixel exactly once
        GLuint fan = program("void main() { float a = float(gl_VertexID - 1) * 6.2831853 / 37.0; gl_Position = gl_VertexID == 0 ? vec4(0.013, 0.027, 0, 1) : vec4(cos(a) * 3, sin(a) * 3, 0, 1); }", "out vec4 o; void main() { o = vec4(0.25); }");
        glUseProgram(fan); glDrawArrays(GL_TRIANGLE_FAN, 0, 39); read();
        check("neighbouring triangles share no pixels", all(0.25f, 0.25f, 0.25f, 0.25f));
        glDeleteProgram(fan);
    }
    glUseProgram(flat);
    struct { GLenum eq, src, dst; float r; } modes[] = {{GL_FUNC_ADD, GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA, 0.8f * 0.5f + 0.4f * 0.5f}, {GL_FUNC_ADD, GL_DST_COLOR, GL_ZERO, 0.32f}, {GL_FUNC_SUBTRACT, GL_ONE, GL_ONE, 0.4f},
        {GL_FUNC_REVERSE_SUBTRACT, GL_ZERO, GL_ONE, 0.4f}, {GL_MIN, GL_ONE, GL_ONE, 0.4f}, {GL_MAX, GL_ONE, GL_ONE, 0.8f}, {GL_FUNC_ADD, GL_CONSTANT_COLOR, GL_ONE_MINUS_CONSTANT_ALPHA, 0.8f * 0.25f + 0.4f * 0.25f}, {GL_FUNC_ADD, GL_ONE_MINUS_DST_COLOR, GL_ONE, 0.88f}};
    glBlendColor(0.25f, 0.25f, 0.25f, 0.75f);
    bool ok = true;
    for (auto& m : modes) {
        target(); glClearColor(0.4f, 0.4f, 0.4f, 1); glClear(GL_COLOR_BUFFER_BIT);
        glBlendEquation(m.eq); glBlendFunc(m.src, m.dst); glUniform4f(c, 0.8f, 0.8f, 0.8f, 0.5f); quad(flat, -1, -1, 1, 1); read();
        if (std::fabs(at(5, 5).c[0] - m.r) > 0.006f) { say("  blend %x %x %x gave %g, expected %g", m.eq, m.src, m.dst, at(5, 5).c[0], m.r); ok = false; }
    }
    check("blend equations and factors", ok);
    glBlendEquation(GL_FUNC_ADD); glDisable(GL_BLEND);
    target(); glColorMask(1, 0, 1, 0); glUniform4f(c, 1, 1, 1, 1); quad(flat, -1, -1, 1, 1); glColorMask(1, 1, 1, 1); read();
    check("colour mask", all(1, 0, 1, 0));
    target(); glEnable(GL_SCISSOR_TEST); glScissor(8, 16, 10, 5); quad(flat, -1, -1, 1, 1); glDisable(GL_SCISSOR_TEST); read();
    check("scissor", count(1, 1, 1, 1) == 50 && want(8, 16, 1, 1, 1, 1) && want(17, 20, 1, 1, 1, 1));
    target(); glEnable(GL_CULL_FACE); quad(flat, -1, -1, 1, 1); read(); ok = all(1, 1, 1, 1);
    glCullFace(GL_FRONT); target(); quad(flat, -1, -1, 1, 1); read(); ok &= all(0, 0, 0, 0);
    glFrontFace(GL_CW); target(); quad(flat, -1, -1, 1, 1); read(); ok &= all(1, 1, 1, 1);
    glFrontFace(GL_CCW); glCullFace(GL_BACK); glDisable(GL_CULL_FACE);
    check("face culling", ok);
    glDeleteProgram(flat);
    GLuint coords = program(quad_vs, "in vec2 uv; out vec4 o; void main() { o = vec4(gl_FragCoord.xy / 64.0, gl_FrontFacing ? 1 : 0, uv.x * uv.y); }");
    target(GL_RGBA32F); quad(coords, -1, -1, 1, 1); read(); ok = true;
    for (int y = 0; y < N; y++) for (int x = 0; x < N; x++) { float u = (float(x) + 0.5f) / N, v = (float(y) + 0.5f) / N; ok &= near(at(x, y), u, v, 1, u * v, 1e-5f); }
    check("fragment position and interpolation", ok);
    glDeleteProgram(coords);
    GLuint persp = program("out vec2 p; noperspective out vec2 q; flat out int id; void main() { p = q = vec2(gl_VertexID & 1, gl_VertexID >> 1); id = gl_VertexID; float w = (gl_VertexID & 1) == 1 ? 4 : 1; gl_Position = vec4((p * 2 - 1) * w, 0, w); }",
        "in vec2 p; noperspective in vec2 q; flat in int id; out vec4 o; void main() { o = vec4(p.x, q.x, id, gl_PrimitiveID); }");
    target(GL_RGBA32F); glUseProgram(persp); quad(); read();
    { float s = 16.5f / 64, e = s / 4 / ((1 - s) + s / 4); check("perspective, linear and flat inputs", want(16, 2, e, s, 2, 0, 1e-4f) && want(60, 62, at(60, 62).c[0], 60.5f / 64, 3, 1, 1e-4f)); }
    glDeleteProgram(persp);
}
static void test_depth_stencil() {
    GLuint p = program(quad_vs, "uniform vec4 c; out vec4 o; void main() { o = c; }"), rb;
    GLint c = glGetUniformLocation(p, "c");
    glUseProgram(p);
    glGenRenderbuffers(1, &rb); glBindRenderbuffer(GL_RENDERBUFFER, rb);
    const GLenum formats[] = {GL_DEPTH24_STENCIL8, GL_DEPTH_COMPONENT32F, GL_DEPTH_COMPONENT16, GL_DEPTH32F_STENCIL8};
    bool ok = true;
    for (GLenum f : formats) {
        target(); glRenderbufferStorage(GL_RENDERBUFFER, f, N, N);
        glFramebufferRenderbuffer(GL_FRAMEBUFFER, f == GL_DEPTH24_STENCIL8 || f == GL_DEPTH32F_STENCIL8 ? GL_DEPTH_STENCIL_ATTACHMENT : GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, rb);
        glClearDepth(1); glClear(GL_DEPTH_BUFFER_BIT); glEnable(GL_DEPTH_TEST); glDepthFunc(GL_LESS);
        glUniform4f(c, 1, 0, 0, 1); quad(p, -1, -1, 1, 1, 0.2f);
        glUniform4f(c, 0, 1, 0, 1); quad(p, -1, -1, 0, 1, 0.5f);
        glUniform4f(c, 0, 0, 1, 1); quad(p, 0, -1, 1, 1, -0.5f);
        glDepthMask(0); quad(p, -1, 0, 0, 1, -0.9f); glDepthMask(1);
        glUniform4f(c, 1, 1, 1, 1); quad(p, -1, 0, 0, 1, 0.0f); read();
        ok &= want(5, 5, 1, 0, 0, 1) && want(40, 5, 0, 0, 1, 1) && want(5, 40, 1, 1, 1, 1);
        std::vector<float> d(N * N); glReadPixels(0, 0, N, N, GL_DEPTH_COMPONENT, GL_FLOAT, d.data());
        if (std::fabs(d[5 * N + 40] - 0.25f) > 1e-4f || std::fabs(d[5 * N + 5] - 0.6f) > 1e-4f) { say("  depth %x: %g %g", f, d[5 * N + 40], d[5 * N + 5]); ok = false; }
    }
    check("depth test in every depth format", ok);
    target(); glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH24_STENCIL8, N, N); glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_STENCIL_ATTACHMENT, GL_RENDERBUFFER, rb);
    glDisable(GL_DEPTH_TEST); glEnable(GL_STENCIL_TEST); glClearStencil(3); glClear(GL_STENCIL_BUFFER_BIT);
    glStencilFunc(GL_ALWAYS, 7, 0xff); glStencilOp(GL_KEEP, GL_KEEP, GL_REPLACE); quad(p, -1, -1, 0, 1);
    glStencilOp(GL_KEEP, GL_KEEP, GL_INCR); quad(p, 0, -1, 1, 0);
    glClear(GL_COLOR_BUFFER_BIT); glStencilOp(GL_KEEP, GL_KEEP, GL_KEEP);
    glUniform4f(c, 1, 0, 0, 1); glStencilFunc(GL_EQUAL, 7, 0xff); quad(p, -1, -1, 1, 1);
    glUniform4f(c, 0, 1, 0, 1); glStencilFunc(GL_EQUAL, 4, 0xff); quad(p, -1, -1, 1, 1);
    glUniform4f(c, 0, 0, 1, 1); glStencilFunc(GL_GREATER, 4, 0xff); quad(p, -1, -1, 1, 1); read();
    check("stencil", want(5, 5, 1, 0, 0, 1) && want(40, 5, 0, 1, 0, 1) && want(40, 40, 0, 0, 1, 1));
    glDisable(GL_STENCIL_TEST);
    GLuint q; glGenQueries(1, &q); glBeginQuery(GL_SAMPLES_PASSED, q); quad(p, -1, -1, 0, 0); glEndQuery(GL_SAMPLES_PASSED);
    GLuint n = 0; glGetQueryObjectuiv(q, GL_QUERY_RESULT, &n); if (n != N * N / 4) say("  %u samples", n); check("occlusion query", n == N * N / 4); glDeleteQueries(1, &q);
    GLuint fd = program(quad_vs, "in vec2 uv; out vec4 o; void main() { if (uv.y > 0.75) discard; gl_FragDepth = uv.x; o = vec4(0, 1, 0, 1); }");
    target(); glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_STENCIL_ATTACHMENT, GL_RENDERBUFFER, rb); glEnable(GL_DEPTH_TEST); glClearDepth(0.5); glClear(GL_DEPTH_BUFFER_BIT); quad(fd, -1, -1, 1, 1); read();
    check("discard and shader depth", count(0, 1, 0, 1) == 32 * 48 && want(31, 47, 0, 1, 0, 1) && want(32, 47, 0, 0, 0, 0) && want(5, 48, 0, 0, 0, 0));
    glDisable(GL_DEPTH_TEST); glClearDepth(1); glDeleteProgram(fd); glDeleteProgram(p); glDeleteRenderbuffers(1, &rb);
}
static void test_formats() {
    GLuint p = program(quad_vs, "uniform vec4 c; out vec4 o; void main() { o = c; }");
    GLuint show = program(quad_vs, "uniform sampler2D t; out vec4 o; void main() { o = texelFetch(t, ivec2(gl_FragCoord.xy), 0); }");
    struct { GLenum f; int n; float hi, eps; const char* name; } fm[] = {{GL_R8, 1, 1, 0.003f, "R8"}, {GL_RG8, 2, 1, 0.003f, "RG8"}, {GL_RGBA8, 4, 1, 0.003f, "RGBA8"}, {GL_SRGB8_ALPHA8, 4, 1, 0.006f, "SRGB8_A8"},
        {GL_RGB10_A2, 4, 1, 0.17f, "RGB10_A2"}, {GL_R11F_G11F_B10F, 3, 8, 0.05f, "R11G11B10F"}, {GL_R16F, 1, 8, 0.002f, "R16F"}, {GL_RG16F, 2, 8, 0.002f, "RG16F"}, {GL_RGBA16F, 4, 8, 0.002f, "RGBA16F"},
        {GL_R32F, 1, 8, 1e-6f, "R32F"}, {GL_RG32F, 2, 8, 1e-6f, "RG32F"}, {GL_RGBA32F, 4, 8, 1e-6f, "RGBA32F"}, {GL_RGBA16, 4, 1, 1e-4f, "RGBA16"}, {GL_RGB565, 3, 1, 0.02f, "RGB565"}, {GL_RGBA8_SNORM, 4, 1, 0.005f, "RGBA8_SNORM"}, {GL_RGBA4, 4, 1, 0.04f, "RGBA4"}, {GL_RGB5_A1, 4, 1, 0.52f, "RGB5_A1"}};
    bool ok = true;
    glActiveTexture(GL_TEXTURE0);
    for (auto& f : fm) {
        target(f.f);
        float v[4] = {0.2f, 0.7f, 0.4f, 0.6f}, e[4] = {0, 0, 0, 1};
        for (int i = 0; i < 4; i++) { if (f.hi > 1) v[i] *= 7; if (i < f.n) e[i] = v[i]; }
        if (f.f == GL_SRGB8_ALPHA8) glEnable(GL_FRAMEBUFFER_SRGB);
        glUseProgram(p); glUniform4fv(glGetUniformLocation(p, "c"), 1, v); quad(p, -1, -1, 1, 1); glDisable(GL_FRAMEBUFFER_SRGB);
        GLuint src = color, out, ofb;
        glGenTextures(1, &out); glBindTexture(GL_TEXTURE_2D, out); glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA32F, N, N);
        glGenFramebuffers(1, &ofb); glBindFramebuffer(GL_FRAMEBUFFER, ofb); glFramebufferTexture(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, out, 0);
        glBindTexture(GL_TEXTURE_2D, src); quad(show, -1, -1, 1, 1); read();
        if (!want(33, 17, e[0], e[1], e[2], e[3], f.eps * (f.hi > 1 ? 7 : 1))) { say("  format %s", f.name); ok = false; }
        glDeleteFramebuffers(1, &ofb); glDeleteTextures(1, &out);
    }
    check("render target and texture formats", ok);
    GLuint ip = program(quad_vs, "layout(location=0) out uvec4 o; void main() { o = uvec4(gl_FragCoord.x, 4000000000u, 7, 65535); }");
    target(GL_RGBA32UI); { GLuint z[4] = {}; glClearBufferuiv(GL_COLOR, 0, z); while (glGetError()) {} }
    quad(ip, -1, -1, 1, 1); std::vector<GLuint> u(N * N * 4); glReadPixels(0, 0, N, N, GL_RGBA_INTEGER, GL_UNSIGNED_INT, u.data());
    check("integer render target", u[4 * 9] == 9 && u[1] == 4000000000u && u[2] == 7 && u[3] == 65535);
    // several targets at once
    GLuint mrt = program(quad_vs, "layout(location=0) out vec4 a; layout(location=1) out vec4 b; layout(location=2) out vec4 c; void main() { a = vec4(1,0,0,1); b = vec4(0,1,0,1); c = vec4(0,0,1,1); }"), t[3], f3;
    glGenTextures(3, t); glGenFramebuffers(1, &f3); glBindFramebuffer(GL_FRAMEBUFFER, f3);
    for (int i = 0; i < 3; i++) { glBindTexture(GL_TEXTURE_2D, t[i]); glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, N, N); glFramebufferTexture(GL_FRAMEBUFFER, GLenum(GL_COLOR_ATTACHMENT0 + i), t[i], 0); }
    const GLenum bufs[] = {GL_COLOR_ATTACHMENT0, GL_COLOR_ATTACHMENT1, GL_COLOR_ATTACHMENT2}; glDrawBuffers(3, bufs); quad(mrt, -1, -1, 1, 1);
    ok = true; for (int i = 0; i < 3; i++) { glReadBuffer(bufs[i]); read(); ok &= all(i == 0, i == 1, i == 2, 1); }
    check("multiple render targets", ok);
    glDeleteFramebuffers(1, &f3); glDeleteTextures(3, t); glDeleteProgram(p); glDeleteProgram(show); glDeleteProgram(ip); glDeleteProgram(mrt);
}
static void test_textures() {
    GLuint t; glActiveTexture(GL_TEXTURE0);
    GLuint p = program(quad_vs, "uniform sampler2D t; uniform vec4 m = vec4(1, 1, 0, 0); uniform float lod = -1; in vec2 uv; out vec4 o; void main() { vec2 c = uv * m.xy + m.zw; o = lod < 0 ? texture(t, c) : textureLod(t, c, lod); }");
    glGenTextures(1, &t); glBindTexture(GL_TEXTURE_2D, t); glTexStorage2D(GL_TEXTURE_2D, 5, GL_RGBA8, 16, 16);
    for (int l = 0; l < 5; l++) { int s = 16 >> l; std::vector<u8> d(size_t(s * s * 4)); for (int i = 0; i < s * s; i++) { d[size_t(i * 4)] = u8(l ? 0 : i % s * 16); d[size_t(i * 4 + 1)] = u8(l ? 0 : i / s * 16); d[size_t(i * 4 + 2)] = u8(l * 50); d[size_t(i * 4 + 3)] = 255; } glTexSubImage2D(GL_TEXTURE_2D, l, 0, 0, s, s, GL_RGBA, GL_UNSIGNED_BYTE, d.data()); }
    auto param = [](GLenum k, GLint v) { glTexParameteri(GL_TEXTURE_2D, k, v); };
    param(GL_TEXTURE_MIN_FILTER, GL_NEAREST); param(GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    target(); quad(p, -1, -1, 1, 1); read(); bool ok = true;
    for (int y = 0; y < N; y++) for (int x = 0; x < N; x++) ok &= near(at(x, y), float(x / 4 * 16) / 255, float(y / 4 * 16) / 255, 0, 1);
    check("nearest filtering", ok);
    param(GL_TEXTURE_MAG_FILTER, GL_LINEAR); target(GL_RGBA32F); quad(p, -1, -1, 1, 1); read();
    check("linear filtering", want(32, 32, (float(32.5 / 4 - 0.5) * 16) / 255, (float(32.5 / 4 - 0.5) * 16) / 255, 0, 1, 0.003f));
    GLint m = glGetUniformLocation(p, "m"), lod = glGetUniformLocation(p, "lod");
    param(GL_TEXTURE_MAG_FILTER, GL_NEAREST); ok = true;
    struct { GLenum w; int a, b; } wr[] = {{GL_REPEAT, 8, 8}, {GL_MIRRORED_REPEAT, 7, 7}, {GL_CLAMP_TO_EDGE, 15, 0}, {GL_CLAMP_TO_BORDER, -1, -1}};
    float border[4] = {0.5f, 0.5f, 0.5f, 0.5f}; glTexParameterfv(GL_TEXTURE_2D, GL_TEXTURE_BORDER_COLOR, border);
    for (auto& w : wr) {
        param(GL_TEXTURE_WRAP_S, GLint(w.w)); param(GL_TEXTURE_WRAP_T, GLint(w.w)); glUniform4f(m, 4, 4, -1, -1); target(); quad(p, -1, -1, 1, 1); read();
        // Pixel 40 lands at 1.53 and pixel 8 at -0.47.
        float hi = w.a < 0 ? 0.5f : float(w.a * 16) / 255, lo = w.b < 0 ? 0.5f : float(w.b * 16) / 255;
        if (std::fabs(at(40, 20).c[0] - hi) > 0.006f || std::fabs(at(8, 20).c[0] - lo) > 0.006f) { say("  wrap %x: %g %g, expected %g %g", w.w, at(40, 20).c[0] * 255 / 16, at(8, 20).c[0] * 255 / 16, hi * 255 / 16, lo * 255 / 16); ok = false; }
    }
    check("wrap modes", ok);
    param(GL_TEXTURE_WRAP_S, GL_REPEAT); param(GL_TEXTURE_WRAP_T, GL_REPEAT);
    param(GL_TEXTURE_MIN_FILTER, GL_NEAREST_MIPMAP_NEAREST); glUniform4f(m, 16, 16, 0, 0); target(); quad(p, -1, -1, 1, 1); read(); ok = want(30, 30, 0, 0, 100 / 255.f, 1);     // 4 texels per pixel
    glUniform1f(lod, 3); target(); quad(p, -1, -1, 1, 1); read(); ok &= want(30, 30, 0, 0, 150 / 255.f, 1);
    param(GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR); glUniform1f(lod, 2.5f); target(); quad(p, -1, -1, 1, 1); read(); ok &= want(30, 30, 0, 0, 125 / 255.f, 1);
    check("mipmaps", ok);
    param(GL_TEXTURE_SWIZZLE_R, GL_BLUE); param(GL_TEXTURE_SWIZZLE_G, GL_ONE); param(GL_TEXTURE_SWIZZLE_B, GL_ZERO); target(); quad(p, -1, -1, 1, 1); read();
    check("texture swizzle", want(30, 30, 125 / 255.f, 1, 0, 1));
    glDeleteTextures(1, &t); glDeleteProgram(p);

    GLuint gen; glGenTextures(1, &gen); glBindTexture(GL_TEXTURE_2D, gen); { std::vector<u8> d(32 * 32 * 4, 0); for (int i = 0; i < 1024; i++) d[size_t(i * 4)] = (i ^ i >> 5) & 1 ? 255 : 0; glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 32, 32, 0, GL_RGBA, GL_UNSIGNED_BYTE, d.data()); }
    glGenerateMipmap(GL_TEXTURE_2D); { u8 d[4]; glGetTexImage(GL_TEXTURE_2D, 5, GL_RGBA, GL_UNSIGNED_BYTE, d); check("mipmap generation", abs(int(d[0]) - 128) < 3 && !d[1]); if (abs(int(d[0]) - 128) >= 3) say("  got %d", d[0]); }
    glDeleteTextures(1, &gen);

    GLuint cube; glGenTextures(1, &cube); glBindTexture(GL_TEXTURE_CUBE_MAP, cube);
    for (int f = 0; f < 6; f++) { std::vector<u8> d(8 * 8 * 4); for (int i = 0; i < 64; i++) { d[size_t(i * 4)] = u8(f * 40); d[size_t(i * 4 + 1)] = u8(i % 8 * 30); d[size_t(i * 4 + 2)] = u8(i / 8 * 30); d[size_t(i * 4 + 3)] = 255; } glTexImage2D(GLenum(GL_TEXTURE_CUBE_MAP_POSITIVE_X + f), 0, GL_RGBA8, 8, 8, 0, GL_RGBA, GL_UNSIGNED_BYTE, d.data()); }
    glTexParameteri(GL_TEXTURE_CUBE_MAP, GL_TEXTURE_MIN_FILTER, GL_NEAREST); glTexParameteri(GL_TEXTURE_CUBE_MAP, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    GLuint cp = program(quad_vs, "uniform samplerCube t; uniform vec3 d; out vec4 o; void main() { o = texture(t, d); }"); glUseProgram(cp); ok = true;
    struct { float d[3]; int f, u, v; } dirs[] = {{{1, 0.3f, 0.3f}, 0, 2, 2}, {{-1, 0.3f, 0.3f}, 1, 5, 2}, {{0.3f, 1, 0.3f}, 2, 5, 5}, {{0.3f, -1, 0.3f}, 3, 5, 2}, {{0.3f, 0.3f, 1}, 4, 5, 2}, {{0.3f, 0.3f, -1}, 5, 2, 2}};
    for (auto& d : dirs) { glUniform3fv(glGetUniformLocation(cp, "d"), 1, d.d); target(); quad(cp, -1, -1, 1, 1); read(); ok &= want(9, 9, float(d.f * 40) / 255, float(d.u * 30) / 255, float(d.v * 30) / 255, 1); }
    check("cube map faces", ok); glDeleteTextures(1, &cube); glDeleteProgram(cp);

    GLuint t3; glGenTextures(1, &t3); glBindTexture(GL_TEXTURE_3D, t3); { std::vector<u8> d(20 * 12 * 9 * 4); for (int i = 0; i < 20 * 12 * 9; i++) { d[size_t(i * 4)] = u8(i % 20 * 10); d[size_t(i * 4 + 1)] = u8(i / 20 % 12 * 10); d[size_t(i * 4 + 2)] = u8(i / 240 * 20); d[size_t(i * 4 + 3)] = 255; } glTexImage3D(GL_TEXTURE_3D, 0, GL_RGBA8, 20, 12, 9, 0, GL_RGBA, GL_UNSIGNED_BYTE, d.data()); }
    glTexParameteri(GL_TEXTURE_3D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    GLuint p3 = program(quad_vs, "uniform sampler3D t; out vec4 o; void main() { o = gl_FragCoord.x < 32 ? texelFetch(t, ivec3(13, 7, 6), 0) : textureLod(t, vec3(13.5/20, 7.5/12, 7.0/9), 0); }"); target(); quad(p3, -1, -1, 1, 1); read();
    check("3D texture", want(3, 3, 130 / 255.f, 70 / 255.f, 120 / 255.f, 1) && want(50, 3, 130 / 255.f, 70 / 255.f, 130 / 255.f, 1)); glDeleteTextures(1, &t3); glDeleteProgram(p3);

    GLuint ta; glGenTextures(1, &ta); glBindTexture(GL_TEXTURE_2D_ARRAY, ta); { std::vector<float> d(40 * 24 * 5); for (int i = 0; i < 40 * 24 * 5; i++) d[size_t(i)] = float(i); glTexStorage3D(GL_TEXTURE_2D_ARRAY, 1, GL_R32F, 40, 24, 5); glTexSubImage3D(GL_TEXTURE_2D_ARRAY, 0, 0, 0, 0, 40, 24, 5, GL_RED, GL_FLOAT, d.data()); }
    GLuint pa = program(quad_vs, "uniform sampler2DArray t; out vec4 o; void main() { o = vec4(textureLod(t, vec3(17.5/40, 9.5/24, 3), 0).r, textureSize(t, 0)); }"); target(GL_RGBA32F); quad(pa, -1, -1, 1, 1); read();
    check("array texture and size query", want(3, 3, 3 * 960 + 9 * 40 + 17, 40, 24, 5)); glDeleteTextures(1, &ta); glDeleteProgram(pa);

    GLuint ds; glGenTextures(1, &ds); glBindTexture(GL_TEXTURE_2D, ds); { float d[4] = {0.2f, 0.4f, 0.6f, 0.8f}; glTexImage2D(GL_TEXTURE_2D, 0, GL_DEPTH_COMPONENT32F, 2, 2, 0, GL_DEPTH_COMPONENT, GL_FLOAT, d); }
    param(GL_TEXTURE_MIN_FILTER, GL_LINEAR); param(GL_TEXTURE_MAG_FILTER, GL_LINEAR); param(GL_TEXTURE_COMPARE_MODE, GL_COMPARE_REF_TO_TEXTURE); param(GL_TEXTURE_COMPARE_FUNC, GL_LEQUAL);
    GLuint ps = program(quad_vs, "uniform sampler2DShadow t; out vec4 o; void main() { o = vec4(texture(t, vec3(0.5, 0.5, 0.5)), textureGather(t, vec2(0.5), 0.5).xyz); }"); target(); quad(ps, -1, -1, 1, 1); read();
    check("shadow comparison and gather", want(3, 3, 0.5f, 1, 1, 0)); glDeleteTextures(1, &ds); glDeleteProgram(ps);

    {   // depth drawn to a texture, then sampled
        GLuint slope = program("void main() { vec2 p = vec2(gl_VertexID & 1, gl_VertexID >> 1); gl_Position = vec4(p * 2 - 1, p.x * 2 - 1, 1); }", "void main() {}");
        GLuint show = program(quad_vs, "uniform sampler2D t; in vec2 uv; out vec4 o; void main() { o = vec4(texture(t, uv).r); }");
        bool ok = true;
        for (GLenum f : {GL_DEPTH_COMPONENT24, GL_DEPTH24_STENCIL8, GL_DEPTH_COMPONENT16, GL_DEPTH_COMPONENT32F, GL_DEPTH32F_STENCIL8}) {
            GLuint dt, df; glGenTextures(1, &dt); glBindTexture(GL_TEXTURE_2D, dt); glTexStorage2D(GL_TEXTURE_2D, 1, f, N, N); param(GL_TEXTURE_MIN_FILTER, GL_NEAREST); param(GL_TEXTURE_MAG_FILTER, GL_NEAREST);
            glGenFramebuffers(1, &df); glBindFramebuffer(GL_FRAMEBUFFER, df);
            glFramebufferTexture(GL_FRAMEBUFFER, f == GL_DEPTH24_STENCIL8 || f == GL_DEPTH32F_STENCIL8 ? GL_DEPTH_STENCIL_ATTACHMENT : GL_DEPTH_ATTACHMENT, dt, 0); glDrawBuffer(GL_NONE);
            glViewport(0, 0, N, N); glClearDepth(1); glClear(GL_DEPTH_BUFFER_BIT); glEnable(GL_DEPTH_TEST); glUseProgram(slope); quad(); glDisable(GL_DEPTH_TEST);
            target(GL_RGBA32F); quad(show, -1, -1, 1, 1); read();
            for (int x : {0, 13, 40, 63}) ok &= want(x, 20, (float(x) + 0.5f) / N, (float(x) + 0.5f) / N, (float(x) + 0.5f) / N, (float(x) + 0.5f) / N, 1e-4f);
            glDeleteFramebuffers(1, &df); glDeleteTextures(1, &dt);
        }
        check("sampling depth in every depth format", ok); glDeleteProgram(slope); glDeleteProgram(show);
    }

    // Compressed blocks with hand-made contents: BC1 (red, blue end points) and BC3 alpha ramp
    static const u8 bc1[8] = {0x00, 0xf8, 0x1f, 0x00, 0xe4, 0xe4, 0xe4, 0xe4};
    GLuint bc; glGenTextures(1, &bc); glBindTexture(GL_TEXTURE_2D, bc); glCompressedTexImage2D(GL_TEXTURE_2D, 0, 0x83F1, 4, 4, 0, 8, bc1); param(GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    GLuint pb = program(quad_vs, "uniform sampler2D t; out vec4 o; void main() { o = texelFetch(t, ivec2(gl_FragCoord.xy) / 16, 0); }"); target(); quad(pb, -1, -1, 1, 1); read();
    check("compressed texture", want(3, 3, 1, 0, 0, 1) && want(20, 3, 0, 0, 1, 1) && want(40, 3, 2 / 3.f, 0, 1 / 3.f, 1) && want(60, 3, 1 / 3.f, 0, 2 / 3.f, 1)); glDeleteTextures(1, &bc);

    // Expected texels come from independent decoders.
    struct { const char* name; GLenum format; int w, h, bytes; u8 data[16]; int x[2], y[2]; float want[2][4]; } blocks[] = {
        {"ETC2 texture", 0x9274, 4, 4, 8, {0xf8, 0xc2, 0xbe, 0xcf, 0x93, 0x1a, 0xed, 0x15}, {2, 0}, {1, 3}, {{0.87059f, 0.64706f, 0.61176f, 1}, {0.94902f, 0.78824f, 0.62745f, 1}}},
        {"ETC2 texture with alpha", 0x9278, 4, 4, 16, {0xf5, 0xd3, 0xef, 0x2d, 0x05, 0x9d, 0x9f, 0x3c, 0x36, 0xec, 0x6d, 0x2e, 0xc7, 0x52, 0x20, 0xcd}, {2, 0}, {1, 3}, {{0.07843f, 0.75686f, 0.27059f, 1}, {0.25882f, 1, 0.48627f, 0.6549f}}},
        {"EAC two-channel texture", 0x9272, 4, 4, 16, {0x07, 0x29, 0x0b, 0x55, 0x3b, 0x68, 0xe1, 0x6e, 0xe2, 0xc9, 0x08, 0x9f, 0x1a, 0x1b, 0xa3, 0x7a}, {2, 0}, {1, 3}, {{0, 1, 0, 1}, {0.06058f, 0.65071f, 0, 1}}},
        {"BC6H texture", 0x8E8F, 4, 4, 16, {0xfd, 0xc4, 0x5e, 0x8b, 0xf6, 0x58, 0x20, 0x56, 0x04, 0xab, 0xac, 0x7a, 0xe3, 0xfb, 0x34, 0x6f}, {2, 0}, {1, 3}, {{0.23132f, 0.22571f, 0.29028f, 1}, {0.05411f, 0.41333f, 0.34326f, 1}}},
        {"ASTC 8x5 texture", 0x93B5, 8, 5, 16, {0x06, 0x80, 0x91, 0x29, 0xc8, 0xb8, 0x65, 0xf0, 0x00, 0xff, 0x01, 0x00, 0xff, 0x00, 0xff, 0x00}, {1, 6}, {2, 2}, {{200 / 255.f, 100 / 255.f, 50 / 255.f, 128 / 255.f}, {20 / 255.f, 220 / 255.f, 120 / 255.f, 1}}},
    };
    for (auto& b : blocks) {       // three blocks wide and two high, so block addressing counts too
        std::vector<u8> d;
        for (int i = 0; i < 6; i++) d.insert(d.end(), b.data, b.data + b.bytes);
        glGenTextures(1, &bc); glBindTexture(GL_TEXTURE_2D, bc); glCompressedTexImage2D(GL_TEXTURE_2D, 0, b.format, b.w * 3, b.h * 2, 0, GLsizei(d.size()), d.data()); param(GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        GLuint p1 = program(quad_vs, "uniform sampler2D t; out vec4 o; void main() { o = texelFetch(t, ivec2(gl_FragCoord.xy), 0); }"); target(); quad(p1, -1, -1, 1, 1); read();
        bool ok = true;
        for (int i = 0; i < 2; i++) { auto& w = b.want[i]; ok &= want(b.x[i], b.y[i], w[0], w[1], w[2], w[3]) && want(b.x[i] + 2 * b.w, b.y[i] + b.h, w[0], w[1], w[2], w[3]); }
        check(b.name, ok); glDeleteTextures(1, &bc); glDeleteProgram(p1);
    }
    glDeleteProgram(pb);
}
static void test_framebuffers() {
    GLuint p = program(quad_vs, "uniform vec4 c = vec4(1); out vec4 o; void main() { o = c; }");
    bool ok = true;
    for (int s : {2, 4, 8}) {
        target(GL_RGBA8, s); GLuint ms = fbo, mt = color; fbo = color = 0; glEnable(GL_MULTISAMPLE);
        GLuint tri = program("void main() { vec2 v[3] = vec2[](vec2(-1,-1), vec2(1,-1), vec2(-1,1)); gl_Position = vec4(v[gl_VertexID], 0, 1); }", "out vec4 o; void main() { o = vec4(1); }"); glUseProgram(tri); glDrawArrays(GL_TRIANGLES, 0, 3); glDeleteProgram(tri);
        target(); glBindFramebuffer(GL_READ_FRAMEBUFFER, ms); glBlitFramebuffer(0, 0, N, N, 0, 0, N, N, GL_COLOR_BUFFER_BIT, GL_NEAREST); glBindFramebuffer(GL_FRAMEBUFFER, fbo); read();
        float d = at(20, 43).c[0];
        if (!(want(5, 5, 1, 1, 1, 1) && want(60, 60, 0, 0, 0, 0) && d > 0.2f && d < 0.8f)) { say("  %d samples: diagonal %g", s, d); ok = false; }
        glDeleteFramebuffers(1, &ms); glDeleteTextures(1, &mt);
    }
    check("multisampling and resolve", ok);
    target(); quad(p, -1, -1, 0, 0); GLuint src = fbo, st = color; fbo = color = 0; target(); glBindFramebuffer(GL_READ_FRAMEBUFFER, src);
    glBlitFramebuffer(0, 0, N, N, N, N, N / 2, N / 2, GL_COLOR_BUFFER_BIT, GL_NEAREST); glBindFramebuffer(GL_FRAMEBUFFER, fbo); read();
    check("scaled and flipped blit", count(1, 1, 1, 1) == 256 && want(63, 63, 1, 1, 1, 1) && want(48, 48, 1, 1, 1, 1) && want(47, 47, 0, 0, 0, 0));
    glBindTexture(GL_TEXTURE_2D, color); glBindFramebuffer(GL_READ_FRAMEBUFFER, src); glCopyTexSubImage2D(GL_TEXTURE_2D, 0, 0, 20, 0, 0, 32, 32); glBindFramebuffer(GL_FRAMEBUFFER, fbo); read();
    check("copy to texture", want(0, 20, 1, 1, 1, 1) && want(31, 47, 1, 1, 1, 1) && want(32, 21, 0, 0, 0, 0));
    glDeleteFramebuffers(1, &src); glDeleteTextures(1, &st);
    GLuint pbo; glGenBuffers(1, &pbo); glBindBuffer(GL_PIXEL_PACK_BUFFER, pbo); glBufferData(GL_PIXEL_PACK_BUFFER, N * N * 4, nullptr, GL_STREAM_READ); glReadPixels(0, 0, N, N, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
    u32* m = static_cast<u32*>(glMapBufferRange(GL_PIXEL_PACK_BUFFER, 0, N * N * 4, GL_MAP_READ_BIT)); check("read into a buffer", m && m[20 * N] == 0xffffffff && m[21 * N + 40] == 0); glUnmapBuffer(GL_PIXEL_PACK_BUFFER); glBindBuffer(GL_PIXEL_PACK_BUFFER, 0); glDeleteBuffers(1, &pbo);
    GLuint layered, lf; glGenTextures(1, &layered); glBindTexture(GL_TEXTURE_2D_ARRAY, layered); glTexStorage3D(GL_TEXTURE_2D_ARRAY, 1, GL_RGBA8, N, N, 3); glGenFramebuffers(1, &lf); glBindFramebuffer(GL_FRAMEBUFFER, lf); glFramebufferTexture(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, layered, 0); glClearColor(0, 0, 1, 1); glClear(GL_COLOR_BUFFER_BIT);
    GLuint gs = link({compile(GL_VERTEX_SHADER, "void main() { gl_Position = vec4(gl_VertexID & 1, gl_VertexID >> 1, 0, 0.5) * 2 - 1; gl_Position.w = 1; }"),
        compile(GL_GEOMETRY_SHADER, "layout(triangles, invocations = 2) in; layout(triangle_strip, max_vertices = 3) out; flat out int g; void main() { for (int i = 0; i < 3; i++) { gl_Layer = gl_InvocationID + 1; g = gl_InvocationID; gl_Position = gl_in[i].gl_Position * vec4(2,2,1,1); EmitVertex(); } EndPrimitive(); }"),
        compile(GL_FRAGMENT_SHADER, "flat in int g; out vec4 o; void main() { o = vec4(1, g, 0, 1); }")});
    glUseProgram(gs); glDrawArrays(GL_TRIANGLE_STRIP, 0, 4); ok = true;
    for (int l = 0; l < 3; l++) { glFramebufferTextureLayer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, layered, 0, l); read(); ok &= l == 0 ? all(0, 0, 1, 1) : want(30, 30, 1, l == 2, 0, 1); }
    check("geometry shader with layers", ok); glDeleteFramebuffers(1, &lf); glDeleteTextures(1, &layered); glDeleteProgram(gs); glDeleteProgram(p); glClearColor(0, 0, 0, 0);
}
static void test_geometry() {
    // Attributes, strides, instancing, base vertex, restart
    struct V { float x, y; s16 n[2]; u8 c[4]; u32 packed; } v[8];
    for (int i = 0; i < 8; i++) v[i] = {float(i & 1) * 0.5f - 1, float(i >> 1 & 1) * 0.5f - 1, {s16(32767), s16(-32767)}, {255, 128, 0, 51}, 1023u | 512u << 20 | 3u << 30};
    GLuint vb, ib, inst; glGenBuffers(1, &vb); glBindBuffer(GL_ARRAY_BUFFER, vb); glBufferData(GL_ARRAY_BUFFER, sizeof v, v, GL_STATIC_DRAW);
    auto off = [](size_t o) { return reinterpret_cast<const void*>(o); };
    glVertexAttribPointer(0, 2, GL_FLOAT, 0, sizeof(V), nullptr); glVertexAttribPointer(1, 2, GL_SHORT, 1, sizeof(V), off(8)); glVertexAttribPointer(2, 4, GL_UNSIGNED_BYTE, 1, sizeof(V), off(12)); glVertexAttribPointer(3, 4, GL_UNSIGNED_INT_2_10_10_10_REV, 1, sizeof(V), off(16)); glVertexAttribIPointer(5, 4, GL_UNSIGNED_BYTE, sizeof(V), off(12));
    float ofs[] = {0, 0, 1, 0, 0, 1, 1, 1}; glGenBuffers(1, &inst); glBindBuffer(GL_ARRAY_BUFFER, inst); glBufferData(GL_ARRAY_BUFFER, sizeof ofs, ofs, GL_STATIC_DRAW); glVertexAttribPointer(4, 2, GL_FLOAT, 0, 0, nullptr); glVertexAttribDivisor(4, 1);
    for (GLuint i = 0; i < 6; i++) glEnableVertexAttribArray(i);
    GLuint p = program("layout(location=0) in vec2 a; layout(location=1) in vec2 n; layout(location=2) in vec4 c; layout(location=3) in vec4 k; layout(location=4) in vec2 o; layout(location=5) in uvec4 u; flat out vec4 d; flat out uvec4 e; out vec4 f; void main() { d = c; e = u; f = vec4(n, k.xz); gl_Position = vec4(a + o, 0, 1); }",
        "flat in vec4 d; flat in uvec4 e; in vec4 f; out vec4 r; void main() { bool ok = e == uvec4(255,128,0,51) && all(lessThan(abs(d - vec4(e) / 255.0), vec4(1e-5))) && all(lessThan(abs(f - vec4(1, -1, 1, 512.0/1023)), vec4(1e-4))); r = ok ? vec4(0,1,0,1) : vec4(1,0,0,1); }");
    glUseProgram(p); target(); glDrawArraysInstanced(GL_TRIANGLE_STRIP, 0, 4, 4); read();
    check("vertex formats and instancing", count(0, 1, 0, 1) == 4 * 256 && want(0, 0, 0, 1, 0, 1) && want(33, 33, 0, 1, 0, 1) && want(20, 20, 0, 0, 0, 0));
    u16 idx[] = {0, 1, 2, 3, 0xffff, 0, 1, 2}; glGenBuffers(1, &ib); glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ib); glBufferData(GL_ELEMENT_ARRAY_BUFFER, sizeof idx, idx, GL_STATIC_DRAW); glEnable(GL_PRIMITIVE_RESTART); glPrimitiveRestartIndex(0xffff);
    target(); glDrawElementsInstancedBaseVertexBaseInstance(GL_TRIANGLE_STRIP, 8, GL_UNSIGNED_SHORT, nullptr, 1, 4, 3); glDisable(GL_PRIMITIVE_RESTART); read();
    check("indexed drawing, restart, base vertex and instance", count(0, 1, 0, 1) == 256 && want(33, 33, 0, 1, 0, 1));
    // Instances of one pixel each: later ones cover earlier ones, attributes step every third instance, primitive numbers restart.
    {
        std::vector<float> step(4000); for (size_t i = 0; i < step.size(); i++) step[i] = float(i);
        GLuint sb; glGenBuffers(1, &sb); glBindBuffer(GL_ARRAY_BUFFER, sb); glBufferData(GL_ARRAY_BUFFER, GLsizeiptr(step.size() * 4), step.data(), GL_STATIC_DRAW);
        for (GLuint i = 0; i < 6; i++) if (i != 4) glDisableVertexAttribArray(i);
        glVertexAttribPointer(4, 1, GL_FLOAT, 0, 0, nullptr); glVertexAttribDivisor(4, 3);
        const char* vert = "layout(location=4) in float st; flat out ivec2 d; void main() { int n = gl_InstanceID % 4096; vec2 c = vec2(gl_VertexID & 1, gl_VertexID >> 1); d = ivec2(gl_InstanceID, int(st)); gl_Position = vec4((vec2(n % 64, n / 64) + c) / 32.0 - 1.0, 0, 1); }";
        for (int number = 0; number < 2; number++) {
            std::string frag = std::string("flat in ivec2 d; out vec4 r; void main() { bool ok = d.y == d.x / 3 && d.x >= 4096") + (number ? " && gl_PrimitiveID < 2" : "") + "; r = vec4(ok ? 1 : 0, (d.x & 63) / 255.0, (d.x >> 6 & 63) / 255.0, 1); }";
            glUseProgram(program(vert, frag.c_str())); target(); glDrawArraysInstanced(GL_TRIANGLE_STRIP, 0, 4, 8192); read();
            bool ok = true;
            for (int y = 0; y < 64; y++) for (int x = 0; x < 64; x++) ok &= want(x, y, 1, float(x) / 255, float(y) / 255, 1, 0.001f);
            check(number ? "many instances with primitive numbers" : "many instances in order", ok);
        }
        glVertexAttribDivisor(4, 1); glDeleteBuffers(1, &sb);
    }
    for (GLuint i = 0; i < 6; i++) glDisableVertexAttribArray(i);
    glVertexAttribDivisor(4, 0); glDeleteBuffers(1, &vb); glDeleteBuffers(1, &ib); glDeleteBuffers(1, &inst); glDeleteProgram(p);
    GLuint pt = program("void main() { gl_PointSize = 8; gl_Position = vec4(gl_VertexID == 0 ? -0.5 : 0.5, 0, 0, 1); }", "out vec4 o; void main() { o = vec4(gl_PointCoord, 0, 1); }"); glEnable(GL_PROGRAM_POINT_SIZE); glUseProgram(pt); target(); glDrawArrays(GL_POINTS, 0, 2); read();
    int n = 0; for (auto& q : img) n += q.c[3] > 0.5f; check("points", n == 128 && want(12, 28, 0.5f / 8, 7.5f / 8, 0, 1, 0.01f) && want(51, 35, 7.5f / 8, 0.5f / 8, 0, 1, 0.01f)); if (n != 128) say("  %d pixels", n); glDisable(GL_PROGRAM_POINT_SIZE); glDeleteProgram(pt);
    GLuint ln = program("void main() { gl_Position = vec4(gl_VertexID == 0 ? -1 : 1, 1.0 / 64, 0, 1); }", "out vec4 o; void main() { o = vec4(1); }"); glUseProgram(ln); target(); glDrawArrays(GL_LINES, 0, 2); read(); n = count(1, 1, 1, 1); check("lines", n >= N - 1 && n <= N && want(20, 32, 1, 1, 1, 1)); glDeleteProgram(ln);
    GLuint cd = program("out float gl_ClipDistance[1]; void main() { vec2 q = vec2(gl_VertexID & 1, gl_VertexID >> 1); gl_Position = vec4(q * 2 - 1, 0, 1); gl_ClipDistance[0] = q.x - 0.25; }", "out vec4 o; void main() { o = vec4(1); }"); glEnable(GL_CLIP_DISTANCE0); glUseProgram(cd); target(); quad(); glDisable(GL_CLIP_DISTANCE0); read();
    check("clip distance", count(1, 1, 1, 1) == N * 48 && want(16, 3, 1, 1, 1, 1) && want(15, 3, 0, 0, 0, 0)); glDeleteProgram(cd);
    GLuint big = program("void main() { vec4 v[3] = vec4[](vec4(-50,-50,0,1), vec4(900,-50,0,1), vec4(0, 900, 0, 1)); gl_Position = v[gl_VertexID]; if (gl_VertexID == 2) gl_Position = vec4(0, 200, 0.5, -0.5); }", "out vec4 o; void main() { o = vec4(1); }"); glUseProgram(big); target(); glDrawArrays(GL_TRIANGLES, 0, 3); read();
    check("clipping behind the viewer", want(32, 32, 1, 1, 1, 1)); glDeleteProgram(big);
    // Tessellation: every level combination must cover the patch exactly once.
    glEnable(GL_BLEND); glBlendFunc(GL_ONE, GL_ONE); bool ok = true;
    for (int shape = 0; shape < 2; shape++) for (const char* sp : {"equal_spacing", "fractional_even_spacing", "fractional_odd_spacing"}) {
        std::string tes = std::string("layout(") + (shape ? "quads" : "triangles") + ", " + sp + ", ccw) in; void main() { " + (shape ? "gl_Position = vec4(gl_TessCoord.xy * 2 - 1, 0, 1);" : "gl_Position = gl_TessCoord.x * gl_in[0].gl_Position + gl_TessCoord.y * gl_in[1].gl_Position + gl_TessCoord.z * gl_in[2].gl_Position;") + " }";
        GLuint tp = link({compile(GL_VERTEX_SHADER, "void main() { vec2 v[3] = vec2[](vec2(-1,-1), vec2(3,-1), vec2(-1,3)); gl_Position = vec4(v[gl_VertexID], 0, 1); }"),
            compile(GL_TESS_CONTROL_SHADER, "layout(vertices = 3) out; uniform vec4 lv; patch out float x; void main() { gl_out[gl_InvocationID].gl_Position = gl_in[gl_InvocationID].gl_Position; barrier(); if (gl_InvocationID == 0) { gl_TessLevelOuter = float[](lv.x, lv.y, lv.z, lv.x + 1); gl_TessLevelInner = float[](lv.w, lv.y); x = 1; } }"),
            compile(GL_TESS_EVALUATION_SHADER, tes), compile(GL_FRAGMENT_SHADER, "out vec4 o; void main() { o = vec4(gl_FrontFacing ? 0.25 : 1.0); }")});
        glUseProgram(tp); glPatchParameteri(GL_PATCH_VERTICES, 3);
        const float lv[][4] = {{1, 1, 1, 1}, {4, 4, 4, 4}, {2, 7, 3, 5.5f}, {1, 9, 1, 1}, {3.3f, 1.2f, 6.7f, 2.4f}};
        for (auto& l : lv) { glUniform4fv(glGetUniformLocation(tp, "lv"), 1, l); target(); glDrawArrays(GL_PATCHES, 0, 3); read(); if (!all(0.25f, 0.25f, 0.25f, 0.25f)) { say("  %s levels %g %g %g %g", sp, l[0], l[1], l[2], l[3]); ok = false; } }
        glDeleteProgram(tp);
    }
    check("tessellation covers patches exactly once", ok); glDisable(GL_BLEND);
}
static void test_shader_math() {
    // Results are compared inside the shader with values computed by this program on the CPU.
    float a = 1.7f, b = -0.35f, c = 3.25f; int i = -77, j = 13; u32 u = 0xdeadbeef;
    std::string fs = "uniform float a, b, c; uniform int i, j; uniform uint u; uniform int n; uniform sampler2D dummy; layout(location=0) out vec4 o; uniform float ef[24]; uniform int ei[24];"
        "int fact(int k) { int r = 1; while (k > 1) { r *= k; k--; } return r; }"
        "void main() { float f[24]; int g[24]; int px = int(gl_FragCoord.x);"
        "f[0]=sin(a); f[1]=cos(a); f[2]=tan(b); f[3]=exp(b); f[4]=log(a); f[5]=pow(a,c); f[6]=sqrt(c); f[7]=inversesqrt(c); f[8]=atan(b,a); f[9]=asin(b); f[10]=floor(b); f[11]=fract(b); f[12]=mod(b,a); f[13]=mix(a,b,0.3); f[14]=smoothstep(b,c,a); f[15]=round(c+0.3); f[16]=length(vec3(a,b,c)); f[17]=dot(vec3(a,b,c),vec3(c,a,b)); f[18]=determinant(mat3(a,b,c,b,c,a,1,2,3)); f[19]=exp2(c); f[20]=float(double(a)*double(c)+double(b)); f[21]=trunc(b*10); f[22]=clamp(a,b,1.0); f[23]=sinh(b);"
        "g[0]=i/j; g[1]=i%j; g[2]=i>>2; g[3]=int(u>>5); g[4]=bitfieldExtract(i,3,9); g[5]=int(bitfieldInsert(u,uint(j),7,6)); g[6]=bitCount(u); g[7]=findMSB(j); g[8]=findLSB(j<<4); g[9]=int(bitfieldReverse(u)); g[10]=fact(j-5); g[11]=min(i,j); g[12]=abs(i); g[13]=int(u/uint(j)); g[14]=int(u%1000u); g[15]=int(floatBitsToUint(a)); g[16]=int(c*1000.0); g[17]=int(packHalf2x16(vec2(a,b))); g[18]=i*j; g[19]=int(u*uint(i)); uint hi, lo; umulExtended(u,0x12345678u,hi,lo); g[20]=int(hi); int hs, ls; imulExtended(i,int(u),hs,ls); g[21]=hs; g[22]=int(uint(-c < 0.0 ? 5 : 6)); g[23]=int(packUnorm4x8(vec4(0.1,0.5,0.9,1.0)));"
        // Paths that differ between neighbouring pixels
        "int loops = 0; for (int k = 0; k < 100; k++) { if (k == px) break; if ((k & 1) == 1) continue; loops += k; } int e = 0; for (int k = 0; k < px; k += 2) e += k; if (px > 60) e = loops; switch (px & 3) { case 0: loops += 1; case 1: loops += 2; break; case 2: loops -= 5; break; default: loops = loops * 2; } int w = (px & 3) == 0 ? e + 3 : (px & 3) == 1 ? e + 2 : (px & 3) == 2 ? e - 5 : e * 2;"
        "bool ok = loops == w; int bad = -1; float got = 0; if (!ok) bad = 99;"
        "for (int k = 0; k < 24; k++) { if (abs(f[k] - ef[k]) > max(abs(ef[k]) * (k == 9 ? 1e-3 : 2e-5), 3e-6)) { bad = k; got = f[k]; } if (g[k] != ei[k]) { bad = 100 + k; got = float(g[k]); } }"
        "o = vec4(bad, got, 0, 1); }";
    GLuint p = program(quad_vs, fs); glUseProgram(p);
    auto loc = [&](const char* s) { return glGetUniformLocation(p, s); };
    glUniform1f(loc("a"), a); glUniform1f(loc("b"), b); glUniform1f(loc("c"), c); glUniform1i(loc("i"), i); glUniform1i(loc("j"), j); glUniform1ui(loc("u"), u);
    float det = a * (c * 3 - a * 2) - b * (b * 3 - a * 1) + c * (b * 2 - c * 1), sm = (a - b) / (c - b);
    float ef[24] = {sinf(a), cosf(a), tanf(b), expf(b), logf(a), powf(a, c), sqrtf(c), 1 / sqrtf(c), atan2f(b, a), asinf(b), floorf(b), b - floorf(b), b - a * floorf(b / a), a + (b - a) * 0.3f, sm * sm * (3 - 2 * sm), roundf(c + 0.3f), sqrtf(a * a + b * b + c * c), a * c + b * a + c * b, det, exp2f(c), float(double(a) * c + b), truncf(b * 10), 1, sinhf(b)};
    u32 rev = 0; for (int k = 0; k < 32; k++) if (u >> k & 1) rev |= 1u << (31 - k);
    int ei[24] = {i / j, i % j, i >> 2, int(u >> 5), (i << 20) >> 23, int((u & ~(63u << 7)) | u32(j) << 7), __builtin_popcount(u), 3, 4, int(rev), 40320, i, 77, int(u / 13u), int(u % 1000u), int(__builtin_bit_cast(u32, a)), 3250, 0, i * j, int(u * u32(i)), int(u64(u) * 0x12345678u >> 32), int(s64(i) * s32(u) >> 32), 5, 0};
    { __fp16 h0 = __fp16(a), h1 = __fp16(b); u16 x, y; memcpy(&x, &h0, 2); memcpy(&y, &h1, 2); ei[17] = int(u32(y) << 16 | x); ei[23] = int(26u | 128u << 8 | 230u << 16 | 255u << 24); }
    glUniform1fv(loc("ef"), 24, ef); glUniform1iv(loc("ei"), 24, ei); target(GL_RGBA32F); quad(p, -1, -1, 1, 1); read(); bool ok = true;
    for (int x = 0; x < N && ok; x++) if (at(x, 9).c[0] != -1) { int k = int(at(x, 9).c[0]); say("  item %d at pixel %d: got %.9g, expected %.9g", k, x, at(x, 9).c[1], k < 24 ? ef[k] : k < 124 && k >= 100 ? float(ei[k - 100]) : 0); ok = false; }
    check("shader arithmetic and control flow", ok); glDeleteProgram(p);
    GLuint dp = program(quad_vs, "in vec2 uv; out vec4 o; void main() { o = vec4(dFdx(uv.x) * 64, dFdy(uv.y * uv.y) * 4096, fwidth(uv.x + uv.y) * 32, 1); }"); target(GL_RGBA32F); quad(dp, -1, -1, 1, 1); read(); check("derivatives", want(20, 20, 1, 42, 1, 1, 1e-3f)); glDeleteProgram(dp);
}
static void test_compute() {
    GLuint p = link({compile(GL_COMPUTE_SHADER, "layout(local_size_x = 10, local_size_y = 7) in; layout(std430, binding = 0) buffer A { uint total; uint hist[7]; uint data[]; }; shared uint s; shared uint v[70];"
        "void main() { if (gl_LocalInvocationIndex == 0) s = 0; barrier(); atomicAdd(s, gl_LocalInvocationIndex); v[gl_LocalInvocationIndex] = gl_GlobalInvocationID.x; barrier(); uint n = v[(gl_LocalInvocationIndex + 11) % 70];"
        "atomicAdd(total, 1); atomicMax(hist[gl_LocalInvocationID.y], gl_GlobalInvocationID.x); data[gl_GlobalInvocationID.y * 30 + gl_GlobalInvocationID.x] = s * 1000 + n; }")}), b;
    glGenBuffers(1, &b); glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, b); std::vector<u32> z(8 + 30 * 14, 0); glBufferData(GL_SHADER_STORAGE_BUFFER, GLsizeiptr(z.size() * 4), z.data(), GL_DYNAMIC_COPY);
    glUseProgram(p); glDispatchCompute(3, 2, 1); glMemoryBarrier(GL_ALL_BARRIER_BITS); glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, GLsizeiptr(z.size() * 4), z.data());
    bool ok = z[0] == 420; for (int k = 0; k < 7; k++) ok &= z[size_t(1 + k)] == 29;
    for (u32 y = 0; y < 14; y++) for (u32 x = 0; x < 30; x++) { u32 l = y % 7 * 10 + x % 10, nx = x / 10 * 10 + (l + 11) % 70 % 10, e = 2415 * 1000 + nx; if (z[8 + y * 30 + x] != e) { if (ok) say("  (%u,%u): %u, expected %u", x, y, z[8 + y * 30 + x], e); ok = false; } }
    if (z[0] != 420) say("  total %u", z[0]);
    check("compute shader with barriers and atomics", ok); glDeleteProgram(p); glDeleteBuffers(1, &b);
    GLuint im = link({compile(GL_COMPUTE_SHADER, "layout(local_size_x = 8, local_size_y = 8) in; layout(rgba8, binding = 0) uniform writeonly image2D a; layout(r32ui, binding = 1) uniform uimage2D c; void main() { ivec2 q = ivec2(gl_GlobalInvocationID.xy); imageStore(a, q, vec4(q / 64.0, 0, 1)); imageAtomicAdd(c, q / 32, 1u); }")}), cnt;
    glGenTextures(1, &cnt); glBindTexture(GL_TEXTURE_2D, cnt); glTexStorage2D(GL_TEXTURE_2D, 1, GL_R32UI, 2, 2); u32 zero[4] = {}; glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 2, 2, GL_RED_INTEGER, GL_UNSIGNED_INT, zero);
    target(); glBindImageTexture(0, color, 0, 0, 0, GL_WRITE_ONLY, GL_RGBA8); glBindImageTexture(1, cnt, 0, 0, 0, GL_READ_WRITE, GL_R32UI); glUseProgram(im); glDispatchCompute(8, 8, 1); glMemoryBarrier(GL_ALL_BARRIER_BITS); read();
    glBindTexture(GL_TEXTURE_2D, cnt); u32 got[4]; glGetTexImage(GL_TEXTURE_2D, 0, GL_RED_INTEGER, GL_UNSIGNED_INT, got);
    check("image store and atomics", want(16, 48, 0.25f, 0.75f, 0, 1) && want(63, 1, 63 / 64.f, 1 / 64.f, 0, 1) && got[0] == 1024 && got[3] == 1024); if (got[0] != 1024) say("  counts %u %u %u %u", got[0], got[1], got[2], got[3]); glDeleteProgram(im); glDeleteTextures(1, &cnt);
    GLuint tf = glCreateProgram(), vs = compile(GL_VERTEX_SHADER, "out vec4 r; void main() { r = vec4(gl_VertexID, gl_VertexID * 2, 5, gl_InstanceID); gl_Position = vec4(0); }"), tb; glAttachShader(tf, vs); const char* names[] = {"r"}; glTransformFeedbackVaryings(tf, 1, names, GL_INTERLEAVED_ATTRIBS); glLinkProgram(tf); glUseProgram(tf);
    glGenBuffers(1, &tb); glBindBufferBase(GL_TRANSFORM_FEEDBACK_BUFFER, 0, tb); glBufferData(GL_TRANSFORM_FEEDBACK_BUFFER, 16 * 6, nullptr, GL_DYNAMIC_COPY); glEnable(GL_RASTERIZER_DISCARD); glBeginTransformFeedback(GL_TRIANGLES); glDrawArrays(GL_TRIANGLES, 0, 6); glEndTransformFeedback(); glDisable(GL_RASTERIZER_DISCARD);
    float f[24] = {}; glGetBufferSubData(GL_TRANSFORM_FEEDBACK_BUFFER, 0, sizeof f, f); if (f[4] != 1) say("  %g %g %g %g %g", f[4], f[5], f[6], f[20], f[22]); check("transform feedback", f[4] == 1 && f[5] == 2 && f[22] == 5 && f[20] == 5); glDeleteProgram(tf); glDeleteShader(vs); glDeleteBuffers(1, &tb);
}
int main() {
    EGLDisplay d = eglGetDisplay(EGL_DEFAULT_DISPLAY);
    eglInitialize(d, nullptr, nullptr); eglBindAPI(EGL_OPENGL_API);
    EGLConfig cfg; EGLint n; static const EGLint ca[] = {EGL_RENDERABLE_TYPE, EGL_OPENGL_BIT, EGL_RED_SIZE, 8, EGL_GREEN_SIZE, 8, EGL_BLUE_SIZE, 8, EGL_ALPHA_SIZE, 8, EGL_NONE};
    eglChooseConfig(d, ca, &cfg, 1, &n);
    EGLSurface s = eglCreateWindowSurface(d, cfg, nwindowGetDefault(), nullptr);
    static const EGLint xa[] = {EGL_CONTEXT_OPENGL_PROFILE_MASK_KHR, EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT_KHR, EGL_CONTEXT_MAJOR_VERSION_KHR, 4, EGL_CONTEXT_MINOR_VERSION_KHR, 3, EGL_NONE};
    EGLContext x = eglCreateContext(d, cfg, EGL_NO_CONTEXT, xa);
    eglMakeCurrent(d, s, s, x);
    if (!x || !gladLoadGL()) { say("FAIL no OpenGL context"); return 1; }
    say("%s", glGetString(GL_RENDERER));
    glGenVertexArrays(1, &vao); glBindVertexArray(vao);
    test_basics(); test_depth_stencil(); test_formats(); test_textures(); test_framebuffers(); test_geometry(); test_shader_math(); test_compute();
    // The screen itself: green when everything passed.
    glBindFramebuffer(GL_FRAMEBUFFER, 0); glViewport(0, 0, 1280, 720); glClearColor(failures ? 0.8f : 0, failures ? 0 : 0.6f, 0, 1); glClear(GL_COLOR_BUFFER_BIT); eglSwapBuffers(d, s); svcSleepThread(50000000);
    say("DONE failures=%d passes=%d", failures, passes);
    eglMakeCurrent(d, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT); eglDestroyContext(d, x); eglDestroySurface(d, s); eglTerminate(d);
    return 0;
}
