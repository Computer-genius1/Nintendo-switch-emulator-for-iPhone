// A small game-like scene at 720p: a shadow map, textured and lit objects, blended glow, and an overlay.
// Every frame depends only on its number, so pictures can be compared. Draws FRAMES frames and quits.
#include <EGL/egl.h>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <glad/glad.h>
#include <switch.h>
#include <vector>

constexpr int FRAMES = 60, W = 1280, H = 720, SHADOW = 1024;
static void say(const char* f, ...) { char b[400]; va_list a; va_start(a, f); int n = vsnprintf(b, sizeof b, f, a); va_end(a); svcOutputDebugString(b, n < 400 ? n : 399); }
struct M { float m[16] = {}; };
static M mul(const M& a, const M& b) { M r; for (int c = 0; c < 4; c++) for (int i = 0; i < 4; i++) for (int k = 0; k < 4; k++) r.m[c * 4 + i] += a.m[k * 4 + i] * b.m[c * 4 + k]; return r; }
static M perspective(float f, float aspect, float n, float z) { M r; r.m[0] = f / aspect; r.m[5] = f; r.m[10] = (z + n) / (n - z); r.m[11] = -1; r.m[14] = 2 * z * n / (n - z); return r; }
static M ortho(float s, float n, float z) { M r; r.m[0] = r.m[5] = 1 / s; r.m[10] = -2 / (z - n); r.m[14] = -(z + n) / (z - n); r.m[15] = 1; return r; }
static M look(float ex, float ey, float ez) {      // at the origin
    float l = std::sqrt(ex * ex + ey * ey + ez * ez), f[3] = {-ex / l, -ey / l, -ez / l}, s[3] = {-f[2], 0, f[0]}, q = std::sqrt(s[0] * s[0] + s[2] * s[2]);
    s[0] /= q; s[2] /= q;
    float u[3] = {s[1] * f[2] - s[2] * f[1], s[2] * f[0] - s[0] * f[2], s[0] * f[1] - s[1] * f[0]};
    M r;
    for (int i = 0; i < 3; i++) { r.m[i * 4] = s[i]; r.m[i * 4 + 1] = u[i]; r.m[i * 4 + 2] = -f[i]; }
    r.m[14] = -l; r.m[15] = 1;
    return r;
}
static M place(float x, float y, float z, float size, float turn) { M r; float c = std::cos(turn) * size, s = std::sin(turn) * size; r.m[0] = c; r.m[2] = -s; r.m[5] = size; r.m[8] = s; r.m[10] = c; r.m[12] = x; r.m[13] = y; r.m[14] = z; r.m[15] = 1; return r; }
static GLuint program(const char* vs, const char* fs) {
    GLuint p = glCreateProgram();
    for (auto [t, s] : {std::pair{GL_VERTEX_SHADER, vs}, {GL_FRAGMENT_SHADER, fs}}) { GLuint o = glCreateShader(t); glShaderSource(o, 1, &s, nullptr); glCompileShader(o); glAttachShader(p, o); glDeleteShader(o); }
    glLinkProgram(p);
    GLint ok; glGetProgramiv(p, GL_LINK_STATUS, &ok);
    if (!ok) { char l[300]; glGetProgramInfoLog(p, sizeof l, nullptr, l); say("FAIL link: %s", l); }
    return p;
}
struct Mesh { GLuint vao; int count; };
static Mesh mesh(const std::vector<float>& v, const std::vector<u16>& idx) {
    GLuint a, b[2]; glGenVertexArrays(1, &a); glBindVertexArray(a); glGenBuffers(2, b);
    glBindBuffer(GL_ARRAY_BUFFER, b[0]); glBufferData(GL_ARRAY_BUFFER, v.size() * 4, v.data(), GL_STATIC_DRAW);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, b[1]); glBufferData(GL_ELEMENT_ARRAY_BUFFER, idx.size() * 2, idx.data(), GL_STATIC_DRAW);
    for (GLuint i = 0, at = 0; i < 3; at += i == 2 ? 2 : 3, i++) { glVertexAttribPointer(i, i == 2 ? 2 : 3, GL_FLOAT, false, 32, reinterpret_cast<void*>(uintptr_t(at) * 4)); glEnableVertexAttribArray(i); }
    return {a, int(idx.size())};
}
static Mesh ball(int n) {
    std::vector<float> v; std::vector<u16> x;
    for (int i = 0; i <= n; i++) for (int j = 0; j <= 2 * n; j++) {
        float a = 3.14159265f * float(i) / float(n), b = 3.14159265f * float(j) / float(n), p[3] = {std::sin(a) * std::cos(b), std::cos(a), std::sin(a) * std::sin(b)};
        v.insert(v.end(), {p[0], p[1], p[2], p[0], p[1], p[2], float(j) / float(n) * 4, float(i) / float(n) * 4});
        if (i < n && j < 2 * n) { u16 q = u16(i * (2 * n + 1) + j), w = u16(q + 2 * n + 1); for (u16 k : {q, u16(q + 1), w, u16(q + 1), u16(w + 1), w}) x.push_back(k); }
    }
    return mesh(v, x);
}
static GLuint texture(int size, u32 seed, u32 tint) {
    std::vector<u32> p(size_t(size * size));
    for (int y = 0; y < size; y++) for (int x = 0; x < size; x++) {
        seed = seed * 1664525 + 1013904223;
        u32 g = ((x >> 4 ^ y >> 4) & 1 ? 200 : 120) + (seed >> 27);
        p[size_t(y * size + x)] = 0xff000000 | (g * (tint >> 16 & 255) / 255) << 16 | (g * (tint >> 8 & 255) / 255) << 8 | g * (tint & 255) / 255;
    }
    GLuint t; glGenTextures(1, &t); glBindTexture(GL_TEXTURE_2D, t);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, size, size, 0, GL_RGBA, GL_UNSIGNED_BYTE, p.data()); glGenerateMipmap(GL_TEXTURE_2D);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR); glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    return t;
}

int main() {
    EGLDisplay d = eglGetDisplay(EGL_DEFAULT_DISPLAY); eglInitialize(d, nullptr, nullptr); eglBindAPI(EGL_OPENGL_API);
    EGLint ca[] = {EGL_RENDERABLE_TYPE, EGL_OPENGL_BIT, EGL_RED_SIZE, 8, EGL_GREEN_SIZE, 8, EGL_BLUE_SIZE, 8, EGL_ALPHA_SIZE, 8, EGL_DEPTH_SIZE, 24, EGL_NONE}, n, xa[] = {EGL_CONTEXT_MAJOR_VERSION, 4, EGL_CONTEXT_MINOR_VERSION, 3, EGL_NONE};
    EGLConfig cfg; eglChooseConfig(d, ca, &cfg, 1, &n);
    EGLSurface surf = eglCreateWindowSurface(d, cfg, nwindowGetDefault(), nullptr);
    EGLContext ctx = eglCreateContext(d, cfg, EGL_NO_CONTEXT, xa); eglMakeCurrent(d, surf, surf, ctx);
    gladLoadGL(); eglSwapInterval(d, 0);

    GLuint depth_only = program("#version 430\nlayout(location=0) in vec3 p; uniform mat4 mvp; void main() { gl_Position = mvp * vec4(p, 1); }", "#version 430\nvoid main() {}");
    GLuint lit = program("#version 430\nlayout(location=0) in vec3 p; layout(location=1) in vec3 n; layout(location=2) in vec2 t; uniform mat4 model, view, light; out vec3 N, P; out vec2 T; out vec4 L;"
        "void main() { vec4 w = model * vec4(p, 1); P = w.xyz; N = mat3(model) * n; T = t; L = light * w; gl_Position = view * w; }",
        "#version 430\nin vec3 N, P; in vec2 T; in vec4 L; layout(binding=0) uniform sampler2D tex; layout(binding=1) uniform sampler2DShadow map; uniform vec3 eye, sun; out vec4 o;"
        "void main() { vec3 n = normalize(N), v = normalize(eye - P), h = normalize(v + sun); vec3 s = L.xyz * 0.5 + 0.5; float lit = 0; for (int i = 0; i < 4; i++) lit += texture(map, vec3(s.xy + vec2(i & 1, i >> 1) / 1024.0, s.z - 0.004)) * 0.25;"
        " vec3 c = texture(tex, T).rgb; float fog = exp(-0.02 * length(eye - P)); vec3 r = c * (0.25 + 0.75 * lit * max(dot(n, sun), 0)) + lit * pow(max(dot(n, h), 0), 40) * 0.5; o = vec4(mix(vec3(0.5, 0.6, 0.8), r, fog), 1); }");
    GLuint flat = program("#version 430\nuniform vec4 box; out vec2 u; void main() { u = vec2(gl_VertexID & 1, gl_VertexID >> 1); gl_Position = vec4(mix(box.xy, box.zw, u), 0, 1); }",
        "#version 430\nin vec2 u; uniform vec4 color; out vec4 o; void main() { float r = length(u * 2 - 1); o = vec4(color.rgb, color.a * smoothstep(1.0, 0.0, r)); }");
    Mesh sphere = ball(24), ground = mesh({-20, 0, -20, 0, 1, 0, 0, 0, 20, 0, -20, 0, 1, 0, 20, 0, -20, 0, 20, 0, 1, 0, 0, 20, 20, 0, 20, 0, 1, 0, 20, 20}, {0, 2, 1, 1, 2, 3});
    GLuint tex[4] = {texture(256, 1, 0xffffff), texture(256, 2, 0x5080ff), texture(256, 3, 0x60ff80), texture(256, 4, 0xffb060)};
    GLuint map, fbo; glGenTextures(1, &map); glBindTexture(GL_TEXTURE_2D, map); glTexStorage2D(GL_TEXTURE_2D, 1, GL_DEPTH_COMPONENT24, SHADOW, SHADOW);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR); glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR); glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_COMPARE_MODE, GL_COMPARE_REF_TO_TEXTURE);
    glGenFramebuffers(1, &fbo); glBindFramebuffer(GL_FRAMEBUFFER, fbo); glFramebufferTexture(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, map, 0); glDrawBuffer(GL_NONE);
    GLuint blank; glGenVertexArrays(1, &blank);
    auto at = [](GLuint p, const char* s) { return glGetUniformLocation(p, s); };
    float sun[3] = {0.48f, 0.8f, 0.36f};
    M light = mul(ortho(14, 1, 50), look(sun[0] * 25, sun[1] * 25, sun[2] * 25));
    glEnable(GL_CULL_FACE); glEnable(GL_DEPTH_TEST);

    u64 start = 0;
    for (int f = 0; f <= FRAMES; f++) {
        if (f == 1) start = armGetSystemTick();             // the first frame compiles shaders
        float t = float(f) * 0.05f, eye[3] = {std::sin(t * 0.3f) * 14, 6, std::cos(t * 0.3f) * 14};
        M view = mul(perspective(1.6f, float(W) / H, 0.5f, 80), look(eye[0], eye[1], eye[2])), at_place[41];
        for (int i = 0; i < 40; i++) { float a = float(i) * 0.7f + t * 0.2f, r = 2 + float(i) * 0.22f; at_place[i] = place(std::cos(a) * r, 0.8f + 0.5f * std::fabs(std::sin(t + float(i))), std::sin(a) * r, 0.7f, t + float(i)); }
        at_place[40] = place(0, 0, 0, 1, 0);
        glDepthMask(GL_TRUE); glDisable(GL_BLEND); glEnable(GL_DEPTH_TEST);
        glBindFramebuffer(GL_FRAMEBUFFER, fbo); glViewport(0, 0, SHADOW, SHADOW); glClear(GL_DEPTH_BUFFER_BIT); glUseProgram(depth_only);
        for (int i = 0; i < 40; i++) { M m = mul(light, at_place[i]); glUniformMatrix4fv(at(depth_only, "mvp"), 1, false, m.m); glBindVertexArray(sphere.vao); glDrawElements(GL_TRIANGLES, sphere.count, GL_UNSIGNED_SHORT, nullptr); }
        glBindFramebuffer(GL_FRAMEBUFFER, 0); glViewport(0, 0, W, H); glClearColor(0.5f, 0.6f, 0.8f, 1); glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
        glUseProgram(lit); glUniformMatrix4fv(at(lit, "view"), 1, false, view.m); glUniformMatrix4fv(at(lit, "light"), 1, false, light.m); glUniform3fv(at(lit, "eye"), 1, eye); glUniform3fv(at(lit, "sun"), 1, sun);
        glActiveTexture(GL_TEXTURE1); glBindTexture(GL_TEXTURE_2D, map); glActiveTexture(GL_TEXTURE0);
        for (int i = 0; i <= 40; i++) { const Mesh& m = i < 40 ? sphere : ground; glBindTexture(GL_TEXTURE_2D, i < 40 ? tex[1 + i % 3] : tex[0]); glUniformMatrix4fv(at(lit, "model"), 1, false, at_place[i].m); glBindVertexArray(m.vao); glDrawElements(GL_TRIANGLES, m.count, GL_UNSIGNED_SHORT, nullptr); }
        glDisable(GL_DEPTH_TEST); glEnable(GL_BLEND); glUseProgram(flat); glBindVertexArray(blank);
        for (int i = 0; i < 12; i++) {
            float x = std::sin(t + float(i) * 2) * 0.8f, y = std::cos(t * 0.7f + float(i)) * 0.6f;
            glBlendFunc(GL_SRC_ALPHA, i & 1 ? GL_ONE : GL_ONE_MINUS_SRC_ALPHA); glUniform4f(at(flat, "box"), x, y, x + 0.2f, y + 0.3f); glUniform4f(at(flat, "color"), i & 1 ? 1.f : 0.f, 0.5f, 0.2f, 0.5f); glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
        }
        eglSwapBuffers(d, surf);
    }
    glFinish();
    say("SCENE %d frames, GL error %x, guest ms %llu", FRAMES, glGetError(), (unsigned long long)(armTicksToNs(armGetSystemTick() - start) / 1000000));
    svcSleepThread(200000000);
    eglMakeCurrent(d, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT); eglTerminate(d);
}
