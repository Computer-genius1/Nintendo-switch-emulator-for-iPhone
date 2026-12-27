// Firefly Lantern: guide a lantern through the night, gather fireflies, avoid the moths.
// An original demo for the emulator. Everything is drawn in software into a 640x360 buffer.
#include <malloc.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <switch.h>

enum { W = 640, H = 360, FLIES = 7, MOTHS_MAX = 8, RATE = 48000, ABUF = 1600, NBUF = 3 };
typedef struct { float x, y, vx, vy, phase; } Bug;

static u32 background[W * H];
static u8 glow_big[128 * 128], glow_small[32 * 32];
static Bug flies[FLIES], moths[MOTHS_MAX];
static float px, py;
static int score, best, light, moth_count, over, shake;
static u32 rng = 0x1234567;

static float rnd(float n) { rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; return (rng & 0xffff) * n / 65536; }
static u32 rgb(int r, int g, int b) { return RGBA8_MAXALPHA(r, g, b); }
static int min(int a, int b) { return a < b ? a : b; }

// ---- Drawing ----
static u32 add(u32 c, int r, int g, int b) { return rgb(min((c & 255) + r, 255), min((c >> 8 & 255) + g, 255), min((c >> 16 & 255) + b, 255)); }
static void glow(u32* fb, const u8* tex, int size, int cx, int cy, int r, int g, int b) {
    int x0 = cx - size / 2, y0 = cy - size / 2;
    for (int y = 0; y < size; y++) {
        if (y0 + y < 0 || y0 + y >= H) continue;
        u32* d = fb + (y0 + y) * W + x0;
        for (int x = 0; x < size; x++) {
            int a = tex[y * size + x];
            if (a && (unsigned)(x0 + x) < W) d[x] = add(d[x], a * r >> 8, a * g >> 8, a * b >> 8);
        }
    }
}
static void rect(u32* fb, int x, int y, int w, int h, u32 c) {
    for (int j = y < 0 ? 0 : y; j < y + h && j < H; j++) for (int i = x < 0 ? 0 : x; i < x + w && i < W; i++) fb[j * W + i] = c;
}
// 3x5 glyphs, one octal digit per row.
static const u16 digits[10] = {075557, 026227, 071747, 071717, 055711, 074717, 074757, 071111, 075757, 075717};
static const u16 letters[26] = {025755, 065656, 034443, 065556, 074647, 074644, 034553, 055755, 072227, 011152, 055655, 044447, 057755, 065555, 025552, 065644, 025563, 065655, 034216, 072222, 055557, 055552, 055775, 055255, 055222, 071247};
static void text(u32* fb, int x, int y, int s, const char* t, u32 c) {
    for (; *t; t++, x += 4 * s) {
        u16 g = *t >= '0' && *t <= '9' ? digits[*t - '0'] : *t >= 'A' && *t <= 'Z' ? letters[*t - 'A'] : 0;
        for (int i = 0; i < 15; i++) if (g >> (14 - i) & 1) rect(fb, x + i % 3 * s, y + i / 3 * s, s, s, c);
    }
}
static void centered(u32* fb, int y, int s, const char* t, u32 c) { text(fb, (W - (int)strlen(t) * 4 * s + s) / 2, y, s, t, c); }

static void make_textures(void) {
    for (int k = 0; k < 2; k++) {
        int n = k ? 32 : 128; u8* t = k ? glow_small : glow_big;
        for (int y = 0; y < n; y++) for (int x = 0; x < n; x++) {
            float d = hypotf(x - n / 2 + .5f, y - n / 2 + .5f) / (n / 2);
            t[y * n + x] = d < 1 ? (u8)(255 * (1 - d) * (1 - d)) : 0;
        }
    }
    float ridge[3][W];
    for (int l = 0; l < 3; l++) for (int x = 0; x < W; x++)
        ridge[l][x] = 215 + l * 42 + sinf(x * .011f * (l + 1) + l * 2) * (24 - l * 5) + sinf(x * .037f + l) * 8 + (l == 2 ? 10 * fabsf(sinf(x * .21f)) : 0);
    for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) {
        u32 c = rgb(8 + y / 16, 12 + y / 9, 38 + y / 6);
        if (y > ridge[0][x]) c = rgb(16, 28, 56);
        if (y > ridge[1][x]) c = rgb(11, 20, 40);
        if (y > ridge[2][x]) c = rgb(5, 10, 22);
        background[y * W + x] = c;
    }
    for (int i = 0; i < 150; i++) { int b = 60 + (int)rnd(150); background[(int)rnd(190) * W + (int)rnd(W)] = rgb(b, b, b + 20); }
    glow(background, glow_big, 128, 520, 70, 60, 65, 80);
    for (int y = -18; y <= 18; y++) for (int x = -18; x <= 18; x++)
        if (x * x + y * y < 324 && (x + 8) * (x + 8) + (y + 5) * (y + 5) > 256) background[(70 + y) * W + 520 + x] = rgb(230, 228, 205);
}

// ---- Sound: a decaying bell, mixed in small buffers ----
static AudioOutBuffer abuf[NBUF];
static float note_freq, note_level, note_phase;
static bool sound;
static void play(float f) { note_freq = f; note_level = 1; }
static void fill(AudioOutBuffer* b) {
    s16* s = b->buffer;
    float step = note_freq * 2 / RATE;
    for (int i = 0; i < ABUF; i++) {
        s16 v = 0;
        if (note_level > .002f) {
            note_phase += step; if (note_phase > 1) note_phase -= 2;
            float t = note_phase, w = 4 * t * (1 - (t < 0 ? -t : t));   // parabolic sine
            v = (s16)(w * note_level * 7000);
            note_level *= .9997f;
        }
        s[i * 2] = s[i * 2 + 1] = v;
    }
    audoutAppendAudioOutBuffer(b);
}
static void sound_init(void) {
    if (R_FAILED(audoutInitialize())) return;
    if (R_FAILED(audoutStartAudioOut())) { audoutExit(); return; }
    sound = true;
    for (int i = 0; i < NBUF; i++) {
        abuf[i].buffer = memalign(0x1000, 0x2000);
        abuf[i].buffer_size = 0x2000; abuf[i].data_size = ABUF * 4;
        fill(&abuf[i]);
    }
}
static void sound_update(void) {
    AudioOutBuffer* b; u32 n;
    while (sound && R_SUCCEEDED(audoutGetReleasedAudioOutBuffer(&b, &n)) && n) fill(b);
}

// ---- Game ----
static void place(Bug* b, bool edge) {
    do { b->x = edge ? (rnd(2) < 1 ? -10 : W + 10) : 20 + rnd(W - 40); b->y = 30 + rnd(H - 60); } while (hypotf(b->x - px, b->y - py) < 100);
    b->vx = rnd(1.6f) - .8f; b->vy = rnd(1.6f) - .8f; b->phase = rnd(6);
}
static void restart(void) {
    px = W / 2; py = H / 2; score = 0; light = 1000; moth_count = 2; over = 0;
    for (int i = 0; i < FLIES; i++) place(&flies[i], false);
    for (int i = 0; i < MOTHS_MAX; i++) place(&moths[i], true);
}
static void drift(Bug* b, float t) {
    b->x += b->vx + sinf(t * 2 + b->phase) * .6f; b->y += b->vy + cosf(t * 1.7f + b->phase) * .6f;
    if (b->x < 12) b->vx = fabsf(b->vx); if (b->x > W - 12) b->vx = -fabsf(b->vx);
    if (b->y < 12) b->vy = fabsf(b->vy); if (b->y > H - 12) b->vy = -fabsf(b->vy);
}
static void update(float t, float mx, float my) {
    static const float scale[5] = {523.3f, 587.3f, 659.3f, 784.f, 880.f};
    px += mx * 4; py += my * 4;
    if (px < 12) px = 12; if (px > W - 12) px = W - 12;
    if (py < 12) py = 12; if (py > H - 12) py = H - 12;
    light--;
    for (int i = 0; i < FLIES; i++) {
        drift(&flies[i], t);
        if (hypotf(flies[i].x - px, flies[i].y - py) < 22) {
            play(scale[score % 5] * (score / 5 & 1 ? 2 : 1));
            score++; light = min(1000, light + 90);
            moth_count = min(MOTHS_MAX, 2 + score / 6);
            place(&flies[i], false);
        }
    }
    for (int i = 0; i < moth_count; i++) {
        Bug* m = &moths[i];
        float dx = px - m->x, dy = py - m->y, d = hypotf(dx, dy) + 1;   // moths are drawn to the light
        m->vx = m->vx * .97f + dx / d * .05f; m->vy = m->vy * .97f + dy / d * .05f;
        m->x += m->vx + sinf(t * 9 + m->phase) * .8f; m->y += m->vy + cosf(t * 8 + m->phase) * .8f;
        if (d < 18) { light -= 220; shake = 12; play(130); place(m, true); }
    }
    if (light <= 0) { light = 0; over = 1; if (score > best) best = score; play(98); }
}
static void draw(u32* fb, float t) {
    char s[32];
    memcpy(fb, background, sizeof background);
    int ox = shake ? (int)rnd(7) - 3 : 0; if (shake) shake--;
    int x = (int)px + ox, y = (int)py, k = 40 + light / 5;
    glow(fb, glow_big, 128, x, y, k, k * 3 / 4, k / 3);
    for (int i = 0; i < FLIES; i++) { int g = 150 + (int)(100 * sinf(t * 5 + flies[i].phase)); glow(fb, glow_small, 32, (int)flies[i].x, (int)flies[i].y, g * 3 / 4, g, 40); rect(fb, (int)flies[i].x - 1, (int)flies[i].y - 1, 3, 3, rgb(240, 255, 170)); }
    rect(fb, x - 5, y - 9, 11, 3, rgb(90, 70, 60)); rect(fb, x - 4, y - 6, 9, 12, rgb(255, 215, 130)); rect(fb, x - 1, y - 3, 3, 7, rgb(255, 250, 225)); rect(fb, x - 5, y + 6, 11, 3, rgb(90, 70, 60)); rect(fb, x - 1, y - 12, 3, 3, rgb(90, 70, 60));
    for (int i = 0; i < moth_count; i++) {
        int mx = (int)moths[i].x, my = (int)moths[i].y, f = 2 + (int)(3 * fabsf(sinf(t * 14 + moths[i].phase)));
        rect(fb, mx - 7, my - f, 6, f + 2, rgb(140, 95, 130)); rect(fb, mx + 2, my - f, 6, f + 2, rgb(140, 95, 130)); rect(fb, mx - 1, my - 4, 3, 9, rgb(70, 45, 75));
    }
    snprintf(s, sizeof s, "FIREFLIES %d", score); text(fb, 12, 12, 3, s, rgb(235, 240, 200));
    snprintf(s, sizeof s, "BEST %d", best); text(fb, W - 12 - (int)strlen(s) * 12, 12, 3, s, rgb(150, 160, 185));
    rect(fb, 12, 34, 152, 7, rgb(40, 45, 70)); rect(fb, 13, 35, light * 150 / 1000, 5, light < 300 ? rgb(240, 110, 80) : rgb(255, 205, 110));
    if (over) { centered(fb, 130, 6, "THE LIGHT WENT OUT", rgb(255, 225, 160)); centered(fb, 185, 3, "PRESS A OR TAP TO RELIGHT IT", rgb(200, 205, 225)); }
    else if (!score) centered(fb, H - 30, 2, "MOVE WITH THE STICK OR YOUR FINGER   GATHER FIREFLIES   AVOID MOTHS", rgb(170, 180, 205));
}
int main(void) {
    PadState pad; HidTouchScreenState touch;
    padConfigureInput(1, HidNpadStyleSet_NpadStandard); padInitializeDefault(&pad); hidInitializeTouchScreen();
    rng ^= (u32)armGetSystemTick(); if (!rng) rng = 1;
    make_textures(); sound_init(); restart();
    Framebuffer fb;
    framebufferCreate(&fb, nwindowGetDefault(), W, H, PIXEL_FORMAT_RGBA_8888, 2); framebufferMakeLinear(&fb);
    bool was_touched = false;
    u64 last = armGetSystemTick(); float t = 0, pending = 0;
    while (appletMainLoop()) {
        padUpdate(&pad);
        u64 down = padGetButtonsDown(&pad), held = padGetButtons(&pad);
        if (down & HidNpadButton_Plus) break;
        bool touched = hidGetTouchScreenStates(&touch, 1) && touch.count > 0;
        HidAnalogStickState st = padGetStickPos(&pad, 0);
        float mx = st.x / 32767.f, my = -st.y / 32767.f;
        if (held & HidNpadButton_Left) mx = -1; if (held & HidNpadButton_Right) mx = 1;
        if (held & HidNpadButton_Up) my = -1; if (held & HidNpadButton_Down) my = 1;
        if (touched && !over) { float dx = touch.touches[0].x * .5f - px, dy = touch.touches[0].y * .5f - py, d = hypotf(dx, dy); if (d > 4) { mx = dx / d; my = dy / d; } }
        if (over && ((down & HidNpadButton_A) || (touched && !was_touched))) restart();
        was_touched = touched;
        // Fixed 60 Hz game speed whatever the frame rate.
        u64 now = armGetSystemTick(); pending += (now - last) / 19200000.f * 60; last = now;
        if (pending > 6) pending = 6;
        for (; pending >= 1; pending--) { t += 1 / 60.f; if (!over) update(t, mx, my); }
        sound_update();
        draw((u32*)framebufferBegin(&fb, NULL), t);
        framebufferEnd(&fb);
    }
    framebufferClose(&fb);
    if (sound) { audoutStopAudioOut(); audoutExit(); }
    return 0;
}
