// Headless runner used for testing: runs a program, feeds it scripted input and saves a frame.
//   emu program.nro [--ms N] [--shot out.ppm] [--sd DIR] [--press MS:BUTTONS[:LEN]] [--touch MS:X,Y] [--exit-at MS] [--wav out.wav]
//       [--text ANSWER] [--font FONT.ttf] [--net 1] [--mic HZ] [--motion AX,AY,AZ,GX,GY,GZ] [--chip 0]
#include "emulator.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "usage: emu program.nro [options]\n"); return 2; }
    std::string shot, sd = ".", wav, answer, font = EMU_FONT;
    bool answers = false;
    long ms = 1000, exit_at = -1;
    struct Ev { long at, len; unsigned buttons; int x, y; };
    std::vector<Ev> evs;
    bool net = false, chip = true;
    double mic = 0, phase = 0;      // frequency of a tone the microphone hears
    float mo[6] = {0, 0, -1, 0, 0, 0}, rumble[2] = {};
    for (int i = 2; i + 1 < argc; i += 2) {
        std::string o = argv[i]; const char* v = argv[i + 1];
        if (o == "--ms") ms = atol(v);
        else if (o == "--shot") shot = v;
        else if (o == "--sd") sd = v;
        else if (o == "--wav") wav = v;
        else if (o == "--text") { answer = v; answers = true; }
        else if (o == "--motion") sscanf(v, "%f,%f,%f,%f,%f,%f", mo, mo + 1, mo + 2, mo + 3, mo + 4, mo + 5);
        else if (o == "--mic") mic = atof(v);
        else if (o == "--net") net = atoi(v);
        else if (o == "--font") font = v;
        else if (o == "--chip") chip = atoi(v);
        else if (o == "--exit-at") exit_at = atol(v);
        else if (o == "--press") { Ev e{0, 100, 0, -1, 0}; sscanf(v, "%ld:%x:%ld", &e.at, &e.buttons, &e.len); evs.push_back(e); }
        else if (o == "--touch") { Ev e{0, 100, 0, 0, 0}; sscanf(v, "%ld:%d,%d", &e.at, &e.x, &e.y); evs.push_back(e); }
        else { fprintf(stderr, "unknown option %s\n", o.c_str()); return 2; }
    }
    Emulator* e = emu_create(sd.c_str(), 512ull << 20, [](void*, const char* s) { fprintf(stderr, "[log] %s\n", s); }, nullptr);
    if (!e) return 2;
    emu_set_motion(e, mo, mo + 3);
    emu_allow_network(e, net);
    emu_use_graphics_chip(e, chip);
    emu_set_certificates(e, EMU_CERTIFICATES);
    emu_set_font(e, font.c_str());
    if (!emu_load(e, argv[1])) { fprintf(stderr, "load failed: %s\n", emu_error(e)); emu_destroy(e); return 1; }
    EmuStatus st = EMU_RUNNING;
    std::vector<uint32_t> px(1920 * 1080);
    std::vector<int16_t> pcm;
    uint32_t w = 0, h = 0; uint64_t serial = 0; int frames = 0;
    for (long t = 0; t < ms && st == EMU_RUNNING; t += 5) {
        EmuInput in{};
        for (auto& v : evs) if (t >= v.at && t < v.at + v.len) { in.buttons |= v.buttons; if (v.x >= 0) in.touches[in.touch_count++] = {0, uint32_t(v.x), uint32_t(v.y)}; }
        emu_set_input(e, &in);
        if (exit_at >= 0 && t >= exit_at) { emu_request_exit(e); exit_at = -1; }
        if (mic > 0) {
            int16_t tone[240];
            for (auto& s : tone) { s = int16_t(8000 * std::sin(phase)); phase += 6.283185307 * mic / 48000; }
            emu_write_microphone(e, tone, 240);
        }
        st = emu_run(e, 5);
        float lo, hi;
        emu_get_rumble(e, &lo, &hi);
        if (lo != rumble[0] || hi != rumble[1]) { fprintf(stderr, "[rumble] low=%.2f high=%.2f\n", lo, hi); rumble[0] = lo; rumble[1] = hi; }
        EmuTextRequest ask;
        if (emu_text_request(e, &ask)) {
            fprintf(stderr, "[text] title=%s message=%s hint=%s text=%s max=%u\n", ask.title, ask.message, ask.hint, ask.text, ask.max_length);
            emu_answer_text(e, ask.id, answers ? answer.c_str() : nullptr);
        }
        frames += emu_copy_frame(e, px.data(), px.size(), &w, &h, &serial);
        int16_t s[4096]; size_t n;
        while ((n = emu_read_audio(e, s, 2048))) pcm.insert(pcm.end(), s, s + n * 2);
    }
    printf("status=%s frames=%d size=%ux%u audio_frames=%zu\n", st == EMU_RUNNING ? "running" : st == EMU_FINISHED ? "finished" : "crashed", frames, w, h, pcm.size() / 2);
    if (st == EMU_CRASHED) printf("%s\n", emu_error(e));
    uint64_t by_chip, by_software;
    emu_draw_counts(e, &by_chip, &by_software);
    if (by_chip + by_software) printf("draws: chip=%llu software=%llu\n", (unsigned long long)by_chip, (unsigned long long)by_software);
    if (!shot.empty() && w) {
        FILE* f = fopen(shot.c_str(), "wb");
        fprintf(f, "P6\n%u %u\n255\n", w, h);
        for (size_t i = 0; i < size_t(w) * h; i++) fwrite(&px[i], 1, 3, f);
        fclose(f);
    }
    if (!wav.empty()) {
        FILE* f = fopen(wav.c_str(), "wb");
        uint32_t n = uint32_t(pcm.size() * 2), v;
        fwrite("RIFF", 1, 4, f); v = n + 36; fwrite(&v, 4, 1, f); fwrite("WAVEfmt ", 1, 8, f); v = 16; fwrite(&v, 4, 1, f);
        uint16_t a[2] = {1, 2}; fwrite(a, 2, 2, f); v = 48000; fwrite(&v, 4, 1, f); v = 192000; fwrite(&v, 4, 1, f);
        uint16_t b[2] = {4, 16}; fwrite(b, 2, 2, f); fwrite("data", 1, 4, f); fwrite(&n, 4, 1, f); fwrite(pcm.data(), 2, pcm.size(), f);
        fclose(f);
    }
    emu_destroy(e);
    return st == EMU_CRASHED;
}
