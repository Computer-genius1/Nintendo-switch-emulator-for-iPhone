// Audio renderer service: mixes the voices a program describes into the sound output.
#include "system.h"
#include <algorithm>
#include <array>
#include <cmath>

namespace {
// ---- Layout of the update messages ----
struct Header { u32 revision, behavior, pools, voices, channels, effects, mixes, sinks, perf, pad[6], total; };
struct PoolIn { u64 addr, size; u32 state, pad[3]; };
struct ChannelIn { u32 id; float mix[24]; u8 used, pad[11]; };
struct Biquad { u8 enable, pad; s16 b[3], a[2]; };
struct WaveBuf { u64 addr, size; s32 start, end; u8 looping, end_of_stream, sent, pad[5]; u64 context, context_size, pad2; };
struct VoiceIn {
    u32 id, node; u8 is_new, used, state, format; u32 rate, priority, order, channels; float pitch, volume; Biquad filter[2];
    u32 buf_count; s16 buf_head; u16 pad; u32 pad2; u64 params, params_size; u32 mix, splitter; WaveBuf bufs[4]; u32 channel_ids[6]; u8 pad3[24];
};
struct VoiceOut { u64 played; u32 consumed, drops; };
struct MixIn { float volume; u32 rate, buffers; u8 used, pad[3]; u32 id, pad2, node, pad3[2]; float mix[24][24]; u32 dest, splitter, pad4; };
struct SinkIn { u8 type, used, pad[2]; u32 node; u64 pad2[3]; char name[256]; u32 inputs; u8 input[6]; u8 rest[0x140 - 0x20 - 256 - 10]; };
static_assert(sizeof(Header) == 0x40 && sizeof(PoolIn) == 0x20 && sizeof(ChannelIn) == 0x70 && sizeof(WaveBuf) == 0x38 &&
              sizeof(VoiceIn) == 0x170 && sizeof(MixIn) == 0x930 && sizeof(SinkIn) == 0x140);
constexpr Result kBadUpdate = 153 | 41 << 9;

struct Voice {
    VoiceIn d{};
    bool fresh = true, playing = false;
    // Playback position
    u32 index = 0, consumed = 0, frac = 0;
    bool valid[4] = {}, begun = false;
    s64 pos = 0;                       // sample frame inside the current buffer
    u64 played = 0;
    float prev[6] = {}, cur[6] = {};
    s16 coef[16] = {}, h0 = 0, h1 = 0;
    float z[2][6][2] = {};             // filter memory
    float gain[6][24] = {};            // gains reached at the end of the last block
};

struct Renderer : AudioRenderer {
    System& sys;
    u32 rate, count, mix_buffers;
    std::vector<Voice> voices;
    std::vector<ChannelIn> channels;
    std::vector<MixIn> mixes;
    std::vector<SinkIn> sinks;
    float tail[2] = {};                // last output sample, for rate conversion
    std::shared_ptr<KEvent> event = std::make_shared<KEvent>();

    Renderer(System& s, u32 r, u32 n, u32 voice_count, u32 mix_count, u32 sink_count)
        : sys(s), rate(r), count(n), mix_buffers(24), voices(voice_count), channels(voice_count), mixes(mix_count), sinks(sink_count) {}

    Result request_update(IpcContext& c) {
        auto in = c.read_buf(0);
        Header h{};
        if (in.size() < sizeof h) return kBadUpdate;
        std::memcpy(&h, in.data(), sizeof h);
        size_t at = sizeof h;
        auto section = [&](u32 size) -> const u8* { if (size > in.size() - at) return nullptr; const u8* p = in.data() + at; at += size; return p; };
        const u8 *behavior = section(h.behavior), *pools = behavior ? section(h.pools) : nullptr, *chans = pools ? section(h.channels) : nullptr,
                 *voi = chans ? section(h.voices) : nullptr, *fx = voi ? section(h.effects) : nullptr, *mix = fx ? section(h.mixes) : nullptr, *snk = mix ? section(h.sinks) : nullptr;
        if (!snk) return kBadUpdate;
        size_t npools = h.pools / sizeof(PoolIn), nvoices = std::min(h.voices / sizeof(VoiceIn), voices.size()), nfx = h.effects / 0xc0;
        for (size_t i = 0; i < std::min(h.channels / sizeof(ChannelIn), channels.size()); i++) std::memcpy(&channels[i], chans + i * sizeof(ChannelIn), sizeof(ChannelIn));
        for (size_t i = 0; i < std::min(h.mixes / sizeof(MixIn), mixes.size()); i++) std::memcpy(&mixes[i], mix + i * sizeof(MixIn), sizeof(MixIn));
        for (size_t i = 0; i < std::min(h.sinks / sizeof(SinkIn), sinks.size()); i++) std::memcpy(&sinks[i], snk + i * sizeof(SinkIn), sizeof(SinkIn));
        for (size_t i = 0; i < nvoices; i++) { VoiceIn v; std::memcpy(&v, voi + i * sizeof v, sizeof v); update_voice(voices[i], v); }

        std::vector<u8> out(sizeof(Header));
        auto put = [&](const void* p, size_t n) { out.insert(out.end(), static_cast<const u8*>(p), static_cast<const u8*>(p) + n); };
        for (size_t i = 0; i < npools; i++) {
            PoolIn p;
            std::memcpy(&p, pools + i * sizeof p, sizeof p);
            u32 r[4] = {p.state == 4 ? 5u : p.state == 2 ? 3u : 0u};         // attach and detach requests complete at once
            put(r, sizeof r);
        }
        for (size_t i = 0; i < h.voices / sizeof(VoiceIn); i++) {
            VoiceOut o{};
            if (i < voices.size()) o = {voices[i].played, voices[i].consumed, 0};
            put(&o, sizeof o);
        }
        out.resize(out.size() + nfx * 0x10 + h.sinks / sizeof(SinkIn) * 0x20 + 0x10 + 0xb0);
        Header r{h.revision, 0xb0, u32(npools * 0x10), u32(h.voices / sizeof(VoiceIn) * 0x10), 0, u32(nfx * 0x10), 0, u32(h.sinks / sizeof(SinkIn) * 0x20), 0x10, {}, u32(out.size())};
        std::memcpy(out.data(), &r, sizeof r);
        c.write_buf(0, out.data(), out.size());
        return 0;
    }

    void update_voice(Voice& v, const VoiceIn& d) {
        if (!d.used) { if (v.d.used) v = Voice{}; return; }
        if (d.is_new || !v.d.used) { v = Voice{}; v.index = u32(d.buf_head) & 3; }
        v.d = d;
        for (u32 i = 0; i < 4; i++) if (!d.bufs[i].sent && d.bufs[i].addr) v.valid[i] = true;
        bool start = d.state == 0;
        if (v.playing && d.state == 1) {        // stopping drops everything that was queued
            for (u32 i = 0; i < 4; i++) if (v.valid[i]) { v.valid[i] = false; v.consumed++; v.index = (v.index + 1) & 3; }
            v.begun = false;
        }
        v.playing = start;
        if (d.format == 6 && d.params && d.params_size >= sizeof v.coef) try { sys.kernel.mem.read_block(d.params, v.coef, sizeof v.coef); } catch (GuestFault&) {}
    }

    /// Reads the next sample frame of a voice; false when nothing is queued.
    bool next_frame(Voice& v, float* out) {
        const u32 channels_ = std::clamp(v.d.channels, 1u, 6u);
        static const u8 width[] = {0, 1, 2, 3, 4, 4, 0};
        const u32 fmt = v.d.format < 7 ? v.d.format : 0;
        for (int guard = 0; guard < 8; guard++) {
            if (!v.valid[v.index]) return false;
            const WaveBuf& b = v.d.bufs[v.index];
            s64 frames = fmt == 6 ? s64(b.size / 8 * 14 + (b.size % 8 > 1 ? (b.size % 8 - 1) * 2 : 0)) : width[fmt] ? s64(b.size / (width[fmt] * channels_)) : 0;
            s64 end = std::min<s64>(b.end, frames), start = std::max(b.start, 0);
            if (!v.begun) {
                v.begun = true;
                v.pos = start;
                if (fmt == 6 && b.context && b.context_size >= 6) {
                    s16 ctx[3] = {};
                    sys.kernel.mem.read_block(b.context, ctx, sizeof ctx);
                    v.h0 = ctx[1]; v.h1 = ctx[2];
                }
            }
            if (v.pos >= end) {
                if (b.looping && end > start) { v.pos = start; continue; }
                if (b.end_of_stream) v.played = 0;
                v.valid[v.index] = false; v.begun = false; v.consumed++; v.index = (v.index + 1) & 3;
                continue;
            }
            if (fmt == 6) {
                u64 block = b.addr + u64(v.pos / 14) * 8;
                u32 k = u32(v.pos % 14);
                u8 head = sys.kernel.mem.read<u8>(block), byte = sys.kernel.mem.read<u8>(block + 1 + k / 2);
                s32 nibble = s32(u32(k & 1 ? byte & 15 : byte >> 4) << 28) >> 28;
                const s16* cf = &v.coef[(head >> 4 & 7) * 2];
                s64 s = (s64(nibble) * (1 << (head & 15)) * 2048 + 1024 + s64(cf[0]) * v.h0 + s64(cf[1]) * v.h1) >> 11;
                v.h1 = v.h0;
                v.h0 = s16(std::clamp<s64>(s, -32768, 32767));
                for (u32 ch = 0; ch < channels_; ch++) out[ch] = v.h0;
            } else {
                u8 raw[24];
                sys.kernel.mem.read_block(b.addr + u64(v.pos) * width[fmt] * channels_, raw, width[fmt] * channels_);
                for (u32 ch = 0; ch < channels_; ch++) {
                    const u8* p = raw + ch * width[fmt];
                    switch (fmt) {
                    case 1: out[ch] = float(s8(p[0])) * 256; break;
                    case 2: out[ch] = float(s16(p[0] | p[1] << 8)); break;
                    case 3: out[ch] = float(s32(u32(p[0]) << 8 | u32(p[1]) << 16 | u32(p[2]) << 24)) / 65536; break;
                    case 4: { s32 s; std::memcpy(&s, p, 4); out[ch] = float(s) / 65536; break; }
                    default: { float s; std::memcpy(&s, p, 4); out[ch] = std::isfinite(s) ? std::clamp(s, -4.0f, 4.0f) * 32768 : 0; }
                    }
                }
            }
            v.pos++;
            v.played++;
            return true;
        }
        return false;
    }

    using Block = std::array<float, 240>;
    void render_voice(Voice& v, std::vector<std::vector<Block>>& bus) {
        if (!v.d.used || !v.playing) return;
        const u32 nch = std::clamp(v.d.channels, 1u, 6u);
        double ratio = double(v.d.rate) * double(v.d.pitch) / rate;
        if (!(ratio > 0)) return;
        u32 step = u32(std::min(ratio, 16.0) * 65536);
        if (!v.valid[v.index]) { for (auto& p : v.prev) p = 0; for (auto& p : v.cur) p = 0; v.fresh = true; return; }
        Block s[6];
        for (u32 i = 0; i < count; i++) {
            if (v.fresh) { v.fresh = false; v.frac = 0; if (!next_frame(v, v.cur)) std::fill(v.cur, v.cur + 6, 0.0f); std::copy(v.cur, v.cur + 6, v.prev); v.frac = 65536; }
            while (v.frac >= 65536) {
                v.frac -= 65536;
                std::copy(v.cur, v.cur + 6, v.prev);
                if (!next_frame(v, v.cur)) std::fill(v.cur, v.cur + 6, 0.0f);
            }
            float t = float(v.frac) / 65536;
            for (u32 ch = 0; ch < nch; ch++) s[ch][i] = v.prev[ch] + (v.cur[ch] - v.prev[ch]) * t;
            v.frac += step;
        }
        for (int f = 0; f < 2; f++) if (const Biquad& q = v.d.filter[f]; q.enable) for (u32 ch = 0; ch < nch; ch++) {
            float b0 = float(q.b[0]) / 16384, b1 = float(q.b[1]) / 16384, b2 = float(q.b[2]) / 16384, a1 = float(q.a[0]) / 16384, a2 = float(q.a[1]) / 16384, *z = v.z[f][ch];
            for (u32 i = 0; i < count; i++) {
                float x = s[ch][i], y = std::clamp(b0 * x + z[0], -1e6f, 1e6f);
                z[0] = b1 * x + a1 * y + z[1]; z[1] = b2 * x + a2 * y;
                s[ch][i] = y;
            }
        }
        if (v.d.mix >= mixes.size() || !mixes[v.d.mix].used) return;
        auto& to = bus[v.d.mix];
        for (u32 ch = 0; ch < nch; ch++) {
            u32 id = v.d.channel_ids[ch];
            if (id >= channels.size()) continue;
            for (u32 b = 0; b < to.size(); b++) {
                float goal = channels[id].mix[b] * v.d.volume, from = v.gain[ch][b];
                if (!std::isfinite(goal)) goal = 0;
                v.gain[ch][b] = goal;
                if (goal == 0 && from == 0) continue;
                float slope = (goal - from) / float(count);        // glide, so that volume changes don't click
                for (u32 i = 0; i < count; i++) to[b][i] += s[ch][i] * (from + slope * float(i + 1));
            }
        }
    }

    void render() {
        std::vector<std::vector<Block>> bus(mixes.size());
        for (size_t i = 0; i < mixes.size(); i++) bus[i].resize(mixes[i].used ? std::min(mixes[i].buffers, 24u) : 0, Block{});
        for (Voice& v : voices) try { render_voice(v, bus); } catch (GuestFault&) {
            sys.log_once("sound data is not mapped");
            for (bool& x : v.valid) if (x) { x = false; v.consumed++; }
            v.begun = false;
        }
        // Mixes feed other mixes; those furthest from the final one go first.
        std::vector<std::pair<u32, u32>> order;
        for (u32 i = 1; i < mixes.size(); i++) {
            u32 depth = 0, at = i;
            while (at && at < mixes.size() && mixes[at].used && depth <= mixes.size()) { at = mixes[at].dest; depth++; }
            if (at == 0 && depth) order.push_back({depth, i});
        }
        std::sort(order.rbegin(), order.rend());
        for (auto [depth, i] : order) {
            const MixIn& m = mixes[i];
            auto& to = bus[m.dest];
            for (u32 a = 0; a < bus[i].size(); a++) for (u32 b = 0; b < to.size(); b++) {
                float g = m.mix[a][b] * m.volume;
                if (g != 0 && std::isfinite(g)) for (u32 k = 0; k < count; k++) to[b][k] += bus[i][a][k] * g;
            }
        }
        float mixed[2][240] = {};
        if (!bus.empty()) for (const SinkIn& s : sinks) {
            if (!s.used || s.type != 1) continue;
            u32 n = std::min(s.inputs, 6u);
            float vol = std::isfinite(mixes[0].volume) ? mixes[0].volume : 0;
            for (u32 ch = 0; ch < n; ch++) {
                if (s.input[ch] >= bus[0].size()) continue;
                const Block& src = bus[0][s.input[ch]];
                // Order for surround sound: left, right, centre, bass, left and right rear.
                static const float gain[6][2] = {{1, 0}, {0, 1}, {0.707f, 0.707f}, {0.5f, 0.5f}, {0.707f, 0}, {0, 0.707f}};
                for (int o = 0; o < 2; o++) {
                    float g = (n == 1 ? 1 : gain[ch][o]) * vol;
                    if (g != 0) for (u32 i = 0; i < count; i++) mixed[o][i] += src[i] * g;
                }
            }
        }
        bool silent = true;
        s16 out[480];
        for (int o = 0; o < 2; o++) {
            for (u32 i = 0; i < 240; i++) {
                float x;
                if (count == 240) x = mixed[o][i];
                else {                                  // 32 kHz to 48 kHz
                    u32 p = (i + 1) * 2, k = p / 3;
                    float a = k ? mixed[o][k - 1] : tail[o], b = k < count ? mixed[o][k] : a;
                    x = a + (b - a) * float(p % 3) / 3;
                }
                out[i * 2 + u32(o)] = s16(std::clamp(x, -32768.0f, 32767.0f));
                silent &= out[i * 2 + u32(o)] == 0;
            }
            tail[o] = mixed[o][count - 1];
        }
        if (silent) for (auto& w : sys.audio) if (auto a = w.lock(); a && a->started) return;      // leave the output to the other stream
        std::lock_guard lock(sys.host_lock);
        sys.pcm.insert(sys.pcm.end(), out, out + 480);
        while (sys.pcm.size() > 48000) sys.pcm.pop_front();
    }

    void update(u64 now) override {
        if (!started || now < next) return;
        if (now - next > 50000000) next = now;           // don't replay long stalls
        for (; next <= now; next += 5000000) render();
        sys.kernel.signal(*event);
    }
};

ServiceRef open_renderer(System& sys, IpcContext& c) {
    u32 rate = c.arg<u32>(0) == 32000 ? 32000 : 48000;
    auto r = std::make_shared<Renderer>(sys, rate, rate / 200, std::min(c.arg<u32>(16), 1024u), std::min(c.arg<u32>(12), 255u) + 1, std::min(c.arg<u32>(20), 256u));
    std::erase_if(sys.renderers, [](auto& w) { return w.expired(); });
    sys.renderers.push_back(r);
    return service("audren:IAudioRenderer", [r](IpcContext& q) -> Result {
        switch (q.command) {
        case 0: q.push<u32>(r->rate); return 0;
        case 1: q.push<u32>(r->count); return 0;
        case 2: q.push<u32>(r->mix_buffers); return 0;
        case 3: q.push<u32>(!r->started); return 0;
        case 4: case 10: return r->request_update(q);
        case 5: r->started = true; r->next = q.sys.kernel.now_ns() + 5000000; return 0;
        case 6: r->started = false; return 0;
        case 7: q.out_copy.push_back(r->event); return 0;
        case 8: return 0;
        case 9: q.push<u32>(100); return 0;
        }
        return unknown_command(q, "audren:IAudioRenderer");
    });
}
Result audio_device(IpcContext& c) {
    char name[0x100] = "AudioTvOutput";
    switch (c.command) {
    case 0: case 6: c.write_buf(0, name, sizeof name); c.push<u32>(1); return 0;
    case 1: case 7: return 0;
    case 2: case 8: c.push<float>(1); return 0;
    case 3: case 10: c.write_buf(0, name, sizeof name); return 0;
    case 4: case 11: case 12: c.out_copy.push_back(std::make_shared<KEvent>()); return 0;
    case 5: c.push<u32>(2); return 0;
    }
    return unknown_command(c, "audren:IAudioDevice");
}
} // namespace

ServiceRef make_audio_renderer_manager() {
    return service("audren:u", [](IpcContext& c) -> Result {
        switch (c.command) {
        case 0: c.out_objects.push_back(open_renderer(c.sys, c)); return 0;
        case 1: c.push<u64>(0x40000); return 0;
        case 2: case 4: c.out_objects.push_back(service("audren:IAudioDevice", audio_device)); return 0;
        }
        return unknown_command(c, "audren:u");
    });
}
