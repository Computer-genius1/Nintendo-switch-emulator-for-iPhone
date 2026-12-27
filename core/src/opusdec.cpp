// The console's Opus audio decoder service, done by libopus.
#include "system.h"
#include <algorithm>
#include <chrono>

#include <opus.h>
#include <opus_multistream.h>

namespace {
constexpr Result kBadRate = make_result(111, 1001), kBadChannels = make_result(111, 1002), kBadInput = make_result(111, 3), kFailed = make_result(111, 2);
constexpr int kMaxSamples = 5760;                 // 120 ms, the longest packet
struct Format { s32 rate = 0, channels = 0, streams = 0, coupled = 0; u8 mapping[256] = {}; };

Result check(const Format& f, bool multi) {
    if (f.rate != 8000 && f.rate != 12000 && f.rate != 16000 && f.rate != 24000 && f.rate != 48000) return kBadRate;
    if (f.channels < 1 || f.channels > (multi ? 255 : 2)) return kBadChannels;
    return multi && (f.streams < 1 || f.coupled < 0 || f.coupled > f.streams || f.streams > 255 - f.coupled) ? kBadInput : 0;
}

struct Decoder : Service {
    Format format;
    OpusDecoder* single = nullptr;
    OpusMSDecoder* multi = nullptr;
    ~Decoder() override {
        if (single) opus_decoder_destroy(single);
        if (multi) opus_multistream_decoder_destroy(multi);
    }
    const char* name() const override { return "hwopus:IHardwareOpusDecoder"; }
    bool open(const Format& f, bool many) {
        int e = 0;
        format = f;
        if (many) multi = opus_multistream_decoder_create(f.rate, f.channels, f.streams, f.coupled, f.mapping, &e);
        else single = opus_decoder_create(f.rate, f.channels, &e);
        return e == OPUS_OK && (single || multi);
    }
    Result handle(IpcContext& c) override {
        // Even commands are for one stream, odd ones for several, but 2 is the oldest one for several.
        bool many = c.command == 2 || c.command == 5 || c.command == 7 || c.command == 9;
        if (c.command == 1 || c.command == 3 || c.command > 9) return unknown_command(c, name());
        if (many != (multi != nullptr) || c.in_bufs.empty() || c.out_bufs.empty()) return kBadInput;
        auto start = std::chrono::steady_clock::now();
        if (c.command >= 6 && c.arg<u8>()) single ? opus_decoder_ctl(single, OPUS_RESET_STATE) : opus_multistream_decoder_ctl(multi, OPUS_RESET_STATE);

        // The packet follows its size and check value, both big-endian.
        if (c.in_bufs[0].size < 8 || c.in_bufs[0].size > 1 << 20) return kBadInput;
        auto v = c.read_buf(0);
        auto field = [&](size_t i) { return u32(v[i]) << 24 | u32(v[i + 1]) << 16 | u32(v[i + 2]) << 8 | v[i + 3]; };
        u32 size = field(0), range = field(4);
        if (!size || size > v.size() - 8) return kBadInput;
        int room = int(std::min<u64>(c.out_bufs[0].size / (2 * u64(format.channels)), kMaxSamples));
        std::vector<s16> pcm(size_t(room) * size_t(format.channels));
        int n = !room ? OPUS_BUFFER_TOO_SMALL : single ? opus_decode(single, v.data() + 8, s32(size), pcm.data(), room, 0)
                                                       : opus_multistream_decode(multi, v.data() + 8, s32(size), pcm.data(), room, 0);
        if (n < 0) return n == OPUS_INVALID_PACKET || n == OPUS_BUFFER_TOO_SMALL ? kBadInput : kFailed;
        if (range) {
            opus_uint32 got = 0;
            single ? opus_decoder_ctl(single, OPUS_GET_FINAL_RANGE(&got)) : opus_multistream_decoder_ctl(multi, OPUS_GET_FINAL_RANGE(&got));
            if (got != range) return kFailed;
        }
        c.write_buf(0, pcm.data(), u64(n) * 2 * u64(format.channels));
        c.push<s32>(s32(size + 8));
        c.push<s32>(n);
        if (c.command >= 4) c.push<u64>(u64(std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - start).count()));
        return 0;
    }
};

Result manager(IpcContext& c) {
    bool many = c.command == 2 || c.command == 3 || c.command == 5 || c.command == 7;
    if (c.command > 7) return unknown_command(c, "hwopus");
    Format f;
    if (many) {
        auto v = c.read_buf(0);
        if (v.size() < 16) return kBadInput;
        // The newer form has eight more bytes before the channel mapping.
        std::memcpy(&f, v.data(), 16);
        size_t at = c.command >= 4 ? 24 : 16;
        if (v.size() > at) std::memcpy(f.mapping, v.data() + at, std::min(v.size() - at, sizeof f.mapping));
    } else {
        f.rate = c.arg<s32>(0);
        f.channels = c.arg<s32>(4);
    }
    if (Result r = check(f, many)) return r;
    if (c.command == 1 || c.command == 3 || c.command == 6 || c.command == 7) {
        int state = many ? opus_multistream_decoder_get_size(f.streams, f.coupled) : opus_decoder_get_size(f.channels);
        c.push<u32>(u32(state + kMaxSamples * 2 * f.channels + 0x1000));
        return 0;
    }
    auto d = std::make_shared<Decoder>();
    if (!d->open(f, many)) return kBadInput;
    c.out_objects.push_back(d);
    return 0;
}
} // namespace

ServiceRef make_opus_service() { return service("hwopus", manager); }
