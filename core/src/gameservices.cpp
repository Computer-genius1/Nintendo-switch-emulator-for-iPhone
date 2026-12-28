// Services that packaged games use and homebrew rarely does. Most report a console that is offline,
// has no parental controls, no extra content and no friends list.
#include "system.h"
#include <algorithm>
#include <cstdlib>

namespace {
constexpr Result kNoAccount = make_result(124, 200);
template <class T> Result value(IpcContext& c, T v) { c.push(v); return 0; }
Result object(IpcContext& c, ServiceRef s) { c.out_objects.push_back(std::move(s)); return 0; }
Result event(IpcContext& c) { c.out_copy.push_back(std::make_shared<KEvent>()); return 0; }

/// Log messages: packets of a header and tagged chunks. Long ones are split over several packets.
struct Logger : Service {
    std::string text;
    const char* name() const override { return "lm:ILogger"; }
    Result handle(IpcContext& c) override {
        if (c.command == 1) return 0;
        if (c.command) return unknown_command(c, name());
        auto d = c.read_buf(0);
        if (d.size() < 0x18) return 0;
        u8 flags = d[0x10];
        if (flags & 1) text.clear();
        for (size_t i = 0x18; i + 1 < d.size();) {
            u8 key = d[i++];
            size_t n = 0;
            for (int sh = 0; i < d.size() && sh < 28; sh += 7) { u8 b = d[i++]; n |= size_t(b & 127) << sh; if (!(b & 128)) break; }
            if (n > d.size() - i) break;
            if (key == 2 && text.size() < 4096) text.append(reinterpret_cast<char*>(&d[i]), n);
            i += n;
        }
        if (flags & 2) {
            while (!text.empty() && (text.back() == '\n' || !text.back())) text.pop_back();
            if (!text.empty()) c.sys.log("guest: " + text);
            text.clear();
        }
        return 0;
    }
};

Result extra_content(IpcContext& c) {
    switch (c.command) {
    case 0: case 2: return value<u32>(c, 0);            // how many are installed
    case 1: case 3: return value<u32>(c, 0);
    case 4: case 5: return value<u64>(c, c.sys.kernel.program_id + 0x1000);
    case 6: case 7: return make_result(166, 1);         // prepare one: there is none
    case 8: case 10: return event(c);
    case 9: return value<u32>(c, 0);
    case 11: case 12: case 13: case 50: return 0;
    case 100: case 101: return object(c, service("aoc:IPurchaseEventManager", [](IpcContext& p) -> Result {
        if (p.command <= 1) return 0;
        if (p.command == 2) return event(p);
        return make_result(166, 600);
    }));
    case 110: return value<u32>(c, 0);
    }
    return unknown_command(c, "aoc:u");
}

Result parental_control(IpcContext& c) {
    switch (c.command) {
    case 1: case 1001: case 1002: case 1003: case 1004: case 1005: case 1007: case 1008: case 1009: case 1011: case 1012: case 1013: case 1014: case 1015:
    case 1016: case 1017: case 1033: case 1036: case 1063: case 1064: case 1451: case 1452: return 0;
    case 1006: case 1010: case 1031: case 1061: case 1062: case 1403: case 1453: case 1455: case 1458: return value<u8>(c, 0);
    case 1018: case 1065: return value<u8>(c, 1);
    case 1032: case 1206: return value<u32>(c, 0);
    case 1035: for (int i = 0; i < 3; i++) c.push<u8>(0); return 0;
    case 1432: case 1457: case 1473: return event(c);
    case 1454: return value<u64>(c, 0);
    case 1456: { u8 z[0x34] = {}; c.push(z); return 0; }
    }
    return unknown_command(c, "pctl:IParentalControlService");
}

Result near_field(IpcContext& c) {        // no reader
    switch (c.command) {
    case 0: case 1: case 400: case 401: return 0;
    case 2: case 403: case 404: return value<u32>(c, 0);
    case 3: case 4: return make_result(115, 64);
    case 17: case 18: case 23: case 407: case 408: return event(c);
    case 19: case 402: return value<u32>(c, c.command == 19 ? 1 : 0);
    case 20: return value<u32>(c, 2);
    }
    return make_result(115, 64);
}

Result friends(IpcContext& c) {
    switch (c.command) {
    case 0: return event(c);
    case 1: case 10400: case 10420: case 10421: case 10500: case 10600: case 10601: case 10610: case 10700: case 10701: case 10702: case 11000: return c.command == 10400 ? value<u32>(c, 0) : 0;
    case 10100: case 10101: case 10102: return value<u32>(c, 0);
    case 10110: case 10200: return kNoAccount;
    case 10120: case 10121: return c.command == 10120 ? value<u8>(c, 1) : 0;
    }
    return unknown_command(c, "friend:IFriendService");
}

Result characters(IpcContext& c) {        // Mii database: empty
    switch (c.command) {
    case 0: case 1: case 11: return value<u8>(c, 0);
    case 2: case 3: case 4: case 9: return value<u32>(c, 0);
    case 22: return 0;
    }
    return make_result(126, 4);
}
} // namespace

ServiceRef make_game_service(System&, const std::string& n) {
    if (n == "lm") return service("lm", [](IpcContext& c) -> Result { return c.command ? unknown_command(c, "lm") : object(c, std::make_shared<Logger>()); });
    if (n == "aoc:u") return service("aoc:u", extra_content);
    if (n == "pctl" || n == "pctl:a" || n == "pctl:s" || n == "pctl:r")
        return service("pctl", [](IpcContext& c) -> Result { return c.command > 1 ? unknown_command(c, "pctl") : object(c, service("pctl:IParentalControlService", parental_control)); });
    if (n == "prepo:u" || n == "prepo:a" || n == "prepo:a2" || n == "srepo:u" || n == "srepo:a")          // usage reports go nowhere
        return service("prepo", [](IpcContext& c) -> Result { return c.command == 10300 || c.command == 40100 || c.command == 40101 ? value<u32>(c, 0) : 0; });
    if (n == "mm:u") return service("mm:u", [](IpcContext& c) -> Result {
        if (c.command == 4) return value<u32>(c, 1);
        if (c.command == 3 || c.command == 7) return value<u32>(c, 0);
        return c.command < 7 ? 0 : unknown_command(c, "mm:u");
    });
    if (n == "nfp:user" || n == "nfc:user" || n == "nfc:mf:u")
        return service("nfp", [](IpcContext& c) -> Result { return c.command ? unknown_command(c, "nfp") : object(c, service("nfp:IUser", near_field)); });
    if (n == "friend:u" || n == "friend:a" || n == "friend:v") return service("friend", [](IpcContext& c) -> Result {
        if (c.command == 0) return object(c, service("friend:IFriendService", friends));
        if (c.command == 1) return object(c, service("friend:INotificationService", [](IpcContext& s) -> Result {
            if (s.command == 0) return event(s);
            return s.command == 1 ? 0 : make_result(121, 15);          // nothing queued
        }));
        return unknown_command(c, "friend");
    });
    if (n == "mii:u" || n == "mii:e") return service("mii", [](IpcContext& c) -> Result { return c.command ? unknown_command(c, "mii") : object(c, service("mii:IDatabaseService", characters)); });
    if (n == "caps:u" || n == "caps:su" || n == "caps:c" || n == "caps:a") return service("caps", [](IpcContext& c) -> Result {
        if (c.command == 32 || c.command == 33) return 0;
        if (c.command >= 100 && c.command < 200) return value<u64>(c, 0);
        return make_result(206, 26);               // no album to save to
    });
    if (n == "bcat:u" || n == "bcat:a" || n == "bcat:m" || n == "bcat:s") return service("bcat", [](IpcContext& c) -> Result {
        return c.command ? make_result(122, 1) : object(c, service("bcat:IBcatService", [](IpcContext&) -> Result { return make_result(122, 1); }));
    });
    if (n == "ngct:u" || n == "ngc:u") return service("ngct", [](IpcContext& c) -> Result {          // checks words; everything passes
        if (c.command == 0) return value<u8>(c, 0);
        auto t = c.read_buf(0);
        if (c.command == 1 && !c.out_bufs.empty()) c.write_buf(0, t.data(), std::min<u64>(t.size(), c.out_bufs[0].size));
        return 0;
    });
    if (n == "fatal:u") return service("fatal:u", [](IpcContext& c) -> Result {
        u32 rc = c.arg<u32>();
        char msg[96];
        snprintf(msg, sizeof msg, "The program stopped with error %04u-%04u.", 2000 + (rc & 511), rc >> 9 & 8191);
        throw std::runtime_error(msg);
    });
    return nullptr;
}
