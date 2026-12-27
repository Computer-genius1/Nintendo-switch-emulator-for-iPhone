// Message framing for service calls: turns the raw thread-local message buffer into an
// IpcContext, dispatches it, and writes the reply.
#include "system.h"
#include <algorithm>

constexpr u32 kMagicIn = 0x49434653, kMagicOut = 0x4f434653;   // "SFCI", "SFCO"
constexpr u16 kPointerBufferSize = 0x1000;

std::vector<u8> IpcContext::read_buf(size_t i) const {
    if (i >= in_bufs.size()) return {};
    constexpr u64 kMax = 64 << 20;
    std::vector<u8> v(std::min(in_bufs[i].size, kMax));
    sys.kernel.mem.read_block(in_bufs[i].addr, v.data(), v.size());
    return v;
}
std::string IpcContext::read_str(size_t i) const {
    if (i >= in_bufs.size()) return {};
    auto v = read_buf(i);
    return std::string(v.begin(), std::find(v.begin(), v.end(), 0));
}
void IpcContext::write_buf(size_t i, const void* p, u64 n) const {
    if (i < out_bufs.size()) sys.kernel.mem.write_block(out_bufs[i].addr, p, std::min(n, out_bufs[i].size));
}
Result unknown_command(IpcContext& c, const char* svc) {
    c.sys.log_once(std::string("unimplemented command ") + svc + "/" + std::to_string(c.command));
    return make_result(10, 221);
}

namespace {
struct Session : KSession, std::enable_shared_from_this<Session> {
    ServiceRef root;
    std::map<u32, ServiceRef> domain;   // non-empty once converted
    u32 next_object = 1;
    explicit Session(ServiceRef r) : root(std::move(r)) {}

    Result request(System& sys, u64 tls) override {
        u32 w[64];
        sys.kernel.mem.read_block(tls, w, sizeof w);
        u32 type = w[0] & 0xffff;
        if (type == 2) return kres::SessionClosed;
        if (type < 4 || type > 7) { sys.log_once("unsupported message type " + std::to_string(type)); return kres::SessionClosed; }

        u32 nx = w[0] >> 16 & 15, na = w[0] >> 20 & 15, nb = w[0] >> 24 & 15, nw = w[0] >> 28, words = w[1] & 0x3ff, cmode = w[1] >> 10 & 15;
        u32 p = 2;
        IpcContext c{sys, 0, {}, {}, {}, {}, {}, {}, {}, {}, {}};
        if (w[1] >> 31) {
            u32 sp = w[p++], handles = (sp >> 1 & 15) + (sp >> 5 & 15);
            if (sp & 1) p += 2;
            for (u32 i = 0; i < handles; i++) c.in_handles.push_back(w[p++]);
        }
        // Every descriptor block must fit in the 0x100-byte buffer.
        u32 nc = cmode > 2 ? cmode - 2 : 0;
        if (p + nx * 2 + (na + nb + nw) * 3 + words + nc * 2 > 64) return kres::OutOfRange;
        std::vector<IpcBuffer> x, a, b, w_, cl;
        for (u32 i = 0; i < nx; i++, p += 2) x.push_back({w[p + 1] | u64(w[p] >> 12 & 15) << 32 | u64(w[p] >> 6 & 63) << 36, w[p] >> 16});
        auto map_desc = [&](u32 n, std::vector<IpcBuffer>& v) {
            for (u32 i = 0; i < n; i++, p += 3)
                v.push_back({w[p + 1] | u64(w[p + 2] >> 28) << 32 | u64(w[p + 2] >> 2 & 0x3fffff) << 36, w[p] | u64(w[p + 2] >> 24 & 15) << 32});
        };
        map_desc(na, a); map_desc(nb, b); map_desc(nw, w_);
        u32 data = p;
        p += words;
        for (u32 i = 0; i < nc; i++, p += 2) cl.push_back({w[p] | u64(w[p + 1] & 0xffff) << 32, w[p + 1] >> 16});
        // "Auto" buffers send one pointer and one mapped descriptor of which one is empty.
        auto merge = [](const std::vector<IpcBuffer>& m, const std::vector<IpcBuffer>& q) {
            std::vector<IpcBuffer> r;
            for (size_t i = 0; i < std::max(m.size(), q.size()); i++) r.push_back(i < m.size() && (m[i].size || i >= q.size()) ? m[i] : q[i]);
            return r;
        };
        c.in_bufs = merge(a, x); c.out_bufs = merge(b, cl);
        for (auto& e : w_) { c.in_bufs.push_back(e); c.out_bufs.push_back(e); }

        u32 h = (data + 3) & ~3u;   // the payload is 16-byte aligned
        if (h + 4 > 64) return kres::OutOfRange;
        if (type == 5 || type == 7) return control(sys, tls, w + h);

        bool is_domain = !domain.empty();
        ServiceRef target = root;
        u32 payload_end = data + words;
        if (is_domain) {
            u32 kind = w[h] & 0xff, obj = w[h + 1];
            if (kind == 2) { if (obj != 1) domain.erase(obj); else domain[1] = root; return reply(sys, tls, c, 0, true); }
            auto it = domain.find(obj);
            if (it == domain.end()) return reply(sys, tls, c, make_result(10, 261), true);
            target = it->second;
            payload_end = std::min(payload_end, h + 4 + (w[h] >> 16) / 4);
            for (u32 i = 0, at = h + 4 + (w[h] >> 16) / 4; i < (w[h] >> 8 & 0xff) && at + i < 64; i++) {
                auto o = domain.find(w[at + i]);
                c.in_objects.push_back(o == domain.end() ? nullptr : o->second);
            }
            h += 4;
            if (h + 4 > 64) return kres::OutOfRange;
        }
        if (w[h] != kMagicIn) return kres::SessionClosed;
        c.command = w[h + 2];
        if (payload_end > h + 4) c.in.assign(reinterpret_cast<u8*>(w + h + 4), reinterpret_cast<u8*>(w + payload_end));
        Result r = target->handle(c);
        if (r == kRetry) return r;
        return reply(sys, tls, c, r, is_domain);
    }

    Result control(System& sys, u64 tls, const u32* hdr) {
        IpcContext c{sys, hdr[2], {}, {}, {}, {}, {}, {}, {}, {}, {}};
        switch (c.command) {
        case 0: domain[1] = root; next_object = 2; c.push<u32>(1); break;                // convert to domain
        case 2: case 4: c.out_move.push_back(shared_from_this()); break;                  // clone
        case 3: c.push<u16>(kPointerBufferSize); break;
        default: return reply(sys, tls, c, make_result(10, 221), false);
        }
        return reply(sys, tls, c, 0, false);
    }

    Result reply(System& sys, u64 tls, IpcContext& c, Result rc, bool is_domain) {
        u32 w[64] = {};
        if (rc) { c.out.clear(); c.out_objects.clear(); c.out_copy.clear(); c.out_move.clear(); }
        std::vector<u32> ids;
        for (auto& o : c.out_objects) {
            if (is_domain) { domain[next_object] = o; ids.push_back(next_object++); }
            else c.out_move.push_back(std::make_shared<Session>(o));
        }
        u32 p = 2;
        if (!c.out_copy.empty() || !c.out_move.empty()) {
            w[1] |= 1u << 31;
            w[p++] = u32(c.out_copy.size()) << 1 | u32(c.out_move.size()) << 5;
            for (auto& o : c.out_copy) w[p++] = sys.kernel.add_handle(o);
            for (auto& o : c.out_move) w[p++] = sys.kernel.add_handle(o);
        }
        u32 h = (p + 3) & ~3u, dw = u32(c.out.size() + 3) / 4;
        if (h + 8 + dw + ids.size() > 64) { sys.log("reply too large"); return kres::OutOfRange; }
        w[1] |= 4 + (is_domain ? 4 : 0) + 4 + dw + u32(ids.size());
        if (is_domain) { w[h] = u32(ids.size()); h += 4; }
        w[h] = kMagicOut;
        w[h + 2] = rc;
        if (!c.out.empty()) std::memcpy(w + h + 4, c.out.data(), c.out.size());
        for (size_t i = 0; i < ids.size(); i++) w[h + 4 + dw + i] = ids[i];
        sys.kernel.mem.write_block(tls, w, sizeof w);
        return 0;
    }
};

/// The service manager: the one named port, handing out sessions to everything else.
struct ServiceManager : Service {
    const char* name() const override { return "sm:"; }
    Result handle(IpcContext& c) override {
        switch (c.command) {
        case 0: case 4: return 0;
        case 1: {
            char n[9] = {};
            u64 raw = c.arg<u64>();
            std::memcpy(n, &raw, 8);
            auto s = c.sys.open_service(n);
            if (!s) { c.sys.log_once(std::string("unknown service ") + n); return make_result(21, 7); }
            c.out_move.push_back(std::make_shared<Session>(s));
            return 0;
        }
        }
        return unknown_command(c, "sm:");
    }
};
} // namespace

std::shared_ptr<KSession> System::connect_port(const std::string& name) {
    if (name != "sm:") return nullptr;
    return std::make_shared<Session>(std::make_shared<ServiceManager>());
}
