// Networking: the console's BSD socket and name resolution services on top of the host's.
// Host sockets never block. A call that has to wait answers kRetry, and the kernel makes the
// guest thread repeat it a moment later while other threads keep running.
#include "system.h"
#include <algorithm>
#include <atomic>
#include <map>
#include <thread>

#include <arpa/inet.h>
#include <cerrno>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/ioctl.h>
#include <sys/socket.h>
#include <unistd.h>

namespace {
constexpr int kMaxSockets = 128;
constexpr u32 kGuestInet = 2, kGuestNonblock = 0x800, kPeek = 2, kWaitAll = 0x40, kDontWait = 0x80;
// The service reports errors with Linux numbers.
enum GuestError { gEBADF = 9, gEAGAIN = 11, gEINVAL = 22, gEMFILE = 24, gENOPROTOOPT = 92, gEOPNOTSUPP = 95, gEAFNOSUPPORT = 97, gENETDOWN = 100, gETIMEDOUT = 110, gEINPROGRESS = 115 };
int guest_errno(int e) {
#ifdef __linux__
    return e;
#else
    static const std::pair<int, int> table[] = {
        {EAGAIN, 11}, {EDEADLK, 35}, {ENAMETOOLONG, 36}, {ENOPROTOOPT, 92}, {ENOTSOCK, 88}, {EDESTADDRREQ, 89}, {EMSGSIZE, 90}, {EPROTOTYPE, 91}, {EPROTONOSUPPORT, 93},
        {ESOCKTNOSUPPORT, 94}, {EOPNOTSUPP, 95}, {ENOTSUP, 95}, {EPFNOSUPPORT, 96}, {EAFNOSUPPORT, 97}, {EADDRINUSE, 98}, {EADDRNOTAVAIL, 99}, {ENETDOWN, 100}, {ENETUNREACH, 101},
        {ENETRESET, 102}, {ECONNABORTED, 103}, {ECONNRESET, 104}, {ENOBUFS, 105}, {EISCONN, 106}, {ENOTCONN, 107}, {ESHUTDOWN, 108}, {ETIMEDOUT, 110}, {ECONNREFUSED, 111},
        {EHOSTDOWN, 112}, {EHOSTUNREACH, 113}, {EALREADY, 114}, {EINPROGRESS, 115}};
    for (auto& [host, guest] : table) if (host == e) return guest;
    return e < 35 ? e : 5;               // the classic numbers agree
#endif
}

struct Socket {
    int fd = -1;
    bool nonblocking = false, connecting = false;
    u64 receive_timeout = 0, send_timeout = 0;       // ns, 0 for none
    ~Socket() { if (fd >= 0) close(fd); }
};
struct Sockets {
    std::map<int, std::shared_ptr<Socket>> open;
    Socket* get(int fd) { auto it = open.find(fd); return it == open.end() ? nullptr : it->second.get(); }
    int add(int host) {
        auto s = std::make_shared<Socket>();
        s->fd = host;
        fcntl(host, F_SETFL, fcntl(host, F_GETFL, 0) | O_NONBLOCK);
        fcntl(host, F_SETFD, FD_CLOEXEC);
#ifdef SO_NOSIGPIPE
        int on = 1;
        setsockopt(host, SOL_SOCKET, SO_NOSIGPIPE, &on, sizeof on);
#endif
        int n = 3;
        while (open.count(n)) n++;
        open[n] = std::move(s);
        return n;
    }
};

// Guest addresses: length, family, port, address, padding.
struct GuestAddress { u8 length, family; u16 port; u32 address; u8 zero[8]; };
static_assert(sizeof(GuestAddress) == 16);
bool to_host(const std::vector<u8>& v, sockaddr_in& out) {
    GuestAddress g{};
    if (v.size() < 8) return false;
    std::memcpy(&g, v.data(), std::min(v.size(), sizeof g));
    out = {};
    out.sin_family = AF_INET;
    out.sin_port = g.port;
    out.sin_addr.s_addr = g.address;
    return g.family == kGuestInet;
}
GuestAddress to_guest(const sockaddr_in& a) { return {sizeof(GuestAddress), u8(kGuestInet), a.sin_port, a.sin_addr.s_addr, {}}; }

struct Option { int guest, host; };
bool find_option(int level, int name, int& host_level, int& host_name) {
    static const Option socket_options[] = {{0x4, SO_REUSEADDR}, {0x8, SO_KEEPALIVE}, {0x20, SO_BROADCAST}, {0x80, SO_LINGER}, {0x100, SO_OOBINLINE}, {0x200, SO_REUSEPORT},
                                            {0x1001, SO_SNDBUF}, {0x1002, SO_RCVBUF}, {0x1007, SO_ERROR}, {0x1008, SO_TYPE}};
    static const Option tcp_options[] = {{1, TCP_NODELAY},
#ifdef TCP_KEEPIDLE
                                         {0x100, TCP_KEEPIDLE},
#else
                                         {0x100, TCP_KEEPALIVE},
#endif
                                         {0x200, TCP_KEEPINTVL}, {0x400, TCP_KEEPCNT}};
    static const Option ip_options[] = {{3, IP_TOS}, {4, IP_TTL}, {9, IP_MULTICAST_IF}, {10, IP_MULTICAST_TTL}, {11, IP_MULTICAST_LOOP}, {12, IP_ADD_MEMBERSHIP}, {13, IP_DROP_MEMBERSHIP}};
    auto search = [&](const auto& list, int to) {
        for (auto& o : list) if (o.guest == name) { host_level = to; host_name = o.host; return true; }
        return false;
    };
    return level == 0xffff ? search(socket_options, SOL_SOCKET) : level == 6 ? search(tcp_options, IPPROTO_TCP) : level == 0 && search(ip_options, IPPROTO_IP);
}

struct Bsd : Service {
    std::shared_ptr<Sockets> sockets;
    const char* name() const override { return "bsd"; }

    static Result answer(IpcContext& c, s64 r, int error = 0) { c.push<s32>(s32(r)); c.push<s32>(r < 0 ? error : 0); return 0; }
    static Result fail(IpcContext& c, int error) { return answer(c, -1, error); }
    static Result finish(IpcContext& c, s64 r) { return answer(c, r, r < 0 ? guest_errno(errno) : 0); }
    static bool would_block() { return errno == EAGAIN || errno == EWOULDBLOCK; }
    /// Waits again unless `limit` ns (0 for none) have gone by since the call began.
    static bool may_wait(IpcContext& c, u64 limit) { return !limit || c.sys.kernel.now_ns() - c.sys.kernel.current->ipc_since < limit; }
    static Result address(IpcContext& c, size_t buf, const sockaddr_in& a, s64 r) {
        auto g = to_guest(a);
        c.write_buf(buf, &g, sizeof g);
        answer(c, r);
        c.push<u32>(sizeof g);
        return 0;
    }

    Result receive(IpcContext& c, u32 flags, bool from) {
        Socket* s = sockets->get(c.arg<s32>());
        if (!s) return fail(c, gEBADF);
        u64 size = c.out_bufs.empty() ? 0 : std::min<u64>(c.out_bufs[0].size, 1 << 20);
        u64& done = c.sys.kernel.current->ipc_progress;          // only used by "wait for everything"
        bool wait = !s->nonblocking && !(flags & kDontWait), all = wait && (flags & kWaitAll) && !(flags & kPeek);
        std::vector<u8> v(size - std::min(done, size));
        sockaddr_in a{};
        socklen_t alen = sizeof a;
        ssize_t n = recvfrom(s->fd, v.data(), v.size(), flags & kPeek ? MSG_PEEK : 0, reinterpret_cast<sockaddr*>(&a), &alen);
        if (n < 0 && would_block() && wait && may_wait(c, s->receive_timeout)) return kRetry;
        if (n < 0 && !done) return finish(c, n);
        if (n > 0) {
            c.sys.kernel.mem.write_block(c.out_bufs[0].addr + done, v.data(), u64(n));
            if (all && done + u64(n) < size) { done += u64(n); return kRetry; }
        }
        s64 total = s64(done) + std::max<s64>(n, 0);
        return from && alen >= sizeof a ? address(c, 1, a, total) : from ? (answer(c, total), c.push<u32>(0), 0) : answer(c, total);
    }
    Result transmit(IpcContext& c, u32 flags, bool to) {
        Socket* s = sockets->get(c.arg<s32>());
        if (!s) return fail(c, gEBADF);
        auto v = c.read_buf(0);
        u64& done = c.sys.kernel.current->ipc_progress;
        done = std::min<u64>(done, v.size());
        sockaddr_in a;
        bool addressed = to && c.in_bufs.size() > 1 && c.in_bufs[1].size;
        if (addressed && !to_host(c.read_buf(1), a)) return fail(c, gEAFNOSUPPORT);
        int host_flags = 0;
#ifdef MSG_NOSIGNAL
        host_flags = MSG_NOSIGNAL;
#endif
        ssize_t n = sendto(s->fd, v.data() + done, v.size() - done, host_flags, addressed ? reinterpret_cast<sockaddr*>(&a) : nullptr, addressed ? sizeof a : 0);
        bool wait = !s->nonblocking && !(flags & kDontWait);
        if (n >= 0) {
            done += u64(n);
            if (wait && done < v.size()) return kRetry;
            return answer(c, s64(done));
        }
        if (would_block() && wait && may_wait(c, s->send_timeout)) return kRetry;
        return done ? answer(c, s64(done)) : finish(c, -1);
    }
    Result connect_to(IpcContext& c) {
        Socket* s = sockets->get(c.arg<s32>());
        if (!s) return fail(c, gEBADF);
        if (!s->connecting) {
            sockaddr_in a;
            if (!to_host(c.read_buf(0), a)) return fail(c, gEAFNOSUPPORT);
            if (!connect(s->fd, reinterpret_cast<sockaddr*>(&a), sizeof a)) return answer(c, 0);
            if (errno != EINPROGRESS || s->nonblocking) return finish(c, -1);
            s->connecting = true;
        }
        pollfd p{s->fd, POLLOUT, 0};
        if (poll(&p, 1, 0) == 0) return kRetry;
        s->connecting = false;
        int e = 0;
        socklen_t n = sizeof e;
        getsockopt(s->fd, SOL_SOCKET, SO_ERROR, &e, &n);
        return e ? fail(c, guest_errno(e)) : answer(c, 0);
    }
    Result wait_many(IpcContext& c) {
        struct Entry { s32 fd; s16 events, revents; };
        u32 n = c.arg<u32>(0);
        s32 timeout = c.arg<s32>(4);
        auto raw = c.read_buf(0);
        if (n > 1024 || raw.size() < n * sizeof(Entry)) return fail(c, gEINVAL);
        std::vector<Entry> e(n);
        if (n) std::memcpy(e.data(), raw.data(), n * sizeof(Entry));
        std::vector<pollfd> p(n);
        for (u32 i = 0; i < n; i++) {
            Socket* s = e[i].fd < 0 ? nullptr : sockets->get(e[i].fd);
            int ev = e[i].events;
            p[i] = {s ? s->fd : -1, short((ev & 0x41 ? POLLIN : 0) | (ev & 0x82 ? POLLPRI : 0) | (ev & 0x104 ? POLLOUT : 0)), 0};
        }
        if (poll(p.data(), nfds_t(n), 0) < 0) return finish(c, -1);
        int ready = 0;
        for (u32 i = 0; i < n; i++) {
            int r = p[i].revents, ev = e[i].events;
            e[i].revents = s16((r & POLLIN ? ev & 0x41 : 0) | (r & POLLPRI ? ev & 0x82 : 0) | (r & POLLOUT ? ev & 0x104 : 0) | (r & POLLERR ? 8 : 0) | (r & POLLHUP ? 16 : 0) | (r & POLLNVAL ? 32 : 0));
            if (e[i].fd >= 0 && !sockets->get(e[i].fd)) e[i].revents = 32;
            ready += e[i].revents != 0;
        }
        if (!ready && timeout && may_wait(c, timeout < 0 ? 0 : u64(timeout) * 1000000)) return kRetry;
        c.write_buf(0, e.data(), n * sizeof(Entry));
        return answer(c, ready);
    }
    Result select_many(IpcContext& c) {
        s32 n = c.arg<s32>(0);
        s64 sec = c.arg<s64>(8), usec = c.arg<s64>(16);
        bool forever = c.arg<u8>(24);
        if (n < 0 || n > 1024 || sec < 0 || usec < 0) return fail(c, gEINVAL);
        std::vector<u8> in[3], out[3];
        for (size_t k = 0; k < 3; k++) { in[k] = c.read_buf(k); out[k].resize(in[k].size()); }
        auto has = [&](int k, int fd) { return size_t(fd / 8) < in[k].size() && in[k][size_t(fd / 8)] >> (fd % 8) & 1; };
        std::vector<pollfd> p;
        std::vector<int> fds;
        for (int fd = 0; fd < n; fd++) {
            short ev = short((has(0, fd) ? POLLIN : 0) | (has(1, fd) ? POLLOUT : 0) | (has(2, fd) ? POLLPRI : 0));
            if (!ev) continue;
            Socket* s = sockets->get(fd);
            if (!s) return fail(c, gEBADF);
            p.push_back({s->fd, ev, 0});
            fds.push_back(fd);
        }
        if (poll(p.data(), nfds_t(p.size()), 0) < 0) return finish(c, -1);
        int ready = 0;
        for (size_t i = 0; i < p.size(); i++) {
            const int masks[3] = {POLLIN | POLLHUP | POLLERR, POLLOUT | POLLERR, POLLPRI};
            for (int k = 0; k < 3; k++)
                if (has(k, fds[i]) && p[i].revents & masks[k]) { out[k][size_t(fds[i] / 8)] |= u8(1 << (fds[i] % 8)); ready++; }
        }
        u64 limit = u64(std::min<s64>(sec, 1000000000)) * 1000000000 + u64(std::min<s64>(usec, 1000000000)) * 1000;
        if (!ready && (forever || (limit && may_wait(c, limit)))) return kRetry;
        for (size_t k = 0; k < 3; k++) c.write_buf(k, out[k].data(), out[k].size());
        return answer(c, ready);
    }
    Result get_option(IpcContext& c) {
        Socket* s = sockets->get(c.arg<s32>());
        if (!s) return fail(c, gEBADF);
        int level = c.arg<s32>(4), name = c.arg<s32>(8), hl, hn;
        auto reply = [&](const void* p, u32 n) { c.write_buf(0, p, n); answer(c, 0); c.push<u32>(u32(std::min<u64>(n, c.out_bufs.empty() ? 0 : c.out_bufs[0].size))); return Result(0); };
        if (level == 0xffff && (name == 0x1005 || name == 0x1006)) {
            u64 t = name == 0x1005 ? s->send_timeout : s->receive_timeout;
            const u64 tv[2] = {t / 1000000000, t % 1000000000 / 1000};
            return reply(tv, sizeof tv);
        }
        if (!find_option(level, name, hl, hn)) return fail(c, gENOPROTOOPT);
        int v[4] = {};
        socklen_t n = sizeof v;
        if (getsockopt(s->fd, hl, hn, v, &n)) return finish(c, -1);
        if (hl == SOL_SOCKET && hn == SO_ERROR) v[0] = guest_errno(v[0]);
        return reply(v, n);
    }
    Result set_option(IpcContext& c) {
        Socket* s = sockets->get(c.arg<s32>());
        if (!s) return fail(c, gEBADF);
        int level = c.arg<s32>(4), name = c.arg<s32>(8), hl, hn;
        auto v = c.read_buf(0);
        if (level == 0xffff && (name == 0x1005 || name == 0x1006)) {
            u64 tv[2];
            if (v.size() < sizeof tv) return fail(c, gEINVAL);
            std::memcpy(tv, v.data(), sizeof tv);
            (name == 0x1005 ? s->send_timeout : s->receive_timeout) = std::min<u64>(tv[0], 1000000000) * 1000000000 + std::min<u64>(tv[1], 1000000) * 1000;
            return answer(c, 0);
        }
        if (level == 0xffff && name == 0x800) return answer(c, 0);           // no SIGPIPE: always so
        if (!find_option(level, name, hl, hn)) return fail(c, gENOPROTOOPT);
        return finish(c, setsockopt(s->fd, hl, hn, v.data(), socklen_t(v.size())));
    }

    Result handle(IpcContext& c) override {
        Socket* s = sockets->get(c.arg<s32>());
        switch (c.command) {
        case 0: return (c.push<u64>(1), 0);                                  // register the client
        case 1: return 0;
        case 2: case 3: {
            u32 type = c.arg<u32>(4);
            if (!c.sys.network_allowed) return fail(c, gENETDOWN);
            if (c.arg<u32>(0) != kGuestInet) return fail(c, gEAFNOSUPPORT);
            if (sockets->open.size() >= kMaxSockets) return fail(c, gEMFILE);
            u32 kind = type & 0xff;
            if (kind != 1 && kind != 2) return fail(c, gEINVAL);             // streams and datagrams
            int fd = socket(AF_INET, kind == 1 ? SOCK_STREAM : SOCK_DGRAM, c.arg<s32>(8));
            if (fd < 0) return finish(c, -1);
            int n = sockets->add(fd);
            sockets->get(n)->nonblocking = type & 0x20000000;
            return answer(c, n);
        }
        case 4: return fail(c, 2);                                           // no device files
        case 5: return select_many(c);
        case 6: return wait_many(c);
        case 7: answer(c, -1, gEOPNOTSUPP); c.push<u32>(0); return 0;        // sysctl
        case 8: return receive(c, c.arg<u32>(4), false);
        case 9: return receive(c, c.arg<u32>(4), true);
        case 10: return transmit(c, c.arg<u32>(4), false);
        case 11: return transmit(c, c.arg<u32>(4), true);
        case 12: {
            if (!s) return fail(c, gEBADF);
            sockaddr_in a{};
            socklen_t n = sizeof a;
            if (sockets->open.size() >= kMaxSockets) return fail(c, gEMFILE);
            int fd = accept(s->fd, reinterpret_cast<sockaddr*>(&a), &n);
            if (fd < 0) return would_block() && !s->nonblocking && may_wait(c, s->receive_timeout) ? kRetry : finish(c, -1);
            return address(c, 0, a, sockets->add(fd));
        }
        case 13: {
            sockaddr_in a;
            if (!s) return fail(c, gEBADF);
            if (!to_host(c.read_buf(0), a)) return fail(c, gEAFNOSUPPORT);
            return finish(c, bind(s->fd, reinterpret_cast<sockaddr*>(&a), sizeof a));
        }
        case 14: return connect_to(c);
        case 15: case 16: {
            if (!s) return fail(c, gEBADF);
            sockaddr_in a{};
            socklen_t n = sizeof a;
            int r = (c.command == 15 ? getpeername : getsockname)(s->fd, reinterpret_cast<sockaddr*>(&a), &n);
            return r ? finish(c, r) : address(c, 0, a, 0);
        }
        case 17: return get_option(c);
        case 18: return s ? finish(c, listen(s->fd, c.arg<s32>(4))) : fail(c, gEBADF);
        case 19: {
            if (!s) return fail(c, gEBADF);
            u32 request = c.arg<u32>(4);
            if (request == 0x4004667f) {                                     // bytes waiting
                int n = 0, r = ioctl(s->fd, FIONREAD, &n);
                c.write_buf(0, &n, 4);
                return finish(c, r);
            }
            if (request == 0x8004667e) { auto v = c.read_buf(0); s->nonblocking = v.size() >= 4 && (v[0] | v[1] | v[2] | v[3]); return answer(c, 0); }
            return fail(c, gEOPNOTSUPP);
        }
        case 20:
            if (!s) return fail(c, gEBADF);
            if (c.arg<s32>(4) == 3) return answer(c, s->nonblocking ? kGuestNonblock : 0);
            if (c.arg<s32>(4) == 4) { s->nonblocking = c.arg<u32>(8) & kGuestNonblock; return answer(c, 0); }
            return fail(c, gEINVAL);
        case 21: return set_option(c);
        case 22: return s ? finish(c, shutdown(s->fd, c.arg<s32>(4))) : fail(c, gEBADF);
        case 23: for (auto& [n, e] : sockets->open) shutdown(e->fd, c.arg<s32>()); return answer(c, 0);
        case 24: return transmit(c, 0, false);
        case 25: return receive(c, 0, false);
        case 26: return s ? (sockets->open.erase(c.arg<s32>()), answer(c, 0)) : fail(c, gEBADF);
        case 27: {
            if (!s) return fail(c, gEBADF);
            if (sockets->open.size() >= kMaxSockets) return fail(c, gEMFILE);
            int fd = dup(s->fd);
            return fd < 0 ? finish(c, fd) : answer(c, sockets->add(fd));
        }
        case 29: case 30: return fail(c, gEOPNOTSUPP);
        }
        return unknown_command(c, "bsd");
    }
};

// ---- Names ----
int guest_gai(int e) {
    switch (e) {
    case 0: return 0;
    case EAI_AGAIN: return 2;
    case EAI_BADFLAGS: return 3;
    case EAI_FAMILY: return 5;
    case EAI_MEMORY: return 6;
    case EAI_SERVICE: return 9;
    case EAI_SOCKTYPE: return 10;
    case EAI_NONAME: return 8;
    }
    return 4;
}
void put32(std::vector<u8>& v, u32 x) { for (int i = 24; i >= 0; i -= 8) v.push_back(u8(x >> i)); }
void put_text(std::vector<u8>& v, const std::string& s) { v.insert(v.end(), s.begin(), s.end()); v.push_back(0); }

/// A lookup on its own host thread, since the host's resolver blocks.
struct Lookup {
    std::string node, service, host_out, service_out;
    bool has_node = false, has_service = false, reverse = false;
    int flags = 0, type = 0, protocol = 0;
    sockaddr_in from{};
    struct Found { int type, protocol; sockaddr_in address; };
    std::vector<Found> found;
    std::string canonical;
    int error = 0;
    std::atomic<bool> done{false};

    void work() {
        if (reverse) {
            char h[NI_MAXHOST] = {}, s[NI_MAXSERV] = {};
            error = getnameinfo(reinterpret_cast<sockaddr*>(&from), sizeof from, h, sizeof h, s, sizeof s, flags);
            host_out = h; service_out = s;
        } else {
            addrinfo hint{}, *list = nullptr;
            hint.ai_family = AF_INET; hint.ai_flags = flags; hint.ai_socktype = type; hint.ai_protocol = protocol;
            error = getaddrinfo(has_node ? node.c_str() : nullptr, has_service ? service.c_str() : nullptr, &hint, &list);
            for (auto* a = list; a && found.size() < 32; a = a->ai_next) {
                if (a->ai_family != AF_INET || a->ai_addrlen < sizeof(sockaddr_in)) continue;
                Found f{a->ai_socktype, a->ai_protocol, {}};
                std::memcpy(&f.address, a->ai_addr, sizeof f.address);
                found.push_back(f);
                if (a->ai_canonname && canonical.empty()) canonical = a->ai_canonname;
            }
            if (list) freeaddrinfo(list);
        }
        done = true;
    }
};
/// Starts the lookup `make` describes the first time; null while it is still running.
template <class F> std::shared_ptr<Lookup> look_up(IpcContext& c, F&& make) {
    auto& state = c.sys.kernel.current->ipc_state;
    if (!state) {
        auto l = std::make_shared<Lookup>();
        make(*l);
        state = l;
        std::thread([l] { l->work(); }).detach();
    }
    auto l = std::static_pointer_cast<Lookup>(state);
    return l->done ? l : nullptr;
}
Result resolver(IpcContext& c) {
    switch (c.command) {
    case 2: case 3: {                                    // host by name, host by address
        if (!c.sys.network_allowed) { c.push<u32>(2); c.push<u32>(gENETDOWN); c.push<u32>(0); return 0; }
        auto l = look_up(c, [&](Lookup& q) {
            if (c.command == 2) { q.node = c.read_str(0); q.has_node = true; q.type = SOCK_STREAM; return; }
            auto a = c.read_buf(0);
            q.reverse = true; q.flags = NI_NAMEREQD; q.from.sin_family = AF_INET;
            if (a.size() >= 4) std::memcpy(&q.from.sin_addr, a.data(), 4);
        });
        if (!l) return kRetry;
        if (l->error || (!l->reverse && l->found.empty())) { c.push<u32>(l->error == EAI_AGAIN ? 2 : 1); c.push<u32>(0); c.push<u32>(0); return 0; }
        if (l->reverse) l->found.push_back({0, 0, l->from});
        std::vector<u8> v;
        put_text(v, l->reverse ? l->host_out : l->node);
        put32(v, 0);                                     // no aliases
        put32(v, kGuestInet << 16 | 4);                  // family and address length
        put32(v, u32(l->found.size()));
        for (auto& f : l->found) put32(v, f.address.sin_addr.s_addr);       // swapped once more than expected
        if (c.out_bufs.empty() || v.size() > c.out_bufs[0].size) { c.push<u32>(3); c.push<u32>(105); c.push<u32>(0); return 0; }
        c.write_buf(0, v.data(), v.size());
        c.push<u32>(0); c.push<u32>(0); c.push<u32>(u32(v.size()));
        return 0;
    }
    case 4: case 5: { char text[] = "The name could not be resolved."; c.write_buf(0, text, sizeof text); return 0; }
    case 6: {
        auto reply = [&](int r, size_t n) { c.push<u32>(0); c.push<s32>(r); c.push<u32>(u32(n)); return Result(0); };
        if (!c.sys.network_allowed) return reply(2, 0);
        auto l = look_up(c, [&](Lookup& q) {
            q.node = c.read_str(0); q.service = c.read_str(1);
            q.has_node = !q.node.empty(); q.has_service = !q.service.empty();
            auto h = c.read_buf(2);
            if (h.size() < 24) return;
            u32 w[6];
            for (size_t i = 0; i < 6; i++) w[i] = u32(h[i * 4]) << 24 | u32(h[i * 4 + 1]) << 16 | u32(h[i * 4 + 2]) << 8 | h[i * 4 + 3];
            if (w[0] != 0xbeefcafe) return;
            q.flags = (w[1] & 1 ? AI_PASSIVE : 0) | (w[1] & 2 ? AI_CANONNAME : 0) | (w[1] & 4 ? AI_NUMERICHOST : 0) | (w[1] & 8 ? AI_NUMERICSERV : 0);
            q.type = w[3] == 1 ? SOCK_STREAM : w[3] == 2 ? SOCK_DGRAM : 0;
            q.protocol = int(w[4]);
        });
        if (!l) return kRetry;
        if (l->error || l->found.empty()) return reply(l->error ? guest_gai(l->error) : 8, 0);
        std::vector<u8> v;
        for (size_t i = 0; i < l->found.size(); i++) {
            auto& f = l->found[i];
            std::vector<u8> e;
            put32(e, 0xbeefcafe); put32(e, 0); put32(e, kGuestInet); put32(e, u32(f.type == SOCK_STREAM ? 1 : f.type == SOCK_DGRAM ? 2 : 3)); put32(e, u32(f.protocol)); put32(e, 16);
            auto g = to_guest(f.address);
            g.port = __builtin_bswap16(g.port);          // the format swaps these once more than needed
            g.address = __builtin_bswap32(g.address);
            const u8* p = reinterpret_cast<const u8*>(&g);
            e.insert(e.end(), p, p + sizeof g);
            put_text(e, i ? "" : l->canonical);
            if (c.out_bufs.empty() || v.size() + e.size() + 4 > c.out_bufs[0].size) break;
            v.insert(v.end(), e.begin(), e.end());
        }
        if (v.empty()) return reply(14, 0);
        put32(v, 0);
        c.write_buf(0, v.data(), v.size());
        return reply(0, v.size());
    }
    case 7: {
        if (!c.sys.network_allowed) { c.push<u32>(0); c.push<s32>(2); return 0; }
        auto l = look_up(c, [&](Lookup& q) {
            u32 f = c.arg<u32>();
            q.reverse = true;
            q.flags = (f & 1 ? NI_NOFQDN : 0) | (f & 2 ? NI_NUMERICHOST : 0) | (f & 4 ? NI_NAMEREQD : 0) | (f & 8 ? NI_NUMERICSERV : 0) | (f & 16 ? NI_DGRAM : 0);
            to_host(c.read_buf(0), q.from);
        });
        if (!l) return kRetry;
        if (!l->error) { c.write_buf(0, l->host_out.c_str(), l->host_out.size() + 1); c.write_buf(1, l->service_out.c_str(), l->service_out.size() + 1); }
        c.push<u32>(0); c.push<s32>(guest_gai(l->error));
        return 0;
    }
    case 8: c.push<u32>(1); return 0;
    case 9: return 0;
    }
    return unknown_command(c, "sfdnsres");
}

/// The host's own address in network order, or 0 without a connection. Sends nothing.
u32 local_address() {
    int fd = socket(AF_INET, SOCK_DGRAM, 0);
    if (fd < 0) return 0;
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_port = htons(53);
    a.sin_addr.s_addr = htonl(0x08080808);
    socklen_t n = sizeof a;
    bool ok = !connect(fd, reinterpret_cast<sockaddr*>(&a), sizeof a) && !getsockname(fd, reinterpret_cast<sockaddr*>(&a), &n);
    close(fd);
    return ok ? a.sin_addr.s_addr : 0;
}

// ---- Network state ----
constexpr Result kNotConnected = 110 | 300 << 9;
Result network_state(IpcContext& c) {
    u32 ip = c.sys.network_allowed ? local_address() : 0;
    auto put_ip = [&](u32 a) { c.push<u32>(a); };
    switch (c.command) {
    case 1: c.push<u64>(1); return 0;
    case 4:
        c.out_objects.push_back(service("nifm:IRequest", [](IpcContext& r) -> Result {
            bool up = r.sys.network_allowed && local_address();
            switch (r.command) {
            case 0: r.push<u32>(up ? 3 : 1); return 0;                       // accepted or free
            case 1: return up ? 0 : kNotConnected;
            case 2: for (int i = 0; i < 2; i++) { auto e = std::make_shared<KEvent>(); e->set = up; r.out_copy.push_back(e); } return 0;
            case 3: case 4: case 5: case 6: case 8: case 9: case 10: case 11: return 0;
            }
            return unknown_command(r, "nifm:IRequest");
        }));
        return 0;
    case 5: return kNotConnected;                                            // no stored profile
    case 12: if (!ip) return kNotConnected; put_ip(ip); return 0;
    case 15: {
        if (!ip) return kNotConnected;
        u8 v[0x16] = {1};                                                    // automatic address, mask, gateway; automatic name servers
        const u32 mask = htonl(0xffffff00), gateway = (ip & mask) | htonl(1);
        std::memcpy(v + 1, &ip, 4); std::memcpy(v + 5, &mask, 4); std::memcpy(v + 9, &gateway, 4);
        v[13] = 1;
        std::memcpy(v + 14, &gateway, 4);
        for (u8 b : v) c.push(b);
        return 0;
    }
    case 16: return 0;
    case 17: c.push<u8>(c.sys.network_allowed); return 0;
    case 18: if (!ip) return kNotConnected; c.push<u8>(1); c.push<u8>(3); c.push<u8>(4); return 0;     // Wi-Fi, full strength, connected
    case 20: c.push<u8>(0); return 0;
    case 21: c.push<u8>(ip != 0); return 0;
    }
    return unknown_command(c, "nifm:IGeneralService");
}
} // namespace

ServiceRef make_network_service(System& sys, const std::string& n) {
    if (n == "bsd:u" || n == "bsd:s") {
        if (!sys.sockets) sys.sockets = std::make_shared<Sockets>();
        auto b = std::make_shared<Bsd>();
        b->sockets = std::static_pointer_cast<Sockets>(sys.sockets);
        return b;
    }
    if (n == "sfdnsres") return service("sfdnsres", resolver);
    if (n == "nifm:u" || n == "nifm:s" || n == "nifm:a") return service("nifm", [](IpcContext& c) -> Result {
        if (c.command != 4 && c.command != 5) return unknown_command(c, "nifm");
        c.out_objects.push_back(service("nifm:IGeneralService", network_state));
        return 0;
    });
    return nullptr;
}
