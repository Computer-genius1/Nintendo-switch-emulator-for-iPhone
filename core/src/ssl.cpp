// Secure connections: the console's TLS client service, done by Mbed TLS over an emulated socket.
#include "net.h"
#include <algorithm>
#include <cerrno>
#include <fstream>
#include <iterator>
#include <utility>

#include <mbedtls/error.h>
#include <mbedtls/pk.h>
#include <mbedtls/ssl.h>
#include <mbedtls/x509_crl.h>
#include <mbedtls/x509_crt.h>
#include <poll.h>
#include <psa/crypto.h>

namespace {
constexpr Result kBadInput = make_result(123, 101), kNoSocket = make_result(123, 103), kFailed = make_result(123, 206),
                 kWouldBlock = make_result(123, 204), kNotVerified = make_result(123, 207), kUnsupported = make_result(123, 116);
// Which reason belongs to which of these three numbers is a guess; programs treat them alike.
constexpr Result kUntrusted = make_result(123, 301), kExpired = make_result(123, 303), kWrongName = make_result(123, 304);
constexpr u64 kBlockingLimit = 300ull * 1000000000;
constexpr size_t kMaxImport = 1 << 20;
enum Verify : u32 { PeerCa = 1, HostName = 2, DateCheck = 4 };

struct Context {
    u32 versions = 1;
    s32 crl_date_check = 1;
    int connections = 0;
    u64 next_id = 1;
    struct Import { u64 id; bool pem; std::vector<u8> data; };
    std::vector<Import> authorities, revocations;
    u64 client_id = 0;
    std::vector<u8> client_certificate, client_key;
};
int random_bytes(void*, unsigned char* p, size_t n) { return psa_generate_random(p, n) == PSA_SUCCESS ? 0 : MBEDTLS_ERR_SSL_INTERNAL_ERROR; }
std::vector<u8> terminated(std::vector<u8> v, bool pem) { if (pem && (v.empty() || v.back())) v.push_back(0); return v; }
bool parses(mbedtls_x509_crt& c, const std::vector<u8>& v, bool pem) {
    return (pem ? mbedtls_x509_crt_parse(&c, v.data(), v.size()) : mbedtls_x509_crt_parse_der(&c, v.data(), v.size())) >= 0;
}

struct Connection : Service {
    std::shared_ptr<Context> context;
    std::shared_ptr<Socket> socket;
    int descriptor = -1;
    std::string host;
    u32 verify = PeerCa | HostName, io_mode = 1, cache_mode = 0, renegotiation = 0, timeout = 0;
    bool options[4] = {};             // keep the socket, whole chain, skip default checks, ALPN
    std::vector<std::string> protocols;
    std::vector<const char*> protocol_list;
    Result verify_error = 0;
    bool set_up = false, connected = false, dead = false;
    std::vector<u8> plain;            // received and decrypted, not yet read
    size_t plain_pos = 0;

    mbedtls_ssl_context ssl;
    mbedtls_ssl_config config;
    mbedtls_x509_crt authorities, own;
    mbedtls_x509_crl revoked;
    mbedtls_pk_context key;

    explicit Connection(std::shared_ptr<Context> c) : context(std::move(c)) {
        context->connections++;
        mbedtls_ssl_init(&ssl); mbedtls_ssl_config_init(&config); mbedtls_x509_crt_init(&authorities); mbedtls_x509_crt_init(&own);
        mbedtls_x509_crl_init(&revoked); mbedtls_pk_init(&key);
    }
    ~Connection() override {
        if (connected && !dead) mbedtls_ssl_close_notify(&ssl);
        mbedtls_ssl_free(&ssl); mbedtls_ssl_config_free(&config); mbedtls_x509_crt_free(&authorities); mbedtls_x509_crt_free(&own);
        mbedtls_x509_crl_free(&revoked); mbedtls_pk_free(&key);
        context->connections--;
    }
    Connection(const Connection&) = delete;
    const char* name() const override { return "ssl:ISslConnection"; }

    static int transmit(void* p, const unsigned char* d, size_t n) {
        int flags = 0;
#ifdef MSG_NOSIGNAL
        flags = MSG_NOSIGNAL;
#endif
        ssize_t r = send(static_cast<Connection*>(p)->socket->fd, d, n, flags);
        return r >= 0 ? int(r) : errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR ? MBEDTLS_ERR_SSL_WANT_WRITE : MBEDTLS_ERR_SSL_INTERNAL_ERROR;
    }
    static int receive(void* p, unsigned char* d, size_t n) {
        ssize_t r = recv(static_cast<Connection*>(p)->socket->fd, d, n, 0);
        return r >= 0 ? int(r) : errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR ? MBEDTLS_ERR_SSL_WANT_READ : MBEDTLS_ERR_SSL_INTERNAL_ERROR;
    }
    /// Drops the complaints about checks the program turned off.
    static int check(void* p, mbedtls_x509_crt*, int, u32* flags) {
        u32 v = static_cast<Connection*>(p)->verify;
        constexpr u32 dates = MBEDTLS_X509_BADCERT_EXPIRED | MBEDTLS_X509_BADCERT_FUTURE | MBEDTLS_X509_BADCRL_EXPIRED | MBEDTLS_X509_BADCRL_FUTURE;
        if (!(v & DateCheck)) *flags &= ~dates;
        if (!(v & HostName)) *flags &= ~u32(MBEDTLS_X509_BADCERT_CN_MISMATCH);
        if (!(v & PeerCa)) *flags &= dates | MBEDTLS_X509_BADCERT_CN_MISMATCH;
        return 0;
    }

    bool prepare(System& sys) {
        if (psa_crypto_init() != PSA_SUCCESS || mbedtls_ssl_config_defaults(&config, MBEDTLS_SSL_IS_CLIENT, MBEDTLS_SSL_TRANSPORT_STREAM, MBEDTLS_SSL_PRESET_DEFAULT)) return false;
        mbedtls_ssl_conf_rng(&config, random_bytes, nullptr);
        // Versions before 1.2 aren't offered. "Automatic" also allows 1.3.
        bool only12 = !(context->versions & (1 | 1 << 24 | 1 << 6)), only13 = (context->versions & 0x1000079) == 1 << 6;
        mbedtls_ssl_conf_min_tls_version(&config, only13 ? MBEDTLS_SSL_VERSION_TLS1_3 : MBEDTLS_SSL_VERSION_TLS1_2);
        mbedtls_ssl_conf_max_tls_version(&config, only12 ? MBEDTLS_SSL_VERSION_TLS1_2 : MBEDTLS_SSL_VERSION_TLS1_3);
        mbedtls_ssl_conf_authmode(&config, verify & (PeerCa | HostName | DateCheck) ? MBEDTLS_SSL_VERIFY_REQUIRED : MBEDTLS_SSL_VERIFY_NONE);
        mbedtls_ssl_conf_verify(&config, check, this);

        std::ifstream f(sys.certificates_path, std::ios::binary);
        std::vector<u8> roots{std::istreambuf_iterator<char>(f), {}};
        if (roots.empty() || !parses(authorities, terminated(std::move(roots), true), true)) sys.log_once("no trusted certificates");
        for (auto& i : context->authorities) parses(authorities, i.data, i.pem);
        for (auto& i : context->revocations) mbedtls_x509_crl_parse(&revoked, i.data.data(), i.data.size());
        mbedtls_ssl_conf_ca_chain(&config, &authorities, context->revocations.empty() ? nullptr : &revoked);
        if (context->client_id) {
            bool ok = mbedtls_x509_crt_parse(&own, context->client_certificate.data(), context->client_certificate.size()) == 0 &&
                      !mbedtls_pk_parse_key(&key, context->client_key.data(), context->client_key.size(), nullptr, 0, random_bytes, nullptr);
            if (!ok || mbedtls_ssl_conf_own_cert(&config, &own, &key)) return false;
        }
        if (options[3] && !protocols.empty()) {
            protocol_list.clear();
            for (auto& p : protocols) protocol_list.push_back(p.c_str());
            protocol_list.push_back(nullptr);
            if (mbedtls_ssl_conf_alpn_protocols(&config, protocol_list.data())) return false;
        }
        if (mbedtls_ssl_setup(&ssl, &config) || mbedtls_ssl_set_hostname(&ssl, host.empty() ? nullptr : host.c_str())) return false;
        mbedtls_ssl_set_bio(&ssl, this, transmit, receive, nullptr);
        return true;
    }

    static bool waiting(int r) { return r == MBEDTLS_ERR_SSL_WANT_READ || r == MBEDTLS_ERR_SSL_WANT_WRITE; }
    /// The call's answer when nothing can move right now.
    Result wait(IpcContext& c) const {
        u64 limit = timeout ? u64(timeout) * 1000000 : kBlockingLimit;
        return io_mode == 1 && c.sys.kernel.now_ns() - c.sys.kernel.current->ipc_since < limit ? kRetry : kWouldBlock;
    }
    Result handshake(IpcContext& c, bool want_certificates) {
        if (!socket) return kNoSocket;
        if (dead) return kFailed;
        if (verify & HostName && host.empty()) return kBadInput;
        if (!set_up) {
            if (!prepare(c.sys)) { dead = true; return kFailed; }
            set_up = true;
        }
        if (!connected) {
            int r = mbedtls_ssl_handshake(&ssl);
            if (waiting(r)) {
                Result w = wait(c);
                if (w != kRetry && want_certificates) { c.push<u32>(0); c.push<u32>(0); }
                return w;
            }
            if (r) {
                dead = true;
                u32 flags = mbedtls_ssl_get_verify_result(&ssl);
                char text[96];
                mbedtls_strerror(r, text, sizeof text);
                c.sys.log("secure connection to " + host + " failed: " + text);
                if (r != MBEDTLS_ERR_X509_CERT_VERIFY_FAILED && r != MBEDTLS_ERR_SSL_BAD_CERTIFICATE) return kFailed;
                verify_error = flags & MBEDTLS_X509_BADCERT_NOT_TRUSTED ? kUntrusted : flags & MBEDTLS_X509_BADCERT_CN_MISMATCH ? kWrongName
                             : flags & (MBEDTLS_X509_BADCERT_EXPIRED | MBEDTLS_X509_BADCERT_FUTURE) ? kExpired : kUntrusted;
                return kNotVerified;
            }
            connected = true;
        }
        if (!want_certificates) return 0;
        u32 count = 0;
        auto data = server_certificates(count);
        if (data.size() > (c.out_bufs.empty() ? 0 : c.out_bufs[0].size)) { data.clear(); count = 0; }
        c.write_buf(0, data.data(), data.size());
        c.push<u32>(u32(data.size()));
        c.push<u32>(count);
        return 0;
    }
    std::vector<u8> server_certificates(u32& count) const {
        std::vector<u8> v;
        count = 0;
        auto* first = connected && verify & PeerCa ? mbedtls_ssl_get_peer_cert(&ssl) : nullptr;
        if (!first) return v;
        if (!options[1]) { count = 1; return {first->raw.p, first->raw.p + first->raw.len}; }
        auto put = [&](size_t at, auto x) { std::memcpy(v.data() + at, &x, sizeof x); };
        for (auto* x = first; x; x = x->next) count++;
        v.resize(16 + count * 8);
        put(0, u64(0x4e4d684374726543)); put(8, count);
        size_t at = 16;
        for (auto* x = first; x; x = x->next, at += 8) {
            put(at, u32(x->raw.len)); put(at + 4, u32(v.size()));
            v.insert(v.end(), x->raw.p, x->raw.p + x->raw.len);
        }
        return v;
    }
    size_t buffered() const { return plain.size() - plain_pos; }
    /// Decrypts more data into the empty buffer. Returns a positive count, 0 at the end, or an error.
    int fill() {
        plain.resize(16384);
        plain_pos = 0;
        int r;
        do r = mbedtls_ssl_read(&ssl, plain.data(), plain.size()); while (r == MBEDTLS_ERR_SSL_RECEIVED_NEW_SESSION_TICKET);
        plain.resize(size_t(std::max(r, 0)));
        return r == MBEDTLS_ERR_SSL_PEER_CLOSE_NOTIFY || r == MBEDTLS_ERR_SSL_CONN_EOF ? 0 : r;
    }
    Result read(IpcContext& c, bool keep) {
        if (!connected || dead) return kNoSocket;
        if (!buffered()) {
            int r = fill();
            if (waiting(r)) return wait(c);
            if (r < 0) { dead = true; return kFailed; }
        }
        size_t n = std::min<u64>(buffered(), c.out_bufs.empty() ? 0 : c.out_bufs[0].size);
        c.write_buf(0, plain.data() + plain_pos, n);
        if (!keep) plain_pos += n;
        c.push<u32>(u32(n));
        return 0;
    }
    Result write(IpcContext& c) {
        if (!connected || dead) return kNoSocket;
        auto v = c.read_buf(0);
        u64& done = c.sys.kernel.current->ipc_progress;
        done = std::min<u64>(done, v.size());
        while (done < v.size()) {
            int r = mbedtls_ssl_write(&ssl, v.data() + done, v.size() - done);
            if (waiting(r)) {
                Result w = wait(c);
                if (w == kRetry || !done) return w;
                break;
            }
            if (r < 0) { dead = true; return kFailed; }
            done += u64(r);
            if (io_mode != 1) break;
        }
        c.push<u32>(u32(done));
        return 0;
    }
    Result poll_events(IpcContext& c) {
        if (!socket) return kNoSocket;
        u32 want = c.arg<u32>(0), limit = c.arg<u32>(4), got = 0;
        pollfd p{socket->fd, short((want & 1 ? POLLIN : 0) | (want & 2 ? POLLOUT : 0) | (want & 4 ? POLLPRI : 0)), 0};
        poll(&p, 1, 0);
        if (want & 1 && (buffered() || (connected && mbedtls_ssl_get_bytes_avail(&ssl)) || p.revents & (POLLIN | POLLHUP))) got |= 1;
        if (want & 2 && p.revents & POLLOUT) got |= 2;
        if (p.revents & (POLLPRI | POLLERR)) got |= 4;
        if (!got && limit) return c.sys.kernel.now_ns() - c.sys.kernel.current->ipc_since < u64(limit) * 1000000 ? kRetry : kWouldBlock;
        c.push<u32>(got);
        return 0;
    }

    Result handle(IpcContext& c) override {
        u32 a = c.arg<u32>(), b = c.arg<u32>(4);
        auto value = [&](u32 v) { c.push<u32>(v); return Result(0); };
        switch (c.command) {
        case 0: {
            if (socket || !c.sys.sockets) return kNoSocket;
            auto& open = std::static_pointer_cast<Sockets>(c.sys.sockets)->open;
            auto it = open.find(s32(a));
            if (it == open.end()) return kNoSocket;
            socket = it->second;
            descriptor = s32(a);
            return value(options[0] ? ~0u : a);         // the program closes what it gets back
        }
        case 1: { host = c.read_str(0); return host.size() < 256 ? 0 : kBadInput; }
        case 2: verify = a; return 0;
        case 3: if (a != 1 && a != 2) return kBadInput; io_mode = a; return 0;
        case 4: return value(u32(descriptor));
        case 5: c.write_buf(0, host.c_str(), host.size() + 1); return value(u32(host.size()));
        case 6: return value(verify);
        case 7: return value(io_mode);
        case 8: return handshake(c, false);
        case 9: return handshake(c, true);
        case 10: return read(c, false);
        case 11: return write(c);
        case 12: return value(u32(buffered() + (connected ? mbedtls_ssl_get_bytes_avail(&ssl) : 0)));
        case 13: return read(c, true);
        case 14: return poll_events(c);
        case 15: return std::exchange(verify_error, 0);
        case 16: { u32 n; return value(u32(server_certificates(n).size())); }
        case 17: cache_mode = a; return 0;
        case 18: return value(cache_mode);
        case 19: return 0;
        case 20: renegotiation = a; return 0;
        case 21: return value(renegotiation);
        case 22: if (b > 3) return kBadInput; options[b] = a & 1; return 0;
        case 23: if (a > 3) return kBadInput; c.push<u8>(options[a]); return 0;
        case 24: {
            u32 e = verify_error;
            if (e) c.write_buf(0, &e, 4);
            c.push<u32>(e != 0);
            return value(e != 0);
        }
        case 25: {
            struct { char cipher[0x40], version[8]; } info = {};
            if (!connected) return kNoSocket;
            snprintf(info.cipher, sizeof info.cipher, "%s", mbedtls_ssl_get_ciphersuite(&ssl));
            snprintf(info.version, sizeof info.version, "%s", mbedtls_ssl_get_version(&ssl));
            c.write_buf(0, &info, sizeof info);
            return 0;
        }
        case 26: {
            auto v = c.read_buf(0);
            std::vector<std::string> list;
            for (size_t i = 0; i < v.size() && list.size() < 32; i += size_t(v[i]) + 1) {
                if (!v[i] || i + v[i] >= v.size()) return kBadInput;
                list.emplace_back(v.begin() + s64(i) + 1, v.begin() + s64(i) + 1 + v[i]);
            }
            if (!set_up) protocols = std::move(list);    // in use once the handshake has begun
            return 0;
        }
        case 27: {
            const char* p = connected ? mbedtls_ssl_get_alpn_protocol(&ssl) : nullptr;
            u32 n = p ? u32(std::strlen(p)) : 0;
            if (p) c.write_buf(0, p, n);
            c.push<u32>(p != nullptr);
            return value(n);
        }
        case 34: timeout = a; return 0;
        case 35: return value(timeout);
        }
        return unknown_command(c, name());
    }
};

struct ContextService : Service {
    std::shared_ptr<Context> context = std::make_shared<Context>();
    std::shared_ptr<u32> count;
    explicit ContextService(std::shared_ptr<u32> n) : count(std::move(n)) { ++*count; }
    ~ContextService() override { --*count; }
    const char* name() const override { return "ssl:ISslContext"; }

    static Result remove(std::vector<Context::Import>& list, u64 id) { return std::erase_if(list, [&](auto& i) { return i.id == id; }) ? 0 : kBadInput; }
    Result handle(IpcContext& c) override {
        auto& x = *context;
        for (auto& b : c.in_bufs) if (b.size > kMaxImport) return kBadInput;
        auto new_id = [&] { c.push<u64>(x.next_id); return x.next_id++; };
        switch (c.command) {
        case 0: if (c.arg<u32>() == 1) x.crl_date_check = c.arg<s32>(4); return 0;
        case 1: c.push<s32>(c.arg<u32>() == 1 ? x.crl_date_check : 0); return 0;
        case 2: case 100: c.out_objects.push_back(std::make_shared<Connection>(context)); return 0;
        case 3: c.push<u32>(u32(x.connections)); return 0;
        case 4: {
            bool pem = c.arg<u32>() == 1;
            auto v = terminated(c.read_buf(0), pem);
            mbedtls_x509_crt test;
            mbedtls_x509_crt_init(&test);
            bool ok = x.authorities.size() < 71 && psa_crypto_init() == PSA_SUCCESS && parses(test, v, pem);
            mbedtls_x509_crt_free(&test);
            if (!ok) return kBadInput;
            x.authorities.push_back({new_id(), pem, std::move(v)});
            return 0;
        }
        case 5: case 8: c.sys.log_once("this kind of client certificate is not supported"); return kUnsupported;
        case 6: return remove(x.authorities, c.arg<u64>());
        case 7: if (!x.client_id || c.arg<u64>() != x.client_id) return kBadInput; x.client_id = 0; return 0;
        case 9: return 0;
        case 10: {
            auto v = c.read_buf(0);
            bool pem = v.size() > 10 && !std::memcmp(v.data(), "-----BEGIN", 10);
            v = terminated(std::move(v), pem);
            mbedtls_x509_crl test;
            mbedtls_x509_crl_init(&test);
            bool ok = x.revocations.size() < 71 && !mbedtls_x509_crl_parse(&test, v.data(), v.size());
            mbedtls_x509_crl_free(&test);
            if (!ok) return kBadInput;
            x.revocations.push_back({new_id(), pem, std::move(v)});
            return 0;
        }
        case 11: return remove(x.revocations, c.arg<u64>());
        case 12: {
            bool pem = c.arg<u32>() == 1;
            x.client_certificate = terminated(c.read_buf(0), pem);
            x.client_key = terminated(c.read_buf(1), pem);
            x.client_id = new_id();
            return 0;
        }
        }
        return unknown_command(c, name());
    }
};

/// The trusted authorities as the service lists them: {id, status, size, offset} each, then the data.
std::vector<u8> list_certificates(System& sys, const std::vector<u8>& ids, u32& count) {
    std::vector<u8> v;
    count = 0;
    u32 first = 0;
    if (ids.size() >= 4) std::memcpy(&first, ids.data(), 4);
    if (first != ~0u) { sys.log_once("asked for single trusted certificates, which is not supported"); return v; }
    std::ifstream f(sys.certificates_path, std::ios::binary);
    std::vector<u8> roots{std::istreambuf_iterator<char>(f), {}};
    mbedtls_x509_crt list;
    mbedtls_x509_crt_init(&list);
    if (psa_crypto_init() == PSA_SUCCESS && !roots.empty() && parses(list, terminated(std::move(roots), true), true)) {
        for (auto* x = &list; x; x = x->next) count++;
        v.resize(count * 24);
        u32 i = 0;
        for (auto* x = &list; x; x = x->next, i++) {
            const struct { u32 id, status; u64 size, offset; } e{1000 + i, 1, x->raw.len, v.size()};
            std::memcpy(v.data() + i * 24, &e, 24);
            v.insert(v.end(), x->raw.p, x->raw.p + x->raw.len);
        }
    }
    mbedtls_x509_crt_free(&list);
    return v;
}
} // namespace

ServiceRef make_ssl_service() {
    return service("ssl", [count = std::make_shared<u32>(0), debug = std::make_shared<u8>(0)](IpcContext& c) -> Result {
        switch (c.command) {
        case 0: case 100: {
            auto x = std::make_shared<ContextService>(count);
            x->context->versions = c.arg<u32>();
            c.out_objects.push_back(x);
            return 0;
        }
        case 1: c.push<u32>(*count); return 0;
        case 2: case 3: {
            u32 n;
            auto v = list_certificates(c.sys, c.read_buf(0), n);
            if (v.empty() || (c.command == 2 && (c.out_bufs.empty() || c.out_bufs[0].size < v.size()))) return kBadInput;
            if (c.command == 2) c.write_buf(0, v.data(), v.size());
            c.push<u32>(c.command == 2 ? n : u32(v.size()));
            return 0;
        }
        case 5: case 9: case 101: return 0;
        case 6: c.push<u32>(0); return 0;
        case 7: { auto v = c.read_buf(0); if (!v.empty()) *debug = v[0]; return 0; }
        case 8: c.write_buf(0, debug.get(), 1); return 0;
        case 102: c.push<u64>(0xf); return 0;
        }
        return unknown_command(c, "ssl");
    });
}
