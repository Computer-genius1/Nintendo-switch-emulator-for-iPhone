// Sockets shared by the plain and the secure connection services.
#pragma once
#include "system.h"
#include <map>

#include <fcntl.h>
#include <sys/socket.h>
#include <unistd.h>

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
