// Emulated SD card backed by a host directory. Guest paths can never leave that directory.
#include "system.h"
#include <algorithm>
#include <filesystem>
#include <sys/stat.h>
#include <unistd.h>

namespace fs = std::filesystem;
namespace {
constexpr Result kNotFound = make_result(2, 1), kExists = make_result(2, 2), kNotEmpty = make_result(2, 8),
    kInvalidPath = make_result(2, 6001), kBadOffset = make_result(2, 3005), kNoPermission = make_result(2, 6203), kIo = make_result(2, 5000);
constexpr u64 kMaxFile = 4ull << 30;

struct File : Service {
    FILE* f; u32 mode;
    File(FILE* f_, u32 m) : f(f_), mode(m) {}
    ~File() override { fclose(f); }
    const char* name() const override { return "fs:IFile"; }
    s64 size() { fflush(f); struct stat st{}; return fstat(fileno(f), &st) ? 0 : s64(st.st_size); }
    Result handle(IpcContext& c) override {
        s64 off = c.arg<s64>(8), len = c.arg<s64>(16);
        switch (c.command) {
        case 0: {
            if (!(mode & 1)) return kNoPermission;
            if (off < 0 || len < 0) return kBadOffset;
            s64 n = c.out_bufs.empty() ? 0 : std::min<s64>(len, s64(c.out_bufs[0].size)), done = 0;
            if (fseeko(f, off, SEEK_SET)) return kIo;
            std::vector<u8> tmp(size_t(std::min<s64>(n, 1 << 20)));
            while (done < n) {
                size_t got = fread(tmp.data(), 1, size_t(std::min<s64>(n - done, s64(tmp.size()))), f);
                if (!got) break;
                c.sys.kernel.mem.write_block(c.out_bufs[0].addr + u64(done), tmp.data(), got);
                done += s64(got);
            }
            c.push<u64>(u64(done));
            return 0;
        }
        case 1: {
            if (!(mode & 2)) return kNoPermission;
            if (off < 0 || len < 0 || u64(off) + u64(len) > kMaxFile) return kBadOffset;
            if (!(mode & 4) && off + len > size()) return make_result(2, 6201);
            auto d = c.read_buf(0);
            size_t n = std::min(d.size(), size_t(len));
            if (fseeko(f, off, SEEK_SET) || fwrite(d.data(), 1, n, f) != n) return kIo;
            if (c.arg<u32>() & 1) fflush(f);
            return 0;
        }
        case 2: fflush(f); return 0;
        case 3: {
            s64 s = c.arg<s64>();
            if (!(mode & 2)) return kNoPermission;
            if (s < 0 || u64(s) > kMaxFile) return kBadOffset;
            fflush(f);
            return ftruncate(fileno(f), s) ? kIo : 0;
        }
        case 4: c.push<s64>(size()); return 0;
        case 5: for (int i = 0; i < 8; i++) c.push<u64>(0); return 0;
        }
        return unknown_command(c, name());
    }
};

struct DirEntry { char name[0x301]; u8 pad[3]; s8 type; u8 pad2[3]; s64 size; };
static_assert(sizeof(DirEntry) == 0x310);
struct Directory : Service {
    std::vector<DirEntry> entries;
    size_t pos = 0;
    const char* name() const override { return "fs:IDirectory"; }
    Result handle(IpcContext& c) override {
        if (c.command == 0) {
            size_t n = c.out_bufs.empty() ? 0 : std::min<size_t>(entries.size() - pos, c.out_bufs[0].size / sizeof(DirEntry));
            if (n) c.write_buf(0, &entries[pos], n * sizeof(DirEntry));
            pos += n;
            c.push<u64>(n);
            return 0;
        }
        if (c.command == 1) { c.push<u64>(entries.size()); return 0; }
        return unknown_command(c, name());
    }
};

struct FileSystem : Service {
    System& sys;
    explicit FileSystem(System& s) : sys(s) {}
    const char* name() const override { return "fs:IFileSystem"; }

    struct Path { fs::path host; std::string guest; bool rom = false, ok = false; };
    Path resolve(const std::string& p) const {
        Path r;
        if (p.empty() || p[0] != '/' || p.size() > 0x300) return r;
        r.host = sys.sd_dir;
        for (size_t i = 1; i <= p.size();) {
            size_t e = std::min(p.find('/', i), p.size());
            std::string part = p.substr(i, e - i);
            i = e + 1;
            if (part.empty() || part == ".") continue;
            if (part == ".." || part.find('\\') != std::string::npos) return r;
            r.host /= part;
            r.guest += "/" + part;
            std::error_code ec;
            if (fs::is_symlink(r.host, ec)) return r;   // never follow links out of the card
        }
        r.rom = r.guest == "/program.nro";   // the running program, so that it can read its own assets
        if (r.rom) r.host = sys.rom_path;
        r.ok = true;
        return r;
    }
    Result handle(IpcContext& c) override {
        std::error_code ec;
        if (c.command == 10) return 0;
        Path p = resolve(c.read_str(0));
        if (!p.ok) return kInvalidPath;
        bool is_root = p.guest.empty();
        auto st = fs::status(p.host, ec);
        bool exists = fs::exists(st), dir = fs::is_directory(st);
        bool modifies = c.command <= 6 || c.command == 13;
        if (modifies && (p.rom || (is_root && c.command != 13))) return kNoPermission;
        switch (c.command) {
        case 0: {
            if (exists) return kExists;
            u64 size = c.arg<u64>(8);
            if (size > kMaxFile) return kBadOffset;
            if (!fs::is_directory(p.host.parent_path(), ec)) return kNotFound;
            FILE* f = fopen(p.host.c_str(), "wbx");
            if (!f) return kIo;
            int rc = size ? ftruncate(fileno(f), off_t(size)) : 0;
            fclose(f);
            return rc ? kIo : 0;
        }
        case 1: if (!exists || dir) return kNotFound; return fs::remove(p.host, ec) ? 0 : kIo;
        case 2: if (exists) return kExists; return fs::create_directory(p.host, ec) ? 0 : kNotFound;
        case 3: if (!dir) return kNotFound; if (!fs::is_empty(p.host, ec)) return kNotEmpty; return fs::remove(p.host, ec) ? 0 : kIo;
        case 4: if (!dir) return kNotFound; fs::remove_all(p.host, ec); return ec ? kIo : 0;
        case 5: case 6: {
            Path to = resolve(c.read_str(1));
            if (!to.ok || to.rom || to.guest.empty()) return kInvalidPath;
            if (!exists || dir != (c.command == 6)) return kNotFound;
            if (fs::exists(to.host, ec)) return kExists;
            fs::rename(p.host, to.host, ec);
            return ec ? kNotFound : 0;
        }
        case 7: if (!exists) return kNotFound; c.push<u32>(!dir); return 0;
        case 8: {
            u32 mode = c.arg<u32>();
            if (!exists || dir) return kNotFound;
            if (p.rom && (mode & 6)) return kNoPermission;
            FILE* f = fopen(p.host.c_str(), mode & 2 ? "r+b" : "rb");
            if (!f) return kNotFound;
            c.out_objects.push_back(std::make_shared<File>(f, mode));
            return 0;
        }
        case 9: {
            if (!dir) return kNotFound;
            u32 mode = c.arg<u32>();
            auto d = std::make_shared<Directory>();
            for (auto it = fs::directory_iterator(p.host, ec); !ec && it != fs::directory_iterator(); it.increment(ec)) {
                bool sub = it->is_directory(ec);
                if (!(mode & (sub ? 1 : 2)) || it->is_symlink(ec)) continue;
                DirEntry e{};
                strncpy(e.name, it->path().filename().c_str(), 0x300);
                e.type = !sub;
                e.size = sub || mode >> 31 ? 0 : s64(it->file_size(ec));
                d->entries.push_back(e);
            }
            std::sort(d->entries.begin(), d->entries.end(), [](auto& a, auto& b) { return std::strcmp(a.name, b.name) < 0; });
            c.out_objects.push_back(d);
            return 0;
        }
        case 11: case 12: { auto s = fs::space(p.host, ec); c.push<u64>(ec ? 0 : c.command == 11 ? s.available : s.capacity); return 0; }
        case 13: {
            if (!dir) return kNotFound;
            std::vector<fs::path> all;
            for (auto& e : fs::directory_iterator(p.host, ec)) all.push_back(e.path());
            for (auto& e : all) fs::remove_all(e, ec);
            return ec ? kIo : 0;
        }
        case 14: {
            struct stat s{};
            if (stat(p.host.c_str(), &s)) return kNotFound;
            c.push<u64>(u64(s.st_ctime)); c.push<u64>(u64(s.st_mtime)); c.push<u64>(u64(s.st_atime)); c.push<u64>(1);
            return 0;
        }
        }
        return unknown_command(c, name());
    }
};
} // namespace

ServiceRef make_filesystem(System&) {
    return service("fsp-srv", [](IpcContext& c) -> Result {
        switch (c.command) {
        case 1: case 1003: case 1004: return 0;
        case 18: c.out_objects.push_back(std::make_shared<FileSystem>(c.sys)); return 0;
        case 1005: c.push<u32>(0); return 0;
        case 51: case 52: case 53: case 200: case 202: case 203: return kNotFound;   // no saves or packaged content
        }
        return unknown_command(c, "fsp-srv");
    });
}
