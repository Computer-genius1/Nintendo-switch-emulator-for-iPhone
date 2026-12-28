// Emulated SD card and save data in host directories, and packaged assets. Guest paths can never leave their directory.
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
    std::string root;
    bool card;
    FileSystem(System& s, std::string r, bool sd) : sys(s), root(std::move(r)), card(sd) {}
    const char* name() const override { return "fs:IFileSystem"; }

    struct Path { fs::path host; std::string guest; bool rom = false, ok = false; };
    Path resolve(const std::string& p) const {
        Path r;
        if (p.empty() || p[0] != '/' || p.size() > 0x300) return r;
        r.host = root;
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
        r.rom = card && !sys.packaged && r.guest == "/program.nro";   // the running program, so that it can read its own assets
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

/// The program's assets: one large image that it reads piece by piece.
struct Storage : Service {
    FileSlice f;
    explicit Storage(FileSlice s) : f(std::move(s)) {}
    const char* name() const override { return "fs:IStorage"; }
    Result handle(IpcContext& c) override {
        switch (c.command) {
        case 0: {
            s64 off = c.arg<s64>(0), len = c.arg<s64>(8);
            if (off < 0 || len < 0 || u64(off) > f.size || u64(len) > f.size - u64(off)) return kBadOffset;
            u64 n = c.out_bufs.empty() ? 0 : std::min<u64>(u64(len), c.out_bufs[0].size);
            std::vector<u8> tmp(std::min<u64>(n, 1 << 20));
            for (u64 done = 0; done < n;) {
                u64 got = f.read(u64(off) + done, tmp.data(), std::min<u64>(n - done, tmp.size()));
                if (!got) return kIo;
                c.sys.kernel.mem.write_block(c.out_bufs[0].addr + done, tmp.data(), got);
                done += got;
            }
            return 0;
        }
        case 1: case 3: return kNoPermission;
        case 2: return 0;
        case 4: c.push<u64>(f.size); return 0;
        }
        return unknown_command(c, name());
    }
};

/// What a save belongs to, as programs describe it.
struct SaveAttribute { u64 program; std::array<u64, 2> user; u64 system_id; u8 type, rank; u16 index; u32 pad; u64 pad2[3]; };
static_assert(sizeof(SaveAttribute) == 0x40);
/// Saves lie next to other files on the card, so the player can copy them: Saves/<program>/<kind>.
fs::path save_folder(System& sys, const SaveAttribute& a) {
    static const char* kinds[] = {"system", "account", "news", "device", "temporary", "cache"};
    if (a.type >= std::size(kinds) || (a.program && a.program != sys.kernel.program_id)) return {};
    char id[24];
    snprintf(id, sizeof id, "%016llx", static_cast<unsigned long long>(sys.kernel.program_id));
    std::string kind = kinds[a.type];
    if (a.type == 5 && a.index) kind += "-" + std::to_string(a.index);
    return fs::path(sys.sd_dir) / "Saves" / id / kind;
}
Result open_save(IpcContext& c, const SaveAttribute& a, bool create) {
    if (!c.sys.packaged) return kNotFound;            // homebrew keeps its files on the card
    fs::path p = save_folder(c.sys, a);
    std::error_code ec;
    if (p.empty()) return kNotFound;
    for (fs::path q = p; q != fs::path(c.sys.sd_dir) && q.has_relative_path(); q = q.parent_path()) if (fs::is_symlink(q, ec)) return kNotFound;
    if (a.type == 4 && !create) { fs::remove_all(p, ec); create = true; }      // temporary: empty every time
    if (create) fs::create_directories(p, ec);
    if (!fs::is_directory(p, ec)) return kNotFound;
    if (!c.command || c.command == 22) return 0;
    c.out_objects.push_back(std::make_shared<FileSystem>(c.sys, p.string(), false));
    return 0;
}
} // namespace

/// Creates the save folders of the player and of the console, which games expect to exist.
void ensure_saves(System& sys) {
    std::error_code ec;
    for (u8 type : {1, 3}) {
        SaveAttribute a{};
        a.type = type;
        fs::create_directories(save_folder(sys, a), ec);
    }
}

ServiceRef make_filesystem(System&) {
    return service("fsp-srv", [](IpcContext& c) -> Result {
        switch (c.command) {
        case 1: case 1003: case 1004: return 0;
        case 18: c.out_objects.push_back(std::make_shared<FileSystem>(c.sys, c.sys.sd_dir, true)); return 0;
        case 1005: c.push<u32>(0); return 0;
        case 22: return open_save(c, c.arg<SaveAttribute>(), true);
        case 25: case 58: case 59: case 71: case 5: case 6: case 32: case 1002: case 1011: case 1012: return 0;
        case 34: c.push<u64>(0); return 0;
        case 51: case 53: {
            auto a = c.arg<SaveAttribute>(8);
            return open_save(c, a, c.sys.packaged && (a.type == 1 || a.type == 3));
        }
        case 60: case 61: case 62: case 64: case 67: case 68:       // no list of saves
            c.out_objects.push_back(service("fs:ISaveDataInfoReader", [](IpcContext& r) -> Result { r.push<u64>(0); return 0; }));
            return 0;
        case 200: case 203: case 205:      // assets of the running program
            if (!c.sys.romfs || (c.command == 205 && c.arg<u8>())) return kNotFound;
            c.out_objects.push_back(std::make_shared<Storage>(c.sys.romfs));
            return 0;
        case 2: case 7: case 8: case 52: case 201: case 202: return kNotFound;   // other packaged content
        case 400: c.out_objects.push_back(service("fs:IDeviceOperator", [](IpcContext& d) -> Result {
            if (d.command == 0) { d.push<u8>(1); return 0; }         // the SD card is in, a game card is not
            if (d.command == 200) { d.push<u8>(0); return 0; }
            return unknown_command(d, "fs:IDeviceOperator");
        })); return 0;
        case 500: case 501: c.out_objects.push_back(service("fs:IEventNotifier", [](IpcContext& d) -> Result {
            if (d.command) return unknown_command(d, "fs:IEventNotifier");
            d.out_copy.push_back(std::make_shared<KEvent>());
            return 0;
        })); return 0;
        }
        return unknown_command(c, "fsp-srv");
    });
}
