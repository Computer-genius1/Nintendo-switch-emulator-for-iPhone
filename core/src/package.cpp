// Reads unencrypted programs in the console's own layout. Encrypted packages are recognised, but not decrypted.
#include "package.h"
#include <algorithm>
#include <cstring>
#include <filesystem>
#include <mbedtls/sha256.h>
#include <stdexcept>
#include <unistd.h>

namespace fs = std::filesystem;

u64 FileSlice::read(u64 at, void* out, u64 n) const {
    if (!file || at >= size) return 0;
    n = std::min(n, size - at);
    u64 done = 0;
    while (done < n) {
        ssize_t got = pread(fileno(file.get()), static_cast<u8*>(out) + done, size_t(std::min<u64>(n - done, 1 << 30)), off_t(offset + at + done));
        if (got <= 0) break;
        done += u64(got);
    }
    return done;
}
static FileSlice open_slice(const fs::path& p) {
    std::error_code ec;
    if (!fs::is_regular_file(p, ec)) return {};
    FILE* f = fopen(p.c_str(), "rb");
    if (!f) return {};
    u64 size = fs::file_size(p, ec);
    return {std::shared_ptr<FILE>(f, fclose), 0, ec ? 0 : size};
}
static bool is_module(const std::string& n) {
    return n == "rtld" || n == "main" || n == "sdk" || (n.size() == 7 && n.compare(0, 6, "subsdk") == 0 && n[6] >= '0' && n[6] <= '9');
}
/// Files a file under its role; ignores the ones that have none.
static void adopt(Package& p, const std::string& name, const FileSlice& f) {
    if (is_module(name) || name == "main.npdm") p.files[name] = f;
    else if (name == "romfs.bin") p.romfs = f;
    else if (name == "control.nacp") p.control = f;
    else if (name.compare(0, 5, "icon_") == 0 && name.size() > 9 && name.compare(name.size() - 4, 4, ".dat") == 0 && (!p.icon || name == "icon_AmericanEnglish.dat")) p.icon = f;
}
PackageKind open_package(const std::string& path, Package& out) {
    std::error_code ec;
    out = {};
    if (fs::is_directory(path, ec)) {
        for (const char* sub : {"", "exefs", "control", "romfs"}) {      // the last only for a control.nacp extracted there
            fs::path dir = *sub ? fs::path(path) / sub : fs::path(path);
            for (auto it = fs::directory_iterator(dir, ec); !ec && it != fs::directory_iterator(); it.increment(ec)) {
                std::string n = it->path().filename().string();
                if (std::string(sub) == "romfs" && n != "control.nacp" && n.compare(0, 5, "icon_") != 0) continue;
                adopt(out, n, open_slice(it->path()));
            }
        }
    } else {
        FileSlice f = open_slice(path);
        struct { char magic[4]; u32 count, names, pad; } h;
        if (f.read(0, &h, sizeof h) != sizeof h || std::memcmp(h.magic, "PFS0", 4)) return PackageKind::None;
        if (!h.count || h.count > 4096 || h.names > 1 << 20) return PackageKind::Encrypted;
        struct Entry { u64 offset, size; u32 name, pad; };
        std::vector<Entry> e(h.count);
        std::string names(h.names, 0);
        u64 data = sizeof h + e.size() * sizeof(Entry) + h.names;
        if (f.read(sizeof h, e.data(), e.size() * sizeof(Entry)) != e.size() * sizeof(Entry) || f.read(data - h.names, names.data(), h.names) != h.names) return PackageKind::Encrypted;
        for (auto& x : e) {
            if (x.name >= names.size() || data > f.size || x.offset > f.size - data || x.size > f.size - data - x.offset) continue;
            adopt(out, names.c_str() + x.name, {f.file, data + x.offset, x.size});
        }
        if (!out.files.count("main") || !out.files.count("main.npdm")) return PackageKind::Encrypted;
    }
    return out.files.count("main") && out.files["main"] && out.files.count("main.npdm") && out.files["main.npdm"] ? PackageKind::Program : PackageKind::None;
}

bool lz4_decode(const u8* in, size_t n, u8* out, size_t size) {
    const u8* end = in + n;
    size_t at = 0;
    auto length = [&](size_t& v) {        // extension bytes of a 15
        u8 b;
        do { if (in == end) return false; b = *in++; v += b; } while (b == 255);
        return true;
    };
    while (in < end) {
        u8 token = *in++;
        size_t lit = token >> 4;
        if (lit == 15 && !length(lit)) return false;
        if (lit > size_t(end - in) || lit > size - at) return false;
        std::memcpy(out + at, in, lit);
        in += lit; at += lit;
        if (in == end) break;                 // the last sequence has no match
        if (end - in < 2) return false;
        size_t back = size_t(in[0] | in[1] << 8), len = (token & 15);
        in += 2;
        if (len == 15 && !length(len)) return false;
        len += 4;
        if (!back || back > at || len > size - at) return false;
        for (size_t k = 0; k < len; k++, at++) out[at] = out[at - back];
    }
    return at == size;
}

Module read_module(const FileSlice& f) {
    const std::runtime_error bad("One of the program's modules is damaged.");
    struct Seg { u32 file, mem, size, extra; };
    struct { char magic[4]; u32 version, pad, flags; Seg seg[3]; u8 id[32]; u32 packed[3]; u32 pad2[13]; u8 hash[3][32]; } h;
    static_assert(sizeof h == 0x100);
    if (f.read(0, &h, sizeof h) != sizeof h || std::memcmp(h.magic, "NSO0", 4)) throw bad;
    Module m;
    Module::Segment* to[] = {&m.text, &m.ro, &m.data};
    u64 end = 0;
    for (int i = 0; i < 3; i++) {
        const Seg& s = h.seg[i];
        if ((s.mem & 0xfff) || s.mem < end || s.size > 256u << 20 || s.mem > 512u << 20) throw bad;
        end = (u64(s.mem) + s.size + 0xfff) & ~0xfffull;
        *to[i] = {s.mem, s.size};
    }
    m.bss = h.seg[2].extra;
    if (h.seg[0].mem || !h.seg[0].size || m.bss > 1u << 30) throw bad;
    m.image.resize(end);
    for (int i = 0; i < 3; i++) {
        const Seg& s = h.seg[i];
        bool packed = h.flags >> i & 1;
        u32 n = packed ? h.packed[i] : s.size;
        if (n > f.size || !s.size) { if (s.size) throw bad; continue; }
        std::vector<u8> raw(n);
        if (f.read(s.file, raw.data(), n) != n) throw bad;
        u8* p = m.image.data() + s.mem;
        if (!packed) std::memcpy(p, raw.data(), n);
        else if (!lz4_decode(raw.data(), n, p, s.size)) throw bad;
        if (h.flags >> (3 + i) & 1) {
            u8 sum[32];
            if (mbedtls_sha256(p, s.size, sum, 0) || std::memcmp(sum, h.hash[i], 32)) throw bad;
        }
    }
    return m;
}

ProgramInfo read_program_info(const FileSlice& f) {
    const std::runtime_error bad("The program's description (main.npdm) is damaged.");
    u8 h[0x80], a[0x18];
    auto at = [](const u8* p) { u32 v; std::memcpy(&v, p, 4); return v; };
    if (f.read(0, h, sizeof h) != sizeof h || std::memcmp(h, "META", 4)) throw bad;
    if (!(h[0xc] & 1)) throw std::runtime_error("This program is made for 32-bit mode, which this emulator does not provide.");
    if (f.read(at(h + 0x70), a, sizeof a) != sizeof a || std::memcmp(a, "ACI0", 4)) throw bad;
    ProgramInfo p;
    p.priority = h[0xe]; p.core = h[0xf];
    p.system_resource = at(h + 0x14); p.stack_size = at(h + 0x1c);
    std::memcpy(&p.program_id, a + 0x10, 8);
    if (p.priority > 63 || p.core > 3 || p.stack_size > 64u << 20 || (p.stack_size & 0xfff) || p.system_resource > 0x1fe00000 || (p.system_resource & 0x1fffff)) throw bad;
    return p;
}
