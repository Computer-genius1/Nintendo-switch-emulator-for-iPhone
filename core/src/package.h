#pragma once
// Programs in the console's own layout: several linked modules, a description, and a file system image.
#include "common.h"
#include <cstdio>
#include <map>
#include <memory>
#include <string>
#include <vector>

/// Part of a host file. Reads never leave it.
struct FileSlice {
    std::shared_ptr<FILE> file;
    u64 offset = 0, size = 0;
    explicit operator bool() const { return file != nullptr; }
    /// Returns how many bytes were read.
    u64 read(u64 at, void* out, u64 n) const;
};
struct Package {
    std::map<std::string, FileSlice> files;      // rtld, main, subsdk0-9, sdk, main.npdm
    FileSlice romfs, control, icon;
};
enum class PackageKind { None, Program, Encrypted };
/// Opens an unencrypted program: a PFS0 file with its modules, or a folder with them (directly or in "exefs").
/// `romfs.bin`, `control.nacp` and `icon_*.dat` may lie next to them.
PackageKind open_package(const std::string& path, Package& out);

/// One module, unpacked.
struct Module {
    struct Segment { u32 offset = 0, size = 0; } text, ro, data;      // offsets in memory
    u32 bss = 0;
    std::vector<u8> image;
};
Module read_module(const FileSlice& f);                     // throws std::runtime_error

struct ProgramInfo { u64 program_id = 0, system_resource = 0; u32 stack_size = 0; s32 priority = 44, core = 0; };
ProgramInfo read_program_info(const FileSlice& f);          // throws std::runtime_error

/// Decodes one LZ4 block of known size; false when it is damaged.
bool lz4_decode(const u8* in, size_t n, u8* out, size_t size);
