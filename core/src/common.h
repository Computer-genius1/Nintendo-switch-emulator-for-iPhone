#pragma once
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>

using u8 = uint8_t;   using s8 = int8_t;
using u16 = uint16_t; using s16 = int16_t;
using u32 = uint32_t; using s32 = int32_t;
using u64 = uint64_t; using s64 = int64_t;
using u128 = unsigned __int128;
using s128 = __int128;

/// Thrown by guest memory accessors; the CPU loop turns it into a guest crash.
struct GuestFault {
    u64 addr;
    enum Kind { Read, Write, Fetch, Undefined } kind;
    u32 insn = 0;
};
