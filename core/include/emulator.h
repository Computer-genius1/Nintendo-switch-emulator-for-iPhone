// C interface to the emulator core. One thread drives emu_run; the input, frame and audio
// functions may be called from any thread.
#pragma once
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
#ifndef __clang__
#define _Nullable
#define _Nonnull
#endif

typedef struct Emulator Emulator;
typedef enum { EMU_RUNNING = 0, EMU_FINISHED = 1, EMU_CRASHED = 2 } EmuStatus;

enum {
    EMU_A = 1 << 0, EMU_B = 1 << 1, EMU_X = 1 << 2, EMU_Y = 1 << 3, EMU_LSTICK = 1 << 4, EMU_RSTICK = 1 << 5,
    EMU_L = 1 << 6, EMU_R = 1 << 7, EMU_ZL = 1 << 8, EMU_ZR = 1 << 9, EMU_PLUS = 1 << 10, EMU_MINUS = 1 << 11,
    EMU_LEFT = 1 << 12, EMU_UP = 1 << 13, EMU_RIGHT = 1 << 14, EMU_DOWN = 1 << 15,
};
typedef struct { uint32_t id, x, y; } EmuTouch;                 // in a 1280x720 space
typedef struct {
    uint32_t buttons;
    float lx, ly, rx, ry;                                       // -1..1, up and right are positive
    int32_t touch_count;
    EmuTouch touches[10];
} EmuInput;

/// sd_dir is the host folder exposed to programs as the SD card. log may be NULL.
Emulator* _Nullable emu_create(const char* _Nonnull sd_dir, uint64_t memory_bytes,
                               void (*_Nullable log)(void* _Nullable, const char* _Nonnull), void* _Nullable log_ctx);
void emu_destroy(Emulator* _Nullable e);
bool emu_load(Emulator* _Nonnull e, const char* _Nonnull path);
EmuStatus emu_run(Emulator* _Nonnull e, uint32_t milliseconds);
/// Asks the program to quit; it may take a moment or ignore the request.
void emu_request_exit(Emulator* _Nonnull e);
/// Message for the last failed emu_load or crash. Valid until the next call.
const char* _Nonnull emu_error(Emulator* _Nonnull e);

/// True once the program has asked for motion data.
bool emu_wants_motion(Emulator* _Nonnull e);
/// Movement of the device held in landscape: x right, y up the screen, z out of the screen.
/// Acceleration in g, lying face up is (0, 0, -1); rotation in full turns per second, counterclockwise.
void emu_set_motion(Emulator* _Nonnull e, const float accel[_Nonnull 3], const float turns[_Nonnull 3]);
/// Strength the program wants from the low and the high frequency rumble, 0..1.
void emu_get_rumble(Emulator* _Nonnull e, float* _Nonnull low, float* _Nonnull high);

void emu_set_input(Emulator* _Nonnull e, const EmuInput* _Nonnull in);
/// Copies the newest frame as RGBA8 if it is newer than *serial. Returns false otherwise or
/// if capacity (in pixels) is too small; width and height are always updated.
bool emu_copy_frame(Emulator* _Nonnull e, uint32_t* _Nonnull rgba, size_t capacity, uint32_t* _Nonnull width, uint32_t* _Nonnull height, uint64_t* _Nonnull serial);
/// Reads up to `frames` stereo 48 kHz 16-bit frames; returns how many were available.
size_t emu_read_audio(Emulator* _Nonnull e, int16_t* _Nonnull samples, size_t frames);

/// True while the program records sound.
bool emu_wants_microphone(Emulator* _Nonnull e);
/// Passes on what the microphone heard: mono, 48 kHz. Ignored unless the program records.
void emu_write_microphone(Emulator* _Nonnull e, const int16_t* _Nonnull samples, size_t count);

/// TrueType font programs get when they ask for the system's; optional, set before emu_load.
void emu_set_font(Emulator* _Nonnull e, const char* _Nonnull path);

/// Whether programs may use the network; off unless set. Call before emu_load.
void emu_allow_network(Emulator* _Nonnull e, bool allow);

/// Whether 3D drawing may use the device's graphics chip; on unless turned off, and only available on Apple devices.
/// Anything the chip can't draw is drawn in software. Call before emu_load.
void emu_use_graphics_chip(Emulator* _Nonnull e, bool use);
/// How many draws were done each way so far.
void emu_draw_counts(Emulator* _Nonnull e, uint64_t* _Nonnull chip, uint64_t* _Nonnull software);

/// PEM file of the certificate authorities secure connections trust. Call before emu_load.
void emu_set_certificates(Emulator* _Nonnull e, const char* _Nonnull path);

/// Text the program wants the player to type. All strings are UTF-8.
typedef struct {
    uint32_t id;                                                // changes with every request
    uint32_t min_length, max_length;                            // in UTF-16 units
    bool password, multiline, number;
    char title[256], message[1024], hint[1024], text[4096];     // `text` is the suggested answer
} EmuTextRequest;
/// Id of the request waiting for an answer, or 0. Fills `out` when it isn't NULL.
uint32_t emu_text_request(Emulator* _Nonnull e, EmuTextRequest* _Nullable out);
/// Answers a request; NULL cancels it.
void emu_answer_text(Emulator* _Nonnull e, uint32_t id, const char* _Nullable text);

/// PROGRAM is an unencrypted package or a folder with a program's modules; PACKAGED_GAME is encrypted.
typedef enum { EMU_FILE_UNKNOWN = 0, EMU_FILE_HOMEBREW = 1, EMU_FILE_PACKAGED_GAME = 2, EMU_FILE_UNREADABLE = 3, EMU_FILE_PROGRAM = 4 } EmuFileKind;
/// Looks only at the first bytes of the file.
EmuFileKind emu_identify(const char* _Nonnull path);

/// Title, author and icon (JPEG) embedded in a homebrew file. Sizes include the terminator.
/// Returns the icon size and writes it when it fits in icon_capacity; -1 if not a homebrew file.
long emu_read_metadata(const char* _Nonnull path, char* _Nonnull title, size_t title_size, char* _Nonnull author, size_t author_size,
                       uint8_t* _Nullable icon, size_t icon_capacity);
#ifdef __cplusplus
}
#endif
