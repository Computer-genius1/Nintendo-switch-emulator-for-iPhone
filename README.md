# Lantern: a from-scratch Switch homebrew emulator for iPhone

Drop a homebrew game (`.nro`) onto the app and it starts playing.

Everything here is written from scratch: the ARM CPU interpreter, the graphics chip, the operating
system layer, and the iPhone app. It is not based on any other emulator. It needs no JIT, no keys and no firmware files.

## What works, and what doesn't

| | |
|---|---|
| Homebrew programs that draw in software | Yes |
| Buttons, sticks, touch, game controllers | Yes |
| Sound (including Opus), clock, saving to the emulated SD card, bundled assets | Yes |
| On-screen keyboard, player account, system font (no Japanese, Chinese or Korean characters) | Yes |
| Homebrew that uses the GPU (OpenGL, deko3d, SDL2) | Yes. Pixels are drawn by the iPhone's own graphics chip where possible; vertices, and effects not covered yet, still take the CPU, so 3D games can be slow. Not yet tried on a real iPhone |
| Motion controls, rumble and microphone | Yes, but not yet tried on a real iPhone |
| Networking | Yes, including secure (HTTPS) connections. Not yet tried on a real iPhone |
| Programs in the console's own package format, unencrypted (NSP file or extracted folder) | Yes: linked modules, bundled assets, save data. Tried only with our own test program |
| Commercial games as sold (NSP, XCI) | **No**. They are encrypted, and this emulator does not decrypt them. Much of the system software they expect is still missing too |

The app says so clearly when you add something it can't run. A small original game, *Firefly Lantern*, is built in
so that you can try it straight away.

## Installing it on an iPhone (iOS 16 or later)

Apps outside the App Store have to be signed with your own Apple ID:

1. Open this repository's **Actions** tab, choose the newest successful **Build** run, and download **Lantern-ipa**.
   Unzip it to get `Lantern.ipa`.
2. Install it with [AltStore](https://altstore.io) or [Sideloadly](https://sideloadly.io) from a Mac or Windows PC.
   With a free Apple ID the app has to be refreshed every 7 days.

With a Mac you can also build it yourself: `brew install xcodegen`, `cd ios && xcodegen`, open `Lantern.xcodeproj`,
choose your team under Signing, and run.

## Playing

- Drag a `.nro` from Files onto the app, tap **Drop a game here** to pick one, or open one from Files with Lantern.
- A folder with a program's extracted files works as well: its modules (`main`, `main.npdm`, ...) directly or in `exefs`, with `romfs.bin` next to them. Saves are in `SD Card/Saves`.
- Touch controls disappear when you connect a game controller.
- Games and the emulated SD card are in Files, under *On My iPhone › Lantern*.

## How it is built

| Folder | Contents |
|---|---|
| `core/` | The emulator in portable C++20, with a C interface in `core/include/emulator.h` |
| `ios/` | The iPhone app (SwiftUI) |
| `assets/` | The font given to programs that ask for the system font |
| `guest/` | Programs that run *inside* the emulator: the demo, a system test, a GPU test and a timed 3D scene, with prebuilt copies |
| `tools/emu.cpp` | Runs a program without a screen, for testing |
| `tests/` | The CPU is compared with QEMU on random instructions; guest programs check the system and the graphics chip, on Macs also when drawing with Metal; shaders translated to Metal are compared with the interpreter (`shadercheck`); damaged files check robustness |

```
cmake -S . -B build -G Ninja -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ && ninja -C build
tests/run_difftest.sh && tests/run_guest_tests.sh build/emu
build/emu game.nro --ms 3000 --shot frame.ppm
```

The core needs Clang. Rebuilding the guest programs needs [devkitPro](https://devkitpro.org) with `switch-dev`, and
`switch-mesa` and `switch-glad` for the GPU test.

This project is not affiliated with or endorsed by Nintendo. Only run software you have the right to use.
