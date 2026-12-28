#!/usr/bin/env python3
"""Builds the packaged test program: make_package.py main.nso main.npdm romfs.bin out_folder out.nsp

The folder gets the modules as an extracted game has them; the file is an unencrypted package of the same."""
import hashlib, os, struct, sys

def nso(text, ro, data):
    """An uncompressed module of one page per segment, with checked hashes."""
    parts = [p.ljust(0x1000, b"\0") for p in (text, ro, data)]
    head = b"NSO0" + struct.pack("<III", 0, 0, 0x38)
    for i, p in enumerate(parts):
        head += struct.pack("<4I", 0x100 + 0x1000 * i, 0x1000 * i, 0x1000, 0)
    head += b"\0" * 32 + struct.pack("<3I", 0x1000, 0x1000, 0x1000) + b"\0" * 52
    head += b"".join(hashlib.sha256(p).digest() for p in parts)
    assert len(head) == 0x100
    return head + b"".join(parts)

main, npdm, romfs, folder, package = sys.argv[1:]
read = lambda p: open(p, "rb").read()
# The first module only passes control on to the next, three pages later: b +0x3000
files = {"rtld": nso(struct.pack("<I", 0x14000000 | 0x3000 // 4), b"", b""), "main": read(main), "main.npdm": read(npdm)}
nacp = bytearray(0x4000)
nacp[0:13] = b"Packaged test"; nacp[0x200:0x20e] = b"Emulator tests"; nacp[0x3060:0x3065] = b"4.5.6"
extra = {"romfs.bin": read(romfs), "control.nacp": bytes(nacp)}
os.makedirs(folder + "/exefs", exist_ok=True)
for n, d in files.items(): open(f"{folder}/exefs/{n}", "wb").write(d)
for n, d in extra.items(): open(f"{folder}/{n}", "wb").write(d)
entries, names, data = b"", b"", b""
for n, d in {**files, **extra}.items():
    entries += struct.pack("<QQII", len(data), len(d), len(names), 0)
    names += n.encode() + b"\0"; data += d
names = names.ljust((len(names) + 31) & ~31, b"\0")
open(package, "wb").write(b"PFS0" + struct.pack("<III", len(files) + len(extra), len(names), 0) + entries + names + data)
