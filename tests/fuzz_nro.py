#!/usr/bin/env python3
"""Runs damaged copies of a program and checks that the emulator itself never crashes.
Usage: fuzz_nro.py path/to/emu program.nro [count] [seed]"""
import concurrent.futures, os, random, subprocess, sys, tempfile
emu, prog, count, seed = sys.argv[1], open(sys.argv[2], "rb").read(), int(sys.argv[3]) if len(sys.argv) > 3 else 60, int(sys.argv[4]) if len(sys.argv) > 4 else 1

# In a package: its table, then the headers of its modules and of their description.
module_heads = [0] + [k for m in (b"NSO0", b"META", b"ACI0") for k in range(len(prog)) if prog.startswith(m, k)] if prog[:4] == b"PFS0" else []

def one(i):
    r = random.Random(seed * 100003 + i)
    d = bytearray(prog)
    package = prog[:4] == b"PFS0"
    head = r.choice(module_heads) if package else 0x10
    kind = i % 3
    if kind == 0:                       # header damage
        for _ in range(r.randint(1, 3)): d[head + r.randrange(0x70 if package else 0x30)] = r.choice([0, 1, 0x10, 0x7f, 0xff, r.randrange(256)])
    elif kind == 1:                     # random code and data damage
        for _ in range(r.choice([1, 20, 400])): d[r.randrange(0x80, len(d))] = r.randrange(256)
    else:                               # truncation
        d = d[:r.randrange(0, len(d))]
    with tempfile.TemporaryDirectory() as t:
        p = os.path.join(t, "p.nro")
        open(p, "wb").write(d)
        os.mkdir(os.path.join(t, "sd"))
        try: res = subprocess.run([emu, p, "--sd", t + "/sd", "--ms", "700"], capture_output=True, text=True, errors="replace", timeout=60)
        except subprocess.TimeoutExpired: return i, "hang"
        return i, None if res.returncode in (0, 1) and "Sanitizer" not in res.stderr and "runtime error" not in res.stderr else f"exit {res.returncode}\n" + res.stderr[-3000:]

with concurrent.futures.ThreadPoolExecutor(os.cpu_count()) as ex: bad = [(i, e) for i, e in ex.map(one, range(count)) if e]
for i, e in bad[:5]: print(f"case {i}: {e}\n")
print(f"{count} damaged programs, {len(bad)} emulator failures")
sys.exit(bool(bad))
