# Compares two pictures from emu --shot. Usage: compare_ppm.py a.ppm b.ppm ; fails when more than 0.5% of pixels clearly differ.
import sys
def load(p):
    f = open(p, "rb"); assert f.readline().strip() == b"P6"; size = tuple(map(int, f.readline().split())); f.readline()
    return size, f.read()
(sa, a), (sb, b) = load(sys.argv[1]), load(sys.argv[2])
assert sa == sb and len(a) == len(b), (sa, sb)
far = [i // 3 for i in range(0, len(a), 3) if max(abs(a[i] - b[i]), abs(a[i + 1] - b[i + 1]), abs(a[i + 2] - b[i + 2])) > 8]
mean = sum(abs(x - y) for x, y in zip(a, b)) / len(a)
print(f"{len(far)} of {len(a) // 3} pixels clearly differ, mean difference {mean:.3f}" + (f", first at {far[0] % sa[0]},{far[0] // sa[0]}" if far else ""))
sys.exit(len(far) > len(a) // 3 // 200)
