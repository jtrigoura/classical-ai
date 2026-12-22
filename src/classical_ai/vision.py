"""Count objects in a grayscale image: blur, threshold, label, outline.

    python -m classical_ai.vision               run on a generated picture
    python -m classical_ai.vision photo.pgm     run on a PGM file

An image is a list of rows of numbers from 0 to 255.
"""

import math
import random
import sys


def convolve(image, kernel):
    """Same-size filtering (correlation). Edges repeat the nearest pixel."""
    h, w, k = len(image), len(image[0]), len(kernel) // 2
    offsets = [(i - k, j - k, v) for i, row in enumerate(kernel) for j, v in enumerate(row) if v]
    return [[sum(v * image[min(max(r + i, 0), h - 1)][min(max(c + j, 0), w - 1)]
                 for i, j, v in offsets) for c in range(w)] for r in range(h)]


def gaussian_kernel(sigma=1.0):
    k = math.ceil(2 * sigma)
    g = [math.exp(-x * x / (2 * sigma**2)) for x in range(-k, k + 1)]
    total = sum(g) ** 2
    return [[a * b / total for b in g] for a in g]


def sobel(image):
    """Gradient magnitude."""
    gx = convolve(image, [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])
    gy = convolve(image, [[-1, -2, -1], [0, 0, 0], [1, 2, 1]])
    return [[math.hypot(a, b) for a, b in zip(r, s)] for r, s in zip(gx, gy)]


def otsu_threshold(image):
    """The cut that maximizes the variance between dark and bright pixels."""
    hist = [0] * 256
    for row in image:
        for v in row:
            hist[min(max(round(v), 0), 255)] += 1
    n, total = sum(hist), sum(i * c for i, c in enumerate(hist))
    best, cut, below, below_sum = -1.0, 0, 0, 0
    for t, c in enumerate(hist):
        below += c
        below_sum += t * c
        if 0 < below < n:
            gap = below_sum / below - (total - below_sum) / (n - below)
            score = below * (n - below) * gap**2
            if score > best:
                best, cut = score, t
    return cut


def components(mask, min_size=1):
    """Groups of touching True pixels (8-connected), largest first."""
    h, w, seen, found = len(mask), len(mask[0]), set(), []
    for r in range(h):
        for c in range(w):
            if not mask[r][c] or (r, c) in seen:
                continue
            seen.add((r, c))
            blob, stack = [], [(r, c)]
            while stack:
                y, x = stack.pop()
                blob.append((y, x))
                for ny in range(max(y - 1, 0), min(y + 2, h)):
                    for nx in range(max(x - 1, 0), min(x + 2, w)):
                        if mask[ny][nx] and (ny, nx) not in seen:
                            seen.add((ny, nx))
                            stack.append((ny, nx))
            if len(blob) >= min_size:
                found.append(blob)
    return sorted(found, key=len, reverse=True)


def find_objects(image, sigma=1.0, min_size=12):
    """Bright objects on a dark background."""
    smooth = convolve(image, gaussian_kernel(sigma))
    cut = otsu_threshold(smooth)
    return components([[v > cut for v in row] for row in smooth], min_size)


def synthetic_scene(noise=25, seed=0):
    """Two discs, a square and a bar in Gaussian noise."""
    rng = random.Random(seed)

    def bright(r, c):
        return (math.hypot(r - 10, c - 12) < 6 or math.hypot(r - 28, c - 48) < 8
                or (22 <= r < 34 and 8 <= c < 20) or (6 <= r < 10 and 30 <= c < 56))

    return [[min(max((180 if bright(r, c) else 60) + rng.gauss(0, noise), 0), 255)
             for c in range(64)] for r in range(40)]


def read_pgm(path):
    """Read an 8-bit PGM, plain (P2) or binary (P5)."""
    with open(path, "rb") as f:
        data = f.read()
    fields, pos = [], 0
    while len(fields) < 4:
        while data[pos:pos + 1].isspace():
            pos += 1
        if data[pos:pos + 1] == b"#":
            pos = data.index(b"\n", pos)
            continue
        end = pos
        while end < len(data) and not data[end:end + 1].isspace():
            end += 1
        if end == pos:
            raise ValueError("truncated PGM header")
        fields.append(data[pos:end])
        pos = end
    magic, (w, h, peak) = fields[0], map(int, fields[1:])
    if magic not in (b"P2", b"P5") or not 0 < peak < 256:
        raise ValueError("only 8-bit PGM files are supported")
    pixels = data[pos + 1:] if magic == b"P5" else [int(v) for v in data[pos:].split()]
    if len(pixels) < w * h:
        raise ValueError("truncated PGM data")
    return [[pixels[r * w + c] * 255 / peak for c in range(w)] for r in range(h)]


def main():
    image = read_pgm(sys.argv[1]) if len(sys.argv) > 1 else synthetic_scene()
    objects = find_objects(image)
    print(f"{len(objects)} objects")
    for n, blob in enumerate(objects, 1):
        cy, cx = (sum(p[k] for p in blob) / len(blob) for k in (0, 1))
        print(f"  {n}: {len(blob)} pixels, centre at row {cy:.0f}, column {cx:.0f}")
    if len(image[0]) <= 100:
        edges = sobel(convolve(image, gaussian_kernel()))
        cut = otsu_threshold(edges)
        for row in edges[::2]:  # terminal characters are about twice as tall as wide
            print("".join("#" if v > cut else "." for v in row))


if __name__ == "__main__":
    main()
