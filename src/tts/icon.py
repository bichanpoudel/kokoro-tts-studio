"""Draws the app icon (a sound wave on a rounded square) as a Windows .ico file.

No imaging library is needed: pixels are computed directly and stored as PNG
images inside the .ico container.
"""

import struct
import zlib
from pathlib import Path

ICON_PATH = Path(__file__).with_name("assets") / "icon.ico"
SIZE = 256
TOP, BOTTOM = (0x7B, 0x7B, 0xF0), (0x4A, 0x4A, 0xC4)
BAR_HEIGHTS = (0.30, 0.55, 0.85, 1.0, 0.70, 0.45, 0.25)
BAR_WIDTH, BAR_GAP, BAR_MAX = 18, 12, 150


def _in_rounded_square(x: float, y: float, inset: float = 8, radius: float = 56) -> bool:
    lo, hi = inset + radius, SIZE - inset - radius
    dx = max(lo - x, 0, x - hi)
    dy = max(lo - y, 0, y - hi)
    return inset <= x <= SIZE - inset and inset <= y <= SIZE - inset and dx * dx + dy * dy <= radius * radius


def _in_bar(x: float, y: float) -> bool:
    total = len(BAR_HEIGHTS) * BAR_WIDTH + (len(BAR_HEIGHTS) - 1) * BAR_GAP
    left = (SIZE - total) / 2
    i = int((x - left) // (BAR_WIDTH + BAR_GAP))
    if not 0 <= i < len(BAR_HEIGHTS):
        return False
    r = BAR_WIDTH / 2
    cx = left + i * (BAR_WIDTH + BAR_GAP) + r
    dy = max(0.0, abs(y - SIZE / 2) - (BAR_HEIGHTS[i] * BAR_MAX / 2 - r))
    return (x - cx) ** 2 + dy * dy <= r * r


def _render() -> list[list[tuple[float, float, float, float]]]:
    """Full-size RGBA image (0..1 floats), anti-aliased with 3x3 supersampling."""
    offsets = (1 / 6, 1 / 2, 5 / 6)
    image = []
    for py in range(SIZE):
        t = py / (SIZE - 1)
        bg = tuple((a + (b - a) * t) / 255 for a, b in zip(TOP, BOTTOM))
        row = []
        for px in range(SIZE):
            r = g = b = a = 0.0
            for oy in offsets:
                for ox in offsets:
                    x, y = px + ox, py + oy
                    if not _in_rounded_square(x, y):
                        continue
                    c = (1.0, 1.0, 1.0) if _in_bar(x, y) else bg
                    r, g, b, a = r + c[0], g + c[1], b + c[2], a + 1
            row.append((r / a, g / a, b / a, a / 9) if a else (0.0, 0.0, 0.0, 0.0))
        image.append(row)
    return image


def _downscale(image, size: int):
    """Area-average the full-size image down to size x size."""
    scale = SIZE / size
    out = []
    for ty in range(size):
        y0, y1 = int(ty * scale), max(int(ty * scale) + 1, int((ty + 1) * scale))
        row = []
        for tx in range(size):
            x0, x1 = int(tx * scale), max(int(tx * scale) + 1, int((tx + 1) * scale))
            r = g = b = a = 0.0
            for y in range(y0, y1):
                for x in range(x0, x1):
                    pr, pg, pb, pa = image[y][x]
                    r, g, b, a = r + pr * pa, g + pg * pa, b + pb * pa, a + pa
            n = (y1 - y0) * (x1 - x0)
            row.append((r / a, g / a, b / a, a / n) if a else (0.0, 0.0, 0.0, 0.0))
        out.append(row)
    return out


def _png(image) -> bytes:
    size = len(image)
    raw = b"".join(
        b"\x00" + bytes(round(v * 255) for px in row for v in px) for row in image
    )

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    return (b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 6, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 9))
            + chunk(b"IEND", b""))


def write_icon(path: Path = ICON_PATH) -> Path:
    full = _render()
    sizes = (256, 64, 48, 32, 24, 16)
    images = [_png(full if s == SIZE else _downscale(full, s)) for s in sizes]
    header = struct.pack("<HHH", 0, 1, len(images))
    offset = len(header) + 16 * len(images)
    entries = b""
    for s, data in zip(sizes, images):
        entries += struct.pack("<BBBBHHII", s % 256, s % 256, 0, 0, 1, 32, len(data), offset)
        offset += len(data)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(header + entries + b"".join(images))
    return path


def ensure_icon() -> Path:
    return ICON_PATH if ICON_PATH.exists() else write_icon()


if __name__ == "__main__":
    print(write_icon())
