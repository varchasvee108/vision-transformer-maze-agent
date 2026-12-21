"""The look of every visual, and the rules behind it.

Rules (shared with the other projects' posts):
  * calm and clean: dark background, Segoe UI headlines, Cascadia Mono labels
  * orange is the only accent color; everything else is grays
  * every number drawn comes from a results or run file, never typed in by hand
  * show what still fails next to what works
  * nothing private: no account ids, bucket names, IPs or local paths in any image

Where Segoe UI / Cascadia Mono are missing (Linux), DejaVu stands in: render post visuals on Windows.
"""

from __future__ import annotations

import functools
from pathlib import Path

from PIL import ImageFont


def rgb(h: str) -> tuple[int, int, int]:
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


BG = rgb("0d1117")
CARD = rgb("161b22")
RULE = rgb("21262d")
TRACK = rgb("30363d")
TEXT = rgb("e6edf3")
GRAY = rgb("8b949e")
DIM = rgb("6e7681")
ORANGE = rgb("ffa657")

SOFT = rgb("c9d1d9")


def hexs(c: tuple[int, int, int]) -> str:
    """'#rrggbb', for matplotlib / pyvista."""
    return "#%02x%02x%02x" % c

_FONT_DIRS = [Path("C:/Windows/Fonts"), Path.home() / "AppData/Local/Microsoft/Windows/Fonts"]
_FILES = {("sans", False): "segoeui.ttf", ("sans", True): "segoeuib.ttf", ("sans-light", False): "segoeuil.ttf",
          ("mono", False): "CascadiaMono.ttf", ("mono", True): "CascadiaMono.ttf"}
_FALLBACK = {"sans": "DejaVu Sans", "sans-light": "DejaVu Sans", "mono": "DejaVu Sans Mono"}


@functools.lru_cache(maxsize=128)
def font(size: int, kind: str = "sans", bold: bool = False) -> ImageFont.FreeTypeFont:
    """kind: 'sans' (Segoe UI, headlines), 'sans-light', or 'mono' (Cascadia Mono, labels)."""
    name = _FILES.get((kind, bold), _FILES[(kind, False)])
    for d in _FONT_DIRS:
        if (d / name).exists():
            return ImageFont.truetype(str(d / name), size)
    from matplotlib import font_manager
    path = font_manager.findfont(font_manager.FontProperties(family=_FALLBACK[kind],
                                                             weight="bold" if bold else "normal"))
    return ImageFont.truetype(path, size)


def mix(a, b, t: float) -> tuple[int, int, int]:
    return tuple(int(round(a[i] + (b[i] - a[i]) * t)) for i in range(3))
