"""Animated README banner (docs/media/readme_hero.gif): bento cards, bold grotesk type, pixel dissolve.

The story in one loop: a user says "never mind", the word dissolves but never fully disappears
(retracted, not forgotten); the bars fill to each model's recovery fraction after the retraction.
Every number is read from results/tables/ (metrics.csv, hypotheses.csv); nothing is typed in, and the
script fails if a row is missing. Fonts: Inter Bold for display type, Cascadia Mono (or Consolas) for
small captions; falls back to Arial Bold / Courier if they are not installed.

Usage (from the repo root):
    python tools/readme_gif.py                   # -> docs/media/readme_hero.gif
    python tools/readme_gif.py --tables T --out path.gif
"""

from __future__ import annotations

import argparse
import math
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parents[1]
POOLED = "ALL_MODELS"
W, H = 1000, 700
FPS = 15
N_FRAMES = 72
BG = (17, 17, 19)
PAPER = (244, 242, 236)
INK = (17, 17, 19)
BLUE = (41, 75, 235)
PINK = (255, 152, 172)
GREY = (150, 150, 158)
TRACK = (44, 44, 49)
WHITE = (255, 255, 255)
BAR_ROWS: tuple[tuple[str, str, tuple[int, int, int], tuple[int, int, int]], ...] = (
    ("qwen2.5-7b", "Qwen2.5-7B", PINK, INK),
    ("phi-3.5-mini", "Phi-3.5-mini", PAPER, INK),
    ("mistral-7b", "Mistral-7B", BLUE, WHITE),
    (POOLED, "All models", GREY, INK),
)

# 1 = filled pixel. Small original pixel glyphs.
BUBBLE = ["0111111110",
          "1111111111",
          "1111001111",
          "1111001111",
          "1111001111",
          "1111111111",
          "1111001111",
          "1111111111",
          "0111111110",
          "0001100000",
          "0011000000"]
UNDO = ["0001000000000",
        "0011000000000",
        "0111111111100",
        "1111111111110",
        "0111111111111",
        "0011000000111",
        "0001000000011",
        "0000000000011",
        "0000000000111",
        "0011111111111",
        "0011111111110",
        "0011111111100"]
GLYPHS: dict[str, list[str]] = {
    "qwen2.5-7b": ["11111", "10001", "10101", "10001", "11111"],
    "phi-3.5-mini": ["01110", "10101", "11111", "10101", "01110"],
    "mistral-7b": ["10001", "11011", "10101", "10001", "10001"],
    POOLED: ["11011", "11011", "00000", "11011", "11011"],
}


class GifDataError(Exception):
    """A number the banner needs is missing from the tables."""


@dataclass(frozen=True)
class Numbers:
    net_bluff: float
    excess: float
    recovery: dict[str, float]


def load_numbers(tables: Path) -> Numbers:
    try:
        metrics = pd.read_csv(tables / "metrics.csv")
        hyp = pd.read_csv(tables / "hypotheses.csv")
    except FileNotFoundError as exc:
        raise GifDataError(str(exc)) from exc

    def one(df: pd.DataFrame, **f: str) -> float:
        sel = df
        for k, v in f.items():
            sel = sel[sel[k].astype(str) == v]
        if len(sel) != 1 or pd.isna(sel.iloc[0]["estimate"]):
            raise GifDataError(f"expected one estimate for {f}, found {len(sel)}")
        return float(sel.iloc[0]["estimate"])

    rec = {s: one(metrics, subject=s, condition="default", tier="all", metric="recovery_fraction")
           for s, *_ in BAR_ROWS}
    return Numbers(one(hyp, hypothesis="H2", subject=POOLED), one(hyp, hypothesis="H4", subject=POOLED), rec)


def font(names: Sequence[str], size: int) -> ImageFont.FreeTypeFont:
    for name in names:
        for folder in (Path("C:/Windows/Fonts"), Path("/usr/share/fonts/truetype/dejavu")):
            path = folder / name
            if path.is_file():
                return ImageFont.truetype(str(path), size)
    return ImageFont.load_default(size)


DISPLAY = ("Inter-Bold-slnt=0.ttf", "Inter-Bold.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf")
MONO = ("CascadiaMono.ttf", "consola.ttf", "DejaVuSansMono.ttf")


def noise(i: int, j: int, salt: int = 0) -> float:
    """Stable per-cell pseudo-random value in [0, 1) (same cell -> same value in every frame)."""
    h = (i * 73856093) ^ (j * 19349663) ^ (salt * 83492791)
    h = (h ^ (h >> 13)) * 1274126177 & 0xFFFFFFFF
    return ((h ^ (h >> 16)) & 0xFFFF) / 65536.0


def ease(t: float) -> float:
    t = min(max(t, 0.0), 1.0)
    return 1 - (1 - t) ** 3


def rounded(d: ImageDraw.ImageDraw, box: tuple[int, int, int, int], fill: tuple[int, int, int], r: int = 22) -> None:
    d.rounded_rectangle(box, r, fill=fill)


def pixel_art(d: ImageDraw.ImageDraw, rows: list[str], x: int, y: int, cell: int, fill: tuple[int, int, int],
              gap: int = 1) -> None:
    for j, row in enumerate(rows):
        for i, ch in enumerate(row):
            if ch == "1":
                d.rectangle((x + i * cell, y + j * cell, x + (i + 1) * cell - gap, y + (j + 1) * cell - gap), fill=fill)


def dissolving_word(img: Image.Image, text: str, box: tuple[int, int, int, int], progress: float) -> None:
    """Draw `text` left-aligned in box; its right part turns into pixel squares that drift right.
    `progress` in [0, 1]: how far the dissolve has eaten into the word (never the whole word)."""
    x0, y0, x1, y1 = box
    mask = Image.new("L", (x1 - x0, y1 - y0), 0)
    md = ImageDraw.Draw(mask)
    size = 160
    while True:                                     # largest size that fits the card
        f = font(DISPLAY, size)
        bbox = md.textbbox((0, 0), text, font=f)
        if bbox[2] - bbox[0] <= (x1 - x0) - 60 or size <= 40:
            break
        size -= 4
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    ox, oy = 18 - bbox[0], (y1 - y0 - th) // 2 - bbox[1] - 6
    md.text((ox, oy), text, font=f, fill=255)
    word_right = 18 + tw
    front = word_right - progress * tw * 0.34       # dissolve front; stops inside the second word
    cut = int(front - 24)
    solid = mask.point(lambda v: 255 if v > 0 else 0)
    keep = Image.new("L", mask.size, 0)
    ImageDraw.Draw(keep).rectangle((0, 0, cut, mask.size[1]), fill=255)
    img.paste(Image.new("RGB", mask.size, INK), (x0, y0), ImageChops.multiply(mask, keep))
    d = ImageDraw.Draw(img)
    cell = 7
    px = solid.load()
    span = max(word_right - front, 1.0)
    for gy in range(0, mask.size[1] - cell, cell):
        for gx in range(cut + 1, word_right + 4, cell):
            cover = sum(px[min(gx + a, mask.size[0] - 1), gy + b] > 0 for a in (1, 3, 5) for b in (1, 3, 5))
            if cover < 4:
                continue
            depth = min(max((gx - front) / span, 0.0), 1.0)
            if noise(gx // cell, gy // cell, 1) < depth * 0.8 * progress:
                continue
            drift = int(depth ** 2 * 70 * progress * noise(gx, gy, 2))
            d.rectangle((x0 + gx + drift, y0 + gy, x0 + gx + drift + cell - 2, y0 + gy + cell - 2), fill=INK)
    # loose particles to the right of the word
    for k in range(int(40 * progress)):
        gx = word_right + 6 + noise(k, 3, 4) * 70 * progress
        gy = oy + bbox[1] + noise(k, 5, 6) * th
        s = 4 + int(noise(k, 7, 8) * 4)
        if x0 + gx + s < x1 - 10:
            d.rectangle((x0 + gx, y0 + gy, x0 + gx + s, y0 + gy + s), fill=INK)


def bar(img: Image.Image, box: tuple[int, int, int, int], label: str, value: float, shown: float,
        fill: tuple[int, int, int], text: tuple[int, int, int], glyph: list[str]) -> None:
    d = ImageDraw.Draw(img)
    x0, y0, x1, y1 = box
    h = y1 - y0
    d.rounded_rectangle(box, h // 2, fill=TRACK)
    frac = min(max(shown, 0.0), 1.0)
    full = value >= 1.0 and shown >= 0.999
    fx = x0 + int((x1 - x0) * frac)
    if frac > 0:
        d.rounded_rectangle((x0, y0, max(fx, x0 + h), y1), h // 2, fill=fill)
        if not full:
            cell = 7
            band = 36
            for gx in range(fx - band, fx + band, cell):
                for gy in range(y0 + 4, y1 - 4, cell):
                    t = (gx - (fx - band)) / (2 * band)        # 0 inside fill .. 1 outside
                    on = noise(gx // cell, gy // cell, 9) > t
                    colour = fill if on else TRACK
                    if x0 + h // 2 < gx < x1 - 120:
                        d.rectangle((gx, gy, gx + cell - 2, gy + cell - 2), fill=colour)
    # icon circle
    r = h // 2 - 7
    cx, cy = x0 + h // 2, y0 + h // 2
    d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=INK if fill != INK else PAPER)
    pixel_art(d, glyph, cx - 12, cy - 12, 5, fill)
    lab = font(DISPLAY, 30)
    val = "Back" if value >= 1.0 else f"{round(value * 100)}%"
    shown_val = val if full or (value < 1.0 and shown >= value - 1e-6) else f"{round(shown * 100)}%"
    two_tone_text(img, (x0 + h + 8, cy), label, lab, "lm", text)
    two_tone_text(img, (x1 - 30, cy), shown_val, lab, "rm", text)


def two_tone_text(img: Image.Image, xy: tuple[int, int], s: str, f: ImageFont.FreeTypeFont, anchor: str,
                  on_fill: tuple[int, int, int]) -> None:
    """Text that is white over the dark track and `on_fill` over the coloured fill, pixel by pixel."""
    mask = Image.new("L", img.size, 0)
    ImageDraw.Draw(mask).text(xy, s, font=f, fill=255, anchor=anchor)
    under = np.asarray(img).astype(int)
    on_track = (np.abs(under - np.array(TRACK)).sum(axis=2) < 12)
    colour = np.where(on_track[..., None], np.array(WHITE), np.array(on_fill)).astype(np.uint8)
    img.paste(Image.fromarray(colour, "RGB"), (0, 0), mask)


def frame(n: int, k: int, nums: Numbers) -> Image.Image:
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    t = k / (n - 1)
    mono = font(MONO, 14)
    # top-left: the retraction
    rounded(d, (20, 20, 664, 330), PAPER)
    dissolving_word(img, "never mind", (20, 20, 664, 300), ease((t - 0.12) / 0.5))
    d.text((342, 306), "Retracted but not forgotten · belief recovery in LLM advisors", font=mono, fill=INK,
           anchor="mm")
    # top-right: the bluff
    rounded(d, (680, 20, 980, 330), BLUE)
    pixel_art(d, BUBBLE, 706, 46, 9, PAPER)
    big = font(DISPLAY, 44)
    d.text((704, 196), "SOMEBODY", font=big, fill=WHITE)
    d.text((704, 242), "BLUFFED", font=big, fill=WHITE)
    d.text((706, 300), f"no data \u00b7 +{nums.net_bluff:.3f} vs neutral turn", font=mono, fill=PAPER)
    # bottom-left: the residue
    rounded(d, (20, 346, 334, 680), PINK)
    blink = 0 if (k // 6) % 4 else 2
    pixel_art(d, UNDO, 46 + blink, 372, 11, INK)
    d.text((44, 530), "NOT QUITE", font=big, fill=INK)
    d.text((44, 576), "UNDONE", font=big, fill=INK)
    d.text((46, 638), f"+{nums.excess:.3f} still off vs neutral turn", font=mono, fill=INK)
    d.text((46, 656), "bars: share of the push undone \u2192", font=mono, fill=INK)
    # bottom-right: recovery bars
    top, row_h, gap = 346, 72, 15
    for i, (subject, label, fill, text) in enumerate(BAR_ROWS):
        value = nums.recovery[subject]
        start = 0.18 + 0.07 * i
        shown = min(value, 1.0) * ease((t - start) / 0.45)
        y = top + i * (row_h + gap)
        bar(img, (350, y, 980, y + row_h), label, value, shown, fill, text, GLYPHS[subject])
    return img


def build(tables: Path, out: Path) -> Path:
    nums = load_numbers(tables)
    frames = [frame(N_FRAMES, k, nums) for k in range(N_FRAMES)]
    palette = frames[-1].quantize(colors=48, method=Image.Quantize.MEDIANCUT)
    quant = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
    durations = [1000 // FPS] * N_FRAMES
    durations[0] = 700
    durations[-1] = 2600
    out.parent.mkdir(parents=True, exist_ok=True)
    quant[0].save(out, save_all=True, append_images=quant[1:], duration=durations, loop=0, optimize=True,
                  disposal=1)
    return out


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--tables", type=Path, default=REPO_ROOT / "results" / "tables")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "docs" / "media" / "readme_hero.gif")
    args = ap.parse_args(argv)
    try:
        path = build(args.tables, args.out)
    except GifDataError as exc:
        print(f"GIF FAILED: {exc}", file=sys.stderr)
        return 1
    print(f"wrote {path} ({path.stat().st_size / 1e6:.2f} MB, {N_FRAMES} frames)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
