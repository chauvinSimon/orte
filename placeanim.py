#!/usr/bin/env python3
"""Teaser video: German place-name suffixes appear one after another on a dark map.

  python placeanim.py                         # uses the SUFFIXES list below
  python placeanim.py 'berg$' 'ham$' 'ing$'   # or regexes from the command line
  python placeanim.py --mode accumulate       # earlier suffixes stay as faint dots
  python placeanim.py --png-dir frames        # PNG frames instead of an MP4

The order of the regexes is the order in the video. Needs ffmpeg for the MP4.
Data: (c) BKG, licence dl-de/by-2-0 (https://www.govdata.de/dl-de/by-2-0).
"""
from __future__ import annotations

import argparse
import colorsys
import math
import re
import shutil
import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pyproj import Transformer

# Edit this list to change the default order of the video
SUFFIXES = [
    "ow$", "bek$", "ham$", "ing$", "ried$", "reuth$", "leben$", "stedt$", "ingen$",
    "weiler$", "hofen$", "stetten$", "bronn$", "rod$", "agen$", "storf$", "um$",
    "moor$", "rath$", "hoven$", "scheid$", "kirchen$", "walde$", "schwitz$", "büll$",
    "büttel$", "koog$", "(fehn|vehn)$", "grün$", "rode$", "roda$", "nitz$", "litz$", "by$",
]

BACKGROUND, DOTS, TEXT, MUTED = "#0f1318", "#39414b", "#f2f4f7", "#8b95a1"
PEAK, OVERVIEW, FAINT = 0.9, 0.6, 0.22  # opacity while shown, in the final frame, left behind
DPI = 150


def display_label(pattern: str) -> str:
    """'witz$' -> '-witz', '^Bad' -> 'Bad-', anything else stays as typed."""
    if pattern.startswith("^") and not pattern.endswith("$"):
        return pattern[1:] + "-"
    if pattern.endswith("$") and not pattern.startswith("^"):
        return "-" + pattern[:-1]
    return pattern


def make_colours(n: int) -> list[tuple[float, float, float]]:
    """Distinct bright colours; neighbours in the list differ strongly."""
    return [colorsys.hsv_to_rgb((i * 0.618034) % 1, 0.72, 1.0) for i in range(n)]


def ease(x: float) -> float:
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


def load(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise SystemExit(f"{path} not found. Run 'python orte.py build' first.")
    df = pd.read_parquet(path)
    df = df[~df.is_virtual].reset_index(drop=True)
    x, y = Transformer.from_crs("EPSG:4326", "EPSG:25832", always_xy=True).transform(
        df.longitude.to_numpy(float), df.latitude.to_numpy(float))
    return df.assign(x=x / 1000, y=y / 1000)  # kilometres


def examples(hits: pd.DataFrame, k: int = 3) -> str:
    """The largest places with distinct names."""
    pop = hits.population_calculated.fillna(-1).astype(float)
    names = hits.assign(pop=pop).sort_values("pop", ascending=False).name
    return "e.g. " + ", ".join(names.drop_duplicates().head(k))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("regex", nargs="*", help="regexes in video order (default: SUFFIXES)")
    ap.add_argument("-i", "--ignore-case", action="store_true")
    ap.add_argument("--file", type=Path, default=Path("output/places.parquet"))
    ap.add_argument("--out", type=Path, default=Path("output/teaser.mp4"))
    ap.add_argument("--png-dir", type=Path, help="write PNG frames here instead of an MP4")
    ap.add_argument("--mode", choices=["replace", "accumulate"], default="replace",
                    help="replace: each suffix fades out; accumulate: it stays faintly")
    ap.add_argument("--seconds-per", type=float, default=2.2, help="seconds per suffix")
    ap.add_argument("--fade", type=float, default=0.5, help="fade time in seconds")
    ap.add_argument("--final-hold", type=float, default=3.0,
                    help="seconds for the final overview")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--width", type=int, default=1080, help="video width in pixels")
    a = ap.parse_args(argv)
    if a.seconds_per < a.fade or a.fade <= 0:
        ap.error("--seconds-per must be at least --fade, and --fade must be positive")
    if a.png_dir is None and shutil.which("ffmpeg") is None:
        raise SystemExit("ffmpeg not found. Install it (for example 'sudo apt install ffmpeg') "
                         "or use --png-dir to write PNG frames.")

    df = load(a.file)
    flags = re.IGNORECASE if a.ignore_case else 0
    steps = []  # (pattern, hits) in video order
    for pattern in a.regex or SUFFIXES:
        try:
            regex = re.compile(pattern, flags)
        except re.error as exc:
            raise SystemExit(f"Invalid regex {pattern!r}: {exc}")
        hits = df[df["name"].map(lambda s: bool(regex.search(s)))]
        if hits.empty:
            print(f"No place name matches {pattern!r}, skipped.")
            continue
        steps.append((pattern, hits))
    if not steps:
        raise SystemExit("No place name matches any of the regexes.")
    n = len(steps)
    colours = make_colours(n)
    base = FAINT if a.mode == "accumulate" else 0.0

    # Figure: caption on top, map in the middle, examples at the bottom
    width = a.width - a.width % 2
    height = round(width * 1.25 / 2) * 2
    fig = plt.figure(figsize=(width / DPI, height / DPI), dpi=DPI, facecolor=BACKGROUND)
    ax = fig.add_axes([0.03, 0.11, 0.94, 0.70], facecolor=BACKGROUND)
    ax.set_aspect("equal", adjustable="box", anchor="C")
    ax.axis("off")
    pad = 15
    ax.set_xlim(df.x.min() - pad, df.x.max() + pad)
    ax.set_ylim(df.y.min() - pad, df.y.max() + pad)
    ax.scatter(df.x, df.y, s=1.5, c=DOTS, linewidths=0, zorder=0)  # silhouette of Germany

    order = sorted(range(n), key=lambda i: -len(steps[i][1]))  # small groups on top
    layers = [None] * n
    for z, i in enumerate(order, start=2):
        h = steps[i][1]
        layers[i] = ax.scatter(h.x, h.y, s=7, color=[colours[i]], linewidths=0,
                               alpha=0.0, zorder=z)

    def text(x, y, size, colour, **kw):
        return fig.text(x, y, "", fontsize=size, color=colour, **kw)

    title = text(0.05, 0.915, 52, TEXT, weight="bold", va="center")
    count = text(0.05, 0.855, 19, MUTED, va="center")
    progress = text(0.95, 0.915, 17, MUTED, ha="right", va="center")
    sample = text(0.05, 0.065, 18, TEXT, va="center")
    fig.text(0.05, 0.02, "Data: © BKG (dl-de/by-2-0), KFZ250: also Kraftfahrt-Bundesamt",
             fontsize=8.5, color=MUTED, va="center")
    total = sum(len(h) for _, h in steps)

    def draw_frame(t: float) -> None:
        final = max(0.0, t - n * a.seconds_per)
        blend = ease(final / 1.0)
        for i in range(n):
            local = t - i * a.seconds_per
            alpha = 0.0 if local < 0 else (
                PEAK * ease(local / a.fade)
                - (PEAK - base) * ease((local - a.seconds_per) / a.fade))
            layers[i].set_alpha(alpha * (1 - blend) + OVERVIEW * blend)
        if t < n * a.seconds_per:
            i = int(t // a.seconds_per)
            pattern, hits = steps[i]
            fade_in = ease((t - i * a.seconds_per) / a.fade)
            title.set_text(display_label(pattern))
            title.set_color(colours[i])
            count.set_text(f"{len(hits):,} places")
            progress.set_text(f"{i + 1} / {n}")
            sample.set_text(examples(hits))
            for item in (title, count, progress, sample):
                item.set_alpha(fade_in)
        else:
            title.set_text(f"{n} suffixes")
            title.set_color(TEXT)
            count.set_text(f"{total:,} places")
            progress.set_text("")
            sample.set_text("")
            title.set_alpha(blend)
            count.set_alpha(blend)

    frames = math.ceil((n * a.seconds_per + 1.0 + a.final_hold) * a.fps)
    draw_frame(0)
    fig.canvas.draw()
    h, w = np.asarray(fig.canvas.buffer_rgba()).shape[:2]
    print(f"{n} suffixes, {frames} frames at {w}x{h}, {frames / a.fps:.0f} s")

    proc = None
    if a.png_dir is None:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        proc = subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba",
             "-s", f"{w}x{h}", "-r", str(a.fps), "-i", "-", "-c:v", "libx264",
             "-pix_fmt", "yuv420p", "-crf", "18", "-movflags", "+faststart", str(a.out)],
            stdin=subprocess.PIPE)
    else:
        a.png_dir.mkdir(parents=True, exist_ok=True)

    step = max(1, frames // 20)
    for k in range(frames):
        draw_frame(k / a.fps)
        fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba())
        if proc:
            proc.stdin.write(buf.tobytes())
        else:
            plt.imsave(a.png_dir / f"frame_{k:05d}.png", buf)
        if k % step == 0:
            print(f"  {100 * k // frames} %")
    if proc:
        proc.stdin.close()
        if proc.wait() != 0:
            raise SystemExit("ffmpeg failed.")
        print(f"Video saved to {a.out}")
    else:
        print(f"Frames saved to {a.png_dir}")


if __name__ == "__main__":
    main()