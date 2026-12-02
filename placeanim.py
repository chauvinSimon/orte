#!/usr/bin/env python3
"""Teaser video (in German): place-name suffixes appear one after another on a dark map.

  python placeanim.py                         # uses the SUFFIXES list below
  python placeanim.py 'berg$' 'ham$' 'ing$'   # or regexes from the command line
  python placeanim.py --seed 7                # other random examples
  python placeanim.py --mode accumulate       # earlier suffixes stay as faint dots
  python placeanim.py --png-dir frames        # PNG frames instead of an MP4

The order of the regexes is the order in the video. At the end all clouds are added
again, quickly, one after another. Needs ffmpeg for the MP4.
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
    "ow$"
    "bek$"
    "ham$"
    "ing$"
    "ried$"
    "reuth$"
    "leben$"
    "stedt$"
    "ingen$"
    "weiler$"
    "hofen$"
    "stetten$"
    "bronn$"
    "rod$"
    "agen$"
    "storf$"
    "um$"
    "moor$"
    "rath$"
    "hoven$"
    "scheid$"
    "kirchen$"
    "walde$"
    "schwitz$"
    "büll$"
    "büttel$"
    "koog$"
    "(fehn|vehn)$"
    "grün$"
    "rode$"
    "roda$"
    "nitz$"
    "litz$"
    "by$"
]

BACKGROUND, DOTS, TEXT, MUTED, COPYRIGHT = "#0f1318", "#39414b", "#f2f4f7", "#8b95a1", "#b4bcc6"
PEAK, OVERVIEW, FAINT = 0.9, 0.6, 0.22  # opacity while shown, in the final frame, left behind
BUILD_FADE = 0.3  # seconds each cloud needs to fade in during the final build-up
COLUMNS, ROWS, CELL_CHARS = 3, 3, 24
DPI = 150
plt.rcParams["font.family"] = "monospace"


def display_label(pattern: str) -> str:
    """'witz$' -> '-witz', '(a|b)$' -> '-a / -b', '^Bad' -> 'Bad-', else as typed."""
    if pattern.startswith("^") and not pattern.endswith("$"):
        return pattern[1:] + "-"
    if pattern.endswith("$") and not pattern.startswith("^"):
        body = pattern[:-1]
        alternatives = re.fullmatch(r"\(([\w|]+)\)", body)
        if alternatives:
            return " / ".join("-" + s for s in alternatives.group(1).split("|"))
        return "-" + body
    return pattern


def make_colours(n: int) -> list[tuple[float, float, float]]:
    """Distinct bright colours; neighbours in the list differ strongly."""
    return [colorsys.hsv_to_rgb((i * 0.618034) % 1, 0.72, 1.0) for i in range(n)]


def ease(x: float) -> float:
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


def german(n: int) -> str:
    return f"{n:,}".replace(",", ".")


def clip(s: str, width: int = CELL_CHARS) -> str:
    return s if len(s) <= width else s[:width - 1] + "…"


def load(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise SystemExit(f"{path} not found. Run 'python orte.py build' first.")
    df = pd.read_parquet(path)
    df = df[~df.is_virtual].reset_index(drop=True)
    x, y = Transformer.from_crs("EPSG:4326", "EPSG:25832", always_xy=True).transform(
        df.longitude.to_numpy(float), df.latitude.to_numpy(float))
    return df.assign(x=x / 1000, y=y / 1000)  # kilometres


def pick_examples(hits: pd.DataFrame, k: int, rng: np.random.Generator) -> list[tuple[str, str]]:
    """Random places with distinct names, from as many different Landkreise as possible."""
    chosen, names, districts = [], set(), set()
    order = rng.permutation(len(hits))
    rows = hits.iloc[order]
    for strict in (True, False):  # second pass fills up if there are too few Landkreise
        for r in rows.itertuples():
            if len(chosen) == k:
                return chosen
            if r.name in names or (strict and r.district in districts) or (r.name, r.district) in chosen:
                continue
            chosen.append((r.name, r.district))
            names.add(r.name)
            districts.add(r.district)
    return chosen


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("regex", nargs="*", help="regexes in video order (default: SUFFIXES)")
    ap.add_argument("-i", "--ignore-case", action="store_true")
    ap.add_argument("--file", type=Path, default=Path("output/places.parquet"))
    ap.add_argument("--out", type=Path, default=Path("output/teaser.mp4"))
    ap.add_argument("--png-dir", type=Path, help="write PNG frames here instead of an MP4")
    ap.add_argument("--seed", type=int, default=0, help="seed for the random examples")
    ap.add_argument("--mode", choices=["replace", "accumulate"], default="replace",
                    help="replace: each suffix fades out; accumulate: it stays faintly")
    ap.add_argument("--seconds-per", type=float, default=2.2, help="seconds per suffix")
    ap.add_argument("--fade", type=float, default=0.5, help="fade time in seconds")
    ap.add_argument("--build-seconds", type=float, default=4.0,
                    help="seconds for the final build-up of all clouds")
    ap.add_argument("--final-hold", type=float, default=3.0,
                    help="seconds to hold the final overview")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--width", type=int, default=1080, help="video width in pixels")
    ap.add_argument("--ratio", type=float, default=4 / 3, help="height divided by width")
    a = ap.parse_args(argv)
    if a.seconds_per < a.fade or a.fade <= 0:
        ap.error("--seconds-per must be at least --fade, and --fade must be positive")
    if a.build_seconds <= 0:
        ap.error("--build-seconds must be positive")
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
    stagger = a.build_seconds / n

    # Examples are drawn once per suffix, so every frame of a suffix shows the same ones
    cells = [pick_examples(h, COLUMNS * ROWS, np.random.default_rng([a.seed, i]))
             for i, (_, h) in enumerate(steps)]
    covered = np.zeros(len(df), dtype=bool)  # places shown so far, counted once
    cumulative = []
    for _, h in steps:
        covered[h.index.to_numpy()] = True
        cumulative.append(int(covered.sum()))

    # Figure: caption on top, map in the middle, examples and credits at the bottom
    width = a.width - a.width % 2
    height = round(width * a.ratio / 2) * 2
    fig = plt.figure(figsize=(width / DPI, height / DPI), dpi=DPI, facecolor=BACKGROUND)
    ax = fig.add_axes([0.03, 0.20, 0.94, 0.61], facecolor=BACKGROUND)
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

    title = text(0.05, 0.915, 46, TEXT, weight="bold", va="center")
    count = text(0.05, 0.857, 19, MUTED, va="center")
    progress = text(0.95, 0.915, 17, MUTED, ha="right", va="center")
    header = text(0.05, 0.178, 9.5, MUTED, va="center")
    xs = [0.05, 0.37, 0.69]
    name_y = [0.150, 0.110, 0.070]
    names = [text(xs[c], name_y[r], 10.5, TEXT, va="center")
             for r in range(ROWS) for c in range(COLUMNS)]
    lands = [text(xs[c], name_y[r] - 0.0165, 9, MUTED, va="center")
             for r in range(ROWS) for c in range(COLUMNS)]
    fig.text(0.05, 0.030, "© github.com/chauvinSimon/orte", fontsize=9, color=COPYRIGHT,
             va="center")
    fig.text(0.05, 0.013, "Daten: © BKG (dl-de/by-2-0), KFZ250: auch Kraftfahrt-Bundesamt",
             fontsize=8, color=MUTED, va="center")
    caption_items = [title, count, progress, header, *names, *lands]

    def show_examples(i: int | None) -> None:
        header.set_text("" if i is None else "Beispiele (Ort, Landkreis)")
        for k in range(COLUMNS * ROWS):
            ex = cells[i] if i is not None else []
            names[k].set_text(clip(ex[k][0]) if k < len(ex) else "")
            lands[k].set_text(clip(ex[k][1]) if k < len(ex) else "")

    def draw_frame(t: float) -> None:
        build_t = t - n * a.seconds_per  # positive during the final build-up
        for i in range(n):
            local = t - i * a.seconds_per
            alpha = 0.0 if local < 0 else (
                PEAK * ease(local / a.fade)
                - (PEAK - base) * ease((local - a.seconds_per) / a.fade))
            if build_t > 0:
                b = ease((build_t - i * stagger) / BUILD_FADE)
                alpha = alpha * (1 - b) + OVERVIEW * b
            layers[i].set_alpha(alpha)

        if build_t < 0:
            i = int(t // a.seconds_per)
            fade_in = ease((t - i * a.seconds_per) / a.fade)
            title.set_text(display_label(steps[i][0]))
            title.set_color(colours[i])
            count.set_text(f"{german(len(steps[i][1]))} Orte")
            progress.set_text(f"{i + 1} / {n}")
            show_examples(i)
            for item in caption_items:
                item.set_alpha(fade_in)
        else:
            for item in caption_items:
                item.set_alpha(1.0)
            show_examples(None)
            if build_t < a.build_seconds:  # clouds are added, the caption keeps up
                j = min(int(build_t // stagger), n - 1)
                title.set_text(display_label(steps[j][0]))
                title.set_color(colours[j])
                count.set_text(f"{german(cumulative[j])} Orte")
                progress.set_text(f"{j + 1} / {n}")
            else:
                title.set_text(f"{n} Endungen")
                title.set_color(TEXT)
                count.set_text(f"{german(cumulative[-1])} Orte")
                progress.set_text("")

    duration = n * a.seconds_per + a.build_seconds + BUILD_FADE + a.final_hold
    frames = math.ceil(duration * a.fps)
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