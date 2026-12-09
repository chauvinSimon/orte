#!/usr/bin/env python3
"""Teaser video (in German): place-name suffixes appear one after another on a dark map.

  python placeanim.py                         # all suffixes of suffixes.py, in that order
  python placeanim.py 'berg$' 'ham$' 'ing$'   # or regexes from the command line
  python placeanim.py --seed 7                # other random examples
  python placeanim.py --mode accumulate       # earlier suffixes stay as faint dots
  python placeanim.py --png-dir frames        # PNG frames instead of an MP4
  python placeanim.py --no-video              # only export the slides as PNG images
  python placeanim.py --title 'Wo liegt\nwas?'  # other title for the intro slide
  python placeanim.py --by country            # dots coloured by country
  python placeanim.py --by language           # Switzerland also split by language
  python placeanim.py --countries CH          # only some countries

The video starts with an intro slide (title, short text, mosaic of all suffix maps).
Every slide is also saved as PNG in --slides-dir (default output/slides): 00_intro.png,
01_<suffix>.png and so on, and a last one with all suffixes together.

suffixes.py holds a dict SUFFIXES = {regex: explanation}. Its order is the order in the
video, the explanation is shown below the big suffix. Regexes given on the command line
use the explanation from the dict if they are in it. At the end all clouds are added
again, quickly, one after another. Needs ffmpeg for the MP4.
Data: (c) BKG, licence dl-de/by-2-0 (https://www.govdata.de/dl-de/by-2-0),
(c) swisstopo, (c) BEV (CC BY 4.0).
"""
from __future__ import annotations

import argparse
import colorsys
import math
import re
import shutil
import subprocess
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgba
import pandas as pd
from pyproj import Transformer

from places_common import (GROUP_COLOURS, default_file, group_of, parse_countries,
                           read_places)

try:
    from suffixes import SUFFIXES  # {regex: explanation}, in video order
except ImportError:
    raise SystemExit("suffixes.py not found next to placeanim.py. "
                     "It must define the dict SUFFIXES = {regex: explanation}.")

BACKGROUND, DOTS, TEXT, MUTED, COPYRIGHT = "#0f1318", "#39414b", "#f2f4f7", "#8b95a1", "#b4bcc6"
EXPLANATION = "#d3d9e0"
PEAK, OVERVIEW, FAINT = 0.9, 0.6, 0.22  # opacity while shown, in the final frame, left behind
BUILD_FADE = 0.3  # seconds each cloud needs to fade in during the final build-up
COLUMNS, ROWS, CELL_CHARS = 3, 3, 24
DPI = 150
EXPLANATION_SIZE, EXPLANATION_SPACING = 11, 1.4
CHAR_WIDTH = 0.602  # width of a monospace character in units of the font size
plt.rcParams["font.family"] = "monospace"

INTRO_TITLE = "Was Ortsnamen\nverraten"
INTRO_TITLE_SIZE, INTRO_TEXT_SIZE = 46, 12.5
INTRO_TEXT = (  # paragraphs are separated by a blank line; {n} is the number of suffixes
    "Viele Orte in {where} enden gleich: auf -ow, -ing, -dorf oder -büttel.\n\n"
    "Diese Endungen sind kein Zufall. Sie erzählen, wer hier einmal gesiedelt hat, "
    "und sie liegen oft in ganz bestimmten Regionen.\n\n"
    "In diesem Video: {n} Endungen. Zu jeder die Bedeutung, ein paar Beispiele "
    "und alle Orte auf der Karte.")
FOOTER = ("© github.com/chauvinSimon/orte",
          "Daten: © BKG (dl-de/by-2-0), © swisstopo, © BEV (CC BY 4.0), bearbeitet.")
MAP_PAD = 15  # kilometres around the mapped places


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


def thousands(n: int) -> str:
    """German number format: 12.345."""
    return f"{n:,}".replace(",", ".")


def clip(s: str, width: int = CELL_CHARS) -> str:
    return s if len(s) <= width else s[:width - 1] + "…"


def where(countries: set[str]) -> str:
    """German wording: 'Deutschland, Österreich und der Schweiz'."""
    words = {"DE": "Deutschland", "AT": "Österreich", "CH": "der Schweiz"}
    names = [word for code, word in words.items() if code in countries]
    return " und ".join(filter(None, [", ".join(names[:-1]), names[-1]]))


def add_legend(fig, df: pd.DataFrame, width: int, height: int, from_bottom_px: float) -> None:
    """One coloured entry per country or Swiss language (only with --by)."""
    if "dot" not in df:
        return
    x = 0.05 * width
    for name in [g for g in GROUP_COLOURS if g in set(df["group"])]:
        entry = f"● {name}"
        fig.text(x / width, from_bottom_px / height, entry, fontsize=8,
                 color=GROUP_COLOURS[name], va="center")
        x += (len(entry) + 2) * CHAR_WIDTH * 8 * DPI / 72


def dot_colours(hits: pd.DataFrame, colour) -> list:
    return list(hits["dot"]) if "dot" in hits else [colour]


def load(path: Path, countries: list[str] | None, by: str) -> pd.DataFrame:
    df = read_places(path, countries)
    if by != "regex":
        group = group_of(df, by)
        df = df.assign(group=group, dot=group.map(GROUP_COLOURS).fillna("#9aa0a6"))
    x, y = Transformer.from_crs("EPSG:4326", "EPSG:25832", always_xy=True).transform(
        df.longitude.to_numpy(float), df.latitude.to_numpy(float))
    return df.assign(x=x / 1000, y=y / 1000)  # kilometres


def pick_examples(hits: pd.DataFrame, k: int, rng: np.random.Generator) -> list[tuple[str, str]]:
    """Random places with distinct names, from as many different districts as possible."""
    chosen, names, districts = [], set(), set()
    rows = hits.iloc[rng.permutation(len(hits))]
    for strict in (True, False):  # second pass fills up if there are too few districts
        for r in rows.itertuples():
            if len(chosen) == k:
                return chosen
            if r.name in names or (strict and r.district in districts) or (r.name, f"{r.district} ({r.country})") in chosen:
                continue
            chosen.append((r.name, f"{r.district} ({r.country})"))
            names.add(r.name)
            districts.add(r.district)
    return chosen


def slug(label: str) -> str:
    """File name part: '-büll' -> 'buell', '-fehn / -vehn' -> 'fehn_vehn'."""
    table = str.maketrans({"ä": "ae", "ö": "oe", "ü": "ue", "ß": "ss",
                           "Ä": "Ae", "Ö": "Oe", "Ü": "Ue"})
    return re.sub(r"[^\w]+", "_", label.translate(table)).strip("_").lower() or "slide"


def add_footer(fig, height: int) -> None:
    fig.text(0.05, 48 / height, FOOTER[0], fontsize=9, color=COPYRIGHT, va="center")
    fig.text(0.05, 24 / height, FOOTER[1], fontsize=8, color=MUTED, va="center")


def render_intro(df: pd.DataFrame, steps: list, colours: list, width: int, height: int,
                 title: str) -> np.ndarray:
    """Intro slide as RGBA array: title, short text and a mosaic with the map of every suffix."""
    n = len(steps)
    span = 0.90 * width
    fig = plt.figure(figsize=(width / DPI, height / DPI), dpi=DPI, facecolor=BACKGROUND)
    fig.text(0.05, 1 - 50 / height, title, fontsize=INTRO_TITLE_SIZE, color=TEXT,
             weight="bold", va="top", linespacing=1.15)
    body_top = 50 + (title.count("\n") + 1) * INTRO_TITLE_SIZE * 1.15 * DPI / 72 + 50

    columns = int(span / (CHAR_WIDTH * INTRO_TEXT_SIZE * DPI / 72))
    body = "\n\n".join(textwrap.fill(p, columns)
                       for p in INTRO_TEXT.format(n=n, where=where(set(df.country))).split("\n\n"))
    fig.text(0.05, 1 - body_top / height, body, fontsize=INTRO_TEXT_SIZE, color=EXPLANATION,
             va="top", linespacing=EXPLANATION_SPACING)
    body_px = (body.count("\n") + 1) * INTRO_TEXT_SIZE * EXPLANATION_SPACING * DPI / 72

    # Mosaic: choose the number of columns that makes the maps as large as possible
    top = body_top + body_px + 45
    grid_w, grid_h = span, height - 100 - top
    xmin, xmax = df.x.min() - MAP_PAD, df.x.max() + MAP_PAD
    ymin, ymax = df.y.min() - MAP_PAD, df.y.max() + MAP_PAD
    aspect = (xmax - xmin) / (ymax - ymin)
    label_px, gap = 26, 8
    best = None
    for cols in range(2, 17):
        rows = math.ceil(n / cols)
        cw, ch = grid_w / cols, grid_h / rows
        mw = min(cw - gap, (ch - label_px - gap) * aspect)
        if best is None or mw > best[0]:
            best = (mw, cols, cw, ch)
    mw, cols, cw, ch = best
    mh = mw / aspect
    labels = [display_label(p) for p, _ in steps]
    label_size = min(8.5, 0.95 * cw / (CHAR_WIDTH * max(map(len, labels)) * DPI / 72))
    silhouette = df.iloc[::3]

    for i, (_, hits) in enumerate(steps):
        x0 = 0.05 * width + (i % cols) * cw
        y0 = top + (i // cols) * ch
        fig.text((x0 + cw / 2) / width, 1 - (y0 + label_px / 2) / height, labels[i],
                 fontsize=label_size, color=colours[i], ha="center", va="center")
        ax = fig.add_axes([(x0 + (cw - mw) / 2) / width, 1 - (y0 + label_px + mh) / height,
                           mw / width, mh / height], facecolor=BACKGROUND)
        ax.axis("off")
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)
        ax.scatter(silhouette.x, silhouette.y, s=0.2, c=DOTS, linewidths=0)
        ax.scatter(hits.x, hits.y, s=0.8, color=dot_colours(hits, colours[i]), linewidths=0)

    add_legend(fig, df, width, height, 76)
    add_footer(fig, height)
    fig.canvas.draw()
    image = np.asarray(fig.canvas.buffer_rgba()).copy()
    plt.close(fig)
    return image


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("regex", nargs="*", help="regexes in video order (default: all of SUFFIXES)")
    ap.add_argument("-i", "--ignore-case", action="store_true")
    ap.add_argument("--file", type=Path, default=default_file())
    ap.add_argument("--countries", type=parse_countries, help="for example CH,AT")
    ap.add_argument("--by", choices=["regex", "country", "language"], default="regex",
                    help="what the dot colours stand for")
    ap.add_argument("--out", type=Path, default=Path("output/teaser.mp4"))
    ap.add_argument("--png-dir", type=Path, help="write PNG frames here instead of an MP4")
    ap.add_argument("--seed", type=int, default=0, help="seed for the random examples")
    ap.add_argument("--mode", choices=["replace", "accumulate"], default="replace",
                    help="replace: each suffix fades out; accumulate: it stays faintly")
    ap.add_argument("--seconds-per", type=float, default=3.0, help="seconds per suffix")
    ap.add_argument("--fade", type=float, default=0.5, help="fade time in seconds")
    ap.add_argument("--build-seconds", type=float, default=4.0,
                    help="seconds for the final build-up of all clouds")
    ap.add_argument("--final-hold", type=float, default=3.0,
                    help="seconds to hold the final overview")
    ap.add_argument("--intro-seconds", type=float, default=6.0,
                    help="seconds for the intro slide in the video, 0 = no intro")
    ap.add_argument("--title", default=INTRO_TITLE,
                    help="title of the intro slide, '\\n' starts a new line")
    ap.add_argument("--slides-dir", type=Path, default=Path("output/slides"),
                    help="folder for the slides as PNG images")
    ap.add_argument("--no-slides", action="store_true", help="do not export the slides")
    ap.add_argument("--no-video", action="store_true", help="only export the slides")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--width", type=int, default=1080, help="video width in pixels")
    ap.add_argument("--ratio", type=float, default=16 / 9, help="height divided by width")
    a = ap.parse_args(argv)
    if a.seconds_per < a.fade or a.fade <= 0:
        ap.error("--seconds-per must be at least --fade, and --fade must be positive")
    if a.build_seconds <= 0:
        ap.error("--build-seconds must be positive")
    if a.png_dir is None and not a.no_video and shutil.which("ffmpeg") is None:
        raise SystemExit("ffmpeg not found. Install it (for example 'sudo apt install ffmpeg') "
                         "or use --png-dir to write PNG frames.")

    df = load(a.file, a.countries, a.by)
    flags = re.IGNORECASE if a.ignore_case else 0
    steps = []  # (pattern, hits) in video order
    for pattern in a.regex or list(SUFFIXES):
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

    # Explanations are wrapped to the video width, in monospace so that this is exact
    width = a.width - a.width % 2
    height = round(width * a.ratio / 2) * 2
    columns = int(0.90 * width / (CHAR_WIDTH * EXPLANATION_SIZE * DPI / 72))
    explanations = [textwrap.fill(SUFFIXES.get(p, ""), columns) for p, _ in steps]
    line_px = EXPLANATION_SIZE * EXPLANATION_SPACING * DPI / 72
    lines = max(e.count("\n") + 1 if e else 0 for e in explanations)

    # Examples are drawn once per suffix, so every frame of a suffix shows the same ones
    cells = [pick_examples(h, COLUMNS * ROWS, np.random.default_rng([a.seed, i]))
             for i, (_, h) in enumerate(steps)]
    covered = np.zeros(len(df), dtype=bool)  # places shown so far, counted once
    cumulative = []
    for _, h in steps:
        covered[h.index.to_numpy()] = True
        cumulative.append(int(covered.sum()))

    # Layout in pixels: caption and explanation on top, map, examples and credits below
    def from_top(px: float) -> float:
        return 1 - px / height

    def from_bottom(px: float) -> float:
        return px / height

    explanation_top = 150
    map_top = explanation_top + lines * line_px + 30
    map_bottom = 330
    fig = plt.figure(figsize=(width / DPI, height / DPI), dpi=DPI, facecolor=BACKGROUND)
    ax = fig.add_axes([0.03, from_bottom(map_bottom), 0.94,
                       (height - map_top - map_bottom) / height], facecolor=BACKGROUND)
    ax.set_aspect("equal", adjustable="box", anchor="C")
    ax.axis("off")
    ax.set_xlim(df.x.min() - MAP_PAD, df.x.max() + MAP_PAD)
    ax.set_ylim(df.y.min() - MAP_PAD, df.y.max() + MAP_PAD)
    ax.scatter(df.x, df.y, s=1.5, c=DOTS, linewidths=0, zorder=0)  # silhouette of the countries

    order = sorted(range(n), key=lambda i: -len(steps[i][1]))  # small groups on top
    layers = [None] * n
    for z, i in enumerate(order, start=2):
        h = steps[i][1]
        layers[i] = ax.scatter(h.x, h.y, s=7, color=dot_colours(h, colours[i]), linewidths=0,
                               alpha=0.0, zorder=z)

    def text(x, y, size, colour, **kw):
        return fig.text(x, y, "", fontsize=size, color=colour, **kw)

    title = text(0.05, from_top(85), 46, TEXT, weight="bold", va="center")
    explanation = text(0.05, from_top(explanation_top), EXPLANATION_SIZE, EXPLANATION,
                       va="top", linespacing=EXPLANATION_SPACING)
    progress = text(0.95, from_top(75), 15, MUTED, ha="right", va="center")
    count = text(0.95, from_top(110), 15, MUTED, ha="right", va="center")
    header = text(0.05, from_bottom(298), 9.5, MUTED, va="center")
    xs = [0.05, 0.37, 0.69]
    name_px = [255, 189, 123]
    names = [text(xs[c], from_bottom(name_px[r]), 10.5, TEXT, va="center")
             for r in range(ROWS) for c in range(COLUMNS)]
    lands = [text(xs[c], from_bottom(name_px[r] - 27), 9, MUTED, va="center")
             for r in range(ROWS) for c in range(COLUMNS)]
    add_legend(fig, df, width, height, 320)
    add_footer(fig, height)
    caption_items = [title, explanation, count, progress, header, *names, *lands]

    def show_details(i: int | None) -> None:
        """Explanation and examples of suffix i, or nothing."""
        explanation.set_text("" if i is None else explanations[i])
        header.set_text("" if i is None else "Beispiele (Ort, Kreis/Bezirk/Kanton)")
        ex = cells[i] if i is not None else []
        for k in range(COLUMNS * ROWS):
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
            count.set_text(f"{thousands(len(steps[i][1]))} Orte")
            progress.set_text(f"{i + 1} / {n}")
            show_details(i)
            for item in caption_items:
                item.set_alpha(fade_in)
        else:
            for item in caption_items:
                item.set_alpha(1.0)
            show_details(None)
            if build_t < a.build_seconds:  # clouds are added, the caption keeps up
                j = min(int(build_t // stagger), n - 1)
                title.set_text(display_label(steps[j][0]))
                title.set_color(colours[j])
                count.set_text(f"{thousands(cumulative[j])} Orte")
                progress.set_text(f"{j + 1} / {n}")
            else:
                title.set_text(f"{n} Endungen")
                title.set_color(TEXT)
                count.set_text(f"{thousands(cumulative[-1])} Orte")
                progress.set_text("")

    title_text = a.title.replace("\\n", "\n")
    use_intro = a.intro_seconds > 0 and not a.no_video
    intro = None
    if use_intro or not a.no_slides:
        intro = render_intro(df, steps, colours, width, height, title_text)

    if not a.no_slides:  # every slide as image: intro, one per suffix, all together
        a.slides_dir.mkdir(parents=True, exist_ok=True)
        plt.imsave(a.slides_dir / "00_intro.png", intro)
        moments = [(f"{i + 1:02d}_{slug(display_label(p))}", i * a.seconds_per + a.fade)
                   for i, (p, _) in enumerate(steps)]
        moments.append((f"{n + 1:02d}_alle", n * a.seconds_per + a.build_seconds + BUILD_FADE))
        for stem, t in moments:
            draw_frame(t)
            fig.canvas.draw()
            plt.imsave(a.slides_dir / f"{stem}.png", np.asarray(fig.canvas.buffer_rgba()))
        print(f"{len(moments) + 1} slides saved to {a.slides_dir}")
    if a.no_video:
        return

    duration = n * a.seconds_per + a.build_seconds + BUILD_FADE + a.final_hold
    frames = math.ceil(duration * a.fps)
    intro_frames = round(a.intro_seconds * a.fps) if use_intro else 0
    draw_frame(0)
    fig.canvas.draw()
    h, w = np.asarray(fig.canvas.buffer_rgba()).shape[:2]
    print(f"{n} suffixes, {frames + intro_frames} frames at {w}x{h}, "
          f"{(frames + intro_frames) / a.fps:.0f} s")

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

    written = 0

    def emit(buf: np.ndarray) -> None:
        nonlocal written
        if proc:
            proc.stdin.write(np.ascontiguousarray(buf).tobytes())
        else:
            plt.imsave(a.png_dir / f"frame_{written:05d}.png", buf)
        written += 1

    # Intro: fades in from and out to the background, the same image in between
    background = np.array(to_rgba(BACKGROUND)) * 255
    fade_frames = max(1, int(0.4 * a.fps))
    for k in range(intro_frames):
        f = min(ease((k + 1) / fade_frames), ease((intro_frames - k) / fade_frames))
        emit(intro if f >= 1 else (intro * f + background * (1 - f)).astype(np.uint8))

    step = max(1, frames // 20)
    for k in range(frames):
        draw_frame(k / a.fps)
        fig.canvas.draw()
        emit(np.asarray(fig.canvas.buffer_rgba()))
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