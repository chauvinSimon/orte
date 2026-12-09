# /// script
# requires-python = ">=3.11"
# dependencies = ["pandas", "pyarrow", "numpy", "scipy", "matplotlib", "pyproj"]
# ///
"""Find common and regional place-name suffixes in the merged database.

  uv run suffix_stats.py                  # output/suffix_report.html and candidates.csv
  uv run suffix_stats.py --export-keep    # add the rows marked in 'keep' to suffixes.py

Mark a suffix by writing x in the column 'keep' of output/candidates.csv.
"""
from __future__ import annotations

import argparse
import base64
import html
import io
import re
import runpy
import shutil
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pyproj import Transformer
from scipy.stats import binom

from places_common import default_file, group_of, read_places

LENGTHS = range(2, 8)
TOP_PER_LENGTH = 50
SHOWN = 30             # rows per table in the report
MIN_COUNT = 15         # a suffix needs this many names ...
SMALL_GROUP = 3000     # ... but only SMALL_MIN_COUNT in groups smaller than this
SMALL_MIN_COUNT = 5
MERGE_SHARE = 0.8      # '-orf' is dropped if 80 % of it is '-dorf'
REGIONAL_RATIO = 0.6   # dispersion relative to random places
REGIONAL_CLUSTERED = 0.5
HEX_KM, HOT_LIFT, HOT_MIN, HOT_P = 40, 5, 4, 1e-4
SAMPLE, DRAWS = 300, 60
ALL = "All three countries"

QUALIFIER = re.compile(
    r"(\s+(an der|an dem|am|a\.\s?d\.|ob der|bei|b\.|im|in der|in|vor der|unter|auf|"
    r"sur|sous|près|sul|di)\b.*)|(\s*\(.*?\))|(,.*)", re.IGNORECASE)
DIRECTION = re.compile(
    r"[\s-]+(Nord|Süd|Sued|Ost|West|Sud|Est|Ouest|Dessus|Dessous|Sopra|Sotto|I|II|III)$")


def clean_names(name: str) -> list[str]:
    """'Biel/Bienne' -> ['biel', 'bienne'], 'Neustadt an der Aisch' -> ['neustadt']."""
    parts = []
    for part in str(name).split("/"):
        part = DIRECTION.sub("", QUALIFIER.sub("", part).strip()).strip()
        if part:
            parts.append(part.lower())
    return parts


def prepare(path: Path) -> pd.DataFrame:
    df = read_places(path)
    df["group"] = group_of(df, "language")
    x, y = Transformer.from_crs("EPSG:4326", "EPSG:25832", always_xy=True).transform(
        df.longitude.to_numpy(float), df.latitude.to_numpy(float))
    df["x"], df["y"] = x / 1000, y / 1000  # kilometres
    df["original"] = df["name"]
    df["clean"] = df["name"].map(clean_names)
    df = df.explode("clean").dropna(subset=["clean"])
    place = df.municipality.where(df.municipality != "", df.district)
    df = df.assign(place=place).drop_duplicates(["clean", "country", "district", "place"])
    return df.reset_index(drop=True)


def suffix_counts(names: pd.Series) -> dict[str, int]:
    counts: Counter = Counter()
    for name in names:
        for k in LENGTHS:
            # at least two characters must remain in front of the suffix
            if len(name) >= k + 2 and name[-k:].isalpha():
                counts[name[-k:]] += 1
    return counts


def merge_nested(counts: dict[str, int]) -> set[str]:
    """Suffixes that are not mostly explained by one longer suffix."""
    covered = {longer[1:] for longer, n in counts.items()
               if longer[1:] in counts and n >= MERGE_SHARE * counts[longer[1:]]}
    return set(counts) - covered


def median_distance(xy: np.ndarray, rng: np.random.Generator) -> float:
    if len(xy) > SAMPLE:
        xy = xy[rng.choice(len(xy), SAMPLE, replace=False)]
    diff = xy[:, None, :] - xy[None, :, :]
    upper = np.triu_indices(len(xy), 1)
    return float(np.median(np.sqrt((diff ** 2).sum(-1))[upper]))


def hex_ids(xy: np.ndarray) -> np.ndarray:
    """Number of the hexagon (HEX_KM wide) that contains each point."""
    radius = HEX_KM / np.sqrt(3)
    q = (np.sqrt(3) / 3 * xy[:, 0] - xy[:, 1] / 3) / radius
    r = (2 / 3 * xy[:, 1]) / radius
    s = -q - r
    rq, rr, rs = np.round(q), np.round(r), np.round(s)
    dq, dr, ds = np.abs(rq - q), np.abs(rr - r), np.abs(rs - s)
    fix_q = (dq > dr) & (dq > ds)
    fix_r = ~fix_q & (dr > ds)
    rq, rr = np.where(fix_q, -rr - rs, rq), np.where(fix_r, -rq - rs, rr)
    return np.unique(np.column_stack([rq, rr]), axis=0, return_inverse=True)[1].ravel()


class Group:
    """All names of one country or language, with the measures for its suffixes."""

    def __init__(self, name: str, df: pd.DataFrame):
        self.name, self.df = name, df.reset_index(drop=True)
        self.xy = self.df[["x", "y"]].to_numpy()
        self.hexes = hex_ids(self.xy)
        self.hex_total = np.bincount(self.hexes)
        self.rng = np.random.default_rng(0)
        self.expected: dict[int, float] = {}
        self.min_count = SMALL_MIN_COUNT if len(df) < SMALL_GROUP else MIN_COUNT

    def random_distance(self, n: int) -> float:
        n = min(n, SAMPLE)
        if n not in self.expected:
            self.expected[n] = float(np.median(
                [median_distance(self.xy[self.rng.choice(len(self.xy), n, replace=False)],
                                 self.rng) for _ in range(DRAWS)]))
        return self.expected[n]

    def measure(self, suffix: str) -> dict:
        mask = (self.df.clean.str.endswith(suffix)
                & (self.df.clean.str.len() >= len(suffix) + 2)).to_numpy()
        hits = self.df[mask]
        n, share = len(hits), mask.mean()
        expected = self.random_distance(n)
        ratio = median_distance(self.xy[mask], self.rng) / expected if expected else 1.0
        # Hot hexagons: far more matches than the average share would give
        found = np.bincount(self.hexes[mask], minlength=len(self.hex_total))
        hot = ((found >= HOT_MIN) & (found >= HOT_LIFT * share * self.hex_total)
               & (binom.sf(found - 1, self.hex_total, share) < HOT_P))
        region = hits.state.where(hits.state != "", hits.country).value_counts()
        examples = hits.original.drop_duplicates()
        examples = examples.sample(min(5, len(examples)), random_state=0)
        return {
            "group": self.name, "suffix": suffix, "count": n,
            "share_%": round(100 * float(share), 2), "dispersion": round(ratio, 2),
            "clustered_%": round(100 * float(found[hot].sum()) / n),
            "region": f"{region.index[0]} ({100 * region.iloc[0] / n:.0f} %)",
            "examples": ", ".join(examples),
        }

    def analyse(self) -> tuple[list[dict], list[dict]]:
        """Return the common and the regional suffixes."""
        counts = suffix_counts(self.df.clean)
        top = set()
        for k in LENGTHS:
            same = [(s, n) for s, n in counts.items() if len(s) == k and n >= self.min_count]
            top.update(s for s, _ in sorted(same, key=lambda t: (-t[1], t[0]))[:TOP_PER_LENGTH])
        frequent = {s: n for s, n in counts.items() if n >= self.min_count}
        candidates = merge_nested(frequent)

        rows = {s: self.measure(s) for s in sorted(candidates)}
        common = sorted((rows[s] for s in top & candidates),
                        key=lambda r: (-r["count"], r["suffix"]))[:SHOWN]
        regional = [r for r in rows.values()
                    if r["dispersion"] <= REGIONAL_RATIO
                    or r["clustered_%"] >= 100 * REGIONAL_CLUSTERED]
        regional.sort(key=lambda r: (r["dispersion"], -r["clustered_%"], -r["count"]))
        # Skip a longer suffix if a shorter one already shows the same regional pattern
        kept: list[dict] = []
        for r in sorted(regional, key=lambda r: len(r["suffix"])):
            if not any(r["suffix"].endswith(k["suffix"])
                       and r["dispersion"] > 0.7 * k["dispersion"] for k in kept):
                kept.append(r)
        return common, [r for r in regional if r in kept][:SHOWN]


def mini_map(group: Group, suffix: str, everything: pd.DataFrame) -> str:
    countries = group.df.country.unique()
    base = everything[everything.country.isin(countries)]
    background = base.iloc[::max(1, len(base) // 6000)]
    hits = group.df[group.df.clean.str.endswith(suffix)]
    fig = plt.figure(figsize=(1.8, 1.8), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.scatter(background.x, background.y, s=0.3, c="#c4c9d0", linewidths=0)
    ax.scatter(hits.x, hits.y, s=3, c="#d6173a", linewidths=0)
    ax.set_aspect("equal", adjustable="datalim")
    ax.axis("off")
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png")
    plt.close(fig)
    return base64.b64encode(buffer.getvalue()).decode()


def table(rows: list[dict], group: Group, everything: pd.DataFrame, cache: dict) -> str:
    if not rows:
        return "<p>Nothing found.</p>"
    out = ["<table><tr><th>Suffix</th><th>Map</th><th>Names</th><th>Share</th>"
           "<th>Dispersion</th><th>In hot spots</th><th>Main region</th><th>Examples</th></tr>"]
    for r in rows:
        key = (group.name, r["suffix"])
        if key not in cache:
            cache[key] = mini_map(group, r["suffix"], everything)
        out.append(
            f"<tr><td><b>-{html.escape(r['suffix'])}</b></td>"
            f"<td><img alt='' src='data:image/png;base64,{cache[key]}'></td>"
            f"<td>{r['count']}</td><td>{r['share_%']} %</td><td>{r['dispersion']}</td>"
            f"<td>{r['clustered_%']} %</td><td>{html.escape(r['region'])}</td>"
            f"<td>{html.escape(r['examples'])}</td></tr>")
    return "".join(out) + "</table>"


def is_marked(value) -> bool:
    return str(value).strip().lower() not in {"", "nan", "0", "no", "n", "false"}


def read_candidates(path: Path) -> pd.DataFrame:
    # sep=None: spreadsheet programs may save with ';' instead of ','
    return pd.read_csv(path, sep=None, engine="python", encoding="utf-8-sig",
                       dtype=str, keep_default_na=False)


def export_keep(csv: Path, target: Path) -> None:
    if not csv.exists():
        raise SystemExit(f"{csv} not found. Run the analysis first.")
    rows = read_candidates(csv)
    marked = rows[rows.keep.map(is_marked)]
    if marked.empty:
        raise SystemExit(f"No row is marked in the column 'keep' of {csv}.")
    suffixes = {}
    if target.exists():
        suffixes = dict(runpy.run_path(str(target))["SUFFIXES"])
        shutil.copy(target, target.with_suffix(".py.bak"))
    before = len(suffixes)
    for suffix in marked.suffix:
        suffixes.setdefault(suffix + "$", "")
    lines = [f"    {key!r}: {value!r},\n" for key, value in suffixes.items()]
    target.write_text("SUFFIXES = {\n" + "".join(lines) + "}\n", encoding="utf-8")
    print(f"{len(suffixes) - before} suffixes added to {target}.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--file", type=Path, default=default_file())
    ap.add_argument("--out-dir", type=Path, default=Path("output"))
    ap.add_argument("--export-keep", action="store_true")
    a = ap.parse_args()
    csv = a.out_dir / "candidates.csv"
    if a.export_keep:
        export_keep(csv, Path("suffixes.py"))
        return

    df = prepare(a.file)
    order = ["DE", "AT", "CH German", "CH French", "CH Italian", "CH Romansh", "CH other"]
    groups = [Group(g, df[df.group == g]) for g in order if (df.group == g).sum() >= 20]
    if df.country.nunique() > 1:
        groups.append(Group(ALL, df))

    sections, links, records, cache = [], [], {}, {}
    for i, group in enumerate(groups):
        print(f"{group.name}: {len(group.df)} names ...")
        common, regional = group.analyse()
        for kind, rows in (("common", common), ("regional", regional)):
            for r in rows:
                key = (r["group"], r["suffix"])
                if key in records:
                    records[key]["kind"] = "common and regional"
                else:
                    records[key] = {"keep": "", "kind": kind, **r}
        links.append(f"<a href='#g{i}'>{html.escape(group.name)}</a>")
        sections.append(
            f"<h2 id='g{i}'>{html.escape(group.name)} ({len(group.df)} names)</h2>"
            f"<h3>Regional suffixes</h3>{table(regional, group, df, cache)}"
            f"<h3>Common suffixes</h3>{table(common, group, df, cache)}")

    a.out_dir.mkdir(parents=True, exist_ok=True)
    result = pd.DataFrame(records.values())
    if csv.exists():  # keep the marks of an earlier run
        old = read_candidates(csv)
        marks = {(r.group, r.suffix): r.keep for r in old.itertuples() if is_marked(r.keep)}
        result["keep"] = [marks.get((r.group, r.suffix), "") for r in result.itertuples()]
        lost = set(marks) - set(zip(result.group, result.suffix))
        if lost:
            result = pd.concat([result, old[[(r.group, r.suffix) in lost
                                             for r in old.itertuples()]]])
    result.to_csv(csv, index=False, encoding="utf-8-sig")

    report = a.out_dir / "suffix_report.html"
    report.write_text(
        "<!doctype html><meta charset='utf-8'><title>Place-name suffixes</title><style>"
        "body{font:14px sans-serif;margin:24px}table{border-collapse:collapse}"
        "td,th{border-bottom:1px solid #ddd;padding:4px 10px;text-align:left}"
        "img{width:130px;height:130px}nav a{margin-right:14px}</style>"
        "<h1>Place-name suffixes</h1><p>Dispersion: median distance between the matches, "
        "divided by that of random places (1 = spread like all places, small = regional). "
        f"In hot spots: share of the matches inside {HEX_KM} km hexagons with at least "
        f"{HOT_LIFT} times the average share.</p><nav>" + "".join(links) + "</nav>"
        + "".join(sections), encoding="utf-8")
    print(f"Report: {report}\nSelection table: {csv}")


if __name__ == "__main__":
    main()