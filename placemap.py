#!/usr/bin/env python3
"""Map all German places whose name matches a regex, with counts per state and district.

  python placemap.py 'berg$'
  python placemap.py '(ing|ham)$' --top 30
  python placemap.py -i 'berg' --csv
  python placemap.py -- '-berg$'      # use -- if the regex starts with a dash
"""
from __future__ import annotations

import argparse
import html
import re
from pathlib import Path

import folium
import pandas as pd

TILES = ("https://sgx.geodatenzentrum.de/wmts_topplus_open/tile/1.0.0/web_grau/"
         "default/WEBMERCATOR/{z}/{y}/{x}.png")
ATTRIBUTION = ("&copy; BKG (dl-de/by-2-0), <a href='https://sgx.geodatenzentrum.de/"
               "web_public/gdz/datenquellen/Datenquellen_TopPlusOpen.html'>data sources</a>")


def load(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise SystemExit(f"{path} not found. Run 'python orte.py build' first.")
    df = pd.read_parquet(path)
    return df[~df.is_virtual].reset_index(drop=True)


def match(df: pd.DataFrame, pattern: str, ignore_case: bool) -> pd.Series:
    """True for places whose name (or second name) contains the pattern."""
    try:
        regex = re.compile(pattern, re.IGNORECASE if ignore_case else 0)
    except re.error as exc:
        raise SystemExit(f"Invalid regex {pattern!r}: {exc}")
    return df["name"].map(lambda name: bool(regex.search(name)))


def stats(df: pd.DataFrame, mask: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Matches, all places and share per Bundesland and per Landkreis."""
    data = df.assign(match=mask, lk_key=df.ags.str[:5])

    def summarise(keys: list[str]) -> pd.DataFrame:
        t = data.groupby(keys)["match"].agg(matches="sum", places="size").reset_index()
        t = t[t.matches > 0]
        t["share_%"] = (100 * t.matches / t.places).round(1)
        return t

    states = summarise(["state"])
    # Group by key, not by name: city and Landkreis München share the same name
    districts = summarise(["lk_key", "district", "state"])
    city = districts.lk_key.isin(data.lk_key[data.ags.str.endswith("000")])
    districts.loc[city, "district"] += " (kreisfrei)"
    kfz = data.groupby("lk_key").kfz_code.agg(lambda s: s.mode().iat[0])
    districts.insert(2, "kfz", districts.lk_key.map(kfz))

    order = dict(by=["matches", "share_%"], ascending=False)
    return (states.sort_values(**order),
            districts.sort_values(**order).drop(columns="lk_key"))


def make_map(hits: pd.DataFrame, out: Path) -> None:
    fields = ["name", "municipality", "district", "state", "kfz_code"]
    labels = ["Name", "Municipality", "Landkreis", "Bundesland", "Plate"]
    features = [{
        "type": "Feature",
        "geometry": {"type": "Point", "coordinates": [float(r.longitude), float(r.latitude)]},
        "properties": {f: html.escape(str(getattr(r, f))) for f in fields},
    } for r in hits.itertuples()]

    # Official BKG background map: no API key, works when opened from disk
    m = folium.Map(location=[51.2, 10.4], zoom_start=6, tiles=TILES,
                   attr=ATTRIBUTION, max_zoom=18, prefer_canvas=True)
    folium.GeoJson(
        {"type": "FeatureCollection", "features": features},
        marker=folium.CircleMarker(radius=4, weight=1, color="#c0392b",
                                   fill=True, fill_opacity=0.7),
        tooltip=folium.GeoJsonTooltip(fields=["name", "kfz_code"], aliases=["Name", "Plate"]),
        popup=folium.GeoJsonPopup(fields=fields, aliases=labels),
    ).add_to(m)
    m.fit_bounds([[float(hits.latitude.min()), float(hits.longitude.min())],
                  [float(hits.latitude.max()), float(hits.longitude.max())]])
    out.parent.mkdir(parents=True, exist_ok=True)
    m.save(str(out))


def file_stem(pattern: str) -> str:
    return re.sub(r"[^\w]+", "_", pattern).strip("_") or "regex"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("regex", help="regular expression, in single quotes")
    ap.add_argument("-i", "--ignore-case", action="store_true")
    ap.add_argument("--file", type=Path, default=Path("output/places.parquet"))
    ap.add_argument("--out", type=Path, help="HTML file (default: output/map_<regex>.html)")
    ap.add_argument("--top", type=int, default=20,
                    help="number of Landkreise to print, 0 = all")
    ap.add_argument("--csv", action="store_true", help="also save matches and stats as CSV")
    a = ap.parse_args(argv)

    df = load(a.file)
    mask = match(df, a.regex, a.ignore_case)
    hits = df[mask]
    if hits.empty:
        raise SystemExit(f"No place name matches {a.regex!r}.")

    states, districts = stats(df, mask)
    print(f"\n{len(hits)} of {len(df)} places match {a.regex!r} "
          f"({100 * len(hits) / len(df):.1f} %)")
    print("\nPer Bundesland")
    print(states.to_string(index=False))
    shown = districts if a.top <= 0 else districts.head(a.top)
    print(f"\nPer Landkreis ({len(shown)} of {len(districts)} with matches)")
    print(shown.to_string(index=False))

    out = a.out or a.file.parent / f"map_{file_stem(a.regex)}.html"
    make_map(hits, out)
    print(f"\nMap saved to {out}")

    if a.csv:
        base = out.with_suffix("")
        hits.to_csv(f"{base}_places.csv", index=False)
        states.to_csv(f"{base}_states.csv", index=False)
        districts.to_csv(f"{base}_districts.csv", index=False)  # always all rows
        print(f"CSV files saved as {base}_*.csv")


if __name__ == "__main__":
    main()