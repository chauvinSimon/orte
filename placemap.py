#!/usr/bin/env python3
"""Map all German places whose name matches a regex, with counts per state and district.

  python placemap.py 'berg$'
  python placemap.py '(ing|ham)$' --top 30
  python placemap.py -i 'berg' --csv
  python placemap.py -- '-berg$'      # use -- if the regex starts with a dash
  python placemap.py 'ingen$' --hex-km 10

Map layers (switch them at the top right):
  Share    hexagons coloured by the percentage of local places that match
  Heatmap  where matching places are concentrated (absolute numbers)
  Points   every matching place with details
"""
from __future__ import annotations

import argparse
import html
import re
from pathlib import Path

import folium
import numpy as np
import pandas as pd
from branca.colormap import LinearColormap
from folium.plugins import HeatMap
from pyproj import Transformer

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


def hex_bins(df: pd.DataFrame, mask: pd.Series, width_km: float) -> pd.DataFrame:
    """Count all and matching places per hexagon (equal size on the ground)."""
    x, y = Transformer.from_crs("EPSG:4326", "EPSG:25832", always_xy=True).transform(
        df.longitude.to_numpy(float), df.latitude.to_numpy(float))
    radius = width_km * 1000 / np.sqrt(3)  # centre to corner
    # Axial hexagon coordinates, rounded through cube coordinates
    q = (np.sqrt(3) / 3 * x - y / 3) / radius
    r = (2 / 3 * y) / radius
    s = -q - r
    rq, rr, rs = np.round(q), np.round(r), np.round(s)
    dq, dr, ds = np.abs(rq - q), np.abs(rr - r), np.abs(rs - s)
    fix_q = (dq > dr) & (dq > ds)
    fix_r = ~fix_q & (dr > ds)
    rq = np.where(fix_q, -rr - rs, rq)
    rr = np.where(fix_r, -rq - rs, rr)
    cells = pd.DataFrame({"q": rq.astype(int), "r": rr.astype(int),
                          "match": mask.to_numpy(bool)})
    t = cells.groupby(["q", "r"])["match"].agg(matches="sum", places="size").reset_index()
    t["share"] = 100 * t.matches / t.places
    t["x"] = radius * np.sqrt(3) * (t.q + t.r / 2)
    t["y"] = radius * 1.5 * t.r
    t["radius"] = radius
    return t


def add_share_layer(m: folium.Map, df: pd.DataFrame, mask: pd.Series,
                    width_km: float, min_places: int) -> bool:
    """Return False if there is nothing to show."""
    t = hex_bins(df, mask, width_km)
    t = t[(t.matches > 0) & (t.places >= min_places)]
    if t.empty:
        print("No hexagon is large enough for the share layer. "
              "Try a larger --hex-km or a smaller --min-places.")
        return False
    # Cap the scale at the 95th percentile so that outliers do not wash out the rest
    top = max(float(t.share.quantile(0.95)), 1.0)
    colours = LinearColormap(["#ffffb2", "#fecc5c", "#fd8d3c", "#f03b20", "#800026"],
                             vmin=0, vmax=top)
    colours.caption = "Matching places (%)"
    angles = np.radians(np.arange(30, 390, 60))
    to_geo = Transformer.from_crs("EPSG:25832", "EPSG:4326", always_xy=True)
    features = []
    for c in t.itertuples():
        lon, lat = to_geo.transform(c.x + c.radius * np.cos(angles),
                                    c.y + c.radius * np.sin(angles))
        ring = [[round(float(a), 5), round(float(b), 5)] for a, b in zip(lon, lat)]
        features.append({
            "type": "Feature",
            "geometry": {"type": "Polygon", "coordinates": [ring + ring[:1]]},
            "properties": {"colour": colours(min(c.share, top)),
                           "label": f"{c.matches} of {c.places} places ({c.share:.1f} %)"},
        })
    group = folium.FeatureGroup(name="Share per hexagon").add_to(m)
    folium.GeoJson(
        {"type": "FeatureCollection", "features": features},
        style_function=lambda f: {"fillColor": f["properties"]["colour"], "color": "#666",
                                  "weight": 0.3, "fillOpacity": 0.75},
        tooltip=folium.GeoJsonTooltip(fields=["label"], aliases=[""], labels=False),
    ).add_to(group)
    colours.add_to(m)
    return True


def make_map(hits: pd.DataFrame, out: Path, df: pd.DataFrame | None = None,
             hex_km: float = 20, min_places: int = 5) -> None:
    """Save the map. Pass all places as df to get the share layer too."""
    fields = ["name", "municipality", "district", "state", "kfz_code"]
    labels = ["Name", "Municipality", "Landkreis", "Bundesland", "Plate"]
    features = [{
        "type": "Feature",
        "geometry": {"type": "Point", "coordinates": [float(r.longitude), float(r.latitude)]},
        "properties": {f: html.escape(str(getattr(r, f))) for f in fields},
    } for r in hits.itertuples()]

    # Official BKG background map: no API key, works when opened from disk
    m = folium.Map(location=[51.2, 10.4], zoom_start=6, tiles=None, prefer_canvas=True)
    folium.TileLayer(TILES, attr=ATTRIBUTION, max_zoom=18, control=False).add_to(m)
    has_share = False
    if df is not None:
        # Same index selects the matches within all places
        mask = pd.Series(df.index.isin(hits.index), index=df.index)
        has_share = add_share_layer(m, df, mask, hex_km, min_places)

    heat = folium.FeatureGroup(name="Heatmap of matches", show=not has_share).add_to(m)
    # Scale the weights so that dense areas turn red in the country-wide view
    busy = hex_bins(hits, pd.Series(True, index=hits.index), 25).matches.quantile(0.95)
    weighted = hits[["latitude", "longitude"]].astype(float).assign(
        weight=min(1.0, 1.0 / float(busy)))
    HeatMap(weighted.values.tolist(), radius=14, blur=16, min_opacity=0.25,
            max_zoom=6).add_to(heat)

    points = folium.FeatureGroup(name="Points", show=False).add_to(m)
    folium.GeoJson(
        {"type": "FeatureCollection", "features": features},
        marker=folium.CircleMarker(radius=4, weight=1, color="#c0392b",
                                   fill=True, fill_opacity=0.7),
        tooltip=folium.GeoJsonTooltip(fields=["name", "kfz_code"], aliases=["Name", "Plate"]),
        popup=folium.GeoJsonPopup(fields=fields, aliases=labels),
    ).add_to(points)
    folium.LayerControl(collapsed=False).add_to(m)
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
    ap.add_argument("--hex-km", type=float, default=20, help="hexagon width in km")
    ap.add_argument("--min-places", type=int, default=5,
                    help="hide hexagons with fewer places in total")
    ap.add_argument("--csv", action="store_true", help="also save matches and stats as CSV")
    a = ap.parse_args(argv)
    if a.hex_km <= 0:
        ap.error("--hex-km must be positive")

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
    make_map(hits, out, df, a.hex_km, a.min_places)
    print(f"\nMap saved to {out}")

    if a.csv:
        base = out.with_suffix("")
        hits.to_csv(f"{base}_places.csv", index=False)
        states.to_csv(f"{base}_states.csv", index=False)
        districts.to_csv(f"{base}_districts.csv", index=False)  # always all rows
        print(f"CSV files saved as {base}_*.csv")


if __name__ == "__main__":
    main()