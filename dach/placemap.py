#!/usr/bin/env python3
"""Map all German, Austrian and Swiss places whose name matches one or more regexes.

  python placemap.py 'berg$'
  python placemap.py 'berg$' 'ham$' 'ing$' 'dorf$'     # one colour per regex
  python placemap.py -i 'berg' --csv
  python placemap.py -- '-berg$'      # use -- if the regex starts with a dash
  python placemap.py 'ingen$' --share --hex-km 10      # add the hexagon share layer
  python placemap.py 'wil$' --by country               # colour and toggle by country
  python placemap.py 'ach$' --by language              # also split Switzerland by language
  python placemap.py 'ikon$' --countries CH,AT         # only some countries

Map layers (switch them at the top right, one entry per regex with a coloured dot):
  Regex    transparent density overlay plus every matching place with details
           (shown by default)
  Share    hexagons coloured by the percentage of local places that match
           (only with --share, hidden until you tick it)
"""
from __future__ import annotations

import argparse
import html
import json
import re
from pathlib import Path

import folium
import numpy as np
import pandas as pd
from branca.colormap import LinearColormap
from folium.plugins import HeatMap
from pyproj import Transformer

from places_common import (GROUP_COLOURS, default_file, group_of, parse_countries,
                           read_places)

TILES = ("https://sgx.geodatenzentrum.de/wmts_topplus_open/tile/1.0.0/web_grau/"
         "default/WEBMERCATOR/{z}/{y}/{x}.png")
ATTRIBUTION = ("&copy; BKG (dl-de/by-2-0), swisstopo, BEV (CC BY 4.0), <a href='https://sgx.geodatenzentrum.de/"
               "web_public/gdz/datenquellen/Datenquellen_TopPlusOpen.html'>data sources</a>")
PALETTE = ["#e6194b", "#4363d8", "#3cb44b", "#f58231", "#911eb4",
           "#008080", "#f032e6", "#9a6324", "#808000", "#000075"]


def rgba(colour: str, alpha: float) -> str:
    r, g, b = (int(colour[i:i + 2], 16) for i in (1, 3, 5))
    return f"rgba({r},{g},{b},{alpha})"


def display_label(pattern: str) -> str:
    """'witz$' -> '-witz', '^Bad' -> 'Bad-', anything else stays as typed."""
    if pattern.startswith("^") and not pattern.endswith("$"):
        return pattern[1:] + "-"
    if pattern.endswith("$") and not pattern.startswith("^"):
        return "-" + pattern[:-1]
    return pattern


def layer_name(label: str, colour: str, count: int | None = None, suffix: str = "") -> str:
    """Layer control entry with a coloured dot (Leaflet renders the name as HTML)."""
    dot = (f"<span style='display:inline-block;width:10px;height:10px;border-radius:50%;"
           f"background:{colour};margin:0 4px 0 2px'></span>")
    extra = f" ({count})" if count is not None else ""
    return f"{dot}{html.escape(label)}{extra}{suffix}"


def match(df: pd.DataFrame, pattern: str, ignore_case: bool) -> pd.Series:
    """True for places whose name (or second name) contains the pattern."""
    try:
        regex = re.compile(pattern, re.IGNORECASE if ignore_case else 0)
    except re.error as exc:
        raise SystemExit(f"Invalid regex {pattern!r}: {exc}")
    return df["name"].map(lambda name: bool(regex.search(name)))


def stats(df: pd.DataFrame, mask: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Matches, all places and share per state (or canton) and per district."""
    german = df.country == "DE"
    # German districts are identified by the AGS prefix, the others by their name
    key = df.ags.str[:5].where(german, df.country + ":" + df.district)
    data = df.assign(match=mask, lk_key=key)

    def summarise(keys: list[str]) -> pd.DataFrame:
        t = data.groupby(keys)["match"].agg(matches="sum", places="size").reset_index()
        t = t[t.matches > 0]
        t["share_%"] = (100 * t.matches / t.places).round(1)
        return t

    states = summarise(["country", "state"])
    # Group by key, not by name: city and Landkreis München share the same name
    districts = summarise(["lk_key", "district", "country", "state"])
    city = districts.lk_key.isin(data.lk_key[german & data.ags.str.endswith("000")])
    districts.loc[city, "district"] += " (kreisfrei)"
    kfz = data.groupby("lk_key").kfz_code.agg(lambda s: s.mode().iat[0] if len(s.mode()) else "")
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


def add_share_layer(m: folium.Map, df: pd.DataFrame, mask: pd.Series, label: str,
                    colour: str, width_km: float, min_places: int) -> None:
    """Hexagon layer for one regex (hidden by default)."""
    t = hex_bins(df, mask, width_km)
    t = t[(t.matches > 0) & (t.places >= min_places)]
    if t.empty:
        print(f"No hexagon is large enough for the share layer of {label!r}. "
              "Try a larger --hex-km or a smaller --min-places.")
        return
    # Cap the scale at the 95th percentile so that outliers do not wash out the rest
    top = max(float(t.share.quantile(0.95)), 1.0)
    colours = LinearColormap(["#ffffb2", "#fecc5c", "#fd8d3c", "#f03b20", "#800026"],
                             vmin=0, vmax=top)
    colours.caption = f"{label}: matching places (%)"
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
    group = folium.FeatureGroup(name=layer_name(label, colour, suffix=" (share)"),
                                show=False).add_to(m)
    folium.GeoJson(
        {"type": "FeatureCollection", "features": features},
        style_function=lambda f: {"fillColor": f["properties"]["colour"], "color": "#666",
                                  "weight": 0.3, "fillOpacity": 0.75},
        tooltip=folium.GeoJsonTooltip(fields=["label"], aliases=[""], labels=False),
    ).add_to(group)
    colours.add_to(m)


def add_points(group: folium.FeatureGroup, hits: pd.DataFrame, label: str,
               colour: str) -> None:
    fields = ["name", "country", "language", "municipality", "district", "state", "kfz_code"]
    labels = ["Name", "Country", "Language", "Municipality", "District", "State / canton",
              "Plate"]
    features = [{
        "type": "Feature",
        "geometry": {"type": "Point", "coordinates": [float(r.longitude), float(r.latitude)]},
        "properties": {f: html.escape(str(getattr(r, f))) for f in fields} | {"regex": label},
    } for r in hits.itertuples()]
    folium.GeoJson(
        {"type": "FeatureCollection", "features": features},
        marker=folium.CircleMarker(radius=4, weight=1, color=colour,
                                   fill=True, fill_color=colour, fill_opacity=0.7),
        tooltip=folium.GeoJsonTooltip(fields=["name", "kfz_code"], aliases=["Name", "Plate"]),
        popup=folium.GeoJsonPopup(fields=["regex"] + fields, aliases=["Regex"] + labels),
    ).add_to(group)


def add_density(group: folium.FeatureGroup, hits: pd.DataFrame, colour: str) -> None:
    """Transparent heat overlay that fades from clear to the regex colour."""
    # Scale the weights so that dense areas saturate in the country-wide view
    busy = hex_bins(hits, pd.Series(True, index=hits.index), 25).matches.quantile(0.95)
    weighted = hits[["latitude", "longitude"]].astype(float).assign(
        weight=min(1.0, 1.0 / float(busy)))
    gradient = {0.0: rgba(colour, 0), 0.3: rgba(colour, 0.25),
                0.7: rgba(colour, 0.55), 1.0: rgba(colour, 0.85)}
    HeatMap(weighted.values.tolist(), radius=14, blur=16, min_opacity=0.05,
            max_zoom=6, gradient=gradient).add_to(group)


def add_toggle_button(m: folium.Map, group_names: list[str]) -> None:
    """Button under the layer control: hide all regex layers, or show them all again."""
    script = f"""
window.addEventListener('load', function () {{
  var map = {m.get_name()};
  var names = {json.dumps(group_names)};
  var Toggle = L.Control.extend({{
    onAdd: function () {{
      var b = L.DomUtil.create('button');
      b.textContent = 'Toggle all';
      b.style.cssText = 'padding:4px 10px;cursor:pointer;background:#fff;' +
        'border:2px solid rgba(0,0,0,0.2);border-radius:4px;font:12px sans-serif';
      L.DomEvent.disableClickPropagation(b);
      b.onclick = function () {{
        var groups = names.map(function (n) {{ return window[n]; }});
        var anyOn = groups.some(function (g) {{ return map.hasLayer(g); }});
        groups.forEach(function (g) {{ anyOn ? map.removeLayer(g) : map.addLayer(g); }});
      }};
      return b;
    }}
  }});
  new Toggle({{position: 'topright'}}).addTo(map);
}});
"""
    m.get_root().script.add_child(folium.Element(script))


def make_map(groups: dict[str, pd.DataFrame], out: Path, df: pd.DataFrame | None = None,
             hex_km: float = 20, min_places: int = 5, share: bool = False,
             by: str = "regex") -> None:
    """Save the map. groups maps each regex to its matching places."""
    # Official BKG background map: no API key, works when opened from disk
    m = folium.Map(location=[51.2, 10.4], zoom_start=6, tiles=None, prefer_canvas=True)
    folium.TileLayer(TILES, attr=ATTRIBUTION, max_zoom=18, control=False).add_to(m)

    toggled: list[str] = []  # regex layers only, the hidden share layers are left alone
    # Colours follow the argument order, the layer control lists the largest first
    coloured = [(p, h, PALETTE[i % len(PALETTE)]) for i, (p, h) in enumerate(groups.items())]
    for pattern, hits, colour in sorted(coloured, key=lambda t: len(t[1]), reverse=True):
        label = display_label(pattern)
        if share and df is not None:
            mask = pd.Series(df.index.isin(hits.index), index=df.index)
            add_share_layer(m, df, mask, label, colour, hex_km, min_places)
        # One entry per regex: density and points switch on and off together
        if by == "regex":
            parts = [(label, hits, colour)]
        else:  # one layer per country or Swiss language
            parts = [(f"{label} {name}", part, GROUP_COLOURS.get(name, "#9aa0a6"))
                     for name, part in hits.groupby(group_of(hits, by))]
        for part_label, part, part_colour in parts:
            group = folium.FeatureGroup(
                name=layer_name(part_label, part_colour, len(part))).add_to(m)
            add_density(group, part, part_colour)
            add_points(group, part, part_label, part_colour)
            toggled.append(group.get_name())

    folium.LayerControl(collapsed=False).add_to(m)
    add_toggle_button(m, toggled)
    allhits = pd.concat(groups.values())
    m.fit_bounds([[float(allhits.latitude.min()), float(allhits.longitude.min())],
                  [float(allhits.latitude.max()), float(allhits.longitude.max())]])
    out.parent.mkdir(parents=True, exist_ok=True)
    m.save(str(out))


def file_stem(patterns: list[str]) -> str:
    stem = "__".join(re.sub(r"[^\w]+", "_", p).strip("_") or "regex" for p in patterns)
    return stem[:80]


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("regex", nargs="+", help="one or more regular expressions, in single quotes")
    ap.add_argument("-i", "--ignore-case", action="store_true")
    ap.add_argument("--file", type=Path, default=default_file())
    ap.add_argument("--countries", type=parse_countries, help="for example CH,AT")
    ap.add_argument("--by", choices=["regex", "country", "language"], default="regex",
                    help="what the colours and layers stand for")
    ap.add_argument("--out", type=Path, help="HTML file (default: output/map_<regexes>.html)")
    ap.add_argument("--top", type=int, default=20,
                    help="number of districts to print per regex, 0 = all")
    ap.add_argument("--share", action="store_true",
                    help="also add the hexagon share layer (hidden by default)")
    ap.add_argument("--hex-km", type=float, default=20, help="hexagon width in km")
    ap.add_argument("--min-places", type=int, default=5,
                    help="hide hexagons with fewer places in total")
    ap.add_argument("--csv", action="store_true", help="also save matches and stats as CSV")
    a = ap.parse_args(argv)
    if a.hex_km <= 0:
        ap.error("--hex-km must be positive")
    if len(a.regex) > len(PALETTE):
        print(f"Note: more than {len(PALETTE)} regexes, colours will repeat.")

    df = read_places(a.file, a.countries)
    groups, all_states, all_districts = {}, [], []
    for pattern in a.regex:
        mask = match(df, pattern, a.ignore_case)
        hits = df[mask]
        if hits.empty:
            print(f"\nNo place name matches {pattern!r}, skipped.")
            continue
        groups[pattern] = hits
        for name in hits["name"].tolist():
            print(f"{name:>30}")
        states, districts = stats(df, mask)
        print(f"\n=== {pattern!r}: {len(hits)} of {len(df)} places "
              f"({100 * len(hits) / len(df):.1f} %)")
        print("\nPer country")
        print(hits.country.value_counts().to_string())
        print("\nPer state or canton")
        print(states.to_string(index=False))
        shown = districts if a.top <= 0 else districts.head(a.top)
        print(f"\nPer district ({len(shown)} of {len(districts)} with matches)")
        print(shown.to_string(index=False))
        all_states.append(states.assign(regex=pattern))
        all_districts.append(districts.assign(regex=pattern))
    if not groups:
        raise SystemExit("No place name matches any of the regexes.")

    mode = "" if a.by == "regex" else f"_by_{a.by}"
    out = a.out or a.file.parent / f"map_{file_stem(list(groups))}{mode}.html"
    make_map(groups, out, df, a.hex_km, a.min_places, a.share, a.by)
    print(f"\nMap saved to {out}")

    if a.csv:
        base = out.with_suffix("")
        pd.concat([h.assign(regex=p) for p, h in groups.items()]).to_csv(
            f"{base}_places.csv", index=False)
        pd.concat(all_states).to_csv(f"{base}_states.csv", index=False)
        pd.concat(all_districts).to_csv(f"{base}_districts.csv", index=False)  # all rows
        print(f"CSV files saved as {base}_*.csv")


if __name__ == "__main__":
    main()