#!/usr/bin/env python3
"""German places with Landkreis and number plate code, from two official BKG files.

  python orte.py build                      # download, join, write CSV + Parquet
  python orte.py check Heimstetten Gronsdorf
  python orte.py nearest 48.14 11.58 -k 5

Data: (c) BKG, licence dl-de/by-2-0 (https://www.govdata.de/dl-de/by-2-0).
KFZ250 data source also: Kraftfahrt-Bundesamt.
"""
from __future__ import annotations

import argparse
import io
import re
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from pyproj import Transformer
from scipy.spatial import cKDTree

BASE = "https://daten.gdz.bkg.bund.de/produkte/sonstige/"
URLS = {"gn250": BASE + "gn250/aktuell/gn250.utm32s.csv.zip",
        "kfz250": BASE + "kfz250/aktuell/kfz250.utm32s.csv.zip"}
EXAMPLES = ["München", "Garching", "Zepernick", "Zeppernick", "Heimstetten",
            "Martinsried", "Gronsdorf", "Salmdorf"]
CACHE, OUT = Path("cache"), Path("output")
CSV_OUT = OUT / "places.csv"
TEXT_COLUMNS = ["place_id", "ags", "ars"]  # keep leading zeros


def download(name: str) -> Path:
    target = CACHE / f"{name}.zip"
    if target.exists():
        print(f"Using existing {target}")
        return target
    CACHE.mkdir(parents=True, exist_ok=True)
    part = target.with_suffix(".part")
    print(f"Downloading {URLS[name]}")
    with requests.get(URLS[name], stream=True, timeout=120) as r:
        r.raise_for_status()
        with open(part, "wb") as fh:
            for chunk in r.iter_content(1 << 20):
                fh.write(chunk)
    if not zipfile.is_zipfile(part):
        raise SystemExit(f"{URLS[name]} did not return a ZIP file.")
    part.rename(target)
    return target


def read_table(path: Path, required: set[str]) -> pd.DataFrame:
    """Return the CSV (plain or inside a ZIP) that has all required columns."""
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as z:
            blobs = [(n, z.read(n)) for n in z.namelist() if n.lower().endswith(".csv")]
    else:
        blobs = [(path.name, path.read_bytes())]
    seen = []
    for name, blob in blobs:
        text = blob.decode("utf-8-sig", errors="replace")
        header = text.split("\n", 1)[0]
        sep = max(";,\t", key=header.count)
        columns = [c.strip().strip('"').lower() for c in header.split(sep)]
        seen.append(f"{name}: {columns}")
        if required <= set(columns):
            df = pd.read_csv(io.StringIO(text), sep=sep, dtype=str, keep_default_na=False)
            df.columns = [c.strip().lower() for c in df.columns]
            return df
    raise SystemExit(f"No CSV in {path} has the columns {sorted(required)}.\n"
                     "Found:\n" + "\n".join(seen))


def read_plates(path: Path) -> tuple[dict, dict]:
    """Plate codes per district and per municipality. The main code comes first."""
    districts: dict[str, list[str]] = {}
    municipalities: dict[str, list[str]] = {}
    for row in read_table(path, {"ars", "kfz"}).to_dict("records"):
        ars, codes = row["ars"].strip(), row["kfz"].split()
        if not ars.isdigit() or not codes:
            continue
        ars = ars.zfill(5 if len(ars) <= 5 else 12)
        if "gemeinde" in row.get("oba", "").lower() and len(ars) == 12:
            target, key = municipalities, ars[:5] + ars[9:]  # ARS -> AGS
        else:
            target, key = districts, ars[:5]
        known = target.setdefault(key, [])
        known.extend(c for c in codes if c not in known)
    if not districts:
        raise SystemExit("No district plate codes found in KFZ250.")
    return districts, municipalities


def number(column: pd.Series) -> pd.Series:
    """Parse numbers written with either a decimal point or a decimal comma."""
    s = column.str.strip()
    comma = s.str.contains(",", regex=False)
    s = s.where(~comma, s.str.replace(".", "", regex=False).str.replace(",", ".", regex=False))
    return pd.to_numeric(s, errors="coerce")


def build(gn_path: Path, kfz_path: Path) -> pd.DataFrame:
    needed = {"nnid", "oba", "name", "ags", "ars", "gemeinde", "kreis",
              "bundesland", "hoch", "rechts"}
    raw = read_table(gn_path, needed)
    for optional in ["oba_wert", "name2", "zusatz", "gemteil", "virtuell", "ewz_ger"]:
        if optional not in raw.columns:
            raw[optional] = ""
    df = raw[raw.oba.str.contains("Ortslage", case=False)].copy()
    if df.empty:
        raise SystemExit(f"No settlements found. Object types: {sorted(raw.oba.unique())}")
    df = df[df.ags.str.strip().str.isdigit()].drop_duplicates("nnid")

    df["easting"], df["northing"] = number(df.rechts), number(df.hoch)
    bad = df.easting.isna() | df.northing.isna()
    if bad.any():
        print(f"Warning: {bad.sum()} rows without coordinates skipped.")
        df = df[~bad]
    lon, lat = Transformer.from_crs("EPSG:25832", "EPSG:4326", always_xy=True).transform(
        df.easting.to_numpy(), df.northing.to_numpy())
    if not (((lat > 47) & (lat < 56) & (lon > 5) & (lon < 16)).mean() > 0.99):
        raise SystemExit("Coordinates fall outside Germany. Use the UTM32 (utm32s) file.")

    ags = df.ags.str.strip().str.zfill(8)
    districts, municipalities = read_plates(kfz_path)
    codes = [municipalities.get(a) or districts.get(a[:5]) or [] for a in ags]
    district = df.kreis.str.strip()
    district_free = (district == "") & ags.str.endswith("000")
    district = district.where(~district_free, df.gemeinde)

    out = pd.DataFrame({
        "place_id": "gn250:" + df.nnid,
        "name": df["name"], "name2": df.name2, "name_addition": df.zusatz,
        "kind": df.oba_wert,
        "is_municipal_part": df.gemteil.str.strip().str.lower() == "ja",
        "is_virtual": df.virtuell.str.strip().str.lower() == "ja",
        "ags": ags, "ars": df.ars.str.strip().str.zfill(12),
        "municipality": df.gemeinde, "district": district, "state": df.bundesland,
        "kfz_code": [c[0] if c else "" for c in codes],
        "kfz_codes": [" ".join(c) for c in codes],
        "latitude": np.round(lat, 6), "longitude": np.round(lon, 6),
        "population_calculated": number(df.ewz_ger).round().astype("Int64"),
    }).sort_values(["state", "district", "municipality", "name"], ignore_index=True)

    missing = (out.kfz_code == "").sum()
    if missing:
        print(f"Warning: {missing} places have no plate code.")
    OUT.mkdir(parents=True, exist_ok=True)
    out.to_csv(CSV_OUT, index=False, encoding="utf-8")
    out.to_parquet(OUT / "places.parquet", index=False)
    print(f"Wrote {len(out)} places to {CSV_OUT} and places.parquet")
    return out


def load() -> pd.DataFrame:
    if not CSV_OUT.exists():
        raise SystemExit("Run 'python orte.py build' first.")
    return pd.read_csv(CSV_OUT, dtype={c: str for c in TEXT_COLUMNS},
                       keep_default_na=False, na_values={"population_calculated": [""]})


def find(df: pd.DataFrame, query: str) -> pd.DataFrame:
    """Exact name, or name followed by an addition such as 'b.München'."""
    pattern = rf"{re.escape(query)}(?:$|[ ,(/])"
    hit = df["name"].str.match(pattern, case=False) | df.name2.str.match(pattern, case=False)
    return df[hit]


def check(df: pd.DataFrame, names: list[str]) -> list[str]:
    missing = []
    for name in names:
        hits = find(df, name)
        if hits.empty:
            missing.append(name)
            print(f"MISSING  {name}")
        for r in hits.itertuples():
            print(f"found    {r.name} | {r.municipality} | {r.district} | {r.kfz_code} "
                  f"| {r.latitude}, {r.longitude}")
    print(f"\n{len(names) - len(missing)} of {len(names)} names found.")
    return missing


def nearest(df: pd.DataFrame, lat: float, lon: float, k: int) -> pd.DataFrame:
    """Closest places by great-circle distance (straight line)."""
    def xyz(la, lo):
        la, lo = np.radians(np.atleast_1d(la)), np.radians(np.atleast_1d(lo))
        return np.c_[np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)]

    df = df[~df.is_virtual.astype(bool)]
    if df.empty:
        raise SystemExit("No places match.")
    k = min(k, len(df))
    chord, idx = cKDTree(xyz(df.latitude, df.longitude)).query(xyz(lat, lon)[0], k=k)
    dist = 2 * 6371.0088 * np.arcsin(np.clip(np.atleast_1d(chord) / 2, 0, 1))
    return df.iloc[np.atleast_1d(idx)].assign(distance_km=dist.round(2))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build", help="create the places file")
    b.add_argument("--gn250-file", type=Path, help="use a manually downloaded file")
    b.add_argument("--kfz-file", type=Path, help="use a manually downloaded file")
    c = sub.add_parser("check", help="look up place names")
    c.add_argument("names", nargs="*", default=EXAMPLES)
    n = sub.add_parser("nearest", help="closest places to a GPS position")
    n.add_argument("lat", type=float)
    n.add_argument("lon", type=float)
    n.add_argument("-k", type=int, default=5)
    n.add_argument("--kfz", help="only areas with this plate code, e.g. EBE")
    a = ap.parse_args(argv)

    if a.command == "build":
        out = build(a.gn250_file or download("gn250"), a.kfz_file or download("kfz250"))
        print("\nChecking the example places:")
        check(out, EXAMPLES)
    elif a.command == "check":
        check(load(), a.names or EXAMPLES)
    else:
        df = load()
        if a.kfz:
            df = df[[a.kfz.upper() in codes.split() for codes in df.kfz_codes]]
        hits = nearest(df, a.lat, a.lon, a.k)
        print(hits[["distance_km", "name", "municipality", "district", "kfz_code"]]
              .to_string(index=False))


if __name__ == "__main__":
    sys.exit(main())
