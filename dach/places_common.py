"""Shared loading and grouping logic for placemap.py and placeanim.py."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

COUNTRIES = ("DE", "AT", "CH")
GROUP_COLOURS = {
    "DE": "#f58231", "AT": "#e6194b", "CH": "#3cb44b",
    "CH German": "#3cb44b", "CH French": "#4363d8", "CH Italian": "#f032e6",
    "CH Romansh": "#d4a900", "CH other": "#9aa0a6",
}


def default_file() -> Path:
    merged = Path("output/places_dach.parquet")
    return merged if merged.exists() else Path("output/places.parquet")


def parse_countries(value: str) -> list[str]:
    """'ch,at' -> ['CH', 'AT']."""
    codes = [c.strip().upper() for c in value.split(",") if c.strip()]
    unknown = set(codes) - set(COUNTRIES)
    if unknown or not codes:
        raise SystemExit(f"Unknown countries {value!r}, use a list such as DE,AT,CH")
    return codes


def read_places(path: Path, countries: list[str] | None = None) -> pd.DataFrame:
    if not path.exists():
        raise SystemExit(f"{path} not found. Run 'python orte.py build' and merge.py first.")
    df = pd.read_parquet(path)
    if "country" not in df:
        df["country"] = "DE"
    df = df[~df.is_virtual.fillna(False).astype(bool)]
    if countries:
        df = df[df.country.isin(countries)]
    if df.empty:
        raise SystemExit("No places for the selected countries.")
    df = df.reset_index(drop=True)
    for column in ("ags", "municipality", "district", "state", "kfz_code", "language"):
        values = df[column] if column in df else pd.Series("", index=df.index)
        df[column] = values.astype("string").fillna("").astype(object)
    return df


def group_of(df: pd.DataFrame, by: str) -> pd.Series:
    """Colour group of each place: its country, with Switzerland split by language."""
    group = df.country.astype(object).copy()
    if by == "language":
        swiss = df.country == "CH"
        group[swiss] = "CH " + df.language[swiss].replace("", "other")
    return group