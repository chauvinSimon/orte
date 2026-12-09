# /// script
# requires-python = ">=3.11"
# dependencies = ["geopandas", "pandas", "pyogrio", "pyarrow"]
# ///
"""Merge the German places (output/places.parquet) with Swiss and Austrian ones."""

from pathlib import Path

import geopandas as gpd
import pandas as pd

DATA = Path("data")
GERMANY = Path("output/places.parquet")  # written by 'orte.py build'
OUTPUT = Path("output/places_dach.parquet")
AT_TYPES = {"Stadt", "Markt", "Dorf", "Stadtteil"}  # no single houses, no abandoned places

COLUMNS = [
    "id", "country", "name", "type", "ags", "municipality", "district", "state", "kfz_code",
    "latitude", "longitude", "population_class", "language", "is_virtual", "source",
]
# Plate codes of the cantons, in the official order of the canton numbers 1 to 26
CANTONS = ("ZH BE LU UR SZ OW NW GL ZG FR SO BS BL SH AR AI SG GR AG TG TI VD VS NE GE JU").split()
LANGUAGES = {
    "German": ("deutsch",),
    "French": ("franz", "franco"),
    "Italian": ("italien",),
    "Romansh": ("romanisch", "rumantsch", "sursilv", "sutsilv", "surmiran", "puter", "vallader"),
}


def find(*folders: str, pattern: str) -> Path:
    """Look in the new folder names first, then in those of the first download script."""
    for folder in folders:
        matches = sorted((DATA / folder).rglob(pattern))
        if matches:
            return matches[-1]
    raise FileNotFoundError(f"{pattern} not found in data/. Run download.py first.")


def language(code: str) -> str:
    text = str(code).lower()
    found = [name for name, keys in LANGUAGES.items() if any(k in text for k in keys)]
    return found[0] if len(found) == 1 else "other"


def join(points: gpd.GeoDataFrame, areas: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Add to each point the columns of the polygon that contains it."""
    joined = gpd.sjoin(points, areas.to_crs(points.crs), how="left", predicate="within")
    joined = joined[~joined.index.duplicated()]
    return joined.drop(columns="index_right")


def finish(places: gpd.GeoDataFrame, country: str) -> pd.DataFrame:
    wgs84 = places.geometry.to_crs(4326)
    table = pd.DataFrame(places.drop(columns="geometry"))
    table["latitude"] = wgs84.y
    table["longitude"] = wgs84.x
    table["country"] = country
    table["is_virtual"] = False
    return table.reindex(columns=COLUMNS)


def load_switzerland() -> pd.DataFrame:
    frames = []
    for part in ("PKT", "PLY"):
        path = find("ch_names", "ch_noms", pattern=f"swissNAMES3D_{part}.csv")
        with path.open(encoding="utf-8-sig") as handle:
            separator = ";" if ";" in handle.readline() else ","
        frame = pd.read_csv(path, sep=separator, encoding="utf-8-sig", low_memory=False)
        frames.append(frame[frame["OBJEKTKLASSE_TLM"] == "TLM_SIEDLUNGSNAME"])
    names = pd.concat(frames, ignore_index=True).drop_duplicates(["UUID", "NAME"])
    print("\nSwiss language codes:")
    codes = names["SPRACHCODE"].value_counts()
    for code, count in codes.items():
        print(f"  {code} -> {language(code)}: {count}")
    points = gpd.GeoDataFrame(
        {
            "id": "CH-" + names["UUID"].str.strip("{}") + "-" + names["NAME"],
            "name": names["NAME"],
            "type": names["OBJEKTART"],
            "population_class": names["EINWOHNERKATEGORIE"].replace({"k_W": None, "ub": None}),
            "language": names["SPRACHCODE"].map(language),
            "source": "swissNAMES3D 2026",
        },
        geometry=gpd.points_from_xy(names["E"], names["N"]),
        crs=2056,
    ).reset_index(drop=True)

    gpkg = find("ch_borders", "ch_limites", pattern="*.gpkg")
    cantons = gpd.read_file(gpkg, layer="tlm_kantonsgebiet")
    canton_names = dict(zip(cantons["kantonsnummer"], cantons["name"]))
    towns = gpd.read_file(gpkg, layer="tlm_hoheitsgebiet")
    towns = towns[(towns["icc"] == "CH") & towns["kantonsnummer"].notna()].copy()
    towns["state"] = towns["kantonsnummer"].map(canton_names)
    towns["district"] = towns["state"]
    towns["municipality"] = towns["name"]
    towns["kfz_code"] = towns["kantonsnummer"].map(lambda n: CANTONS[int(n) - 1])
    towns["ags"] = towns["bfs_nummer"].astype("Int64").astype(str)
    columns = ["municipality", "ags", "district", "state", "kfz_code", "geometry"]
    places = join(points, towns[columns])
    return finish(places[places["state"].notna()], "CH")  # drops Liechtenstein


def load_austria() -> pd.DataFrame:
    names = gpd.read_file(find("at_names", "at_noms", pattern="*.gpkg"),
                          layer="NAM_7100_SIEDLUNG_P")
    names = names[names["F_NAME"].isin(AT_TYPES)].reset_index(drop=True)
    places = gpd.GeoDataFrame(
        {
            "id": "AT-" + names["GLOBALID"].str.strip("{}"),
            "name": names["NAME"],
            "type": names["F_NAME"],
            "population_class": names["EINWOHNER_KLASSE"].replace({"Keine Erfassung": None}),
            "source": "BEV DLM Namen 2026-03-23",
        },
        geometry=names.geometry,
        crs=names.crs,
    )
    units = gpd.read_file(find("at_borders", "at_limites", pattern="*.gpkg"),
                          layer="AU_flat_view")
    for level, column in (("2ndOrder", "state"), ("3rdOrder", "district"),
                          ("4thOrder", "municipality")):
        areas = units[units["nationalLevel"] == level].drop_duplicates("inspireId")
        wanted = areas[["text", "geometry"]].rename(columns={"text": column})
        if level == "4thOrder":
            wanted["ags"] = areas["nationalCode"]
        places = join(places, wanted)
    return finish(places, "AT")


def main() -> None:
    if not GERMANY.exists():
        raise SystemExit(f"{GERMANY} not found. Run 'orte.py build' first.")
    germany = pd.read_parquet(GERMANY).assign(country="DE")
    missing = {"name", "latitude", "longitude", "is_virtual", "district", "state"} - set(germany)
    if missing:
        raise SystemExit(f"Missing columns in {GERMANY}: {sorted(missing)}")

    result = pd.concat([germany, load_switzerland(), load_austria()], ignore_index=True)
    result["is_virtual"] = result["is_virtual"].fillna(False).astype(bool)
    for column in [c for c in result.columns if result[c].dtype == object]:
        result[column] = result[column].astype("string")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    result.to_parquet(OUTPUT, index=False)
    result.to_csv(OUTPUT.with_suffix(".csv"), index=False, encoding="utf-8-sig")
    print("\nPlaces per country:")
    print(result["country"].value_counts().to_string())


if __name__ == "__main__":
    main()