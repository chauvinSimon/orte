# /// script
# requires-python = ">=3.11"
# dependencies = ["geopandas", "pandas", "pyogrio", "pyarrow"]
# ///
"""Fusionne les lieux habites de Suisse et d'Autriche (et d'Allemagne si disponible)."""

from pathlib import Path

import geopandas as gpd
import pandas as pd

DATA = Path("data")
GERMANY = Path("places_de.parquet")  # fichier allemand, facultatif
AT_EXCLUDED_TYPES = {"Einzelhäuser"}  # mettre set() pour tout garder

COLUMNS = [
    "id", "country", "name", "type", "ags", "parent_place", "district", "state",
    "latitude", "longitude", "population", "population_year", "population_class",
    "language", "source",
]


def find(folder: str, pattern: str) -> Path:
    matches = sorted((DATA / folder).rglob(pattern))
    if not matches:
        raise FileNotFoundError(f"{pattern} introuvable dans {DATA / folder}")
    return matches[-1]


def join(points: gpd.GeoDataFrame, areas: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Ajoute a chaque point les colonnes du polygone qui le contient."""
    joined = gpd.sjoin(points, areas.to_crs(points.crs), how="left", predicate="within")
    joined = joined[~joined.index.duplicated()]
    return joined.drop(columns="index_right")


def finish(places: gpd.GeoDataFrame, country: str) -> pd.DataFrame:
    wgs84 = places.geometry.to_crs(4326)
    table = pd.DataFrame(places.drop(columns="geometry"))
    table["latitude"] = wgs84.y
    table["longitude"] = wgs84.x
    table["country"] = country
    return table.reindex(columns=COLUMNS)


def load_switzerland() -> pd.DataFrame:
    frames = []
    for pattern in ("swissNAMES3D_PKT.csv", "swissNAMES3D_PLY.csv"):
        path = find("ch_noms", pattern)
        with path.open(encoding="utf-8-sig") as handle:
            separator = ";" if ";" in handle.readline() else ","
        frame = pd.read_csv(path, sep=separator, encoding="utf-8-sig", low_memory=False)
        frames.append(frame[frame["OBJEKTKLASSE_TLM"] == "TLM_SIEDLUNGSNAME"])
    names = pd.concat(frames, ignore_index=True).drop_duplicates(["UUID", "NAME"])
    points = gpd.GeoDataFrame(
        {
            "id": "CH-" + names["UUID"].str.strip("{}") + "-" + names["NAME"],
            "name": names["NAME"],
            "type": names["OBJEKTART"],
            "population_class": names["EINWOHNERKATEGORIE"].replace({"k_W": None, "ub": None}),
            "language": names["SPRACHCODE"],
            "source": "swissNAMES3D 2026",
        },
        geometry=gpd.points_from_xy(names["E"], names["N"]),
        crs=2056,
    ).reset_index(drop=True)

    gpkg = find("ch_limites", "*.gpkg")
    cantons = gpd.read_file(gpkg, layer="tlm_kantonsgebiet")
    canton_names = dict(zip(cantons["kantonsnummer"], cantons["name"]))
    towns = gpd.read_file(gpkg, layer="tlm_hoheitsgebiet")
    towns = towns[(towns["icc"] == "CH") & towns["kantonsnummer"].notna()].copy()
    towns["state"] = towns["kantonsnummer"].map(canton_names)
    towns["district"] = towns["state"]
    towns["parent_place"] = towns["name"]
    towns["ags"] = towns["bfs_nummer"].astype("Int64").astype(str)
    places = join(points, towns[["parent_place", "ags", "district", "state", "geometry"]])
    return finish(places[places["state"].notna()], "CH")  # exclut le Liechtenstein


def load_austria() -> pd.DataFrame:
    names = gpd.read_file(find("at_noms", "*.gpkg"), layer="NAM_7100_SIEDLUNG_P")
    print("\nTypes autrichiens avant filtre :")
    print(names["F_NAME"].value_counts().to_string())
    names = names[~names["F_NAME"].isin(AT_EXCLUDED_TYPES)].reset_index(drop=True)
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

    units = gpd.read_file(find("at_limites", "*.gpkg"), layer="AU_flat_view")
    for level, column in (("2ndOrder", "state"), ("3rdOrder", "district"), ("4thOrder", "parent_place")):
        areas = units[units["nationalLevel"] == level].drop_duplicates("inspireId")
        if areas.empty:
            raise ValueError(f"Aucune limite de niveau {level}")
        print(f"{level} -> {column} : {len(areas)} unites ({areas['nationalLevelName'].iloc[0]})")
        wanted = areas[["text", "geometry"]].rename(columns={"text": column})
        if level == "4thOrder":
            wanted["ags"] = areas["nationalCode"]
        places = join(places, wanted)
    return finish(places, "AT")


def main() -> None:
    tables = [load_switzerland(), load_austria()]
    if GERMANY.exists():
        germany = pd.read_parquet(GERMANY).assign(country="DE")
        tables.insert(0, germany.reindex(columns=COLUMNS))
    else:
        print(f"\n{GERMANY} absent : la sortie contient seulement CH et AT.")

    result = pd.concat(tables, ignore_index=True)
    result["ags"] = result["ags"].astype("string")
    result.to_parquet("places_dach.parquet", index=False)
    result.to_csv("places_dach.csv", index=False, encoding="utf-8-sig")

    print("\nLieux par pays :")
    print(result["country"].value_counts().to_string())
    print("\nSans district, par pays :")
    print(result[result["district"].isna()]["country"].value_counts().to_string())


if __name__ == "__main__":
    main()