# /// script
# requires-python = ">=3.11"
# ///
"""Download the Swiss and Austrian source data into data/."""

import shutil
import urllib.request
import zipfile
from pathlib import Path

DATA = Path("data")
URLS = {
    "ch_names": "https://data.geo.admin.ch/ch.swisstopo.swissnames3d/swissnames3d_2026/swissnames3d_2026_2056.csv.zip",
    "ch_borders": "https://data.geo.admin.ch/ch.swisstopo.swissboundaries3d/swissboundaries3d_2026-01/swissboundaries3d_2026-01_2056_5728.gpkg.zip",
    "at_names": "https://data.bev.gv.at/download/DLM/DLM_20260323/DLM_7000_NAMEN_20260323.gpkg",
    "at_borders": "https://data.bev.gv.at/download/Verwaltungsgrenzen/gpkg/20251001/AT_INSPIRE_BEV_AU_AB_epsg3416_20251001.gpkg",
}


def download(key: str, url: str) -> None:
    folder = DATA / key
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / url.rsplit("/", 1)[-1]
    if not target.exists():
        print(f"Downloading {target.name} ...")
        partial = target.with_name(target.name + ".part")
        with urllib.request.urlopen(url, timeout=120) as response, partial.open("wb") as out:
            shutil.copyfileobj(response, out)
        partial.rename(target)
    if target.suffix == ".zip":
        with zipfile.ZipFile(target) as archive:
            archive.extractall(folder)


if __name__ == "__main__":
    for key, url in URLS.items():
        download(key, url)