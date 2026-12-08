# German places

All German settlements from official data, with Landkreis, number plate code and GPS position.

Ideal to analyse the endings of the place names for instance.

## Example

|                                                   ![example.gif](media/example.gif)                                                   | 
|:-----------------------------------------------------------------------------------------------------------------------------------------------:| 
| *html page created from the command `python placemap.py "ow$" "weiler$"  "leben$" "ham$" "grün$"  "bek$" "by$" "fehn$" "koog$"`.* |


| [![Example of generated maps](media/teaser_video.png)](https://www.youtube.com/watch?v=Xfp489yp5BE) |
|:---:|
| *Example of generated maps. Click to watch the video (preferably in HD).* |


See other examples in [output_examples](output_examples):
- Download and open the `.html` to see the map.
- Look at statistics in the `.txt` file.

## Files

| File | Purpose |
| --- | --- |
| `orte.py` | Download the data, build the dataset, search by name or position. |
| `placemap.py` | Search names by regex, print stats and draw a OSM map (html file). |
| `placeanim.py` | Search names by regex, create slides and a video. |


## Setup

You need [uv](https://docs.astral.sh/uv/getting-started/installation/). Run this once in the project folder:

```bash
uv init --bare
uv add pandas numpy scipy pyproj pyarrow requests folium
```

Skip `uv init` if the folder already has a `pyproject.toml`. After these commands, the folder contains `pyproject.toml`, `uv.lock` and `.venv`. On another machine, copy the project including those two files and run:

```bash
uv sync
```

There is no need to activate the environment, as `uv run` uses it automatically.

## Build the dataset

```bash
uv run orte.py build
```

- It downloads GN250 and KFZ250 from the BKG into `cache/`.
- It writes `output/places.parquet` and `output/places.csv`.
- It ends by checking a few example place names.
- To fetch fresh data, delete `cache/` and build again.

If a download fails, get the two `utm32s.csv.zip` files by hand from the [GN250](https://daten.gdz.bkg.bund.de/produkte/sonstige/gn250/) and [KFZ250](https://daten.gdz.bkg.bund.de/produkte/sonstige/kfz250/aktuell/) folders:

```bash
uv run orte.py build --gn250-file <path> --kfz-file <path>
```

## Search places

```bash
uv run orte.py check Poing Haar Feldkirchen
uv run orte.py nearest 48.14 11.58 -k 5
uv run orte.py nearest 48.14 11.58 -k 5 --kfz EBE
```

- `check` finds a name, including additions such as "b.München".
- `nearest` takes latitude and longitude. Distances are straight lines in km.

## Map and stats

```bash
uv run placemap.py 'berg$'
```

This prints the matches per Bundesland and Landkreis, then saves `output/map_berg.html`. Open that file in a browser. The background map needs an internet connection.

| Option | Effect |
| --- | --- |
| `-i`, `--ignore-case` | Ignore upper and lower case. |
| `--top N` | Print N Landkreise (default 20, 0 means all). |
| `--csv` | Also save matches and stats as CSV. |
| `--out FILE` | Choose the HTML file name. |
| `--file FILE` | Use another Parquet file with the same columns. |

Quote the regex. If it starts with a dash, write `uv run placemap.py -- '-berg$'`. Only the `name` column is searched.

## Use with pandas

```python
import pandas as pd

df = pd.read_parquet("output/places.parquet")
df = df[~df.is_virtual]
print(df[df.name.str.contains(r"berg$")].state.value_counts())
```

Save this as a script and start it with `uv run my_script.py`.

## Columns

| Column | Meaning |
| --- | --- |
| `place_id` | Unique ID based on the GN250 name identifier. |
| `name`, `name2`, `name_addition` | Name, second name and name addition. |
| `kind` | GN250 detail on the object type. |
| `is_municipal_part` | Place is part of a municipality. |
| `is_virtual` | Municipality entry without a real settlement. |
| `ags`, `ars` | Official municipality and regional keys (text). |
| `municipality`, `district`, `state` | Gemeinde, Landkreis and Bundesland. |
| `kfz_code`, `kfz_codes` | Main plate code and all codes of the area. |
| `latitude`, `longitude` | GPS position in decimal degrees. |
| `population_calculated` | Calculated population from GN250, where given. |

## Good to know

- Coverage is limited to what GN250 lists, so very small places may be missing.
- City and Landkreis can share a name (e.g. München). Use `ags.str[:5]` to tell them apart.
- A plate code is not a unique Landkreis ID.

## Interesting queries

```
# South and south-west
uv run placemap.py 'ingen$'          # Baden-Württemberg, Bavarian Swabia
uv run placemap.py 'ing$'            # Upper and Lower Bavaria
uv run placemap.py 'weiler$'         # south-west
uv run placemap.py 'heim$'           # Rhine, Main and Franconia

# East
uv run placemap.py 'ow$'             # Mecklenburg-Vorpommern, Brandenburg
uv run placemap.py 'itz$'            # Slavic origin, mostly east
uv run placemap.py 'leben$'          # Saxony-Anhalt, Thuringia

# North and coast
uv run placemap.py 'büll$'           # North Frisia
uv run placemap.py 'büttel$'         # around Braunschweig, western Holstein
uv run placemap.py 'koog$'           # reclaimed land on the North Sea
uv run placemap.py '(fehn|vehn)$'    # moor settlements in the north-west

# Forests and clearings
uv run placemap.py 'reuth$'          # north-eastern Bavaria
uv run placemap.py 'grün$'           # Vogtland, Upper Franconia
uv run placemap.py 'scheid$'         # western uplands
uv run placemap.py 'rod[ea]$'        # around the Harz, Thuringia

# Prefixes
uv run placemap.py '^Bad '           # spa towns (the space excludes "Baden")
uv run placemap.py '^Unter'          # compare with the next one
uv run placemap.py '^Nieder'

# Multiple
python placemap.py  "weiler$"  "leben$" "ham$" "grün$"  "bek$" "by$" "fehn$" "koog$" "ow$"
python placemap.py "(rhein|Rhein)$" "Main$" "Donau$"
```

## Data licence

Place data and background map: © Bundesamt für Kartographie und Geodäsie, [dl-de/by-2-0](https://www.govdata.de/dl-de/by-2-0). The plate code data also comes from the Kraftfahrt-Bundesamt. The build script converts the coordinates and joins the two datasets.

python placemap.py "Rhein$" "Elbe$" "Donau$" "Main$" "Weser$" "Saale$" "Spree$" "Ems$" "Neckar$" "Havel$" "Werra$" "Leine$" "Isar$" "Aller$" "Lahn$" "Mosel$" "Weiße$" "Altmühl$" "Lippe$" "Ruhr$" 
