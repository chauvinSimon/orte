```
uv run download.py          # seulement si data/ n'existe pas encore
uv run orte.py build        # crée la base allemande, output/places.parquet
uv run merge.py             # crée output/places_dach.parquet

Places per country:
CH    54_873
DE    46_824
AT    24_467

uv run placemap.py 'wil$' --by country
uv run placemap.py 'ach$' --by language
uv run placemap.py 'ikon$' --countries CH,AT
uv run placeanim.py --by language

# stats
uv run suffix_stats.py
# open `output/suffix_report.html` set `x` in `keep`of   `output/candidates.csv`
uv run suffix_stats.py --export-keep
uv run placeanim.py --by language

# Swiss only
uv run placeanim.py --countries CH --by language --out output/teaser_ch.mp4 --slides-dir output/slides_ch --ratio 1.25
```