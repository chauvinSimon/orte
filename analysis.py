
from pathlib import Path
import unicodedata

import pandas as pd


# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------

OUTPUT_DIR = Path("suffix_analysis")
OUTPUT_DIR.mkdir(exist_ok=True)

SUFFIX_LENGTHS = range(2, 8)
TOP_N_PER_REGION = 10

NAME_COLUMN = "name"
ID_COLUMN = "place_id"

# Optional filters.
EXCLUDE_VIRTUAL = False
ONLY_MUNICIPAL_PARTS = False


# ---------------------------------------------------------
# Prepare data
# ---------------------------------------------------------
from orte import load
df = load()
data = df.copy()

if EXCLUDE_VIRTUAL:
    data = data[~data["is_virtual"].fillna(False)]

if ONLY_MUNICIPAL_PARTS:
    data = data[data["is_municipal_part"].fillna(False)]


def normalise_name(value):
    if pd.isna(value):
        return None

    return unicodedata.normalize(
        "NFC", str(value).strip().lower()
    ) or None


data["name_normalised"] = data[NAME_COLUMN].map(normalise_name)

data = (
    data.dropna(subset=[ID_COLUMN, "name_normalised"])
        .drop_duplicates(subset=[ID_COLUMN])
        .copy()
)

print(f"Places: {len(data):,}", flush=True)


# ---------------------------------------------------------
# Create pivot table for one region level and suffix length
# ---------------------------------------------------------

def create_suffix_pivot(
    data,
    region_column,
    suffix_length,
    top_n=50,
):

    print(
        f"  {region_column}: suffix length {suffix_length}",
        flush=True,
    )

    work = data.dropna(subset=[region_column]).copy()

    # Denominator: ALL places in each region.
    region_totals = (
        work.groupby(region_column)[ID_COLUMN]
        .nunique()
    )

    # Extract suffixes.
    valid = work[
        work["name_normalised"].str.len() >= suffix_length
    ].copy()

    valid["suffix"] = (
        valid["name_normalised"].str[-suffix_length:]
    )

    # Count places per region and suffix.
    counts = (
        valid.groupby([region_column, "suffix"])[ID_COLUMN]
        .nunique()
        .rename("count")
        .reset_index()
    )

    # Select the top N suffixes in EACH region.
    top_suffixes = (
        counts.sort_values(
            ["count", "suffix"],
            ascending=[False, True],
        )
        .groupby(region_column)
        .head(top_n)
    )

    # Union of all regional top-N suffixes.
    selected_suffixes = top_suffixes["suffix"].unique()

    # Count selected suffixes nationally.
    national_counts = (
        valid[valid["suffix"].isin(selected_suffixes)]
        .groupby("suffix")[ID_COLUMN]
        .nunique()
        .rename("Germany_count")
    )

    national_total = work[ID_COLUMN].nunique()

    # Pivot: suffixes as rows, regions as columns.
    pivot = (
        counts[counts["suffix"].isin(selected_suffixes)]
        .pivot(
            index="suffix",
            columns=region_column,
            values="count",
        )
        .fillna(0)
    )

    # Convert regional counts into percentages.
    pivot = pivot.div(region_totals, axis=1) * 100

    # Add national statistics.
    pivot.insert(
        0,
        "Germany %",
        national_counts / national_total * 100,
    )

    pivot.insert(
        0,
        "Germany count",
        national_counts,
    )

    # Sort by the highest percentage in ANY region.
    region_columns = [
        c for c in pivot.columns
        if c not in ["Germany count", "Germany %"]
    ]

    pivot["_max_regional_pct"] = pivot[region_columns].max(axis=1)

    pivot = pivot.sort_values(
        "_max_regional_pct",
        ascending=False,
    )

    pivot = pivot.drop(columns="_max_regional_pct")
    # Make the index a normal column.
    pivot = pivot.reset_index()

    return pivot


# ---------------------------------------------------------
# Run analysis
# ---------------------------------------------------------

results = {}

for length in SUFFIX_LENGTHS:

    print(f"\nSuffix length: {length}", flush=True)

    results[("state", length)] = create_suffix_pivot(
        data,
        region_column="state",
        suffix_length=length,
        top_n=TOP_N_PER_REGION,
    )

    results[("district", length)] = create_suffix_pivot(
        data,
        region_column="district",
        suffix_length=length,
        top_n=TOP_N_PER_REGION,
    )


import matplotlib.pyplot as plt
import numpy as np


# ---------------------------------------------------------
# Heat map generation
# ---------------------------------------------------------

def create_heatmap(
    pivot,
    region_type,
    suffix_length,
    output_dir,
):

    # Identify regional columns.
    region_columns = [
        c for c in pivot.columns
        if c not in ["suffix", "Germany count", "Germany %"]
    ]

    # Sort by maximum regional percentage.
    plot_data = pivot.copy()

    plot_data["_max_pct"] = plot_data[region_columns].max(axis=1)

    plot_data = plot_data.sort_values(
        "_max_pct",
        ascending=False,
    )

    # Matrix for plotting.
    matrix = (
        plot_data.set_index("suffix")[region_columns]
        .fillna(0)
    )

    if matrix.empty:
        return

    # Figure dimensions adapt to the number of regions and suffixes.
    n_rows, n_cols = matrix.shape

    fig_width = max(12, n_cols * 0.35 + 2)
    fig_height = max(8, n_rows * 0.22 + 2)

    fig, ax = plt.subplots(
        figsize=(fig_width, fig_height)
    )

    # Use the 99th percentile to avoid one extreme value
    # making all other cells appear almost identical.
    vmax = np.percentile(matrix.values, 99)

    if vmax <= 0:
        vmax = 1

    im = ax.imshow(
        matrix.values,
        aspect="auto",
        interpolation="nearest",
        cmap="YlOrRd",
        vmin=0,
        vmax=vmax,
    )

    # Axis labels.
    ax.set_xticks(np.arange(n_cols))
    ax.set_xticklabels(
        matrix.columns,
        rotation=90,
        fontsize=7,
    )

    ax.set_yticks(np.arange(n_rows))
    ax.set_yticklabels(
        matrix.index,
        fontsize=7,
    )

    ax.set_xlabel(
        "Bundesländer" if region_type == "state" else "Landkreise"
    )

    ax.set_ylabel("Suffix")

    ax.set_title(
        f"German place-name suffixes - "
        f"{region_type} - length {suffix_length}"
    )

    # Colour bar.
    cbar = fig.colorbar(im, ax=ax, pad=0.01)
    cbar.set_label("Places ending in suffix (%)")

    fig.tight_layout()

    filename = (
        f"heatmap_{region_type}_{suffix_length}"
    )

    # High-resolution PNG.
    fig.savefig(
        output_dir / f"{filename}.png",
        dpi=100,
        bbox_inches="tight",
    )

    # # Vector PDF (heat map rasterised, text remains vector).
    # fig.savefig(
    #     output_dir / f"{filename}.pdf",
    #     bbox_inches="tight",
    #     dpi=50,
    # )

    plt.close(fig)

    print(
        f"Saved {filename} "
        f"({n_rows} suffixes x {n_cols} regions)",
        flush=True,
    )


# ---------------------------------------------------------
# Generate all heat maps
# ---------------------------------------------------------

for (region_type, length), pivot in results.items():

    create_heatmap(
        pivot=pivot,
        region_type=region_type,
        suffix_length=length,
        output_dir=OUTPUT_DIR,
    )
