"""
fold_sizing.py
==============
The measurement behind N_SPATIAL_FOLDS. Run it to remake the decision.

WHY THIS EXISTS
---------------
The fold count was a round number for a long time (20) with no recorded reason.
A number that decides what every validation score means should be derivable,
so this script derives it, and anyone who doubts the answer can re-run it
rather than argue about it.

THE PRINCIPLE
-------------
Valavi et al. (2019), "blockCV: An R package for generating spatially or
environmentally separated folds" (doi:10.1111/2041-210X.13107), which
fold_manifest.py already follows for the blocking itself: choose the block
SIZE from the range of spatial autocorrelation in the data, and let the number
of blocks follow. A block narrower than that range is decorative -- the
held-out stations are still predictable from the training stations just
outside it, and the score flatters the model.

So there are two measurements:

  1. How far apart must two stations be before one stops informing the other?
     Measured as the median correlation of deseasonalised monthly anomalies
     against separation distance. Deseasonalising matters: the shared annual
     cycle makes every Mediterranean pair correlate at ~0.99 regardless of
     distance, which would hide the signal entirely.

  2. For a candidate fold count, how far is a held-out station from the
     nearest station still in training? That is the quantity blocking is
     supposed to control, and it is what makes a fold count good or bad.

WHAT IT FOUND ON THIS ARCHIVE (1,162 scored stations, 2026-09)
--------------------------------------------------------------
Median correlation of monthly anomalies by separation:

    band          tas    tasmax     pr
    25-50 km     0.83     0.84     0.62
    100-150 km   0.80     0.80     0.46
    200-300 km   0.78     0.76     0.26
    600-900 km   0.60     0.58     0.12

Precipitation behaves as blocking assumes: below r=0.5 by 100-150 km, below
1/e by 200-300 km.

TEMPERATURE DOES NOT. Monthly tas/tasmax anomalies are still correlated at
~0.6 across 900 km, so no block that fits inside this domain makes a held-out
temperature station independent. For temperature this CV measures
interpolation among correlated sites, not extrapolation to an ungauged region.
That is a limitation to report, not a parameter to tune -- and it deserves
stating plainly in anything that quotes a temperature skill score.

Separation achieved, by fold count:

    folds   smallest  largest   median separation   within 100 km
        5        107      501           213 km            9.5 %
       10         13      481           170 km           17.6 %
       15         12      299           106 km           46.6 %
       20          6      293            94 km           54.1 %
       40          2      128            53 km           80.8 %

15 was chosen: it puts the median held-out station ~100 km from the nearest
training station, which is where precipitation reaches r=0.5, while keeping
the smallest fold large enough (12 stations) to yield a meaningful per-fold
metric. 20 was worse on both counts -- a 6-station fold, and over half the
held-out stations within 100 km of training.

THE JUDGEMENT THE NUMBERS CANNOT MAKE
-------------------------------------
The right block size depends on the deployment question. If the model will
predict a grid over terrain that mostly has nearby gauges, a tight block is
the honest test because that is the real situation. If it will predict
genuinely ungauged terrain hundreds of kilometres from any gauge, fewer, wider
folds (5-10) are the honest test and 15 is optimistic. Re-run this script with
that question in mind before trusting the default.

USAGE
-----
    python -m downscaling.fold_sizing            # both measurements
    python -m downscaling.fold_sizing --folds 5 10 15 20
"""
from __future__ import annotations

import argparse
import glob
from pathlib import Path

import numpy as np
import pandas as pd

BANDS = [(0, 10), (10, 25), (25, 50), (50, 100), (100, 150), (150, 200),
         (200, 300), (300, 400), (400, 600), (600, 900)]

MIN_MONTHS = 60          # a pair needs a real overlap before r means anything
MAX_STATIONS = 260       # keeps the pairwise loop tractable

_EARTH_RADIUS_KM = 6371.0088


def pairwise_km(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """Great-circle distance between every pair, in kilometres."""
    la, lo = np.radians(lat), np.radians(lon)
    a = (
        np.sin((la[:, None] - la[None, :]) / 2) ** 2
        + np.cos(la)[:, None] * np.cos(la)[None, :]
        * np.sin((lo[:, None] - lo[None, :]) / 2) ** 2
    )
    return 2 * _EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def monthly_anomalies(values: pd.DataFrame, variable: str) -> pd.DataFrame:
    """
    Stations as columns, months as rows, calendar-month climatology removed.

    Deseasonalising is not optional here: without it the shared annual cycle
    puts every pair above 0.99 and the distance signal disappears.
    """
    sub = values[values["variable"] == variable]
    if sub.empty:
        return pd.DataFrame()
    sub = sub.assign(month=sub["date"].dt.to_period("M"))
    monthly = sub.groupby(["canonical_station_id", "month"])["value"].mean().unstack(0)
    monthly.index = monthly.index.to_timestamp()
    return monthly - monthly.groupby(monthly.index.month).transform("mean")


def decorrelation_profile(
    anomalies: pd.DataFrame,
    meta: pd.DataFrame,
    min_months: int = MIN_MONTHS,
    max_stations: int = MAX_STATIONS,
) -> pd.DataFrame:
    """Median correlation per separation band, longest records first."""
    counts = anomalies.notna().sum().sort_values(ascending=False)
    keep = [s for s in counts[counts >= min_months].head(max_stations).index
            if s in meta.index]
    if len(keep) < 3:
        return pd.DataFrame()
    anomalies = anomalies[keep]
    coords = meta.loc[keep]
    corr = anomalies.corr(min_periods=min_months).to_numpy()
    d = pairwise_km(coords["lat"].to_numpy(), coords["lon"].to_numpy())

    iu = np.triu_indices(len(keep), k=1)
    pairs = pd.DataFrame({"km": d[iu], "r": corr[iu]}).dropna()
    rows = []
    for lo, hi in BANDS:
        band = pairs[(pairs.km >= lo) & (pairs.km < hi)]
        if len(band) >= 20:
            rows.append({"band": f"{lo}-{hi} km", "pairs": len(band),
                         "median_r": round(float(band.r.median()), 3)})
    return pd.DataFrame(rows)


def separation_by_fold_count(
    stations: pd.DataFrame,
    fold_counts: list[int],
    seed: int = 0,
) -> pd.DataFrame:
    """
    For each candidate fold count, how isolated a held-out station really is.

    'median_separation_km' is the distance from a held-out station to the
    nearest station STILL IN TRAINING. That is what blocking controls, and a
    fold count that leaves it small has not blocked anything.
    """
    from downscaling.fold_manifest import assign_spatial_folds

    lat = stations["lat"].to_numpy()
    lon = stations["lon"].to_numpy()
    d = pairwise_km(lat, lon)
    np.fill_diagonal(d, np.inf)

    rows = []
    for k in fold_counts:
        folds = assign_spatial_folds(lat, lon, k, seed)
        sizes = pd.Series(folds).value_counts()
        nearest = np.array([d[i][folds != folds[i]].min() for i in range(len(stations))])
        rows.append({
            "folds": k,
            "smallest_fold": int(sizes.min()),
            "largest_fold": int(sizes.max()),
            "median_separation_km": round(float(np.median(nearest)), 1),
            "p90_separation_km": round(float(np.percentile(nearest, 90)), 1),
            "pct_within_25km": round(100 * float((nearest < 25).mean()), 1),
            "pct_within_100km": round(100 * float((nearest < 100).mean()), 1),
        })
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> int:
    from downscaling import config

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[3])
    parser.add_argument("--folds", nargs="+", type=int,
                        default=[5, 10, 15, 20, 30, 40])
    parser.add_argument("--variables", nargs="+",
                        default=["tas", "tasmax", "pr"])
    args = parser.parse_args(argv)

    archive = Path(config.STATION_ARCHIVE_DIR)
    meta = pd.read_csv(archive / "canonical" / "canonical_stations.csv")

    parts = sorted(glob.glob(str(archive / "consolidated" /
                                 "observations_consolidated" / "part-*.parquet")))
    values = pd.concat(
        [pd.read_parquet(p, columns=["canonical_station_id", "date", "variable", "value"])
         for p in parts],
        ignore_index=True,
    )
    values["date"] = pd.to_datetime(values["date"])
    print(f"{len(values):,} values, {meta.canonical_station_id.nunique()} canonical stations\n")

    indexed = meta.set_index("canonical_station_id")[["lat", "lon"]]
    print("=== 1. how far until stations stop informing each other ===")
    for variable in args.variables:
        profile = decorrelation_profile(monthly_anomalies(values, variable), indexed)
        if profile.empty:
            continue
        print(f"\n{variable}:")
        print(profile.to_string(index=False))

    manifest_path = Path(config.FOLD_MANIFEST_PATH)
    if manifest_path.exists():
        fm = pd.read_parquet(manifest_path)
        scored = set(fm.loc[fm["included"], "canonical_station_id"])
    else:
        scored = set(meta["canonical_station_id"])
    stations = meta[meta.canonical_station_id.isin(scored)].reset_index(drop=True)

    print(f"\n\n=== 2. what each fold count achieves ({len(stations)} scored stations) ===")
    print(separation_by_fold_count(stations, args.folds).to_string(index=False))
    print(f"\ncurrently configured: N_SPATIAL_FOLDS = {config.N_SPATIAL_FOLDS}")
    print("\nA held-out station with a training station 25 km away is not held out in "
          "any meaningful sense.\nSee this module's docstring for what the numbers mean "
          "and the judgement they cannot make.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
