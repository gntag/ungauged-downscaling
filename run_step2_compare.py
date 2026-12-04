"""
run_step2_compare.py
====================
Score Step 2 candidates against raw CERRA and against a baseline run, on the
rows all of them share (AGENTS.md §11.1, §16).

For each variable and estimate: per-station MAE and bias (stations with at
least --min-days matched days), their station means, and the station-mean
difference against CERRA and against the baseline's estimate of the same
name, with a station-block bootstrap 90 % interval (resampling stations, so
day-to-day autocorrelation does not inflate confidence). Reported for all
stations, the low coastal Aegean stations that resemble Delos and the
stations within 150 km of it.

Usage:
    python run_step2_compare.py --baseline <oof.parquet> --candidate <oof.parquet> \
        --out-dir <E: dir> [--folds 6 8 9 11 12]

An estimate missing from one run is simply not compared there. Nothing here
chooses: the tables are read by a person (AGENTS.md §16).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from downscaling.config import CACHE_DIR, FOLD_MANIFEST_PATH, YEAR_END, YEAR_START

DELOS = (37.395, 25.270)
N_BOOT = 2000

# variable -> (observation column, CERRA column, candidate estimate columns)
ESTIMATES = {
    "tmean": ("obs_tmean_c", "cerra_tmean", ["tmean_p50"]),
    "tmin": ("obs_tmin_c", "cerra_tmin", ["tmin_p50", "tmin_rec_p50"]),
    "tmax": ("obs_tmax_c", "cerra_tmax", ["tmax_p50", "tmax_rec_p50"]),
    "dtr": ("obs_dtr_c", "cerra_dtr", ["dtr_from_p50", "dtr_rec"]),
    "rh": ("obs_rh_pct", "cerra_rh", ["rh_p50"]),
    "precip": ("obs_prcp_mm", "cerra_precip", ["precip_best_eqm", "precip_point", "precip_best"]),
    "wind": ("obs_wdsp_ms", "cerra_wind", ["wind_p50", "wind_mean"]),
    "gust": ("obs_gust_ms", "cerra_gust", ["gust_p50", "gust_mean"]),
}


def haversine_km(lat, lon):
    p1, p2 = np.radians(DELOS[0]), np.radians(lat)
    a = (np.sin((p2 - p1) / 2) ** 2
         + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lon - DELOS[1]) / 2) ** 2)
    return 2 * 6371.0 * np.arcsin(np.sqrt(a))


def add_range_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Diurnal range of the observations, of CERRA and of each run's estimates."""
    df["obs_dtr_c"] = df["obs_tmax_c"] - df["obs_tmin_c"]
    df["cerra_dtr"] = df["cerra_tmax"] - df["cerra_tmin"]
    for arm in ("base", "cand"):
        if f"{arm}:tmax_p50" in df and f"{arm}:tmin_p50" in df:
            df[f"{arm}:dtr_from_p50"] = df[f"{arm}:tmax_p50"] - df[f"{arm}:tmin_p50"]
        if f"{arm}:tmax_rec_p50" in df and f"{arm}:tmin_rec_p50" in df:
            df[f"{arm}:dtr_rec"] = df[f"{arm}:tmax_rec_p50"] - df[f"{arm}:tmin_rec_p50"]
    return df


def load(baseline: Path, candidate: Path, folds: list[int] | None) -> pd.DataFrame:
    def read(path, arm):
        d = pd.read_parquet(path)
        d["date"] = pd.to_datetime(d["date"]).dt.normalize()
        if folds is not None:
            d = d[d["spatial_fold"].isin(folds)]
        keep = ["station_id", "date"] + [c for c in d.columns if c not in ("station_id", "date")]
        d = d[keep].rename(columns={c: f"{arm}:{c}" for c in keep[2:] if not c.startswith("obs_")})
        return d

    base, cand = read(baseline, "base"), read(candidate, "cand")
    obs_cols = [c for c in cand.columns if c.startswith("obs_")]
    df = cand.merge(base.drop(columns=[c for c in base.columns if c.startswith("obs_")]),
                    on=["station_id", "date"], how="inner")
    cerra = pd.read_parquet(Path(CACHE_DIR) / f"cerra_stations_{YEAR_START}_{YEAR_END}.parquet",
                            columns=["id", "date", "cerra_tmean", "cerra_tmin", "cerra_tmax", "cerra_rh",
                                     "cerra_precip", "cerra_wind", "cerra_gust"])
    cerra = cerra.rename(columns={"id": "station_id"})
    cerra["date"] = pd.to_datetime(cerra["date"]).dt.normalize()
    df = df.merge(cerra, on=["station_id", "date"], how="inner")
    print(f"rows {len(df):,}  stations {df.station_id.nunique()}  obs columns {obs_cols}")
    return add_range_columns(df)


def station_table(df: pd.DataFrame, min_days: int) -> pd.DataFrame:
    rows = []
    for var, (obs, cerra, names) in ESTIMATES.items():
        arms = {"cerra": cerra}
        for arm in ("base", "cand"):
            arms.update({f"{arm}:{n}": f"{arm}:{n}" for n in names if f"{arm}:{n}" in df})
        cols = [c for c in arms.values()]
        sub = df.dropna(subset=[obs, *cols])
        if sub.empty:
            continue
        for sid, g in sub.groupby("station_id"):
            if len(g) < min_days:
                continue
            row = {"station_id": sid, "var": var, "n_days": len(g)}
            for name, col in arms.items():
                err = g[col].to_numpy() - g[obs].to_numpy()
                row[f"mae|{name}"] = np.mean(np.abs(err))
                row[f"bias|{name}"] = np.mean(err)
            rows.append(row)
    return pd.DataFrame(rows)


def boot(diff: np.ndarray, rng) -> tuple[float, float]:
    diff = diff[np.isfinite(diff)]
    if len(diff) < 3:
        return np.nan, np.nan
    means = rng.choice(diff, (N_BOOT, len(diff)), replace=True).mean(axis=1)
    return float(np.percentile(means, 5)), float(np.percentile(means, 95))


def summarise(st: pd.DataFrame, subsets: dict) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    out = []
    for sub_name, ids in subsets.items():
        for var, g in st[st.station_id.isin(ids)].groupby("var"):
            for col in [c for c in g.columns if c.startswith("mae|")]:
                name = col.split("|", 1)[1]
                if g[col].isna().all():
                    continue
                r = {"subset": sub_name, "var": var, "estimate": name, "stations": int(g[col].notna().sum()),
                     "mae": g[col].mean(), "bias": g[f"bias|{name}"].mean()}
                if name != "cerra":
                    d = (g[col] - g["mae|cerra"]).to_numpy()
                    r["d_vs_cerra"], (r["d_vs_cerra_lo"], r["d_vs_cerra_hi"]) = d.mean(), boot(d, rng)
                if name.startswith("cand:") and f"mae|base:{name[5:]}" in g:
                    d = (g[col] - g[f"mae|base:{name[5:]}"]).to_numpy()
                    r["d_vs_base"], (r["d_vs_base_lo"], r["d_vs_base_hi"]) = np.nanmean(d), boot(d, rng)
                out.append(r)
    return pd.DataFrame(out)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare a Step 2 candidate with CERRA and a baseline.")
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--folds", nargs="+", type=int, default=None)
    parser.add_argument("--min-days", type=int, default=365)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    df = load(args.baseline, args.candidate, args.folds)
    man = pd.read_parquet(FOLD_MANIFEST_PATH)
    geo = pd.read_parquet(Path(CACHE_DIR) / "geo_stations_v3.parquet", columns=["id", "coast_dist_km"])
    meta = man[man["included"]].merge(geo.rename(columns={"id": "canonical_station_id"}), on="canonical_station_id")
    dist = haversine_km(meta["lat"].to_numpy(), meta["lon"].to_numpy())
    ids = meta["canonical_station_id"]
    subsets = {
        "all": set(ids),
        "coastal_low_aegean": set(ids[(meta.coast_dist_km <= 5) & (meta.elevation_m <= 150) & (dist <= 400)]),
        "within_150km": set(ids[dist <= 150]),
    }

    st = station_table(df, args.min_days)
    st.to_csv(args.out_dir / "per_station.csv", index=False)
    summary = summarise(st, subsets)
    summary.to_csv(args.out_dir / "summary.csv", index=False)

    pd.set_option("display.width", 200)
    for sub in subsets:
        s = summary[summary.subset == sub].copy()
        if s.empty:
            continue
        for k in ("cerra", "base"):
            s[f"vs_{k}"] = [f"{m:+.3f} [{lo:+.3f}, {hi:+.3f}]" if pd.notna(m) else ""
                            for m, lo, hi in zip(s.get(f"d_vs_{k}", np.nan), s.get(f"d_vs_{k}_lo", np.nan),
                                                 s.get(f"d_vs_{k}_hi", np.nan))]
        print(f"\n===== {sub}")
        print(s[["var", "estimate", "stations", "mae", "bias", "vs_cerra", "vs_base"]]
              .to_string(index=False, float_format="%.3f"))
    print(f"\nWritten: {args.out_dir / 'summary.csv'}, {args.out_dir / 'per_station.csv'}")


if __name__ == "__main__":
    main()
