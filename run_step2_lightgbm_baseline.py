"""
run_step2_lightgbm_baseline.py
===============================
Step 2A of AGENTS.md (Part B): builds the frozen fold manifest (the
missing Step 1 hand-off artifact) and produces the expanded-data LightGBM
out-of-fold prediction archive and metric/guardrail report, under grouped
spatial-fold cross-validation (every model, LightGBM included -- see the
Step 2 Design Decision Record for why this replaces literal per-station
LOOCV).

Per the Step 2 design decision, this run trains ONLY the expanded-data
LightGBM on the consolidated archive (every station the fold manifest
includes); the old 126-station GSOD-only "frozen baseline" retrain is not
reproduced here (AGENTS.md Part B, "Step 2 infrastructure built alongside").

Phases:
  Phase 1  Load the consolidated archive + canonical station metadata,
           apply the elevation overrides, build the fold manifest or load it
           -- refusing to load one that no longer matches the archive's
           station set or N_SPATIAL_FOLDS (delete it to rebuild).
  Phase 2  CERRA (cubic interpolation) and geo features at every included
           station and at the Delos grid, through the id-keyed cache in
           config.CACHE_DIR: only stations missing from it are extracted.
  Phase 3  Run grouped spatial-fold CV (downscaling.oof.run_grouped_cv),
           including the production precip estimate precip_best_eqm.
  Phase 4  Compute the metric/guardrail table (downscaling.metrics) and
           write both the OOF archive and the report to
           <STATION_ARCHIVE_DIR>/derived/step2_output/.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from downscaling.archive_ingest import (
    apply_elevation_overrides,
    find_pinnable_duplicate_pairs,
    load_canonical_stations,
    load_station_observations,
    load_elevation_overrides,
)
from downscaling.cache import cerra_at, geo_at
from downscaling.config import (
    DELOS_CSV,
    ELEVATION_OVERRIDES_PATH,
    FOLD_MANIFEST_PATH,
    FOLD_MANIFEST_SEED,
    N_SPATIAL_FOLDS,
    STATION_ARCHIVE_DIR,
    YEAR_END,
    YEAR_START,
)
from downscaling.fold_manifest import build_fold_manifest, load_fold_manifest, save_fold_manifest
from downscaling.metrics import compute_guardrails, compute_metric_table
from downscaling.oof import monthly_climatology, run_grouped_cv
from downscaling.similarity import compute_zone_memberships

# Outputs live on E: (STATION_ARCHIVE_DIR's drive), never on the repository
# drive (AGENTS.md, Part B "Shared execution constraint": G: is full). CERRA and
# geo features come from the shared id-keyed cache in config.CACHE_DIR
# (downscaling/cache.py), which also lives on E: and only extracts the stations
# it is missing -- so a regenerated archive cannot be scored against features
# built for an older station set.
_OUT_DIR = STATION_ARCHIVE_DIR / "derived" / "step2_output"

_VARIABLE_SPEC = {
    "tmean": ("obs_tmean_c", "tmean_p50"),
    "tmin": ("obs_tmin_c", "tmin_p50"),
    "tmax": ("obs_tmax_c", "tmax_p50"),
    "rh": ("obs_rh_pct", "rh_p50"),
    "precip": ("obs_prcp_mm", "precip_best"),          # model-only hurdle amount
    "precip_eqm": ("obs_prcp_mm", "precip_best_eqm"),  # production estimate (AGENTS.md A.8)
    "wind": ("obs_wdsp_ms", "wind_mean"),
    "gust": ("obs_gust_ms", "gust_mean"),
}


def _check_manifest_matches(manifest: pd.DataFrame, covered: set[str]) -> None:
    """
    Stop if the frozen manifest no longer describes this archive or config.

    The manifest is frozen on purpose, so it is never rebuilt silently. But an
    archive regeneration or a changed N_SPATIAL_FOLDS makes it stale, and
    scoring against a stale split is worse than not scoring. Deleting the file
    is the deliberate act that rebuilds it.
    """
    covered_in_manifest = set(
        manifest.loc[manifest["exclusion_reason"] != "no_1985_2005_coverage", "canonical_station_id"]
    )
    n_folds = manifest.loc[manifest["included"], "spatial_fold"].nunique()
    problems = []
    if covered != covered_in_manifest:
        problems.append(
            f"{len(covered - covered_in_manifest)} archive stations with "
            f"{YEAR_START}-{YEAR_END} data are not in the manifest and "
            f"{len(covered_in_manifest - covered)} manifest stations no longer have data"
        )
    if n_folds != N_SPATIAL_FOLDS:
        problems.append(f"manifest has {n_folds} folds, config N_SPATIAL_FOLDS = {N_SPATIAL_FOLDS}")
    if problems:
        raise SystemExit(
            "Fold manifest is stale: " + "; ".join(problems) + f".\n"
            f"Delete {FOLD_MANIFEST_PATH} to rebuild it, and treat every score "
            "made with the old manifest as superseded."
        )


def _phase1_fold_manifest() -> tuple[pd.DataFrame, pd.DataFrame]:
    print("Phase 1: loading canonical stations and consolidated archive …")
    canonical_dir = STATION_ARCHIVE_DIR / "canonical"
    stations_meta = load_canonical_stations(canonical_dir)
    overrides = load_elevation_overrides(ELEVATION_OVERRIDES_PATH)
    stations_meta = apply_elevation_overrides(stations_meta, overrides)

    archive = load_station_observations(
        STATION_ARCHIVE_DIR, YEAR_START, YEAR_END, ELEVATION_OVERRIDES_PATH,
    )
    covered = set(archive["station_id"].unique())
    print(f"   -> {len(stations_meta)} canonical stations, {len(covered)} with {YEAR_START}-{YEAR_END} coverage")

    if FOLD_MANIFEST_PATH.exists():
        print(f"   Loading existing fold manifest from {FOLD_MANIFEST_PATH}")
        manifest = load_fold_manifest(FOLD_MANIFEST_PATH)
        _check_manifest_matches(manifest, covered)
    else:
        print("   Building fold manifest …")
        duplicate_evidence = pd.read_csv(canonical_dir / "duplicate_evidence.csv")
        station_aliases = pd.read_csv(canonical_dir / "station_aliases.csv")
        canonical_ids = set(stations_meta["canonical_station_id"])
        pinnable_pairs = find_pinnable_duplicate_pairs(duplicate_evidence, station_aliases, canonical_ids)
        manifest = build_fold_manifest(
            stations_meta, pinnable_pairs, covered, N_SPATIAL_FOLDS, FOLD_MANIFEST_SEED,
        )
        save_fold_manifest(manifest, FOLD_MANIFEST_PATH)
        n_incl = int(manifest["included"].sum())
        print(f"   -> {n_incl} stations included across {N_SPATIAL_FOLDS} spatial folds "
              f"(saved to {FOLD_MANIFEST_PATH})")

    return archive, manifest


def _phase2_features(archive: pd.DataFrame, manifest: pd.DataFrame):
    included_ids = set(manifest.loc[manifest["included"], "canonical_station_id"])
    # Coordinates and (override-applied) elevation from the archive itself, so a
    # reviewed elevation correction reaches the features without a manifest rebuild.
    locations = (
        archive[archive["station_id"].isin(included_ids)]
        [["station_id", "lat", "lon", "elevation_m"]]
        .drop_duplicates("station_id")
        .rename(columns={"station_id": "id"})
        .reset_index(drop=True)
    )

    print(f"\nPhase 2: CERRA + geo features for {len(locations)} stations …")
    t0 = time.time()
    cerra = cerra_at(locations, "stations")
    geo = geo_at(locations, "stations")
    print(f"   -> {len(cerra):,} CERRA rows, {len(geo)} stations  ({time.time() - t0:.0f}s)")

    stations = archive[archive["station_id"].isin(included_ids)].reset_index(drop=True)

    print("\nPhase 2: loading Delos zone-centroid inputs …")
    delos_locs = (
        pd.read_csv(DELOS_CSV)[["lon", "lat", "VALUE"]]
        .rename(columns={"VALUE": "elevation_m"})
        .assign(id=lambda df: range(len(df)))[["id", "lat", "lon", "elevation_m"]]
    )
    cerra_delos = cerra_at(delos_locs, "delos")
    geo_delos = geo_at(delos_locs, "delos")
    delos_feats_for_zones = geo_delos.rename(columns={"id": "station_id"}).merge(
        monthly_climatology(cerra_delos, "id").rename(columns={"id": "station_id"}),
        on="station_id", how="left",
    )
    delos_memberships = compute_zone_memberships(delos_feats_for_zones, northness_col="dem_northness")
    print(f"   -> {len(delos_memberships)} Delos grid points")

    return stations, cerra, geo, delos_feats_for_zones, delos_memberships


def main() -> None:
    _OUT_DIR.mkdir(parents=True, exist_ok=True)

    archive, manifest = _phase1_fold_manifest()
    stations, cerra, geo, delos_feats_for_zones, delos_memberships = _phase2_features(archive, manifest)

    print("\nPhase 3: grouped spatial-fold CV — expanded-data LightGBM …")
    t0 = time.time()
    oof = run_grouped_cv(
        stations=stations, cerra=cerra, geo=geo, fold_manifest=manifest,
        delos_feats_for_zones=delos_feats_for_zones, delos_memberships=delos_memberships,
        model_name="lightgbm_expanded", model_dir=_OUT_DIR / "fold_models", fast=False,
    )
    oof_path = _OUT_DIR / "oof_lightgbm_expanded.parquet"
    oof.to_parquet(oof_path)
    print(f"   -> {len(oof):,} OOF rows  ({time.time() - t0:.0f}s)  saved to {oof_path}")

    print("\nPhase 4: metrics and guardrails …")
    table = compute_metric_table(oof, _VARIABLE_SPEC)
    table_path = _OUT_DIR / "metric_table_lightgbm_expanded.csv"
    table.to_csv(table_path, index=False)

    guardrail_rows = []
    for var, (obs_col, pred_col) in _VARIABLE_SPEC.items():
        if obs_col not in oof.columns or pred_col not in oof.columns:
            continue
        # precip_eqm is precipitation too: it needs the wet-day guardrails.
        g = compute_guardrails(oof, "precip" if var.startswith("precip") else var, obs_col, pred_col)
        for name, value in g.items():
            guardrail_rows.append({"variable": var, "guardrail": name, "value": value})
    guardrail_path = _OUT_DIR / "guardrails_lightgbm_expanded.csv"
    pd.DataFrame(guardrail_rows).to_csv(guardrail_path, index=False)

    print(f"   -> metric table: {table_path}")
    print(f"   -> guardrails:   {guardrail_path}")
    print("\nDone.")


if __name__ == "__main__":
    main()
