"""
run_pipeline_cerra_downscaling.py
==================================
End-to-end CERRA statistical downscaling pipeline for the Delos grid.

OVERVIEW
--------
This script orchestrates the full nine-step pipeline that trains LightGBM
quantile-regression models on regional station observations (the
station-archive, AGENTS.md §2.1) + CERRA reanalysis predictors, then applies
those models to every point in the Delos target grid.

  Step 1  Load station observations from the consolidated archive (archive_ingest.py)
  Step 2  Extract CERRA predictors at station locations (cerra_extract.py)
  Step 3  Extract CERRA predictors at Delos grid points (cerra_extract.py)
  Step 4  Extract static CERRA terrain features at both sets of locations
          (cerra_extract.extract_cerra_static) — orography, northness, eastness
  Step 5  Compute geographic features — coast distance, is_island, directional
          fetch, DEM-based northness/eastness/TPI/SVF (geo_features.py)
  Step 6  Compute soft zone memberships for Delos and stations (similarity.py)
  Step 7  Compute per-zone donor-similarity weights for training (similarity.py)
  Step 8  Build training DataFrame and train per-zone LightGBM models (train.py)
  Step 9  Apply zone-ensemble models to Delos grid, write output Zarr (predict.py),
          with the point precipitation precip_point and a separate store of
          precipitation realisations; their calibration is fitted on the Step 2
          out-of-fold predictions (config.PRECIP_CALIBRATION_OOF)

FEATURES
--------
The feature contract is AGENTS.md §5; derived features come from
train.add_derived_features, the one definition shared with prediction and
validation:
  delta_elev_m      : target elevation − elevation of the CERRA cells the
                      predictors come from
  lapse_correction_c: delta_elev_m × monthly ELR / 1000
  fetch_N … fetch_NW: log1p of 8-direction ocean fetch
  cerra_u10/v10     : CERRA wind components derived from wdir10 + si10
  dem_northness/east: direction the DEM slope faces (+1 = north/east-facing)
  tpi_500m/2000m    : topographic position index from the DEM
  svf               : sky view factor from the DEM
  Zone training     : soft zone memberships weight the temperature/RH models

CACHING
-------
CERRA extraction (steps 2 and 3) and geographic features (steps 4-5) are slow
(hours for ~1,200 stations).  They are cached per location id under
config.CACHE_DIR (downscaling/cache.py): a run extracts only the ids its cache
lacks, so a regenerated station archive adds its new stations instead of being
silently matched against an old station set.  A location whose coordinates
changed is recomputed too.  The CERRA file name carries the year range.
Delete a cache file to force re-extraction (e.g. after changing the
extraction code or re-downloading CERRA).

USAGE
-----
  python run_pipeline_cerra_downscaling.py             # all variables
  python run_pipeline_cerra_downscaling.py --vars wind gust
  python run_pipeline_cerra_downscaling.py --vars precip

  --vars filters model training in step 8.  Prediction in step 9 always runs
  all variables using whatever model files exist on disk.
"""
from __future__ import annotations

import argparse
import json
import time

import pandas as pd

from downscaling import precip_distribution as pdist
from downscaling.cache import cerra_at, geo_at, load_delos_points, station_locations
from downscaling.config import (
    DELOS_PRECIP_REALISATIONS_PATH,
    EARLY_STOPPING_PATIENCE,
    FOLD_MANIFEST_PATH,
    MODEL_DIR,
    OUT_DIR,
    ELEVATION_OVERRIDES_PATH,
    PRECIP_CALIBRATION_OOF,
    PRECIP_N_REALISATIONS,
    STATION_ARCHIVE_DIR,
    YEAR_END,
    YEAR_START,
)
from downscaling.fold_manifest import load_fold_manifest
from downscaling.oof import fit_precip_calibration, precip_donor_pairs, zone_features
from downscaling.predict import predict_delos
from downscaling.similarity import (
    N_ZONES,
    compute_zone_memberships,
    compute_zone_similarity,
)
from downscaling.archive_ingest import load_station_observations
from downscaling.train import ALL_VARS, build_training_df, train_all


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Delos statistical downscaling pipeline")
    parser.add_argument(
        "--vars", nargs="+", choices=ALL_VARS, default=None, metavar="VAR",
        help="Variables to (re)train LightGBM models for. Default: all.",
    )
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    # First, so a missing out-of-fold file stops the run before hours of training.
    calibration = _precip_calibration()

    # ── 1. Station observations ──────────────────────────────────────────────
    print("━━ 1/9  Loading station observations from the consolidated archive")
    t0 = time.time()
    stations = load_station_observations(
        STATION_ARCHIVE_DIR, YEAR_START, YEAR_END, ELEVATION_OVERRIDES_PATH
    )
    print(f"   {len(stations)} station-days from {stations['station_id'].nunique()} stations "
          f"({time.time()-t0:.0f}s)")

    station_locs = station_locations(stations)

    # ── 2. CERRA at station locations ────────────────────────────────────────
    print("━━ 2/9  Extracting CERRA values at station locations")
    t0 = time.time()
    cerra_stations = cerra_at(station_locs, "stations")
    print(f"   {len(cerra_stations)} rows ({time.time()-t0:.0f}s)")

    # ── 3. CERRA at Delos grid ───────────────────────────────────────────────
    print("━━ 3/9  Extracting CERRA values at Delos grid points")
    delos_locs = load_delos_points()
    t0 = time.time()
    cerra_delos = cerra_at(delos_locs, "delos")
    print(f"   {len(cerra_delos)} rows ({time.time()-t0:.0f}s)")

    # ── 4-5. Static CERRA terrain + geographic features ─────────────────────
    # CERRA orography (needs cerra_data/orography/cerra_orography.nc):
    #   cerra_elev_m, cerra_northness, cerra_eastness.
    # Geography: coast_dist_km, is_island, fetch_N…NW, dem_northness/eastness,
    #   dem_slope_deg, tpi_500m, tpi_2000m, svf.
    print("━━ 4-5/9  Static CERRA terrain + geographic features")
    t0 = time.time()
    geo_stations = geo_at(station_locs, "stations")
    geo_delos    = geo_at(delos_locs, "delos")
    print(f"   done ({time.time()-t0:.0f}s)")

    # ── 6. Soft zone memberships ─────────────────────────────────────────────
    # Each Delos point gets a (N_ZONES,) vector of soft memberships based on
    # its coast distance, elevation, and dem_northness.  Stations lie off the
    # DEM and use cerra_northness: coarser, but the same facing convention.
    print("━━ 6/9  Computing soft zone memberships")
    t0 = time.time()

    delos_feats_for_zones = zone_features(geo_delos, cerra_delos)
    station_feats_for_zones = zone_features(geo_stations, cerra_stations)

    # Delos: prefer fine-scale DEM northness for zone assignments
    delos_memberships   = compute_zone_memberships(
        delos_feats_for_zones, northness_col="dem_northness"
    )
    # Stations: CERRA-scale northness (every station lies off the Delos DEM)
    station_memberships = compute_zone_memberships(
        station_feats_for_zones, northness_col="cerra_northness"
    )

    for k in range(N_ZONES):
        col = f"zone_{k}"
        m_min = delos_memberships[col].min()
        m_max = delos_memberships[col].max()
        print(f"   zone {k} Delos membership: min={m_min:.3f}  max={m_max:.3f}")
    print(f"   done ({time.time()-t0:.0f}s)")

    # ── 7. Per-zone donor-similarity weights ─────────────────────────────────
    print("━━ 7/9  Computing per-zone donor-similarity weights")
    t0 = time.time()

    zone_weights = compute_zone_similarity(
        station_feats_for_zones, delos_feats_for_zones, delos_memberships
    )
    for k, w in zone_weights.items():
        print(f"   zone {k}: min={w.min():.2f}  mean={w.mean():.2f}  max={w.max():.2f}")
    print(f"   done ({time.time()-t0:.0f}s)")

    # ── 8. Train ─────────────────────────────────────────────────────────────
    print("━━ 8/9  Building training data and training per-zone LightGBM models")
    training_df = build_training_df(
        stations, cerra_stations, geo_stations,
        zone_weights, station_memberships,
    )
    print(f"   {len(training_df)} training rows, {N_ZONES} zones")
    early_stopping = EARLY_STOPPING_PATIENCE is not None
    if early_stopping:
        # Boosting rounds are chosen on whole held-out spatial folds of the frozen
        # manifest, as in cross-validation; stations outside it always train.
        manifest = load_fold_manifest(FOLD_MANIFEST_PATH)
        fold_of = manifest[manifest["included"]].set_index("canonical_station_id")["spatial_fold"]
        training_df["spatial_fold"] = training_df["station_id"].map(fold_of)
    t0 = time.time()
    models = train_all(training_df, MODEL_DIR, vars=args.vars, early_stopping=early_stopping)
    print(f"   models trained: {len(models)} total ({time.time()-t0:.0f}s)")

    # ── 9. Predict at Delos ──────────────────────────────────────────────────
    print("━━ 9/9  Predicting at Delos grid (zone-ensemble)")
    t0 = time.time()
    output_path = OUT_DIR / "delos_downscaled.zarr"
    # Donor pool for the precipitation EQM: paired (obs, CERRA) per station-day,
    # so predict.py can fit the QM(CERRA→obs) transfer and blend with the model.
    donors = precip_donor_pairs(stations, cerra_stations)
    predict_delos(
        cerra_delos, geo_delos, MODEL_DIR, output_path,
        delos_memberships=delos_memberships,
        donor_obs=donors["prcp_mm"].to_numpy(),
        donor_cerra=donors["cerra_precip"].to_numpy(),
        donor_doy=pd.to_datetime(donors["date"]).dt.dayofyear.to_numpy(),
        precip_calibration=calibration,
        realisations_path=DELOS_PRECIP_REALISATIONS_PATH,
        n_realisations=PRECIP_N_REALISATIONS,
    )
    print(f"   output written to {output_path} and {DELOS_PRECIP_REALISATIONS_PATH} "
          f"({time.time()-t0:.0f}s)")


def _precip_calibration() -> pdist.Calibration:
    """
    Fit the precipitation calibration on the Step 2 out-of-fold predictions
    (config.PRECIP_CALIBRATION_OOF) and record it beside the models.
    """
    if not PRECIP_CALIBRATION_OOF.exists():
        raise SystemExit(f"PRECIP_CALIBRATION_OOF does not exist: {PRECIP_CALIBRATION_OOF}. "
                         "precip_point needs the out-of-fold predictions of a full Step 2 run.")
    oof = pd.read_parquet(PRECIP_CALIBRATION_OOF,
                          columns=["station_id", "date", "obs_prcp_mm", "precip_occ_prob",
                                   *pdist.WET_COLUMNS])
    calibration = fit_precip_calibration(oof)
    record = {"source_oof": str(PRECIP_CALIBRATION_OOF), **pdist.calibration_to_dict(calibration)}
    (MODEL_DIR / "precip_calibration.json").write_text(json.dumps(record, indent=1))
    print(f"   precipitation calibration from {PRECIP_CALIBRATION_OOF.name}: "
          f"tail xi {calibration.tail.xi:+.3f} scale {calibration.tail.scale:.3f}, phi {calibration.phi:.3f}")
    return calibration


if __name__ == "__main__":
    main()
