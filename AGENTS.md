# AGENTS.md — Delos ungauged-site climate downscaling

This file is the complete, self-contained description of this repository for
coding agents and contributors who arrive with no prior context. It explains
what the project is for, how the code is organised, the contracts every module
relies on, what has been measured so far, and what is still open.

- `README.md` is the human quick-start: installing, configuring and running.
- This file is the reference: design, conventions, results and research plan.
- **Precedence when sources disagree: the code, then this file, then the README.**
- The station archive is a separate repository with its own `AGENTS.md`, which is
  authoritative for anything inside the archive (identity, QC, consolidation,
  homogeneity): <https://github.com/gntag/station-archive>.

Last full update: **7 December 2026**.

---

## 0. Summary

| | |
|---|---|
| Target | Delos, a ~5 km² uninhabited archaeological island in the Cyclades (lat ≈ 37.38–37.41, lon ≈ 25.26–25.28). No meteorological station. |
| Output grid | 516 points on a regular 3-arc-second lattice (0.000833°, ≈ 74 m E–W × 93 m N–S) |
| Variables | daily tmean, tmin, tmax (°C), relative humidity (%), precipitation (mm), mean wind (m/s), gust (m/s) |
| Historical reference | 1985–2005, from LightGBM models that learn the correction to CERRA reanalysis at regional stations, from CERRA predictors and static geography |
| Training truth | ~1,200 regional stations (ECA&D, GHCN-Daily, GSOD, and RH derived from GSOD dew point) consolidated by the companion `station-archive` package |
| Precipitation products | a daily point series (the median of a calibrated predictive distribution) and 50 daily realisations that carry the wet-day frequency, totals and extremes (§7) |
| Projections | 7 CORDEX EUR-11 GCM–RCM pairs, historical / RCP4.5 / RCP8.5 to 2100, bias-adjusted with EQM against the reference |
| Impacts (beta) | carbonate-stone recession, freeze-thaw cycles and salt-crystallization cycles for the marble monuments |
| Evaluation | grouped spatial-fold cross-validation (15 geographic folds), out-of-fold only, scored against raw CERRA |
| Current state | production model chosen on 7 Dec 2026 from the 15-fold comparison (§12.1) and the reference regenerated with it (§12.3); the CORDEX bias correction and the damage indices were not re-run and still rest on the June 2026 reference (§15) |
| Headline result | out of fold, at all 1,168 stations: the model beats raw CERRA for tmean, tmin, tmax, the diurnal range, RH, wind and precipitation (point product −0.28 mm/day MAE), and is on par for gust; at the low coastal Aegean stations most like Delos it is better or on par for every variable |

---

## 1. Goal and scientific framing

### 1.1 What the project produces

1. **A historical reference climate for Delos (1985–2005).** LightGBM models
   learn `station observation = f(CERRA predictors, geography, season)` at
   regional stations. They are then applied at the 516 Delos points, which have
   no observations.
2. **Climate projections to 2100.** CORDEX EUR-11 output is interpolated to the
   same 516 points and bias-adjusted against the historical reference.
3. **Material-damage indices (beta).** Daily climate is turned into weathering
   indices for the site's open-air marble.

### 1.2 The central difficulty

All 516 points fall inside **one or two native CERRA cells** (~5.5 km). CERRA
predictors are therefore nearly identical across the island, and **every bit
of within-island variation comes from static geographic features** (elevation,
coast distance, fetch, terrain). That fact drives most design decisions:

- geography is a first-class predictor, and its derivation must be identical
  at stations and on Delos;
- models are weighted towards stations that resemble Delos (low, coastal,
  insular);
- DEM-derived terrain features exist only inside the Delos DEM, so stations
  carry neutral values for them and the model learns little from them.

### 1.3 What counts as truth

- **Station observations are the truth at their own locations.**
- **CERRA is a predictor, never truth.** Gridded products are never called
  observations.
- **The Delos field is a modelled estimate with uncertainty**, not an
  observation. Validation is therefore always done in station space, on stations
  the model did not see.

---

## 2. Repository map

### 2.1 Companion repository: station-archive

Station data is not built here. The separate MIT-licensed
[`station-archive`](https://github.com/gntag/station-archive) package downloads
ECA&D, GHCN-Daily, NOAA GSOD and Copernicus C3S land records. It reconciles them
into one canonical station identity each, picks one value per station, day and
variable by a per-variable source priority, and keeps full lineage. It also
layers QC flags, homogeneity flags and reviewed elevation overrides on top.

- This repository needs the **package installed** (`pip install -e <checkout>` or
  `pip install git+https://github.com/gntag/station-archive.git`), because
  `archive_ingest.py` imports its definitions.
- It also needs a **built archive on disk** at `config.STATION_ARCHIVE_DIR`. The
  archive data is never committed anywhere: ECA&D data is licensed for
  non-commercial research and education only.
- The fold manifest and Step 2 outputs are written under the archive's
  `derived/` directory.

### 2.2 Layout and the `downscaling/` library

The code is three namespace packages (no `__init__.py`), always run from the
repository root:

- `downscaling/`: the library and the configuration.
- `projections/`: the CORDEX chain (extraction, bias adjustment, ensemble
  statistics, maps). Run as `python -m projections.<script>`.
- `impacts/`: the consumers of the climate results (the beta damage indices and
  the sea-level figure). Run as `python -m impacts.<script>`.

The root holds the entry points that build and evaluate the reference. The root
`pytest.ini` puts the repository root on the path for the tests.

| Module | Role | Key entry points |
|---|---|---|
| `config.py` | Every path and knob. **Gitignored**; created from `config_template.py`. | — |
| `archive_ingest.py` | The **only** read path to station data. Pivots the archive's long table to one row per station-day, layers elevation overrides at read time, attaches homogeneity flags. | `load_station_observations`, `attach_homogeneity_flags`, `find_pinnable_duplicate_pairs` |
| `cache.py` | Id-keyed caches for CERRA and geo features, shared by every script. Computes only the ids that are missing, that moved by more than 1e-4° (a `<stem>_coords.parquet` record stores each id's lat/lon) or that lack a column the extractor now returns. Year range, extraction method and the geo feature version (`GEO_CACHE_VERSION`, now 3) are in the file name; elevation is always taken from the caller. Also the one loader of the Delos grid. | `cerra_at(locs, kind, …, nearest_cell=False)`, `geo_at(locs, kind)`, `cached_by_id`, `load_delos_points`, `station_locations` |
| `cerra_extract.py` | CERRA → arbitrary points: 4×4 patch, Delaunay + CloughTocher2D cubic interpolation, land-sea-mask-aware "island patching", daily aggregation, u10/v10 from speed + direction. The static terrain (`cerra_elev_m`, aspect) comes from the same cells as the predictors; sea cells carry no aspect. A missing year, month, file, land-sea mask or orography raises, and so do overlapping files. | `extract_all(cerra_dir, locs[id,lat,lon], y0, y1, nearest_cell=False)`, `extract_cerra_static` |
| `geo_features.py` | Static predictors from the S2Coast shoreline and a DEM, and the one aspect convention (§8). | `compute_geo_features(locs[id,lat,lon,elevation_m])`, `aspect_components` |
| `similarity.py` | Soft zone memberships and per-zone donor similarity weights. | `compute_zone_memberships`, `compute_zone_similarity` (`compute_similarity` is legacy, tests only) |
| `train.py` | The single definition of the derived features, the variable sets and targets (incl. the diurnal range and skew), residual learning over CERRA, spatially grouped early stopping, LightGBM training, and the feature stamp written beside every model set. | `add_derived_features`, `build_training_df`, `train_all`, `inner_validation_splits`, `ALL_VARS`, `RESIDUAL_BASELINE`, `feature_stamp` |
| `predict.py` | Zone-ensemble prediction with the residual baselines added back, tmin/tmax rebuilt from mean, range and skew, and the physical constraints, shared by production and cross-validation; the precipitation point product and realisations; the former QM blend; Zarr writers. Refuses models whose feature stamp differs from the current features. | `predict_rows`, `reconstruct_extremes`, `apply_constraints`, `load_models`, `predict_delos` |
| `realisations_store.py` | The one reader of the precipitation realisations store: checks its days against the daily Zarr and its shape; detects a point-product `precip_mm` (§7). Zarr and NumPy only, for the CORDEX server. | `read_realisations`, `is_point_product` |
| `precip_distribution.py` | The predictive distribution of daily precipitation (dry mass, wet-day quantiles, GPD tail), its out-of-fold calibration (isotonic occurrence map, wet-level map, AR(1) φ), the point product (median), realisations, CRPS and PIT (§7). | `fit_calibration`, `point`, `realisations`, `crps`, `pit`, `calibration_to_dict` |
| `bias_correct.py` | EQM library: single-point and vectorised grid fit/apply, day-of-year windows, 360→365-day mapping, the complete-year filter, seasonal precipitation QM, the blended precipitation estimator. | `fit_eqm`, `apply_eqm`, `fit_eqm_grid`, `apply_eqm_grid`, `complete_years`, `seasonal_precip_eqm`, `fit_seasonal_precip_transfers`, `blended_precip_eqm` |
| `maps.py` | Map figures: S2Coast coastline (Natural Earth fallback), grid reconstruction, shared style. | `coastline_segments`, `values_to_grid`, `edges_from_centers`, `apply_map_style` |
| `fold_manifest.py` | Frozen fold assignment: KMeans on cos(lat)-scaled coordinates, union-find pinning of duplicate-risk pairs. | `build_fold_manifest`, `load_fold_manifest` |
| `fold_sizing.py` | The measurement behind `N_SPATIAL_FOLDS`: decorrelation distance against held-out separation. | `python -m downscaling.fold_sizing` |
| `oof.py` | Grouped spatial-fold CV runner writing the common out-of-fold (OOF) schema, with per-fold checkpoint/resume and `--folds`/`--vars` subset runs. Predicts through `predict.predict_rows`, so it scores the production estimator; resumes only checkpoints with the current feature stamp. Fits the precipitation calibration on OOF rows (nested by fold in CV). | `run_grouped_cv`, `predict_oof`, `add_precip_point`, `fit_precip_calibration`, `add_precip_eqm`, `precip_donor_pairs`, `zone_features` |
| `metrics.py` | Station- and region-weighted core metrics, per-variable guardrails, paired station-block bootstrap CIs. | `compute_metric_table`, `compute_guardrails`, `paired_bootstrap_ci` |
| `validation_config.py` | Thresholds and environment groups for the legacy LOOCV script. | — |
| `plt_config.py` | Figure output paths and styles for the projection and sea-level figures (input paths live in `config.py`). **Gitignored**; from `plt_config_template.py`. | — |
| `data/elevation_overrides.csv` | Offline fallback copy of the archive's reviewed elevation overrides. | — |

### 2.3 Scripts

| Script | Purpose |
|---|---|
| `run_pipeline_cerra_downscaling.py` | Train on all stations and predict the Delos reference (9 steps, see §3). |
| `post_processing_cerra_downscaling.py` | Quantile Zarr → daily best-estimate Zarr + PNG maps. |
| `run_step2_lightgbm_baseline.py` | Step 2 benchmark of a model specification: fold manifest, grouped spatial CV (`--folds`, `--vars`, `--out-dir`, `--model-name`), `precip_point`, metric and guardrail tables. |
| `run_step2_compare.py` | A candidate's OOF against raw CERRA and a baseline's OOF: station-mean MAE and bias, paired station-block bootstrap 90 % CIs, for all stations, the low coastal Aegean stations and those within 150 km of Delos (§11.4). |
| `run_loocv_validation.py` | Legacy per-station and environment-group LOOCV (§11.3). |
| `projections/cordex_extract.py` | CORDEX → Delos points (server). Reuses the CERRA patch code; RH from huss + psl (Magnus) for models without `hurs`; keeps the source calendar. |
| `projections/cordex_bias_correct.py` | EQM of CORDEX against the daily reference (server). |
| `projections/ba_postprocessing.py`, `projections/plot_ba_data.py` | Ensemble statistics and 7-panel projection maps. |
| `projections/run_log.py` | Shared run loop of the two CORDEX scripts: per-run log, disk check, per-model failures collected and reported with a non-zero exit. |
| `impacts/damage_functions.py`, `impacts/damage_postprocessing.py`, `impacts/damage_postprocessing_cordex.py` | Beta damage-function experiment (§14). |
| `impacts/plot_delos_sealevel.py` | Sea-level exposure figure (DEM only; uses no pipeline output). |
| `cerra_data/cerra_data.py`, `land_mask/download_land_masks.py`, `raster/delos_mapzen_s2coast.py` | Acquisition: CERRA, land-sea masks, the Delos DEM. They exit non-zero when any download fails. |

### 2.4 What is deliberately not in the repository

- `downscaling/config.py`, `downscaling/plt_config.py`: machine-specific config.
- The Delos grid CSV (`aurehly_PCs_dilos*.csv`, columns `lon`, `lat`, `VALUE` =
  elevation in m) is private. `raster/fix_elevation.py` (local, gitignored)
  samples `VALUE` from the DEM.
- The ignore rules themselves: `.gitignore` is kept local (listed in
  `.git/info/exclude`), so a fresh clone carries no ignore rules. Never run
  `git add -A` in a clone that holds data, `config.py` or the private grid CSV.
- All data, caches, models and outputs.
- The damage experiment's working notes (summarised in §14).

---

## 3. Data flow

```text
ACQUISITION
  cerra_data/cerra_data.py          CDS → cerra_data/<var>/<year>/*.nc  (+ orography/)
  land_mask/download_land_masks.py  CDS → land_mask/cerra_lsm.nc, sftlf_<model>.nc
  raster/delos_mapzen_s2coast.py    Mapzen terrain tiles → raster/delos_mapzen_s2coast.tif
  station-archive (separate repo)   ECA&D / GHCN-D / GSOD / C3S → STATION_ARCHIVE_DIR

HISTORICAL REFERENCE  (run_pipeline_cerra_downscaling.py)
  1 archive_ingest.load_station_observations     station-days + override elevations
  2 cache.cerra_at(stations)                     CERRA at stations
  3 cache.cerra_at(delos)                        CERRA at the 516 points
  4-5 cache.geo_at + extract_cerra_static        geography + CERRA terrain
  6 similarity.compute_zone_memberships          stations and Delos
  7 similarity.compute_zone_similarity           per-zone donor weights
  0 oof.fit_precip_calibration                   on PRECIP_CALIBRATION_OOF → models/precip_calibration.json
  8 train.build_training_df → train.train_all    71 boosters → downscaling/models/
  9 predict.predict_delos                        → output/delos_downscaled.zarr (incl. precip_point)
                                                 + DELOS_PRECIP_REALISATIONS_PATH (50 members)
  post_processing_cerra_downscaling.py --both    → output/delos_downscaled_daily.zarr + maps

EVALUATION
  run_step2_lightgbm_baseline.py   fold manifest → grouped CV → precip_point → OOF parquet + metrics
  run_step2_compare.py             candidate OOF vs CERRA and a baseline OOF, paired CIs
  run_loocv_validation.py          legacy LOOCV (R²/RMSE/bias, POD/FAR/CSI)

PROJECTIONS  (server; python -m projections.<script>)
  cordex_extract          → {model}_{scenario}.nc at the 516 points
  cordex_bias_correct     EQM vs delos_downscaled_daily.zarr → CORDEX_BC_DIR/{model}_bc_{scenario}.nc
  ba_postprocessing       → CORDEX_BC_DIR/ba_<var>.csv (ensemble means per period) → plot_ba_data

IMPACTS  (beta; python -m impacts.<script>)
  damage_postprocessing          daily Zarr → delos_damage_indices.zarr
  damage_postprocessing_cordex   CORDEX_BC_DIR/{model}_bc_*.nc → {model}_damage_{scenario}.nc
  plot_delos_sealevel            DEM → sea-level exposure figure
```

---

## 4. Configuration

`downscaling/config.py` is created from `config_template.py` and differs only in
machine paths. Knobs that change results:

| Knob | Value | Meaning |
|---|---|---|
| `YEAR_START`, `YEAR_END` | 1985, 2005 | Calibration window everywhere (CERRA, training, EQM). |
| `VARIABLE_CERRA_FEATURES` | per variable | CERRA predictors (§5). |
| `GEO_FEATURES`, `VARIABLE_GEO_FEATURES` | per variable | Static and seasonal predictors (§5). |
| `QUANTILES`, `EXTRA_QUANTILES` | [0.1, 0.5, 0.9], [0.95, 0.99] | Extras are precipitation only. |
| `EXTREME_SAMPLE_WEIGHT` | 6.0 | Weight on wet days above the wet-day P95 for precipitation p90/p95/p99. |
| `MONTHLY_LAPSE_RATES` | −4.5 … −6.5 K/km | For `lapse_correction_c`. |
| `ZONE_DEFINITIONS`, `ZONE_COAST_MAX_KM` = 1.0 (log1p-km), `ZONE_ELEV_MAX_M` = 110 | 4 zones | N-Coastal, S-Coastal, Ridge, Transitional. |
| `RESIDUAL_BASELINE` | tmean, tmin, tmax, rh, wind, gust, dtr, skew → their CERRA columns | Variables learnt as a correction to CERRA (§6). Precipitation is not a residual. |
| `EARLY_STOPPING_PATIENCE`, `INNER_VALIDATION_FRACTION`, `INNER_VALIDATION_SPLITS` | 50, 0.2, 3 | Spatially grouped early stopping of the residual models (§6); `None` disables it. |
| `RH_FROM_DEWPOINT` | True | Train RH also on the archive's `hurs_dewpoint` rows, flagged `rh_definition = 1` (§6). |
| `PRECIP_OCCURRENCE_MM` | 0.1 | The one wet-day threshold: occurrence model, distribution and realisations, EQM wet-day correction (reference and CORDEX), wet-day guardrail, freeze-thaw gate. |
| `PRECIP_CALIBRATION_OOF` | the `oof_<name>.parquet` of the chosen Step 2 run (`combined_es3_5277c23`) | Out-of-fold rows the precipitation calibration is fitted on (§7). Must come from the production model specification. |
| `DELOS_PRECIP_REALISATIONS_PATH`, `PRECIP_N_REALISATIONS` | a data-drive path, 50 | The precipitation realisations store (§7); ~0.8 GB. |
| `PRECIP_EQM_*` | enabled, ±45 d window, 30 d step (13 centres), min 30 wet donors, blend 0.6 | The former production blend `precip_best_eqm`, still written and scored as a comparison (§7). |
| `STATION_ARCHIVE_DIR`, `ELEVATION_OVERRIDES_PATH`, `FOLD_MANIFEST_PATH` | under the archive root | The archive is authoritative for overrides. |
| `CACHE_DIR` | a large drive | Shared CERRA/geo caches (several GB). |
| `VALIDATION_DIR` | a large drive | Legacy LOOCV outputs. |
| `N_SPATIAL_FOLDS`, `FOLD_MANIFEST_SEED` | 15, 0 | Read only when the manifest is **built**; an existing manifest is loaded as is. |
| `STATION_BBOX` | 33–43 N, 11–32 E | **Not applied by default**: the stations in the 2° buffer are wanted as training evidence. |
| `CORDEX_*` | 7 models; HadGEM2 = 360-day; 5 models carry `hurs` | Server branch. `CORDEX_BC_DIR` is the one directory of bias-corrected files, for the writer and every reader. |
| `DAMAGE_*` | Naxian marble, output paths | Beta damage experiment. |

**Author's deployment** (useful when working on that machine): code on `G:\Dilos`
(the drive is nearly full, so never write large outputs there), caches in
`E:\Dilos\cache`, run logs and backups in `E:\Dilos\runs` and `E:\Dilos\backup_*`,
station archive at `E:\station_archive`. The local `config.py` points `OUT_DIR`
and `MODEL_DIR` at the production of 7 Dec 2026,
`E:\Dilos\production_2026-12-07\{output,models}`; the realisations are in
`E:\Dilos\output`. The CORDEX branch runs on a separate
Linux server whose raw CORDEX archive is read-only; never write into it.

---

## 5. Feature contract

Rows are station-days (training) or point-days (prediction). Per-variable
feature list = `VARIABLE_CERRA_FEATURES[var] + VARIABLE_GEO_FEATURES[var]`,
filtered to the columns present.

| Variable | CERRA predictors | Geo set |
|---|---|---|
| tmean | cerra_tmean, cerra_wind, u10, v10 | full `GEO_FEATURES` |
| tmin / tmax | cerra_tmin / cerra_tmax, cerra_tmean, u10, v10 | full `GEO_FEATURES` |
| dtr (diurnal range) | cerra_dtr, cerra_tmax, cerra_tmin, cerra_tmean, cerra_wind, cerra_rh, cerra_precip, u10, v10 | full `GEO_FEATURES` |
| skew (position of tmean in the range) | cerra_skew, cerra_dtr, cerra_tmean, cerra_wind, cerra_rh, cerra_precip, u10, v10 | full `GEO_FEATURES` |
| rh | cerra_rh, cerra_tmean, u10, v10 | full `GEO_FEATURES` + `rh_definition` |
| precip | cerra_precip, cerra_rh, cerra_wind, u10, v10 | `_GEO_PRECIP` |
| wind | cerra_wind, cerra_tmean, u10, v10 | `_GEO_WIND` |
| gust | cerra_gust, cerra_wind, u10, v10, gust_factor_cerra | `_GEO_WIND` |

- `GEO_FEATURES` = month_sin/cos, lat, lon, elevation_m, delta_elev_m,
  lapse_correction_c, coast_dist_km, is_island, 8 × fetch,
  cerra_northness/eastness, dem_northness/eastness, dem_slope_deg, tpi_500m,
  tpi_2000m, svf.
- `_GEO_PRECIP` = month_sin/cos, lat, lon, elevation_m, coast_dist_km, is_island,
  8 × fetch. `_GEO_WIND` = the same plus `wind_terrain_align`. These sets have no
  lapse term and no DEM terrain. Those features caused "elevated = drier/calmer"
  artefacts and were deep extrapolation: no training station resembles a 113 m
  hill under 1 km from the sea.
- **Derived features are defined once**, in `train.add_derived_features`, and
  every path (training, Delos prediction, cross-validation, LOOCV) calls it. They
  are:
  - month_sin/cos;
  - `delta_elev_m = elevation_m − cerra_elev_m`;
  - `lapse_correction_c = delta_elev_m × lapse[month] / 1000`;
  - `gust_factor_cerra = clip(gust / wind, 1, 10)`;
  - `wind_terrain_align = u10·dem_eastness + v10·dem_northness`;
  - `cerra_dtr = max(cerra_tmax − cerra_tmin, 0.5 °C)` and
    `cerra_skew = clip((cerra_tmean − cerra_tmin) / cerra_dtr, 0.02, 0.98)`;
  - `rh_definition`: 0 for ECA&D daily-mean RH (and always 0 at Delos), 1 for
    RH computed from GSOD's daily mean temperature and dew point.
- **Derived targets** (`train.add_target_columns`, from the station's own three
  values): `dtr_c = tmax − tmin` (where > 0) and
  `skew_frac = (tmean − tmin) / dtr_c`. A station that reports tmean as the
  tmin/tmax midpoint on more than 90 % of its days (82 of 709 stations in the
  18 Oct archive) carries no skew information and gets no skew target.
- DEM features exist only inside the Delos DEM extent. Every station falls back
  to neutral values (0; svf = 1), so treat DEM features as weakly identified.
  `wind_terrain_align` is therefore 0 at every station.
- **Aspect convention** (`geo_features.aspect_components`, used for both the
  CERRA orography and the DEM): aspect is the direction a slope faces
  (downslope); northness = cos(aspect), eastness = sin(aspect); +1 = north- or
  east-facing; 0 on flat ground. CERRA sea cells (land-sea mask) carry no
  aspect. Station `cerra_northness` and Delos `dem_northness` therefore mean the
  same thing in the zone memberships. DEM features are read from the pixel that
  contains the point (before 28 Nov 2026 the lookup rounded, which picked the
  neighbouring pixel at 392 of the 516 Delos points).

---

## 6. Models

- **Residual learning (since 4 Dec 2026).** Every variable in
  `RESIDUAL_BASELINE` (tmean, tmin, tmax, rh, wind, gust, dtr, skew) learns
  `obs − CERRA`, and `predict.predict_rows` adds the CERRA value back before
  the constraints. The diurnal range is learnt in log space and the skew in
  logit space (`train.TARGET_TRANSFORM`). The trees model only the correction,
  so they no longer rebuild CERRA's own day-to-day variability, which had
  compressed it (RH variance ratio 0.85, gust 0.64 against CERRA's 0.93 and
  0.96). A prediction far outside the training range follows CERRA.
- **Spatially grouped early stopping** of the residual models. Up to three
  disjoint sets of whole training folds (each ≥ 20 % of a variable's rows,
  `train.inner_validation_splits`) are held out in turn; each fit stops after
  50 rounds without improvement; the median of the three best rounds is used
  to refit on all training rows. A correction that does not generalise across
  regions shrinks towards CERRA. Precipitation is never early-stopped: a
  single held-out region had cut its boosters to 7–41 trees and raised its
  error by 0.4 mm/day on a development fold. Production uses the frozen fold
  manifest the same way.
- **tmin and tmax from the diurnal range (Lange 2019).** Two more zone models
  predict the range `dtr` and the skew `s = (tmean − tmin) / dtr` (p50 only).
  The production extremes are rebuilt as `tmin_rec = tmean − s·dtr` and
  `tmax_rec = tmean + (1 − s)·dtr`, so tmin ≤ tmean ≤ tmax holds by
  construction. The direct tmin/tmax quantile models remain for their p10/p90
  spread.
- **RH also from dew point.** With `RH_FROM_DEWPOINT`, RH trains on the
  archive's `hurs_dewpoint` rows too (RH of GSOD's daily mean temperature and
  dew point; 109 stations without ECA&D RH, 20 of them low coastal Aegean,
  against 5 before). They are separate rows flagged `rh_definition = 1`; the
  model learns the definition offset, and Delos is predicted with
  `rh_definition = 0`. No observation is adjusted (§9, invariant 1).
- **Temperature, RH, range and skew: a 4-zone ensemble.**
  - For zone *k*, each station's sample weight = `similarity_k × membership_k`,
    normalised to mean 1.
  - `similarity_k` is a product of Gaussian kernels (IQR bandwidth) on elevation,
    log1p coast distance and monthly CERRA tmean climatology. Each is measured
    against the membership-weighted Delos centroid of zone *k*, × 1.5 for island
    stations.
  - Memberships are Gaussian in (coast_norm, elev_norm, northness); stations use
    `cerra_northness`, Delos uses `dem_northness`.
  - The prediction is the membership-weighted average of the zone models.
    Files: `{var}_p{10,50,90}_zone{k}.txt`.
  - Zones 0 and 1 ("N-Coastal", "S-Coastal") are north- and south-facing
    shorelines in the §5 aspect convention.
- **Precipitation, wind and gust: one pooled, unweighted model each.** Splitting
  them by zone only added variance on an island this small.
  - Wind and gust: `{var}_p10/p50/p90` plus `{var}_mean` (L2 loss, larger trees).
  - Precipitation: `precip_occ` (P(> 0.1 mm)), wet-day `precip_p10…p99` and
    `precip_mean` (Gamma objective).
- 71 boosters in total: 4 zones × 3 quantiles for tmean, tmin, tmax and RH (48),
  4 zones × p50 for dtr and skew (8), 7 for precipitation, 4 each for wind and
  gust.
- Hyperparameters: `_LGB_BASE` (learning rate 0.05, 63 leaves, 500 rounds) and
  `_LGB_MEAN` (127 leaves, 800 rounds).
  - Training is deterministic (`deterministic=True`, `force_row_wise=True`,
    `seed=0`): the same data and parameters give the same boosters, so a re-run
    differs from an earlier one only through its inputs. Runs before 28 Nov 2026
    were not reproducible. There is no row subsampling: the former
    `subsample=0.8` never acted (LightGBM bags only with `bagging_freq > 0`) and
    was removed.
  - `train_all` writes a feature stamp (`FEATURE_STAMP`: geo cache version,
    derived-feature version, hash of the feature lists) into the model directory.
    `predict.load_models` refuses a directory without the current stamp, and a
    partial retrain (`--vars`) refuses a directory built on other features: after
    a feature change, retrain every variable.
  - **Gotcha:** `n_estimators` is a LightGBM alias that overrides
    `num_boost_round`, so it is always popped before `lgb.train`.
  - `fast=True` means 20 rounds, for tests and development only.
- `train_all` deletes a variable's old booster files before writing new ones,
  also when it skips a variable (with a warning), so a stale booster can never be
  loaded. `predict.load_models` raises on a booster it cannot read.
- Post-prediction constraints (`predict.apply_constraints`, applied in production
  and in cross-validation alike):
  - RH clipped to [0, 100], wind and gust ≥ 0;
  - tmin and tmax clamped to tmean per quantile (tmin ≤ tmean ≤ tmax; the
    rebuilt `tmin_rec_p50`/`tmax_rec_p50` need no clamp);
  - p10 ≤ p50 ≤ p90, by sorting.
- **Production daily estimates** (`post_processing_cerra_downscaling.py`, chosen
  on 7 Dec 2026 from §12.1): `tmean_p50`, `tmin_rec_p50`, `tmax_rec_p50`,
  `rh_p50`, `wind_p50`, `gust_p50` and `precip_point`. The p50 is what daily
  absolute error rewards; the former wind and gust choice, the L2 mean, scored
  worse.

---

## 7. Precipitation: the point product and the realisations

Since 7 Dec 2026 precipitation is delivered as two products drawn from one
predictive distribution (`precip_distribution.py`). The hurdle models already
define it for every point-day:

```text
P(Y = 0)     = 1 − p                        p = precip_occ_prob, recalibrated
Y | wet      Q_wet(τ): linear from 0.1 mm through the wet-day quantile models
             p10 … p99 (made non-decreasing), generalized Pareto tail above p99
             with σ = scale · q95 and one (ξ, scale) for all rows
```

- **Calibration** (`fit_calibration`, fitted on out-of-fold rows only):
  - an isotonic map of the occurrence probability onto observed wet frequency;
  - the GPD tail, on observed excesses over each row's p99, normalised by its q95;
  - a wet-level map: the training wet-day quantile models are not calibrated
    quantiles (p90–p99 upweight extreme days), so the corrected Q_wet(τ) reads
    the raw quantile function at H⁻¹(τ), H the distribution of the raw wet PIT;
  - φ, the lag-1 correlation of a Gaussian AR(1) copula, chosen so that
    consecutive wet days occur as often as observed.
  Production fits it on `PRECIP_CALIBRATION_OOF` (the 15-fold OOF of the chosen
  model specification) and records it in `models/precip_calibration.json`; the
  7 Dec fit gives ξ = 0.49, scale = 0.50, φ = 0.51 (the 15 per-fold fits span
  ξ 0.45–0.56, φ 0.49–0.53). In cross-validation (`oof.add_precip_point`) each
  fold is scored with a calibration fitted on the other folds only.
- **Point product `precip_point`** = the predictive median: 0 when p ≤ 0.5,
  else Q_wet(1 − 0.5/p). It is the best daily series under absolute error
  (Gneiting 2011), and `precip_mm` in the daily Zarr. As a median it rains on
  too few days and has no extremes: never take totals, wet-day counts or
  extremes from it.
- **Realisations** (`PRECIP_N_REALISATIONS` = 50, `DELOS_PRECIP_REALISATIONS_PATH`,
  array `precip` of shape time × point × member, float32, fixed seed): each
  member draws its daily level from the AR(1) copula, and every Delos point
  shares each day's level, so a member is a spatially coherent island field.
  They carry the wet-day frequency, totals, spells and extremes, and are the
  precipitation input of the historical damage indices (§14, since 8 Dec 2026)
  and the precipitation truth of the CORDEX bias correction (§13, since
  10 Dec 2026). `downscaling/realisations_store.py` reads them for both and
  refuses a store on other days than the daily Zarr.
- **Why not a single series.** Quantile mapping or the former blend inflate one
  series to restore the distribution, which costs point skill (Maraun 2013);
  drawing from the predictive distribution does not (Wong et al. 2014). Out of
  fold the point product beats CERRA by 0.28 mm/day MAE and the realisations
  have the right wet-day frequency, where CERRA and the blend rain on 1.5–2× too
  many days (§12.1).

The former production blend is still computed and stored, as a comparison:

```text
precip_best      = occ_prob × precip_mean                     (hurdle mean)
precip_best_eqm  = 0.6 · QM_seasonal(CERRA → obs) + 0.4 · precip_best
```

- `QM_seasonal` (`bias_correct.fit_seasonal_precip_transfers` +
  `blended_precip_eqm`) is interpolation quantile mapping with a wet-day
  correction (Gudmundsson et al. 2012) at `PRECIP_OCCURRENCE_MM` = 0.1 mm,
  with transfers at day-of-year centres every 30 days from station (obs, CERRA)
  donor pairs within ±45 days (all-season fallback below 30 wet donors).
- In cross-validation the QM donors come from the training fold only.
- `post_processing_cerra_downscaling.py` falls back to `precip_best_eqm`, then
  to `occ × gamma-fitted E[P|wet]`, only for stores without `precip_point`.

---

## 8. Units and conventions that bite

- **`cerra_precip` is in mm.** CERRA `tp` is kg m⁻² (= mm). It meets observed
  `prcp_mm` with no conversion. A ×1000 "metres" conversion once existed and was
  wrong; it has been removed everywhere.
- CERRA `tp` is taken at the 00 Z step and shifted back one day. `fg10` is the
  daily maximum with the 00 Z step assigned to the previous day. Wind direction is
  averaged circularly before u/v are derived (meteorological "from" convention).
- **Aspect**: northness/eastness follow the facing (downslope) convention of
  §5, at both scales. Before 28 Nov 2026 the CERRA version assumed rows run
  southward (they run northward) and averaged longitude steps across the 360→0
  wrap, and the DEM version returned the upslope direction.
- `cerra_elev_m` is the mean orography of the cells the CERRA predictors come
  from: the 16 nearest land cells when the nearest cell is sea. At Delos that is
  about 98 m, against 2.5 m from the sea block used before 28 Nov 2026.
- `coast_dist_km` is stored as **raw km**; `similarity.py` applies log1p
  internally. The `fetch_*_km` columns **are** log1p(km), capped at 400 km,
  ignoring coast within 6.5 km (Delos itself; this excludes neighbouring Rhenia).
- Zarr `time` is int64 nanoseconds since the epoch, written with
  `.as_unit("ns").asi8`. `.asi8` alone returns whatever resolution pandas holds
  (possibly µs). Test fixtures must force `.as_unit("ns")`.
- HadGEM2 models use a 360-day calendar. EQM maps the model day-of-year with
  `map_360_to_365` for the truth lookup. Leap-year DOY 366 is clamped to 365.
- Station observation columns: `tmean_c, tmin_c, tmax_c, rh_pct, prcp_mm,
  wdsp_ms, gust_ms`. Archive variable names: `tas, tasmin, tasmax, hurs, pr,
  sfcWind, gust`.
- Canonical station IDs are `source:id` strings (`ecad:000060`,
  `c3s_land:GR000016716`, `gsod:16716099999`, `ghcnd:…`), never bare WMO numbers.
  `:` cannot appear in a Windows file name (NTFS would write an alternate data
  stream), so per-station files store it as `__`.

---

## 9. Invariants (do not break these)

1. **Observations are never adjusted by project code.** Where sources disagree,
   refuse the splice and leave the gap. A constant may only be applied to the
   exact source pair and variable it was measured on. (A 0.303 °C GSOD
   correction once violated this: measured on `tasmax`, applied to `tas`, against
   the wrong source pair and with the wrong sign. It was withdrawn.)
2. **Station data enters only through `archive_ingest.load_station_observations`.**
3. **Models read the frozen fold manifest and never invent a split. Every score
   comes from out-of-fold predictions.**
4. **CERRA is a predictor, never truth.** Gridded products are never called
   observations.
5. **Feature derivation is defined once** (`train.add_derived_features`) and
   used by training, prediction and validation (§5).
6. **Large caches, checkpoints and OOF arrays go on a data drive**, not the code
   drive.
7. **No credentials in tracked files. Licensed provider data never enters this
   repository.**
8. **To measure the effect of a data change, hold everything else fixed** (folds,
   hyperparameters, features) and separate "removed or changed observations"
   from "retrained model on shared observations" (§11.2).

---

## 10. Running and testing

```bash
pip install -r requirements.txt
pip install git+https://github.com/gntag/station-archive.git   # or -e <local checkout>
cp downscaling/config_template.py downscaling/config.py         # then edit paths

python run_pipeline_cerra_downscaling.py [--vars tmean precip ...]   # train + predict (~4 h)
python post_processing_cerra_downscaling.py --both                   # daily Zarr + maps
python run_step2_lightgbm_baseline.py --out-dir <E:...> --model-name <name>   # Step 2 (~30–40 h)
python run_step2_lightgbm_baseline.py --folds 6 8 9 11 12 ...       # development folds only
python run_step2_compare.py --baseline <oof> --candidate <oof> --out-dir <dir>  # §11.4
python -m downscaling.fold_sizing --folds 5 10 15 20                 # re-derive the fold count
python -m impacts.damage_postprocessing                              # beta damage indices
python -m projections.cordex_bias_correct                            # server: EQM of CORDEX
pytest -q                                                            # 439 tests, ~8 min
```

- The pipeline first fits the precipitation calibration on
  `PRECIP_CALIBRATION_OOF` and stops at once if that file is missing. After a
  change to the model specification, run Step 2 on all folds first and point
  the key at its new OOF parquet.
- Long runs go from a frozen git worktree on the data drive (its `config.py`
  copied, with absolute paths to the inputs), so editing the repository cannot
  change a running job.

Runtime notes (6-core i5, 64 GB RAM):

- The production pipeline (7 Dec 2026, BelowNormal, `OMP_NUM_THREADS=3`)
  takes 3.1 h of training and 24 min of prediction, the realisations
  included; post-processing takes a few minutes more.
- A Step 2 run takes about 2–5 h per fold (2.2–2.8 h for the 18 Oct model).
- PowerShell launchers: `Start-Process -PassThru` can report a null
  `ExitCode` for a process that succeeded (the 7 Dec chain stopped before
  post-processing for this reason). Read `$p.Handle` once right after starting,
  or judge success by the log and the outputs.
- `run_grouped_cv` checkpoints every fold: a `TRAINED` marker plus
  `oof.parquet`. After a crash, rerunning the same command reuses finished folds
  and retrains the interrupted one. **Move an old output directory aside before a
  fresh run**; checkpoints built on other features are refused (feature stamp,
  §6).

Test notes:

- `pytest.ini` sets the path and the four test folders (`downscaling/tests`,
  `impacts/tests`, `projections/tests`, `tests`).
- Tests that need local data skip when it is absent:
  - `test_archive_ingest.py` needs the `station_archive` package;
  - `test_geo_features.py` needs the S2Coast shapefile;
  - `test_wind_direction_pipeline.py::test_wind_direction_folder_present` needs
    local CERRA data.

Caches: moved stations need no manual check, because the cache recomputes any
id whose coordinates changed. The first run after 28 Nov 2026 recomputes every
geo feature (the geo cache is versioned, `geo_<kind>_v3.parquet`, because the
aspect, sea-cell, DEM-pixel and `cerra_elev_m` fixes change them) and needs a
full retrain (every existing model directory lacks the feature stamp). It adopts
the coordinates of an old CERRA cache once, with a warning.

After every archive rebuild, check the fold manifest.
`run_step2_lightgbm_baseline.py` stops if the manifest's station set no longer
matches the archive. Either rebuild it (delete the file) or mark data-less
stations `no_1985_2005_coverage` to keep the split comparable.

---

## 11. Evaluation design

### 11.1 Grouped spatial-fold cross-validation (current)

- **Folds.**
  - Stations are clustered into **15 geographic folds** (KMeans on
    cos(lat)-scaled coordinates, seed 0).
  - Suspected duplicate stations are pinned to one fold by union-find, so a
    physical station can never sit on both sides of a split.
  - The assignment is frozen in `<archive>/derived/fold_manifest.parquet` and
    read by every model.
  - Current manifest: **1,168 included stations**, folds of 12–301 stations.
    Excluded: 343 stations without 1985–2005 data and 35 duplicate-risk stations
    whose partner cannot be located.
- **Why 15 folds** (`fold_sizing.py`): folds must be wider than the distance over
  which stations still inform each other.
  - Monthly precipitation anomalies fall below r = 0.5 at 100–150 km. With 15
    folds, the median held-out station is ~106 km from the nearest training
    station.
  - **Temperature anomalies stay correlated (~0.6) even at 900 km**, so
    temperature scores measure interpolation among correlated sites, not
    extrapolation to unobserved terrain.
- **Why not per-station LOOCV.** At ~1,200 stations it means ~1,200 retrains per
  candidate, which this hardware cannot carry for neural models. The spatial
  folds double as the leave-region-out test.
- **Procedure.** For each fold:
  - train on all other folds;
  - predict the held-out stations with each station's own zone membership,
    through the same `predict.predict_rows` and constraints as production;
  - add `precip_best_eqm` with training-fold QM donors;
  - after every fold, add `precip_point` with a calibration fitted on the other
    folds' OOF rows (`oof.add_precip_point`; it needs at least two folds).
  - A fold with no training or no test rows stops the run.
- **Scoring** (`metrics.py`).
  - Core metrics: MAE, RMSE, mean bias, deseasonalised Spearman ρ (each
    station's monthly means removed) and the predicted/observed variability ratio.
  - Each is computed station-weighted (all rows pooled) and region-weighted (mean
    of per-fold metrics).
  - Every variable is scored by its production estimate (§6): `tmean_p50`,
    `tmin_rec_p50`, `tmax_rec_p50`, `rh_p50`, `wind_p50`, `gust_p50`.
  - Precipitation is scored three times: the point product `precip_point`
    (production), the hurdle mean `precip_best` and the former blend
    `precip_best_eqm`.
  - Guardrails:
    - temperature: TXx/TNn and P05/P95 bias;
    - precipitation: wet-day frequency, SDII, Rx1day and P95/P99 bias;
    - wind, gust and RH: P95/P99 bias.
- **Baseline.** Raw CERRA, cubic-interpolated to each station and scored on the
  same rows. It is the predictor itself, so a model that does not beat it adds
  nothing.

### 11.2 Measuring the effect of a data change

When the archive changes, re-run with the **same fold manifest**. Mark stations
that lost all data `no_1985_2005_coverage`; a KMeans rebuild would move other
stations between folds. Training is deterministic (§6), so the retraining effect
below carries no run-to-run noise. Then report three views:

1. each run's own headline metrics;
2. old vs new model on the rows whose observation is identical in both runs,
   with a paired station-block bootstrap 90 % CI (the retraining effect);
3. the old model's error on the rows the change removed (the evaluation-set
   effect).

The 18 Oct comparison scripts live outside the repository (in the author's run
directory). Their logic is the three views above.

### 11.3 Legacy LOOCV

`run_loocv_validation.py`:

- per-station LOOCV (`--delos-phase`) and environment-group LOOCV (`--env-phase`,
  4 groups × 6 stations, canonical IDs);
- annual and monthly R²/RMSE/bias on 13 indices;
- POD/FAR/CSI on 7 threshold events (`> threshold` convention);
- a nearest-cell CERRA baseline.

It was written for 126 GSOD stations. Phase 3 scores only files of current
archive stations. Since 28 Nov 2026 it uses the same code as §11.1:

- features from `train.build_training_df`, predictions from `oof.predict_oof`,
  so the scores are of the constrained production estimator;
- the held-out station's suspected duplicate partners (the pairs the fold
  manifest pins together) are kept out of its training set;
- the station snapshot is rebuilt when a station's coordinates or elevation
  differ from the canonical table;
- every index (means, totals, threshold counts, aridity, contingency events)
  pairs observation, prediction and CERRA on the days where all three exist; a
  period with no such day is missing, never 0. Gust, which GSOD reports only on
  gusty days, is the index this changes most;
- `precip_best_eqm` blends cubic-interpolated CERRA (column
  `cerra_precip_cubic`), as production does; the nearest-cell `cerra_*`
  columns are only the baseline. Phase 2 files written before 28 Nov 2026 lack
  that column and must be regenerated (`LOOCV_OVERWRITE`,
  `ENV_LOOCV_OVERWRITE` in `validation_config.py`).

### 11.4 Comparing a candidate (since 4 Dec 2026)

- **Development folds** 6, 8, 9, 11 and 12 hold every low coastal Aegean
  station (the Delos-like set) plus two other regions. They were chosen before
  any candidate ran; a candidate is screened on them (`--folds`, ~10–12 h) and
  only a full 15-fold run counts. A later full run reuses the development-fold
  checkpoints.
- **`run_step2_compare.py`** pairs a candidate's OOF with a baseline's OOF and
  raw CERRA on the same rows. Per station (≥ 365 days): MAE and bias of each
  estimate. Per subset: the mean of the station differences, with a 90 %
  station-block bootstrap CI (2,000 resamples). Subsets: all stations;
  `coastal_low_aegean` (≤ 5 km from the coast, ≤ 150 m, ≤ 400 km from Delos;
  36 stations); `within_150km` (11 stations).
- **No preset gate** (a departure from §16, decided by the user on
  4 Dec 2026): every candidate is shown against CERRA and the current model,
  for all stations and the Delos-like subset, and the user picks per variable.
- The precipitation distribution is scored by
  `E:\Dilos_Validation\precip_distribution_2026-12-07\precip_eval.py` (outside
  the repository): point MAE, CRPS, Brier scores at 0.1/1/20/50 mm, PIT, and
  the realisations' wet-day frequency, heavy-day counts, Rx1day and
  P(wet | wet yesterday) as ratios to the observations; calibration nested by
  fold.

---

## 12. Results

### 12.1 Final comparison of 7 Dec 2026 (post-fix code, 15 folds)

Two full 15-fold runs on the 4 Dec archive (with `hurs_dewpoint`), the frozen
manifest (1,168 stations, 3,265,603 OOF station-days), scored with
`run_step2_compare.py` (§11.4):

- **baseline** `lightgbm_postfix`: the code of 28 Nov 2026 (absolute targets,
  no early stopping, clamped tmin/tmax);
- **candidate** `combined_es3_5277c23` (commit 5277c23): residual learning,
  grouped early stopping of the residual models only, the diurnal range and
  skew models, and RH trained also on dew-point RH (§6). **Chosen for
  production by the user on 7 Dec 2026, for every variable.**

Station-mean MAE, and the candidate's paired differences (negative = better)
with 90 % station-block bootstrap CIs. "Delos-like" = the 36 low coastal Aegean
stations, all in the development folds, so their numbers equal the development
run's. RH is scored on ECA&D RH only.

| Variable (estimate) | Stations | CERRA MAE | Baseline MAE | Candidate MAE | Cand. − CERRA, all | Cand. − CERRA, Delos-like | Cand. − baseline, all | Cand. − baseline, Delos-like |
|---|---:|---:|---:|---:|---|---|---|---|
| tmean (°C, p50) | 421 | 1.252 | 1.117 | 1.126 | **−0.126** [−0.151, −0.101] | **−0.053** [−0.082, −0.025] | +0.009 [−0.004, +0.022] | −0.028 [−0.077, +0.019] |
| tmin (°C, rebuilt) | 452 | 1.632 | 1.549 | 1.514 | **−0.118** [−0.144, −0.093] | −0.037 [−0.120, +0.041] | **−0.034** [−0.052, −0.017] | **−0.074** [−0.145, −0.009] |
| tmax (°C, rebuilt) | 442 | 1.826 | 1.513 | 1.533 | **−0.293** [−0.330, −0.254] | **−0.056** [−0.101, −0.012] | +0.020 [−0.001, +0.039] | −0.016 [−0.058, +0.022] |
| Diurnal range (°C, rebuilt) | 439 | 2.443 | 2.072 | 2.021 | **−0.422** [−0.474, −0.369] | −0.004 [−0.106, +0.099] | **−0.052** [−0.074, −0.028] | **−0.109** [−0.167, −0.055] |
| RH (%, p50) | 114 | 7.796 | 7.344 | 7.374 | **−0.42** [−0.56, −0.29] | −0.14 [−0.29, +0.03] | +0.03 [−0.14, +0.22] | **−0.59** [−1.08, −0.16] |
| Wind (m/s, p50) | 339 | 1.133 | 1.146 | 1.113 | **−0.019** [−0.036, −0.003] | −0.001 [−0.037, +0.032] | **−0.033** [−0.056, −0.011] | −0.028 [−0.069, +0.013] |
| Gust (m/s, p50) | 112 | 2.879 | 3.187 | 2.974 | +0.095 [−0.116, +0.315] | **−0.187** [−0.305, −0.073] | **−0.213** [−0.278, −0.152] | **−0.096** [−0.177, −0.017] |
| Precipitation, point product (mm) | 517 | 2.117 | — | 1.840 | **−0.276** [−0.303, −0.249] | **−0.227** [−0.296, −0.158] (26 st.) | — | — |
| Precipitation, former blend (mm) | 517 | 2.117 | 2.124 | 2.124 | +0.007 [−0.003, +0.018] | −0.009 [−0.026, +0.008] | 0 (identical) | 0 (identical) |

Readings:

1. **Temperature beats CERRA**, network-wide for every estimate. The gain over
   CERRA is mostly bias removal (CERRA tmax −0.93 °C, DTR −1.43 °C). At the
   Delos-like stations tmean and tmax beat CERRA; tmin and the range are on par.
2. **The rebuilt extremes** improve tmin and the diurnal range on the baseline
   everywhere, and most near Delos (within 150 km: tmin −0.117 [−0.235, −0.008],
   tmax −0.081 [−0.163, −0.009], DTR −0.204 [−0.291, −0.129]). Network-wide the
   rebuilt tmax ties the baseline's tmax (+0.020). The candidate's own clamped
   `tmax_p50` is worse than the baseline's (+0.160; bias −0.53 against
   −0.31 °C), which is why tmax is taken from the reconstruction.
3. **RH**: both models beat CERRA network-wide; the dew-point training rows give
   the Delos-like stations their RH skill (against CERRA: baseline +0.45
   [−0.05, +1.03], candidate −0.14 [−0.29, +0.03]).
4. **Wind** beats CERRA network-wide and is on par at the Delos-like stations.
   Within 150 km of Delos (10 stations) the candidate is on par with CERRA
   (+0.028 [−0.019, +0.069]) but its L2 mean is worse than the baseline's
   (+0.115 [+0.001, +0.231]); the production estimate is the p50.
5. **Gust** is on par with CERRA network-wide (baseline +0.31 worse) and better
   at the Delos-like stations.
6. **Precipitation**: the candidate's precipitation models are identical to the
   baseline's (deterministic training, no early stopping), so the comparison is
   of the products (§12.2).

### 12.2 The precipitation products (7 Dec 2026, 15 folds)

Candidate OOF, calibration nested by fold, stations with ≥ 365 days with both
an observation and CERRA. CRPS of the full distribution is comparable with the
MAE of a single series (for a point mass they are equal).

| | All (517) | Delos-like (26) | Within 150 km (8) |
|---|---:|---:|---:|
| MAE: CERRA / blend / hurdle mean / **point product** | 2.117 / 2.124 / 2.097 / **1.840** | 1.289 / 1.280 / 1.267 / **1.062** | 0.905 / 0.901 / 0.910 / **0.689** |
| Point − CERRA [90 % CI] | **−0.276** [−0.303, −0.249] | **−0.227** [−0.296, −0.158] | **−0.216** [−0.317, −0.119] |
| CRPS of the distribution − CERRA MAE | −0.683 [−0.708, −0.661] | −0.454 [−0.511, −0.399] | −0.356 [−0.460, −0.260] |
| Brier > 0.1 mm: distribution / CERRA / blend | 0.125 / 0.247 / 0.320 | 0.069 / 0.169 / 0.232 | 0.057 / 0.156 / 0.186 |
| Brier > 20 mm: distribution / CERRA / blend | 0.022 / 0.030 / 0.029 | 0.013 / 0.019 / 0.018 | 0.008 / 0.012 / 0.012 |
| Wet-day frequency ÷ obs: CERRA / blend / point / **realisations** | 1.54 / 1.95 / 0.75 / **0.92** | 1.63 / 2.32 / 0.75 / **1.01** | 1.67 / 1.71 / 0.60 / **0.89** |
| Days > 20 mm ÷ obs: CERRA / blend / realisations | 0.71 / 0.68 / 1.09 | 0.73 / 0.70 / 0.79 | 0.59 / 0.58 / 0.75 |
| Days > 50 mm ÷ obs: CERRA / blend / realisations | 0.38 / 0.50 / 1.22 | 0.36 / 0.47 / 0.84 | 0.36 / 0.55 / 0.75 |
| Rx1day ÷ obs: CERRA / blend / realisations | 0.70 / 0.84 / 1.23 | 0.68 / 0.73 / 0.91 | 0.70 / 0.89 / 0.83 |
| P(wet after a wet day) ÷ obs: CERRA / blend / realisations | 1.15 / 1.36 / 0.94 | 1.18 / 1.38 / 0.87 | 1.26 / 1.41 / 0.97 |

- The PIT is flat: decile frequencies 0.098–0.104.
- The point product wins on daily error everywhere but, being a median, keeps
  only 60–75 % of the wet days and no heavy days; use the realisations for
  anything distributional.
- The realisations fix the wet-day overshoot that CERRA and the blend share.
  Network-wide they overshoot heavy days (+9 % > 20 mm, +22 % > 50 mm); near
  Delos they undershoot them by 15–25 %. On the development folds alone the
  Delos-like ratios were 0.97 / 1.02 / 1.17: the difference comes from the tail
  and φ, which are now fitted on all other folds.

### 12.3 The Delos reference climate of 7 Dec 2026 (1985–2005 island means)

Production rerun with 5277c23 + 2daaa30 on 1,203 stations (training 3.1 h,
prediction with the realisations 24 min). Island means of the daily store,
against raw CERRA at the same points and the 17 Oct reference (§12.5.4). The
new and old daily island means correlate at 0.98–1.00.

| Variable | Raw CERRA | 17 Oct reference | **7 Dec reference** |
|---|---:|---:|---:|
| tmean (°C) | 18.14 | 18.90 | **18.39** |
| tmin (°C, rebuilt) | 15.78 | 15.84 | **15.69** |
| tmax (°C, rebuilt) | 20.68 | 21.12 | **20.96** |
| RH (%) | 68.8 | 67.3 | **67.9** |
| Wind (m/s, p50) | 5.26 | 5.59 | **5.36** |
| Gust (m/s, p50) | 12.49 | 14.79 | **14.22** |
| Precipitation (mm/yr) | 323 | 335 (blend) | **314** (realisations, 5–95 % of members 277–346) |
| Wet-day fraction (> 0.1 mm) | 0.236 | 0.307 (blend) | **0.132** (realisations, 0.125–0.138) |

- The point product `precip_mm` totals only 77 mm/yr on 8.5 % of days: it is a
  daily median, not a climate (§7). The former blend in the same run gives
  332 mm on 29.8 % of days, its known wet-day overshoot.
- Realisations: island-mean Rx1day 55 mm (members 43–72), 3.5 days > 20 mm per
  year at a point.
- The two points to watch from §12.5.4 are resolved: tmean sits +0.07 °C above
  the tmin/tmax midpoint (was +0.42), and the island-wide range of mean tmean is
  0.94 °C (was 1.9). No point-day breaks tmin ≤ tmean ≤ tmax.
- Location: `E:\Dilos\production_2026-12-07\{output,models}` and
  `E:\Dilos\output\delos_precip_realisations.zarr` (§4). The 17 Oct outputs
  remain in `G:\Dilos\downscaling\{output,models}`.

### 12.4 Development candidates (4–5 Dec 2026, development folds)

- **Residual learning with single-region early stopping** (`residual_es`,
  141049d) beat CERRA for tmean, tmin, tmax, DTR, wind and gust p50 and matched
  it for RH, but the early stopping kept 1–496 trees at random and cut the
  precipitation boosters to 7–41 trees (model-only MAE +0.42 mm/day on fold 6).
  Fixed in 5277c23 (precipitation never early-stopped; median over three
  held-out fold sets).
- **Dew-point RH ablation** (`combined_68c38eb` against `residual_es`, same
  early stopping): Delos-like RH MAE 5.02 → 4.43 %, −0.59 [−1.35, −0.01].
- **CERRA forecast-stream extremes** (mx2t/mn2t of the 00 Z run, July 1995 test):
  no better than the 3-hourly analysis extremes at stations (tmin MAE 1.64
  against 1.60 network-wide, 1.32 against 1.26 Delos-like; tmax alike). The
  forecast stream lowers the tmin warm bias (+0.66 → +0.31 °C), which residual
  learning removes anyway, so the 1985–2005 download was dropped.

### 12.5 Pre-fix record (18 Oct 2026 and earlier)

> **Pre-fix results.** Every number in §12.5 was produced before the code fixes of
> 28 Nov 2026 (§17) The fixes that moved them:
> - the CERRA aspect sign and east-west scale, and sea-cell noise in it (231
>   coastal stations): station and Delos zone memberships were mirrored N↔S;
> - the DEM pixel lookup (392 of 516 Delos points read the neighbouring pixel);
> - `cerra_elev_m` now comes from the predictor cells (Delos: 2.5 → ~98 m),
>   which shifts `delta_elev_m` and `lapse_correction_c`;
> - cross-validation now scores the constrained production estimator.
>
> Treat the tables as the record of the 18 Oct state, not as the current skill.

#### 12.5.1 Benchmark of 18 Oct 2026 (Step 2A, 16 Oct archive; pre-fix)

Expanded-data LightGBM, 15 spatial folds, 1,168 stations, 3,265,603 out-of-fold
station-days. Station-weighted; CERRA is scored on the same rows.

| Variable | LightGBM MAE | CERRA MAE | LightGBM bias | CERRA bias | LightGBM ρ (deseas.) | CERRA ρ | Var. ratio LGB / CERRA |
|---|---:|---:|---:|---:|---:|---:|---:|
| tmean (°C) | **1.055** | 1.135 | +0.03 | −0.27 | 0.931 | 0.929 | 0.97 / 0.99 |
| tmin (°C) | **1.547** | 1.590 | +0.00 | +0.42 | 0.863 | 0.857 | 0.96 / 1.00 |
| tmax (°C) | **1.341** | 1.535 | +0.09 | −0.51 | 0.920 | 0.916 | 0.97 / 0.98 |
| rh (%) | 6.876 | **6.812** | +0.70 | +2.23 | 0.825 | 0.832 | 0.85 / 0.91 |
| precip, model only (mm) | **1.979** | 2.076 | −0.24 | −0.04 | 0.625 | 0.646 | 0.46 / 0.72 |
| precip_eqm, production (mm) | 2.086 | **2.076** | −0.03 | −0.04 | **0.669** | 0.646 | 0.98 / 0.72 |
| wind (m/s) | 1.168 | **1.109** | +0.18 | +0.03 | 0.713 | 0.722 | 0.77 / 0.71 |
| gust (m/s) | 3.439 | **2.732** | +1.49 | −0.97 | 0.574 | 0.624 | 0.56 / 0.82 |

Readings:

1. **Temperature:** LightGBM removes CERRA's mean bias (tmax −0.51 → +0.09 °C)
   and lowers MAE by 3–13 %. Correlation barely changes, so the gain is bias and
   elevation correction, not timing.
2. **Precipitation:** the production blend has the best correlation, near-zero
   bias, the right variability and an almost unbiased Rx1day. It only ties CERRA
   on MAE, and it rains on too many days (wet-day frequency +27 % of days).
3. **Wind, gust, RH:** LightGBM does not beat raw CERRA. Gust is dominated by one
   fold holding a Sicilian agrometeorological network: every-day gust reporting
   that the mostly-GSOD training data, which reports gusts only on gusty days,
   does not represent (§15).
4. **Near Delos** (stations within 150 km): tmean MAE is about 0.72 °C. Within
   that radius the retrained model is significantly better for tmean than the
   6 Oct model (−0.05 °C).

**Step 2A exit criterion** ("expanded-data baseline accepted"):

- accepted for temperature;
- accepted for precipitation on correlation, totals and extremes, with the
  wet-day-frequency overshoot as the main precipitation defect;
- not met for wind, gust and RH. Later candidates (TabM, CNN) must beat CERRA
  there too.

#### 12.5.2 Effect of the 16 Oct archive QC

The archive's climatology screen compared every source record with CERRA on the
record's own days. A reviewer excluded 78 records:

- the archive went from 9,688,780 to 9,503,860 values and from 1,206 to 1,203
  stations with 1985–2005 data;
- excluded: 26 airport precipitation series that were false zeros, a Lazio block
  reading +5 °C in `tasmax`, Gran Sasso, and windy summit stations.

Step 2A was re-run with the same folds; the comparison is against the 6 Oct run.

**Removed observations** were scored much worse than the rest:

| Variable | Error on removed rows | Error on kept rows |
|---|---:|---:|
| tmax (°C) | 3.35 | 1.34 |
| wind (m/s) | 3.48 (bias −2.4) | 1.17 |
| gust (m/s) | 4.90 | 3.43 |
| precip (mm) | 1.18 (bias +0.87) | 1.89 |

The false-zero precipitation was easy to "predict" but biased. Dropping these
rows alone moves wind MAE from 1.238 to 1.175 and precipitation MAE from 1.863 to
1.888.

**Retraining on the cleaner archive**: old vs new model on identical observations,
paired station-block bootstrap, 90 % CI:

| Variable | MAE old → new | Δ [90 % CI] | Within 150 km of Delos: Δ [90 % CI] |
|---|---:|---:|---:|
| tmean | 1.062 → 1.055 | −0.007 [−0.013, +0.001] | **−0.047 [−0.102, −0.000]** |
| tmin | 1.542 → 1.547 | +0.006 [−0.004, +0.013] | +0.015 [−0.004, +0.035] |
| tmax | 1.339 → 1.341 | +0.002 [−0.004, +0.009] | +0.001 [−0.016, +0.013] |
| rh | 6.857 → 6.876 | +0.019 [−0.036, +0.083] | −0.051 [−0.069, +0.037] |
| precip | 1.879 → 1.955 | **+0.076 [+0.064, +0.086]** | +0.055 [+0.029, +0.094] |
| precip_eqm | 1.997 → 2.059 | **+0.063 [+0.056, +0.067]** | +0.041 [+0.027, +0.058] |
| wind | 1.175 → 1.168 | −0.007 [−0.018, +0.005] | −0.035 [−0.086, +0.012] |
| gust | 3.432 → 3.439 | +0.007 [−0.028, +0.048] | +0.063 [−0.038, +0.139] |

**Conclusions:**

- Retraining changed nothing measurable network-wide except precipitation.
- Without the false zeros the model learns that stations rain more often. Totals
  improve (blend bias −0.15 → −0.02 mm/day, variability ratio 0.94 → 0.98,
  Rx1day bias −1.8 → −0.4 mm). Daily MAE rises 3–4 %, and the wet-day overshoot
  grows (+24 % → +27 % of days).
- MAE rewards dry under-prediction on a skewed variable, so this is a trade, not
  a plain regression.

#### 12.5.3 Heavy-precipitation events

Daily observed precipitation above each threshold, all 997 scored precipitation
stations. CSI = H/(H+M+F); frequency bias = forecast events / observed events.

| Threshold | Observed events / station-year | Blend CSI | CERRA CSI | Blend POD / FAR | Blend freq. bias (6 Oct → 18 Oct) | Model-only CSI |
|---|---:|---:|---:|---:|---:|---:|
| > 10 mm | 20.1 | **0.269** | 0.264 | 0.40 / 0.55 | 0.86 → 0.90 | 0.251 |
| > 20 mm | 8.4 | **0.192** | 0.188 | 0.28 / 0.62 | 0.68 → 0.72 | 0.123 |
| > 50 mm | 1.4 | **0.096** | 0.093 | 0.14 / 0.76 | 0.54 → 0.57 | 0.008 |

- On identical observations the retrained blend's CSI rose at every threshold
  (+0.004, +0.006, +0.003; all 90 % CIs exclude zero).
- Within 150 km of Delos (8 stations; 1,060 / 474 / 72 events) the blend scores
  CSI 0.331 / 0.234 / 0.064 against CERRA's 0.327 / 0.229 / 0.053, with
  frequency bias 1.00 / 0.77 / 0.39.
- The blend matches CERRA's event timing (it inherits it through the monotone QM)
  and undercounts heavy days (−28 % at 20 mm, −43 % at 50 mm) while overcounting
  wet days.
- About six in seven 50 mm days are missed by every estimate.
- The model-only hurdle mean cannot represent heavy days.

#### 12.5.4 The Delos reference climate (1985–2005 island means; pre-fix)

| Variable | 4 Oct reference | 17 Oct reference (current) |
|---|---:|---:|
| tmean (°C) | 18.76 | 18.90 |
| tmin (°C) | 15.85 | 15.84 |
| tmax (°C) | 21.19 | 21.12 |
| RH (%) | 67.3 | 67.3 |
| Precipitation (mm/yr) | 313 | 335 |
| Wet-day fraction (> 0.1 mm) | 0.281 | 0.307 |
| Wind (m/s) | 5.70 | 5.59 |
| Gust (m/s) | 15.11 | 14.79 |

The daily timing is unchanged: island-mean series correlate at 0.99–1.00 between
the two references.

Two points to watch:

- tmean now sits 0.42 °C above the tmin/tmax midpoint (0.24 °C before).
- The island-wide tmean range grew from 1.5 to 1.9 °C.

#### 12.5.5 Earlier runs (history)

- **21 Sep 2026:** 20-fold manifest, 20 Sep archive. Temperature, RH,
  precipitation and wind agreed with later runs to within ~0.05 MAE. Gust looked
  better (2.80) only because the Sicilian network was split across two folds and
  trained on its own siblings.
- **6 Oct 2026:** 15-fold manifest, 27 Sep archive. This is the "before" of §12.2.
- **Legacy (126 GSOD stations, environment-group LOOCV, α = 0.6):** monthly
  R² 0.17, annual totals 94 %, CSI 0.159 at 20 mm and 0.052 at 50 mm. Not
  directly comparable: different stations and validation scheme.

---

## 13. Projection branch (CORDEX, EQM)

- **`projections/cordex_bias_correct.py`.** Per model, variable and
  native-calendar day-of-year:
  - EQM with 250 quantiles over a ±15-day window;
  - the truth is `delos_downscaled_daily.zarr` 1985–2005, except for
    precipitation: its truth is the 50 realisations (`--realisations`, default
    `DELOS_PRECIP_REALISATIONS_PATH`), all members pooled within each window
    (about 650 days × 50 members per point), so EQM maps onto the realisations'
    wet-day frequency and extremes, not onto the point product. A reference
    whose `precip_mm` is the point product is refused without them. The
    realisations are read whole (0.8 GB in memory); precipitation takes about
    10 minutes per model (1.7 s per day-of-year window on the author's machine);
  - precipitation uses the wet-day correction (`PRECIP_OCCURRENCE_MM`, 0.1 mm);
  - values outside the calibrated range get a mean delta;
  - corrections are applied to the exact day-of-year of historical, RCP4.5 and
    RCP8.5;
  - post-constraints: precipitation and wind ≥ 0, RH in [0, 100], temperature
    ordering;
  - gust is not bias-corrected (CORDEX has no gust);
  - output goes to `CORDEX_BC_DIR`, and every variable records the reference it
    was fitted against (attribute `bc_reference`: Zarr path and the newest
    modification time of any file in the store; for precipitation the
    realisations store and its member count);
  - `--var` updates only the named variables of existing output files, refuses
    to start a new one or to name a variable the inputs lack, and re-applies the
    temperature ordering against the stored members (so it may rewrite a stored
    tmin or tmax); readers warn when one file mixes references;
  - a failed or missing model is reported and the run exits non-zero
    (`projections/run_log.py`), also when a low-disk check stops the batch;
    logs (UTF-8) go to `projections/logs`.
- **`projections/ba_postprocessing.py`.** Per-member statistics over complete
  years (`bias_correct.complete_years`: at least 340/360 of the calendar's year,
  i.e. 340 days of 360 or 345 of 365, which drops HadGEM2 RCP4.5 2099), then an equal-weight ensemble mean, written as `ba_<var>.csv` next to
  the input files.
  - Periods: 1985–2005, 2041–60, 2061–80, 2081–2100.
  - Indices: annual means and sums, threshold-day counts, `r99p_days` (days above
    the member's own historical wet-day P99; ETCCDI's R99p is a total, hence the
    name), and the Thornthwaite aridity index P/PET.
  - Thornthwaite PET includes the day-length and month-length factor
    (L/12)(N/30), with daylight hours from FAO-56 (30-day months in 360-day
    calendars). The heat index is computed per year. Before 28 Nov 2026 the
    factor was missing, which made annual PET about 7 % too low at Delos and the
    aridity index too high.
- **CORDEX models:**

| GCM | RCM | Calendar |
|---|---|---|
| MPI-M-MPI-ESM-LR | MPI-CSC-REMO2009 | Gregorian |
| ICHEC-EC-EARTH | CLMcom-CCLM4-8-17 | Gregorian |
| MOHC-HadGEM2-ES | SMHI-RCA4 | 360-day |
| MOHC-HadGEM2-ES | KNMI-RACMO22E | 360-day |
| CNRM-CERFACS-CNRM-CM5 | KNMI-RACMO22E | Gregorian |
| MPI-M-MPI-ESM-LR | SMHI-RCA4 | Gregorian |
| ICHEC-EC-EARTH | DMI-HIRHAM5 | Gregorian |

- **The projections still use the June 2026 reference.** They were deliberately
  not re-run on 7 Dec 2026. The code is ready for the re-run since 10 Dec 2026:
  the precipitation EQM reads the realisations (above). The server needs the
  7 Dec daily Zarr and the realisations store (~0.8 GB) copied to it, and its
  `config.py` needs `DELOS_PRECIP_REALISATIONS_PATH` (§15).

---

## 14. Damage functions (beta)

**Status: beta experiment.** It is implemented and has been run once, but it has
not been validated against any deterioration survey and is not yet regenerated on
the current reference. Treat every number as preliminary and comparative, not as
an absolute prediction of stone loss.

**Target.** Open-air **marble** (temples, columns, blocks, statuary).

- Delos marble is mixed, local and imported. Provenance work on the site
  includes a portable-XRF geochemistry study (Vettor et al. 2021,
  *Archaeometry*). The list of source quarries behind the material constants
  below has not been re-checked against a source.
- Out of scope: granite/gneiss masonry (chemically inert to these mechanisms),
  roofed mosaics and museum-held objects.
- Outputs cover the whole 516-point grid; at ~5 km² no monument mask is applied.

**Indices** (`damage_functions.py`, pure NumPy functions of the daily arrays,
kept separate with no blended score):

| Index | Definition | Basis |
|---|---|---|
| `carbonate_recession` | Lipfert (1989) clean-rain ("karst") term: **Lv = 18.8 µm of recession per metre of precipitation**. No SO₂/acid-rain term (Delos is far from pollution sources) and no temperature/CO₂ correction (no sourced equation). | Lipfert 1989; the coefficient as reported by Coletti (2024), *Heritage* 7(6) |
| `freeze_thaw_cycles` | days with tmin < 0 ≤ tmax and same-day precipitation > `PRECIP_OCCURRENCE_MM` (0.1 mm) | Grossi, Brimblecombe & Harris 2007 |
| `salt_crystallization_cycles` | downward crossings of the halite deliquescence point, RH 75.5 % | Noah's Ark project (Sabbioni, Cassar & Brimblecombe 2010) |

Material constants:

- Naxian marble is the v1 default (density 2.71 g/cm³, porosity 0.3 %, coarse
  ~15 mm grain). It is attested at a named Delos monument and well quantified.
- Pentelic constants are also recorded.
- Both are **metadata only**: no sourced formula maps porosity or grain size to a
  recession-rate multiplier.

Scripts (`python -m impacts.<script>`):

- `damage_postprocessing` reads the daily Zarr and the precipitation
  realisations (`DELOS_PRECIP_REALISATIONS_PATH`) and writes
  `delos_damage_indices.zarr` (annual and cumulative values per point; units
  `mm year-1`, `mm`, `year-1`). Recession and freeze-thaw, which depend on
  precipitation (`damage_functions.PRECIP_INDICES`), are computed once per
  realisation: the main arrays hold the member mean and `<name>_members`
  (year × point × member) every member. The salt count needs only RH. It
  refuses a daily store whose `precip_mm` is the point product unless the
  realisations are given, and realisations on other days than the daily store.
- `damage_postprocessing_cordex` reads `CORDEX_BC_DIR/{model}_bc_{scenario}.nc`
  and writes `{model}_damage_{scenario}.nc`, over complete years only. It reports
  every missing model, and any file without a complete year, and exits non-zero.
- Both compute through `damage_functions.compute_damage_indices`. A point-year
  with any missing input day is missing for every index, and an unknown
  `DAMAGE_MARBLE` raises.

**Historical indices on the 7 Dec 2026 reference** (run 8 Dec 2026, 50
precipitation realisations, Naxian marble; 1985–2005 means; range = across the
516 points):

| | Island mean | Range across points | Spread across realisations |
|---|---:|---:|---|
| Recession (µm/yr) | 5.9 | 4.6–7.0 | island mean 5.2–6.5 (5–95 % of members); per point the 5–95 % range is 1.0–1.6 wide |
| Salt crystallization (cycles/yr) | 33.1 | 31.6–35.2 | none (RH only); island-mean years 25.6–40.2 |
| Freeze-thaw (cycles/yr) | 0.014 | 0–0.037 | — |

- Every freeze-thaw cycle comes from one day, 14 Feb 2004, when 215 points
  crossed 0 °C; the realisations rain on it at 62–78 % of members per point.
  The other 301 points have none.
- Recession and salt counts are lowest on the Kynthos hill and highest on the
  low coasts (r with elevation −0.39 and −0.42).
- Maps (graphisci, editable scripts): `E:\Dilos\production_2026-12-07\figures`,
  `fig1_damage_indices`, with the reference climate in
  `fig2_temperature_humidity` and `fig3_wind_precipitation` (precipitation
  from the realisations).

**Preliminary results** (run on the June 2026 reference and its CORDEX bias
correction, before the fixes of 28 Nov 2026). Two of those fixes change these
numbers. On the reference, the old "precipitation > 0" gate never fired, because
the blend is never exactly 0, whereas bias-corrected CORDEX dry days are exactly
0, so the two rows applied different gates. The CORDEX 2041–2100 rows also
included the partial HadGEM2 2099 year.

| | Recession (mm/yr) | Freeze-thaw (cycles/yr) | Salt crystallization (cycles/yr) |
|---|---:|---:|---:|
| CERRA reference 1985–2005 | 0.0063 (0.0020–0.0111) | 0.006 | 33.8 (20–49) |
| CORDEX historical 1985–2005 | 0.0055 | 0.0038 | 35.5 |
| CORDEX RCP4.5 2041–2100 | 0.0057 | 0.0180 | 32.4 |
| CORDEX RCP8.5 2041–2100 | 0.0054 | 0.0032 | 30.8 |

Readings:

- Background recession is 0.6–0.8 mm per century, consistent with
  0.1–1 mm/century reported for unpolluted settings.
- Recession is flat across scenarios: the karst term is precipitation-driven and
  Aegean precipitation does not move it much. This is not evidence that recession
  is "climate-proof", because the temperature/CO₂ term is not implemented.
- Freeze-thaw is negligible.
- **Salt crystallization is the dominant natural mechanism and declines under
  warming** (35.5 → ~31–32 cycles/yr), as the region dries and RH crosses 75.5 %
  less often.

Open questions:

- Does the choice of marble (Naxian vs Pentelic) change the results?
- Should roofed-mosaic points be masked?
- Should CO₂ be held at ~420 ppm or follow the RCP pathways?
- When, if ever, should the indices be blended?

Next step: the CORDEX rows, once the CORDEX branch is re-run on the server
(its EQM reads the realisations since 10 Dec 2026; §13, §15). `damage_postprocessing_cordex` reads the bias-corrected
CORDEX precipitation, which is a full series, and needs no change.

---

## 15. Known defects and open work (7 Dec 2026)

| Issue | What to do |
|---|---|
| **The CORDEX bias correction, its ensemble statistics and the CORDEX damage indices still rest on the June 2026 reference** (§13, §14). They were deliberately not re-run with the 7 Dec reference; the historical damage indices were (8 Dec, §14). The CORDEX EQM reads the realisations since 10 Dec 2026 (§13). | Copy the 7 Dec daily Zarr and the realisations store to the server and add `DELOS_PRECIP_REALISATIONS_PATH` to its `config.py`; then `python -m projections.cordex_extract` (it shares the CERRA patch code that changed on 28 Nov), `python -m projections.cordex_bias_correct`, `python -m projections.ba_postprocessing`; then `impacts.damage_postprocessing_cordex`. Rewrite §13–§14 from the new outputs. |
| **The post-processing maps do not read the realisations yet.** `precip_mm` in the daily Zarr is the point product. The historical damage indices (8 Dec) and the CORDEX EQM (10 Dec) read the realisations. | Post-processing maps of annual precipitation and wet days: from the realisations (the 8 Dec graphisci maps, §14, already are). |
| **Realisation extremes near Delos run 15–25 % low** (days > 20 / > 50 mm, Rx1day within 150 km, §12.2), and high network-wide. One tail (ξ, scale) serves the whole domain. | Try a tail fitted on Delos-like stations or with a covariate, scored nested by fold on the §12.2 ratios. |
| **Gust is only on par with CERRA network-wide** (+0.10 m/s, CI includes 0). LightGBM overpredicted the Sicilian agrometeorological network's gust by ≈ 5 m/s in earlier runs (22 masts, fold 13): GSOD reports a gust only on gusty days, the network every day. | A reporting-regime feature, or Step 2B/2C (§16). |
| **Wind within 150 km of Delos**: the candidate's L2 mean is worse than the baseline's (+0.12 m/s, 10 stations); the production p50 is on par with CERRA. | Watch in Step 2B/2C. |
| **The rebuilt tmin/tmax have no p10/p90 of their own**; the stored `tmin_p10/p90`, `tmax_p10/p90` come from the direct quantile models. | Shift them so their p50 equals the reconstruction, or train range/skew quantiles, when uncertainty bands are needed (Step 3). |
| **Pooled precipitation QM inflates island extremes** (the former blend only). Example (4 Oct reference): Delos on 2003-02-17 got 203 mm (CERRA 90 mm) while Naxos (34 km) observed 21 mm. | Moot while the blend is only a comparison. |
| **An old CERRA cache is trusted once.** The coordinate record is new, so on its first read the cache adopts the caller's coordinates for every id it already holds. | If a station may have moved since the cache was built, delete its rows (or the cache) before the re-run. |
| **The sea-level figure's 0.8 m rise has no confirmed source.** It was labelled the "IPCC RCP4.5 median for 2100"; AR5 gives about 0.5 m for RCP4.5 by 2100. | Choose and cite a scenario value. |

---

## 16. Research roadmap (gated steps)

The project follows four sequential, gated steps. Each step must reproduce its
inputs, write its decision artefact and pass its acceptance items before the next
starts. If an item fails, keep the previous production artefact and document the
failure. Never change a metric, fold, source order or threshold after seeing the
result.

```text
versioned source snapshots
  → canonical station archive + frozen fold manifest     [Step 1]  done
  → common out-of-fold prediction archive, all models    [Step 2]  2A done, improved LightGBM chosen 7 Dec; 2B, 2C open
  → versioned 516-point reference ensemble               [Step 3]  not started
  → QDM / ISIMIP3BASD-adjusted CORDEX projections        [Step 4]  not started
```

| Step | Status (7 Dec 2026) |
|---|---|
| 1. Station archive | **Done** (in `station-archive`). Current build 16 Oct 2026: 1,546 canonical stations, 1,203 with 1985–2005 data, 9,503,860 daily values, 2.1 % same-station fallbacks, 0 values adjusted. The 4 Dec 2026 rebuild adds the derived variable `hurs_dewpoint` (RH of GSOD's daily mean temperature and dew point, Magnus / Alduchov–Eskridge), with every other variable bit-identical. E-OBS as a gridded comparator is out of scope. |
| 2A. Expanded-data LightGBM under grouped spatial CV | **Done** (§12.5). On 7 Dec 2026 an improved LightGBM (residual learning, grouped early stopping, diurnal range and skew, dew-point RH, the calibrated precipitation distribution) replaced it in production after a full 15-fold comparison (§12.1–12.2). It beats CERRA for temperature, RH, wind and precipitation and is on par for gust. The selection had no preset gate: the user chose per variable from the tables (§11.4). |
| 2B. TabM-mini control | Not started; needs a PyTorch environment. |
| 2C. CERRA-patch CNN, final comparison | Not started. |
| 3. Reference ensemble with uncertainty | Not started. Production uses the single LightGBM field; precipitation already carries 50 realisations. |
| 4. QDM / ISIMIP3BASD replacing EQM | Not started. EQM remains in production. |

### Step 1 — the station archive (summary)

Sources: ECA&D, GHCN-Daily, NOAA GSOD and C3S land.

Findings that shaped the rules:

- **C3S is a redelivery of GHCN-Daily** and is used only as a cross-check.
- ECA&D publishes no WMO identifier.
- **46 % of GSOD precipitation was non-observations reported as zero**, so GSOD
  ranks last for `pr`.
- GHCN-D carries an undocumented 999.0 sentinel.

Rules:

- Identity needs an exact shared identifier, or distance ≤ 3 km, elevation within
  50 m, r > 0.995 and mean absolute difference ≤ 0.5 °C over ≥ 365 shared days.
  Pairs with no shared days can never merge.
- A per-variable source priority picks one value.
- Same-station gap filling is allowed only after bias, dispersion, wet-day and
  discontinuity checks; otherwise the gap stays open.
- Nothing is interpolated, averaged or adjusted.
- Homogeneity (SNHT on monthly anomalies against ≥ 2 neighbours, FDR-corrected)
  produces flags only.
- A climatology screen against CERRA on each record's own days proposes
  exclusions; only a reviewer decision removes a record.

Full detail: the archive's own `AGENTS.md`.

### Step 2 — model benchmark at held-out stations

**Candidate funnel** (Step 2A is done):

| Rank | Candidate | What it adds | Verdict |
|---:|---|---|---|
| 1 | Compact CERRA-patch CNN (7×7 or 9×9 native cells) + static-feature MLP | Spatial circulation and windward/leeward context that point features lose | Primary pilot (2C) |
| 2 | TabM-mini on the existing feature table | A different function approximator, same information | Fast control and blend member (2B) |
| 3 | ConvCNP-style grid-to-coordinate model | Arbitrary-location prediction and predictive distributions; the best conceptual match for an ungauged island | Research branch; a licence-clean reimplementation |
| 4 | Causal TCN over daily embeddings | Persistence (antecedent wetness, heat) | Only if OOF residuals show temporal structure |
| 5–8 | DeepESD/U-Net, ConvLSTM, GeoFAR, diffusion/CorrDiff | Feature extractors, pretraining or stochastic detail | Ideas only; poor fit for an 8 GB Pascal GPU and for station-truth targets |

**Combining with LightGBM** (all on identical outer folds):

1. an independent blend with OOF-learned non-negative weights;
2. a cross-fitted neural residual on LightGBM **OOF** residuals, never in-sample
   residuals;
3. later, a cross-fitted gate.

**Variable-specific heads:**

- temperature: residual mean, later Gaussian or Student-t;
- RH: logit, bounded to 0–100;
- wind: u/v, deriving speed;
- gust: a non-negative increment over wind;
- precipitation: Bernoulli occurrence + Gamma or lognormal amount.

**Rules:**

- hyperparameters come from inner folds;
- selection gates are declared before the final run;
- every delta from LightGBM gets a paired bootstrap CI;
- a model is rejected if its gain is not robust or it breaks the extremes,
  physical or worst-region guardrails.

**Compute.** i5-8600K, 64 GB RAM, GTX 1070 8 GB. Use native-Windows PyTorch with
CUDA 11.8 in an isolated environment on the data drive, keep models under a few
million parameters, and use FP32. TensorFlow and JAX have no native-Windows GPU
support here.

### Step 3 — the reference ensemble

- Select per variable from the Step 2 results only; never tune on Delos output.
- Refit the accepted components on all stations.
- Publish a versioned `time × point × member` product (10–30 members from station
  bootstrap and seeds) carrying:
  - mean, median and spread;
  - distance to support and effective station count;
  - extrapolation scores;
  - provenance and a checksum.
- Keep the old reference reproducible until the new one passes.
- E-OBS may be used as a disclosed, non-independent comparator.

### Step 4 — replace EQM

- Benchmark frozen EQM against QDM (`xsdba.QuantileDeltaMapping`) and the
  ISIMIP3BASD bias-adjustment component (`ibicus.debias.ISIMIP`), applied
  pointwise at the 516 points on identical inputs.
- Criteria: historical fidelity, preservation of the modelled change signal per
  quantile/season/member, pseudo-reality tests, tail stability, propagation of
  the reference ensemble, and temporal and multivariate side effects.
- Variable policy:
  - temperature: additive;
  - precipitation: frequency adaptation + multiplicative on wet amounts;
  - RH: additive percentage points, bounded;
  - wind: multiplicative with a near-calm guard;
  - direction: never scalar-adjusted (use u/v).
- Prefer QDM when the methods are indistinguishable; it keeps the current
  pipeline boundary.
- Full two-stage ISIMIP3BASD (bias adjustment + stochastic downscaling) is a
  separate redesign experiment.

### Non-goals

- E-OBS cells are not added as stations.
- CERRA is never used as truth.
- A network trained to reproduce the LightGBM field does not count as independent
  improvement.
- QDM is not spatial downscaling.

---

## 17. Decision and change log (condensed)

| Date | Change |
|---|---|
| 2026-09-09 | Research design written (four gated steps). |
| 2026-09-18/20 | Station archive built. The 0.303 °C GSOD `tas` correction was implemented, found unsupported and withdrawn; the archive was restored bit-for-bit. |
| 2026-09-21 | First Step 2A run (20-fold manifest). |
| 2026-09-27 | Archive regenerated. Fold manifest rebuilt at 15 folds (`fold_sizing.py`). |
| 2026-10-04 | Pipeline migrated to the archive (GSOD extract path deleted). Id-keyed shared cache. Manifest staleness check. Production precipitation scored out of fold. CERRA precipitation unit bug fixed (it is mm). Zarr ns time. Stale-booster removal. Canonical LOOCV IDs. Production retrained on 1,206 stations. |
| 2026-10-06 | Step 2A on the 27 Sep archive. Per-fold checkpoint/resume added after a power loss. |
| 2026-10-16 | Archive climatology screen; 78 records excluded by reviewer decision. |
| 2026-10-17/18 | Reference regenerated; Step 2A re-scored on the same folds (§12.2); heavy-precipitation event scores (§12.3). One crash mid-run, recovered by resume. |
| 2026-11-28 | Repository restructured: `projections/` (CORDEX chain, incl. `cordex_extract` from `downscaling/`) and `impacts/` (damage indices, sea-level figure); tests tracked. Fixed: CERRA aspect sign and east-west scale and the DEM aspect convention; `cerra_elev_m` from the predictor cells; CV scores the constrained production estimator; silent skips (model loading, stale boosters, empty folds, missing CERRA files, failed downloads, failed CORDEX models) now raise or exit non-zero; cache detects moved stations and new columns; LOOCV precipitation masking and cubic CERRA in its blend; freeze-thaw gate at 0.1 mm; partial CORDEX years dropped; Thornthwaite day-length factor; `--var` provenance. Derived features, prediction, variable sets, map helpers and CORDEX run loops each defined once. `requirements.txt` gains `pyarrow` and pins `zarr<3`. CITATIONS.md re-verified (about half the entries corrected). All results flagged pre-fix. |
| 2026-12-04 | Plan to beat CERRA (temperature, precipitation) and match it (RH, wind, gust), with no preset gate: the user picks per variable from paired comparisons. `--folds/--vars/--out-dir` for Step 2; development folds 6 8 9 11 12. Residual learning over CERRA with spatially grouped early stopping; diurnal range and skew models with tmin/tmax rebuilt from them (Lange 2019); `precip_distribution.py`; `run_step2_compare.py`. Archive rebuilt with `hurs_dewpoint`; RH trains on it with `rh_definition`. CERRA forecast-stream extremes tested and dropped (§12.4). |
| 2026-12-05 | Early stopping restricted to the residual models and made the median over three held-out fold sets (5277c23), after single-region stopping cut the precipitation boosters to 7–41 trees. |
| 2026-12-07 | Full 15-fold runs of the post-fix baseline and of 5277c23 (§12.1–12.2). The user chose 5277c23 for every variable, with tmin/tmax rebuilt, wind and gust p50, and precipitation as the calibrated point product plus 50 realisations (2daaa30). Production rerun with it (§12.3); CORDEX bias correction and damage indices deliberately not re-run. |
| 2026-12-08 | Historical damage indices read the precipitation realisations (recession and freeze-thaw per member, mean plus members stored) and were regenerated on the 7 Dec reference (§14); graphisci maps of the indices and the reference climate. |
| 2026-12-10 | The CORDEX precipitation EQM takes its truth from the 50 realisations pooled within each day-of-year window, and refuses a point-product reference without them (§13); one reader for the realisations (`downscaling/realisations_store.py`). The bias correction itself was not run. |

---

## 18. Key references

- Gudmundsson L. et al. (2012). Downscaling RCM precipitation to the station
  scale using statistical transformations. *HESS* 16, 3383–3390.
- Cannon A. J., Sobie S. R., Murdock T. Q. (2015). Bias correction of GCM
  precipitation by quantile mapping. *J. Climate* 28, 6938–6959.
- Lange S. (2019). Trend-preserving bias adjustment and statistical downscaling
  with ISIMIP3BASD (v1.0). *GMD* 12, 3055–3070.
- Vaughan A. et al. (2022). Convolutional conditional neural processes for local
  climate downscaling. *GMD* 15, 251–268.
- Gorishniy Y. et al. (2025). TabM: advancing tabular deep learning with
  parameter-efficient ensembling. ICLR 2025.
- Baño-Medina J. et al. (2022). Downscaling multi-model climate projection
  ensembles with deep learning (DeepESD): contribution to CORDEX EUR-44. *GMD* 15,
  6747–6758.
- Alexandersson H. (1986). A homogeneity test applied to precipitation data.
  *J. Climatology* 6, 661–675.
- Lipfert F. W. (1989). Atmospheric damage to calcareous stones: comparison and
  reconciliation of recent experimental findings. *Atmos. Environ.* 23,
  415–429.
- Grossi C. M., Brimblecombe P., Harris I. (2007). Predicting long term
  freeze–thaw risks on Europe built heritage and archaeological sites in a
  changing climate. *Sci. Total Environ.* 377, 273–281.
- Sabbioni C., Brimblecombe P., Cassar M. (eds) (2010). *The Atlas of Climate
  Change Impact on European Cultural Heritage.* Anthem Press.
- Thornthwaite C. W. (1948). An approach toward a rational classification of
  climate. *Geogr. Rev.* 38, 55–94.
- Allen R. G. et al. (1998). *Crop Evapotranspiration.* FAO Irrigation and
  Drainage Paper 56 (daylight hours for the Thornthwaite correction).
- Data: CERRA (Copernicus C3S), CORDEX EUR-11 (ESGF), ECA&D, GHCN-Daily, NOAA
  GSOD, S2Coast-2023, Mapzen/AWS Terrain Tiles.

`CITATIONS.md` lists further sources, each checked on 28 Nov 2026 against its
abstract or full text, with what it shows and what it is used for here.
