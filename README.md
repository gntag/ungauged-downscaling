# Delos climate downscaling

Daily climate for a place with no weather station: **Delos**, a ~5 km²
archaeological island in the Cyclades (Greece). Delos is too small for any
reanalysis or climate model to resolve. This project learns from about 1,200
regional weather stations how local weather relates to large-scale reanalysis
and geography, then applies that relationship to a 516-point grid (~80 m
spacing) covering the island.

What it produces:

- **A historical reference climate, 1985–2005.** Daily mean, minimum and maximum
  temperature, relative humidity, precipitation, wind and gust at every grid
  point.
- **Projections to 2100.** Seven CORDEX regional climate models, bias-adjusted
  against the reference, for the historical, RCP4.5 and RCP8.5 scenarios.
- **Impact indices (beta).** Marble surface recession, freeze-thaw cycles and
  salt-crystallization cycles for the site's open-air monuments, and a sea-level
  exposure map.

> **Station data comes from a companion project:**
> [**station-archive**](https://github.com/gntag/station-archive). It downloads
> ECA&D, GHCN-Daily, NOAA GSOD and Copernicus station records and reconciles
> them into one quality-controlled archive with full provenance. This repository
> does the modelling; station-archive supplies the observations it learns from.

For the full technical reference (design decisions, module contracts,
conventions, evaluation results and the research roadmap), see
[AGENTS.md](AGENTS.md).

---

## Contents

1. [How it works](#how-it-works)
2. [Results at a glance](#results-at-a-glance)
3. [Requirements](#requirements)
4. [Installation](#installation)
5. [Configuration](#configuration)
6. [Getting the input data](#getting-the-input-data)
7. [Running](#running)
8. [Outputs](#outputs)
9. [Project layout](#project-layout)
10. [Developing](#developing)
11. [Damage functions (beta)](#damage-functions-beta)
12. [Limitations](#limitations)
13. [Data licences and citation](#data-licences-and-citation)

---

## How it works

```text
 regional stations (station-archive)   CERRA reanalysis   coastline + DEM
                 │                            │                 │
                 └──────────────┬─────────────┴─────────────────┘
                                ▼
          LightGBM: station value = f(CERRA, geography, season)
              trained on ~1,200 stations, 1985–2005
                                ▼
          predict at the 516 Delos points  →  historical reference
                                ▼
    CORDEX EUR-11 (7 models) bias-adjusted against the reference   (projections/)
                                ▼
                 projections to 2100  →  impact indices (beta)  (impacts/)
```

**Why geography matters.** The whole island sits inside one or two CERRA cells
(~5.5 km). Reanalysis alone therefore gives Delos almost one value per day.
The differences between the windy north coast, the sheltered south and the
113 m summit of Mount Kynthos come from static features: elevation, distance to
the coast, wind fetch over open sea in eight directions, and terrain.

**Weighting towards stations like Delos.** Temperature and humidity models are
trained four times, once for each of four island "zones" (north-facing coast,
south-facing coast, ridge, transitional). Training stations that resemble each
zone (low, coastal, insular) count more. Each grid point blends the four models
by how much it belongs to each zone. Precipitation, wind and gust use one pooled
model each.

**Precipitation.** The model alone predicts a near-constant amount on every wet
day, which underestimates totals and misses extremes. The final daily value
blends quantile-mapped CERRA (60 %), which keeps CERRA's real day-to-day timing
while correcting its distribution, with the model estimate (40 %), which adds
local structure.

**Honest evaluation.** Stations are split into 15 geographic groups. Each group
is predicted by a model trained on the other 14, so every score comes from
stations the model never saw. The held-out predictions go through the same
physical constraints as the production field. Raw CERRA, scored on the same
days, is the baseline the model has to beat.

---

## Results at a glance

> These are the scores of 18 October 2026. Code fixes made on 28 November 2026
> change the terrain features and the zone weighting, so every result below must
> be re-run ([AGENTS.md §15](AGENTS.md#15-known-defects-and-open-work-28-nov-2026)).

Out-of-fold scores at 1,168 held-out stations, mean absolute error (MAE):

| Variable | Model | Raw CERRA | Verdict |
|---|---:|---:|---|
| Mean temperature | **1.06 °C** | 1.14 °C | better; CERRA's cold bias removed |
| Max temperature | **1.34 °C** | 1.54 °C | better; −0.5 °C bias removed |
| Min temperature | **1.55 °C** | 1.59 °C | slightly better |
| Precipitation (final blend) | 2.09 mm | 2.08 mm | tie on MAE; better correlation and extremes |
| Relative humidity | 6.9 % | 6.8 % | not better |
| Wind | 1.17 m/s | 1.11 m/s | not better |
| Gust | 3.44 m/s | 2.73 m/s | not better |

For heavy rain (days above 10, 20 and 50 mm), the final precipitation blend
scores slightly better than CERRA at every threshold (critical success index
0.27 / 0.19 / 0.10). It still predicts too few heavy days.

The 17 October reference gives Delos a mean temperature of 18.9 °C and 335 mm of
rain a year (1985–2005). Full tables, confidence intervals and the effect of
each data update: [AGENTS.md §12](AGENTS.md#12-results).

---

## Requirements

- **Python 3.10 or newer** (developed on 3.11).
- **Memory.** Developed with 64 GB of RAM; the cross-validation benchmark peaked
  at about 8 GB.
- **Disk.** About **750 GB** for the CERRA files (full domain, 1985–2005, six
  variables), plus a few GB of feature caches. Put both on a data drive.
- **Time.** Training and predicting the reference takes ~4 hours on a 6-core
  desktop. The full cross-validation benchmark takes ~1.5 days.
- **Accounts.** A Copernicus Climate Data Store account (free) for CERRA and the
  land-sea masks.
- **For the projection step only:** access to the CORDEX EUR-11 archive (ESGF).

---

## Installation

```bash
git clone https://github.com/gntag/ungauged-downscaling.git
cd ungauged-downscaling
pip install -r requirements.txt

# The station archive package (required: station data is read through it)
pip install git+https://github.com/gntag/station-archive.git
# or, if you have a local checkout of it:
# pip install -e /path/to/station-archive
```

The repository ships no ignore rules. Before downloading anything into a clone,
add your own `.gitignore` (data folders, `downscaling/config.py`,
`downscaling/plt_config.py`, the grid CSV), and never commit station data.

---

## Configuration

Machine-specific settings live in two files that are not committed. Create them
before anything else, because every step (including the data downloads) reads
them:

```bash
cp downscaling/config_template.py     downscaling/config.py
cp downscaling/plt_config_template.py downscaling/plt_config.py   # figures only
```

The settings to edit in `downscaling/config.py` are marked `EDIT`:

```python
S2COAST_DIR         = Path("/path/to/S2Coast2023_ShapeFile_vector")
STATION_ARCHIVE_DIR = Path("/path/to/station_archive")   # the built archive
CACHE_DIR           = Path("/path/with/space/cache")     # CERRA + geo feature caches
VALIDATION_DIR      = Path("/path/with/space/validation")  # legacy LOOCV outputs
CERRA_DIR           = Path("/path/with/space/cerra_data")  # optional: default is ./cerra_data
# server only:
CORDEX_DIR          = Path("/path/to/CORDEX/archive")
CORDEX_OUTPUT_DIR   = Path("/path/to/cordex_downscaled/output")
CORDEX_BC_DIR       = CORDEX_OUTPUT_DIR / "bias_corrected"  # bias-corrected projections
```

Everything else (years, features, quantiles, zone definitions, precipitation
blend) has working defaults; each is documented in the template and in
[AGENTS.md §4](AGENTS.md#4-configuration).

---

## Getting the input data

| Data | How to get it |
|---|---|
| **Station observations** | Build the archive with [station-archive](https://github.com/gntag/station-archive); its README walks through `discover → fetch → identity → review → consolidate`. Point `STATION_ARCHIVE_DIR` at the result. |
| **CERRA reanalysis** | `python cerra_data/cerra_data.py --start-year 1985 --end-year 2005 [--output-dir <data drive>]` (needs `~/.cdsapirc`, see below). It exits non-zero if any file failed; rerun it to fetch the rest. |
| **Land-sea masks** | `python land_mask/download_land_masks.py --skip-cordex` (add the CORDEX masks later with `--skip-cerra`) |
| **Coastline** | S2Coast-2023 10 m shoreline shapefile from coastline.eu (free academic registration); set `S2COAST_DIR` |
| **Delos elevation model** | `python -m raster.delos_mapzen_s2coast` (downloads public Mapzen terrain tiles; needs the S2Coast shapefile) |
| **Target grid** | a CSV with columns `lon`, `lat`, `VALUE` (elevation in m), set as `DELOS_CSV` |
| **CORDEX EUR-11** (projections only) | ESGF, 7 GCM–RCM pairs × 3 scenarios |

The Delos target grid used here is private and not distributed. To apply the
pipeline elsewhere, provide your own grid CSV in the same three-column format.

CDS API credentials go in `~/.cdsapirc`:

```text
url: https://cds.climate.copernicus.eu/api
key: <your-personal-api-key>
```

---

## Running

Run every command from the repository root.

### 1. Build the historical reference

```bash
python run_pipeline_cerra_downscaling.py               # all variables
python run_pipeline_cerra_downscaling.py --vars precip # retrain one variable
```

Retraining one variable works only on a model directory built with the current
features. After a change to the features (such as the fixes of 28 November 2026),
retrain all variables; the pipeline refuses to mix old and new models.

The run has nine steps:

1. Load station observations from the archive.
2. Extract CERRA at the stations.
3. Extract CERRA at the grid.
4. Extract CERRA terrain.
5. Compute geographic features.
6. Compute zone memberships.
7. Compute station weights.
8. Train 63 LightGBM models.
9. Predict the grid.

CERRA and geographic features are cached per location, so a rerun only extracts
locations it has not seen, or whose coordinates changed. The result is
`downscaling/output/delos_downscaled.zarr`.

### 2. Turn it into daily values and maps

```bash
python post_processing_cerra_downscaling.py --both     # or --daily / --plots
```

This writes `downscaling/output/delos_downscaled_daily.zarr`, PNG maps and
`post_processing_plot_summary.csv`.

### 3. Evaluate (optional, long)

```bash
python run_step2_lightgbm_baseline.py
```

This runs grouped spatial cross-validation over 15 frozen geographic folds and
writes out-of-fold predictions, a metric table and guardrails to
`<station archive>/derived/step2_output/`. Finished folds are checkpointed: if
the machine stops, run the same command again and it resumes. To re-derive the
number of folds:

```bash
python -m downscaling.fold_sizing --folds 5 10 15 20
```

The older leave-one-out validation is still available:
`python run_loocv_validation.py --delos-phase 2 3` (per station, zone target =
the Delos grid) or `--env-phase 1 2 3` (24 stations in 4 environment groups).
It was designed for a 126-station network; Phase 2 files from before
28 November 2026 must be regenerated ([AGENTS.md §11.3](AGENTS.md#113-legacy-loocv)).

### 4. Projections (`projections/`, on the server holding CORDEX)

```bash
python -m projections.cordex_extract        # CORDEX → the 516 points
python -m projections.cordex_bias_correct   # empirical quantile mapping vs the reference
python -m projections.ba_postprocessing     # ensemble statistics per period
python -m projections.plot_ba_data          # 7-panel projection maps
```

Each script exits non-zero and lists the failures if any model could not be
processed. Logs go to `projections/logs/`.

### 5. Impacts (`impacts/`, beta)

```bash
python -m impacts.damage_postprocessing          # from the historical reference
python -m impacts.damage_postprocessing_cordex   # from the bias-corrected projections
python -m impacts.plot_delos_sealevel            # sea-level exposure map (DEM only)
```

---

## Outputs

**`delos_downscaled_daily.zarr`**: the best-estimate daily fields, shape
`(time, point)`.

| Array | Meaning |
|---|---|
| `tmean_c`, `tmin_c`, `tmax_c` | temperature, °C |
| `rh_pct` | relative humidity, % |
| `precip_mm` | precipitation (final blend), mm |
| `wind_ms`, `gust_ms` | mean wind and gust, m/s |
| `time` | int64 nanoseconds since 1970-01-01 |
| `lat`, `lon`, `elevation_m` | the grid points |

**`delos_downscaled.zarr`** holds the full model output:

- quantiles (`<var>_p10/p50/p90`);
- wind and gust means;
- precipitation occurrence probability, wet-day quantiles up to p99, the wet-day
  mean `precip_mean`, and both precipitation estimates (`precip_best`,
  `precip_best_eqm`).

```python
import zarr, pandas as pd

z = zarr.open("downscaling/output/delos_downscaled_daily.zarr", mode="r")
time = pd.to_datetime(z["time"][:], unit="ns")
tmax = z["tmax_c"][:]          # (n_days, 516)
```

**Projections** are written to `CORDEX_BC_DIR` as `{model}_bc_{scenario}.nc`
(bias-corrected; each variable records the reference it was fitted against) and
`ba_<var>.csv` (ensemble means for 1985–2005, 2041–60, 2061–80 and 2081–2100).

**Impact indices** are written as `delos_damage_indices.zarr` (reference) and
`{model}_damage_{scenario}.nc` (projections): annual values per point.

---

## Project layout

```text
downscaling/                      library (a namespace package, run from the repo root)
  archive_ingest.py               the only way station data is read
  cache.py                        per-location CERRA / geography caches, the Delos grid
  cerra_extract.py                CERRA → points (cubic, land-sea aware)
  geo_features.py                 coast distance, fetch, terrain, aspect convention
  similarity.py                   zone memberships and station weights
  train.py, predict.py            features, LightGBM training, constrained prediction
  bias_correct.py                 quantile mapping (CORDEX EQM, precipitation QM)
  fold_manifest.py, fold_sizing.py, oof.py, metrics.py   evaluation
  maps.py                         coastline and grid helpers for map figures
  config_template.py, plt_config_template.py, validation_config.py
  data/elevation_overrides.csv    offline copy of reviewed station elevations
  tests/
projections/                      CORDEX → bias-adjusted projections (server)
  cordex_extract.py, cordex_bias_correct.py, run_log.py
  ba_postprocessing.py, plot_ba_data.py
  tests/
impacts/                          consumers of the climate results (beta)
  damage_functions.py             recession, freeze-thaw, salt crystallization
  damage_postprocessing.py, damage_postprocessing_cordex.py
  plot_delos_sealevel.py          sea-level exposure map
  tests/
run_pipeline_cerra_downscaling.py         build the reference
post_processing_cerra_downscaling.py      daily values + maps
run_step2_lightgbm_baseline.py            cross-validated benchmark
run_loocv_validation.py                   legacy validation
cerra_data/, land_mask/, raster/          data acquisition
tests/                                    tests of the root scripts
AGENTS.md                                 full technical reference
CITATIONS.md                              literature behind the design
```

---

## Developing

- **Read [AGENTS.md](AGENTS.md) first.** It lists the invariants the code relies
  on. Among them:
  - observations are never adjusted;
  - every score is out-of-fold;
  - derived features are defined once and shared by training, prediction and
    validation;
  - CERRA precipitation is already in mm.
- **Tests:** `pytest -q` from the repository root (372 tests, ~3.5 minutes;
  `pytest.ini` sets the path and the test folders). Tests that need the
  station-archive package, the S2Coast shapefile or local CERRA files skip when
  those are absent.
- **Large files** (caches, models, outputs) belong on a data drive, never in the
  repository.

---

## Damage functions (beta)

An early experiment that turns the daily climate into weathering indices for the
open-air marble monuments:

- **Carbonate recession:** stone surface lost to rain dissolving calcite, using
  Lipfert's clean-rain coefficient (18.8 µm per metre of rain).
- **Freeze-thaw cycles:** days crossing 0 °C with more than 0.1 mm of rain.
- **Salt crystallization cycles:** relative humidity falling through 75.5 %, the
  point where sea salt crystallizes.

The indices are computed for the whole island grid. Naxian marble is the default
material. First results, from the June 2026 reference and before the fixes of
28 November 2026:

- background recession is under 1 mm per century;
- freeze-thaw is negligible;
- salt crystallization (~34 cycles a year) is the dominant natural weathering
  mechanism, and it **declines** under RCP4.5 and RCP8.5 as the region dries.

These numbers are preliminary, unvalidated against any field survey, and must be
regenerated. See [AGENTS.md §14](AGENTS.md#14-damage-functions-beta).

---

## Limitations

- Delos has no station, so the gridded result cannot be checked directly. Skill
  is measured at held-out regional stations.
- Temperature skill partly reflects interpolation: temperature anomalies stay
  correlated over hundreds of kilometres.
- Wind, gust and humidity are not yet better than raw CERRA.
- Precipitation falls on too many days and too few heavy days.
- Every published result predates the code fixes of 28 November 2026 and is
  waiting to be re-run.

Open work and the planned next steps (neural-network candidates, a reference
ensemble with uncertainty, trend-preserving bias adjustment) are listed in
[AGENTS.md §15–16](AGENTS.md#15-known-defects-and-open-work-28-nov-2026).

---

## Data licences and citation

- **Station data.** Built by station-archive from public sources.
  - **ECA&D** data is licensed for **non-commercial research and education only**
    and must never be committed to this repository.
  - GHCN-Daily and GSOD are NOAA open data; C3S data is under the Copernicus
    licence.
- **CERRA, land-sea masks and C3S:** © Copernicus Climate Change Service.
- **CORDEX:** under the terms of the ESGF data nodes.
- **S2Coast-2023:** under its provider's terms.

Key methods:

- quantile mapping: Gudmundsson et al. (2012), *HESS* 16, 3383–3390;
- bias correction of extremes: Cannon et al. (2015), *J. Climate* 28, 6938–6959;
- verification scores: Jolliffe & Stephenson (2003), *Forecast Verification*.

Further sources, each checked against the paper, are in
[CITATIONS.md](CITATIONS.md).
