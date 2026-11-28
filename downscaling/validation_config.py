"""
validation_config.py
====================
Thresholds, flags and environment groups of the legacy LOOCV script
(run_loocv_validation.py, AGENTS.md §11.3). Paths, the calibration window
(YEAR_START/YEAR_END) and the precipitation EQM settings are shared with the
rest of the pipeline and live in downscaling/config.py.
"""

# ---------------------------------------------------------------------------
# Climate-event thresholds
# ---------------------------------------------------------------------------
# ETCCDI wet day for the indices; config.PRECIP_OCCURRENCE_MM (0.1 mm) is the occurrence threshold.
WET_DAY_MM      = 1.0     # mm/day  — wet-day definition
PR20_MM         = 20.0    # mm/day  — heavy precipitation
PR50_MM         = 50.0    # mm/day  — very heavy precipitation
TMAX35_C        = 35.0    # °C      — hot day
TMAX37_C        = 37.0    # °C      — extreme heat
TMIN0_C         = 0.0     # °C      — frost day  (tmin < 0)
R99P_PERCENTILE = 99      # percentile for r99p  (from observed wet days per station)

# ---------------------------------------------------------------------------
# Precipitation best-estimate for LOOCV
# ---------------------------------------------------------------------------
# Days where predicted occurrence probability exceeds this value are treated
# as wet; all others receive 0 mm.
OCC_PROB_THRESHOLD = 0.5

# ---------------------------------------------------------------------------
# LOOCV behaviour flags
# ---------------------------------------------------------------------------
LOOCV_FAST_MODE = False   # True: fewer LightGBM trees — for development only
LOOCV_OVERWRITE = False   # True: recompute even if loocv_{station}.parquet exists
CACHE_OVERWRITE = False   # True: recompute Phase-1 cache files even if present
ENV_LOOCV_OVERWRITE = False  # True: recompute env-LOOCV folds even if files exist

# ---------------------------------------------------------------------------
# Environment groups for cross-environment validation
# ---------------------------------------------------------------------------
# Each group defines a set of evaluation stations and a label.
# Zone similarity weights are measured against each held-out station itself
# (not Delos), so the donors that resemble that environment weigh most.
# Training always uses all available stations (n-1 per fold).
#
# ~6 stations per group, 24 total — keeps per-run cost ~20% of full LOOCV.
# Station ids are canonical archive ids (archive_ingest / station_aliases.csv).
# They were bare GSOD numbers before the archive migration; each was resolved
# through station_aliases.csv (source == "gsod"), and the GSOD number is kept in
# the comment.
ENVIRONMENT_GROUPS: dict[str, dict] = {
    "aegean_islands": {
        "label": "Aegean Islands (Delos-like)",
        "stations": [
            "ecad:000842",              # gsod:16732099999  Naxos         37.1N 25.4E   10m  (adjacent to Delos)
            "c3s_land:GR000167230",     # gsod:16723099999  Samos          37.7N 26.9E    6m
            "ecad:023327",              # gsod:16742099999  Kos            36.8N 27.1E  126m
            "gsod:16749099999",         # gsod:16749099999  Rhodes         36.4N 28.1E    6m
            "c3s_land:GR000016754",     # gsod:16754099999  Sitia, Crete   35.3N 25.2E   35m
            "c3s_land:GRW00033209",     # gsod:16746099999  Heraklion      35.5N 24.1E  149m
        ],
    },
    "cities": {
        "label": "Urban / City environments",
        "stations": [
            "c3s_land:GRM00016622",     # gsod:16622099999  Thessaloniki   40.5N 23.0E    7m  (Greece)
            "c3s_land:GR000016716",     # gsod:16716099999  Athens         37.9N 23.7E   21m  (Greece)
            "c3s_land:ITM00016253",     # gsod:16253099999  Naples         41.1N 14.1E    9m  (S Italy)
            "ecad:002093",              # gsod:16289099999  Nola/Naples    40.9N 14.3E   72m  (S Italy)
            "ecad:023010",              # gsod:16405099999  Palermo        38.2N 13.1E   20m  (Sicily)
            "c3s_land:ITM00016420",     # gsod:16420099999  Reggio Calabria 38.2N 15.6E  51m  (S Italy)
        ],
    },
    "high_elevation": {
        "label": "High elevation mountainous",
        "stations": [
            "c3s_land:ITM00016219",     # gsod:16219099999  L'Aquila        42.5N 13.0E 1875m (central Apennines)
            "c3s_land:ITM00016344",     # gsod:16344099999  Calabrian mts   39.3N 16.4E 1677m (S Apennines)
            "ecad:001675",              # gsod:16262099999  Campobasso      41.1N 15.2E 1093m (Apennines)
            "ecad:002094",              # gsod:16300099999  Campania mts    40.6N 15.8E  843m (Apennines)
            "ecad:000840",              # gsod:16710099999  Tripolis, Arcadia 37.5N 22.4E 644m (Greece)
            "ecad:023313",              # gsod:16614099999  Ptolemaida/Kozani 40.4N 21.3E 660m (Greece)
        ],
    },
    "continental_greece": {
        "label": "Continental / Ionian Greece",
        "stations": [
            "c3s_land:GR000016641",     # gsod:16641099999  Kerkira/Corfu   39.6N 19.9E    2m
            "ecad:023317",              # gsod:16643099999  Preveza         38.9N 20.8E    3m
            "c3s_land:GR000016648",     # gsod:16648099999  Larissa         39.7N 22.5E   73m  (Thessaly)
            "gsod:16675099999",         # gsod:16675099999  Lamia           38.9N 22.4E   14m
            "gsod:16687099999",         # gsod:16687099999  Agrinio         38.2N 21.4E   14m
            "gsod:16627099999",         # gsod:16627099999  Alexandroupolis  40.9N 26.0E    7m  (Thrace)
        ],
    },
}
