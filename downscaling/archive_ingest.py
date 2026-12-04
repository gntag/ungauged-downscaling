"""
archive_ingest.py
==================
The downscaling pipeline's single read path into the station archive.

The archive (built by the `station-archive` package, a separate repository)
stores observations in long format -- one row per canonical_station_id x date
x variable. Every model here wants the opposite shape: one row per station-day,
one column per variable. This module does that pivot, joins the canonical
station metadata onto it, layers the reviewed elevation corrections on the way
through, and can attach the archive's breakpoint flags.

WHY IT LIVES HERE AND NOT IN THE ARCHIVE
----------------------------------------
Reading is shaped by what the reader wants. The wide station-day schema, the
column names (tmean_c, prcp_mm, ...), the bbox filter and the decision to apply
elevation overrides at load time are all properties of THIS pipeline, not of
the archive. The archive's job ends at a traceable observation.

Nothing here writes to the archive. Corrections are layered on at read time
rather than edited into the consolidated output, so the archive stays
reproducible from its source snapshots and two pipelines can disagree about
corrections without forking the data.

Requires the station-archive package for its flag-layer definitions:
    pip install git+https://github.com/gntag/station-archive.git
"""
from __future__ import annotations

import glob
from pathlib import Path

import numpy as np
import pandas as pd

from station_archive import homogeneity

# archive variable name -> wide output column name
_VARIABLE_TO_COLUMN = {
    "tas":     "tmean_c",
    "tasmin":  "tmin_c",
    "tasmax":  "tmax_c",
    "hurs":    "rh_pct",
    "pr":      "prcp_mm",
    "sfcWind": "wdsp_ms",
    "gust":    "gust_ms",
    # RH of GSOD's daily mean temperature and dew point (the archive's derived
    # variable); not the daily mean RH of hurs, so a column of its own.
    "hurs_dewpoint": "rh_dp_pct",
}


def load_canonical_stations(canonical_dir: Path) -> pd.DataFrame:
    """
    Load canonical_stations.csv.

    Returns
    -------
    DataFrame with (at least) columns: canonical_station_id, name, lat, lon,
    elevation_m, duplicate_risk.
    """
    path = Path(canonical_dir) / "canonical_stations.csv"
    df = pd.read_csv(path)
    df["duplicate_risk"] = df["duplicate_risk"].astype(bool)
    return df


def apply_elevation_overrides(
    stations: pd.DataFrame,
    overrides: pd.DataFrame,
) -> pd.DataFrame:
    """
    Replace elevation_m for any canonical_station_id present in `overrides`
    (columns: canonical_station_id, elevation_m, reason). Stations not named
    in overrides are left untouched.

    The override table lives with the other reviewed decisions, in
    <archive root>/review/elevation_overrides.csv, beside the merge-review
    workbook whose 'Elevation_overrides' sheet records the same correction.
    Every row carries its own reason, so a correction can be audited without
    reference to the conversation that produced it.
    """
    out = stations.copy()
    override_map = overrides.set_index("canonical_station_id")["elevation_m"]
    replace_mask = out["canonical_station_id"].isin(override_map.index)
    out.loc[replace_mask, "elevation_m"] = (
        out.loc[replace_mask, "canonical_station_id"].map(override_map)
    )
    return out


def load_elevation_overrides(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def load_station_observations(
    archive_dir: Path,
    year_start: int,
    year_end: int,
    elevation_overrides_path: Path | None = None,
    bbox: dict | None = None,
) -> pd.DataFrame:
    """
    The whole read path in one call: canonical station metadata, reviewed
    elevation corrections layered on top, and the consolidated observations
    pivoted to one row per station-day.

    This is the pipeline's single entry point to station data. Every script
    that needs observations goes through here, so there is one definition of
    "the station archive" rather than one per script.

    Parameters
    ----------
    archive_dir : root of the station archive; expects canonical/ and
                  consolidated/ beneath it.
    year_start, year_end : inclusive calendar-year filter.
    elevation_overrides_path : optional reviewed corrections (see
                  apply_elevation_overrides). Skipped when None or absent.
    bbox        : optional dict(lat_min, lat_max, lon_min, lon_max). Left
                  None by default: the archive is already built to a domain
                  with a deliberate buffer beyond the target area, and those
                  buffer stations are wanted as training evidence even though
                  they sit outside it.

    Returns
    -------
    station_id, date, lat, lon, elevation_m, name, tmean_c, tmin_c, tmax_c,
    rh_pct, prcp_mm, wdsp_ms, gust_ms
    """
    archive_dir = Path(archive_dir)
    stations_meta = load_canonical_stations(archive_dir / "canonical")

    if elevation_overrides_path is not None and Path(elevation_overrides_path).exists():
        stations_meta = apply_elevation_overrides(
            stations_meta, load_elevation_overrides(elevation_overrides_path)
        )

    if bbox:
        stations_meta = stations_meta[
            stations_meta["lat"].between(bbox["lat_min"], bbox["lat_max"])
            & stations_meta["lon"].between(bbox["lon_min"], bbox["lon_max"])
        ]

    return load_consolidated_archive(
        archive_dir / "consolidated", stations_meta, year_start, year_end
    )


def load_consolidated_archive(
    consolidated_dir: Path,
    stations_meta: pd.DataFrame,
    year_start: int,
    year_end: int,
) -> pd.DataFrame:
    """
    Load the partitioned long-format observation archive and pivot to the
    wide per-station-day schema.

    Parameters
    ----------
    consolidated_dir : directory containing observations_consolidated/part-*.parquet
    stations_meta     : from load_canonical_stations() (optionally with
                        apply_elevation_overrides applied); must have columns
                        canonical_station_id, name, lat, lon, elevation_m.
    year_start, year_end : inclusive calendar-year filter.

    Returns
    -------
    DataFrame with columns: station_id, date, lat, lon, elevation_m, name,
    tmean_c, tmin_c, tmax_c, rh_pct, prcp_mm, wdsp_ms, gust_ms, rh_dp_pct
    (one row per canonical_station_id x date that has at least one variable).
    """
    parts = sorted(glob.glob(str(Path(consolidated_dir) / "observations_consolidated" / "*.parquet")))
    frames = [pd.read_parquet(p) for p in parts]
    long_df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(
        columns=["canonical_station_id", "date", "variable", "value"]
    )
    long_df["date"] = pd.to_datetime(long_df["date"])

    start = pd.Timestamp(year=year_start, month=1, day=1)
    end = pd.Timestamp(year=year_end, month=12, day=31)
    long_df = long_df[(long_df["date"] >= start) & (long_df["date"] <= end)]
    long_df = long_df[long_df["variable"].isin(_VARIABLE_TO_COLUMN)]

    wide = long_df.pivot_table(
        index=["canonical_station_id", "date"], columns="variable", values="value", aggfunc="first",
    ).reset_index()
    wide = wide.rename(columns=_VARIABLE_TO_COLUMN)
    for col in _VARIABLE_TO_COLUMN.values():
        if col not in wide.columns:
            wide[col] = np.nan
    wide = wide.rename(columns={"canonical_station_id": "station_id"})

    meta = stations_meta.rename(columns={"canonical_station_id": "station_id"})[
        ["station_id", "name", "lat", "lon", "elevation_m"]
    ]
    result = wide.merge(meta, on="station_id", how="inner")

    ordered = ["station_id", "date", "lat", "lon", "elevation_m", "name"] + list(_VARIABLE_TO_COLUMN.values())
    return result[ordered].sort_values(["station_id", "date"]).reset_index(drop=True)


def load_homogeneity_flags(archive_dir: Path) -> pd.DataFrame:
    """
    Load the breakpoint flag layer written by `station-archive homogeneity`
    (consolidated/homogeneity_flags.csv), one row per flagged
    canonical_station_id x variable.

    Returns an empty frame with the right columns when the archive carries
    no layer, so callers need no special case for an archive built before
    the diagnosis was run.
    """
    path = Path(archive_dir) / "consolidated" / "homogeneity_flags.csv"
    if not path.exists():
        return pd.DataFrame(columns=list(homogeneity.FLAG_LAYER_COLUMNS))
    flags = pd.read_csv(path)
    flags["breakpoint_date"] = pd.to_datetime(flags["breakpoint_date"])
    return flags


def attach_homogeneity_flags(
    observations: pd.DataFrame,
    flags: pd.DataFrame,
) -> pd.DataFrame:
    """
    Add per-variable breakpoint flags to the wide station-day table.

    For every value column present, adds:
      <column>_inhomogeneous  True where that station/variable has a
                              suspected breakpoint at all;
      <column>_segment        0 before the breakpoint, 1 from it onward,
                              <NA> where unflagged.

    `homogeneity.apply_flag_layer` does the same job for the archive's own
    long format; this is the wide-table equivalent, for consumers reading
    station-days with one column per variable.

    No observation is altered or dropped. These are flags to filter or
    stratify on, and what to do about a flagged segment stays the caller's
    decision -- the archive diagnoses inhomogeneity and never corrects it.
    """
    out = observations.copy()
    dates = pd.to_datetime(out["date"])

    for variable, column in _VARIABLE_TO_COLUMN.items():
        if column not in out.columns:
            continue
        # The same dedupe rule the long-format applier uses, so the two cannot
        # answer the same question differently (see homogeneity.dedupe_flags).
        deduped = homogeneity.dedupe_flags(flags) if len(flags) else flags
        subset = deduped[deduped["variable"] == variable] if len(deduped) else deduped
        breakpoints = (
            dict(zip(subset["canonical_station_id"], pd.to_datetime(subset["breakpoint_date"])))
            if len(subset) else {}
        )
        # Columns are added for every value column, flagged or not, so a
        # consumer can read them unconditionally rather than probing for
        # which variables happened to produce a flag this run.
        mapped = out["station_id"].map(breakpoints) if breakpoints else pd.Series(pd.NaT, index=out.index)
        flagged = mapped.notna()
        out[f"{column}_inhomogeneous"] = flagged.to_numpy()
        out[f"{column}_segment"] = pd.array(
            np.where(flagged, (dates >= mapped).astype("int8"), None), dtype="Int8"
        )
    return out


def load_pinnable_duplicate_pairs(archive_dir: Path) -> pd.DataFrame:
    """
    find_pinnable_duplicate_pairs over the archive's own canonical tables
    (duplicate_evidence.csv, station_aliases.csv, canonical_stations.csv):
    the suspected-duplicate pairs the fold manifest pins to one fold, and
    that a leave-one-out fold must hold out together.
    """
    canonical_dir = Path(archive_dir) / "canonical"
    return find_pinnable_duplicate_pairs(
        pd.read_csv(canonical_dir / "duplicate_evidence.csv"),
        pd.read_csv(canonical_dir / "station_aliases.csv"),
        set(load_canonical_stations(canonical_dir)["canonical_station_id"]),
    )


def find_pinnable_duplicate_pairs(
    duplicate_evidence: pd.DataFrame,
    station_aliases: pd.DataFrame,
    canonical_ids: set[str],
) -> pd.DataFrame:
    """
    Resolve duplicate_evidence.csv's rejected (accepted=False) left/right
    source-id pairs to canonical_station_id pairs, via station_aliases.csv's
    (source, source_station_id) -> canonical_station_id mapping.

    A pair is "pinnable" (must be pinned to the same fold) when:
      - it was rejected for merging (accepted == False),
      - both sides resolve to a still-separate canonical station, and
      - the rejection reason is not the project's absolute zero-overlap
        "never merge" rule (AGENTS.md §16, Step 1: two records sharing no
        observation day are permanently unmergeable, which the project
        treats as sufficiently resolved to not need fold-level pinning).

    Returns
    -------
    DataFrame with columns 'a', 'b' of canonical_station_id pairs.
    """
    aliases = station_aliases.copy()
    aliases["src_key"] = aliases["source"] + ":" + aliases["source_station_id"].astype(str)
    lookup = dict(zip(aliases["src_key"], aliases["canonical_station_id"]))

    def resolve(key: str) -> str:
        return lookup.get(key, key)

    df = duplicate_evidence.copy()
    df = df[df["accepted"] == False]  # noqa: E712 (pandas boolean mask)
    df["a"] = df["left"].map(resolve)
    df["b"] = df["right"].map(resolve)

    df = df[df["a"].isin(canonical_ids) & df["b"].isin(canonical_ids)]
    df = df[df["a"] != df["b"]]
    df = df[~df["reason"].str.contains("never merge", case=False, na=False)]

    return df[["a", "b"]].drop_duplicates().reset_index(drop=True)
