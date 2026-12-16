"""The precipitation realisations store as its consumers read it (AGENTS.md §7).

The store (config.DELOS_PRECIP_REALISATIONS_PATH) holds "time" (int64 ns) and
"precip" (time × point × member). Its members carry the wet-day frequency,
totals and extremes; precip_mm of the daily store is the point product (a
daily median) and must not stand in for them. Zarr and NumPy only, so the
CORDEX server needs nothing else to read it.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import zarr


def is_point_product(precip_mm) -> bool:
    """True when a daily store's precip_mm array is the point product (its 'definition' attr)."""
    return str(precip_mm.attrs.get("definition", "")).startswith("precip_point")


def read_realisations(path: Path, time_ns: np.ndarray, n_points: int) -> np.ndarray:
    """The realisations as (time, point, member) float32, refused unless on the days time_ns."""
    store = zarr.open(str(path), mode="r")
    if not np.array_equal(store["time"][:], time_ns):
        raise ValueError(f"The realisations in {path} cover other days than the daily store.")
    precip = store["precip"][:]
    if precip.ndim != 3 or precip.shape[1] != n_points:
        raise ValueError(f"The realisations in {path} have shape {precip.shape}; "
                         f"expected (time, {n_points}, member).")
    return precip.astype(np.float32, copy=False)
