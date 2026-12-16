"""Synthetic CORDEX-shaped NetCDF/Zarr files for the projection tests."""
from __future__ import annotations

from pathlib import Path

import netCDF4 as nc4
import numpy as np
import pandas as pd
import pytest
import zarr

_VARS = ("tmean", "tmin", "tmax", "rh", "precip", "wind")


def _daily_climate(n_days, doy, n_points, seed):
    rng = np.random.default_rng(seed)
    season = np.cos(2 * np.pi * (doy - 200) / 365.0)[:, None]
    tmean = 19.0 + 7.0 * season + rng.normal(0, 1.5, (n_days, n_points))
    spread = rng.uniform(2.0, 5.0, (n_days, n_points))
    wet = rng.random((n_days, n_points)) < 0.3
    return {
        "tmean": tmean,
        "tmin": tmean - spread,
        "tmax": tmean + spread,
        "rh": np.clip(68 - 8 * season + rng.normal(0, 8, (n_days, n_points)), 5, 100),
        "precip": np.where(wet, rng.gamma(0.8, 6.0, (n_days, n_points)), 0.0),
        "wind": rng.gamma(4.0, 1.4, (n_days, n_points)),
    }


def write_cordex_nc(path: Path, year0: int, year1: int, calendar: str = "standard",
                    n_points: int = 3, seed: int = 0, drop_last_days: int = 0,
                    variables=_VARS) -> None:
    """A {model}_{scenario}.nc-shaped file with daily data for year0..year1."""
    if calendar == "360_day":
        n_days = (year1 - year0 + 1) * 360
        offsets = (year0 - 1950) * 360 + np.arange(n_days, dtype=float)
        doy = (np.arange(n_days) % 360) + 1
    else:
        dates = pd.date_range(f"{year0}-01-01", f"{year1}-12-31", freq="D")
        n_days = len(dates)
        offsets = (dates - pd.Timestamp("1950-01-01")).days.to_numpy(dtype=float)
        doy = dates.dayofyear.to_numpy()
    if drop_last_days:
        n_days -= drop_last_days
        offsets, doy = offsets[:n_days], doy[:n_days]
    data = _daily_climate(n_days, doy, n_points, seed)

    ds = nc4.Dataset(str(path), "w", format="NETCDF4")
    ds.createDimension("time", n_days)
    ds.createDimension("point", n_points)
    tv = ds.createVariable("time", "f8", ("time",))
    tv.units = "days since 1950-01-01"
    tv.calendar = calendar
    tv[:] = offsets
    for name, values in [("lat", 37.39 + 0.001 * np.arange(n_points)),
                         ("lon", 25.27 + 0.001 * np.arange(n_points)),
                         ("elevation_m", 10.0 * np.arange(n_points))]:
        v = ds.createVariable(name, "f4", ("point",))
        v[:] = values
    for name in variables:
        v = ds.createVariable(name, "f4", ("time", "point"), fill_value=np.float32(1e20))
        v[:] = data[name].astype("float32")
    ds.close()


def write_reference_zarr(path: Path, year0: int, year1: int, n_points: int = 3,
                         seed: int = 99) -> None:
    """A delos_downscaled_daily.zarr-shaped store (the EQM truth)."""
    dates = pd.date_range(f"{year0}-01-01", f"{year1}-12-31", freq="D").as_unit("ns")
    data = _daily_climate(len(dates), dates.dayofyear.to_numpy(), n_points, seed)
    store = zarr.open(str(path), mode="w")
    store.create_dataset("time", data=dates.asi8, dtype="int64")
    store.create_dataset("lat", data=37.39 + 0.001 * np.arange(n_points))
    store.create_dataset("lon", data=25.27 + 0.001 * np.arange(n_points))
    names = {"tmean": "tmean_c", "tmin": "tmin_c", "tmax": "tmax_c",
             "rh": "rh_pct", "precip": "precip_mm", "wind": "wind_ms"}
    for var, zname in names.items():
        store.create_dataset(zname, data=data[var].astype("float32"))


def write_realisations(path: Path, time_ns: np.ndarray, n_points: int = 3,
                       n_members: int = 4, wet_fraction: float = 0.3,
                       seed: int = 7) -> None:
    """A delos_precip_realisations.zarr-shaped store: "time" and "precip" (time × point × member)."""
    rng = np.random.default_rng(seed)
    shape = (len(time_ns), n_points, n_members)
    precip = np.where(rng.random(shape) < wet_fraction, rng.gamma(0.8, 6.0, shape) + 0.2, 0.0)
    store = zarr.open(str(path), mode="w")
    store.create_dataset("time", data=time_ns, dtype="int64")
    store.create_dataset("precip", data=precip.astype("float32"))


@pytest.fixture
def cordex_inputs(tmp_path):
    """Short raw CORDEX inputs for one Gregorian model, plus a reference Zarr."""
    from downscaling.config import CORDEX_ALL_MODELS, CORDEX_HADGEM2_MODELS
    model = next(m for m in CORDEX_ALL_MODELS if m not in CORDEX_HADGEM2_MODELS)
    input_dir = tmp_path / "raw"
    input_dir.mkdir()
    write_cordex_nc(input_dir / f"{model}_historical.nc", 1985, 1987, seed=1)
    write_cordex_nc(input_dir / f"{model}_rcp45.nc", 2041, 2042, seed=2)
    write_cordex_nc(input_dir / f"{model}_rcp85.nc", 2041, 2042, seed=3)
    obs_zarr = tmp_path / "reference.zarr"
    write_reference_zarr(obs_zarr, 1985, 1987)
    return model, input_dir, obs_zarr


@pytest.fixture
def hadgem_inputs(tmp_path):
    """Raw inputs for a 360-day HadGEM2 model (rcp45 ends 30 days short), plus a reference."""
    from downscaling.config import CORDEX_HADGEM2_MODELS
    model = sorted(CORDEX_HADGEM2_MODELS)[0]
    input_dir = tmp_path / "raw_hg"
    input_dir.mkdir()
    write_cordex_nc(input_dir / f"{model}_historical.nc", 1985, 1987, "360_day", seed=4)
    write_cordex_nc(input_dir / f"{model}_rcp45.nc", 2098, 2099, "360_day", seed=5,
                    drop_last_days=30)
    write_cordex_nc(input_dir / f"{model}_rcp85.nc", 2098, 2099, "360_day", seed=6)
    obs_zarr = tmp_path / "reference_hg.zarr"
    write_reference_zarr(obs_zarr, 1985, 1987)
    return model, input_dir, obs_zarr
