"""Smoke tests for projections/plot_ba_data.py on a synthetic ba_<var>.csv."""
import numpy as np
import pandas as pd

import projections.plot_ba_data as pb


def _write_csv(path, var_key):
    lon = 25.27 + 0.000833 * np.array([0, 1, 0, 1])
    lat = 37.39 + 0.000833 * np.array([0, 0, 1, 1])
    row = {"lon": lon, "lat": lat, "historical": [4.0, 5.0, 6.0, 7.0]}
    for scen in pb.SCENARIOS:
        for yr_s, yr_e in pb.FUTURE_PERIODS:
            row[f"{scen}_{yr_s}_{yr_e}"] = [5.0, 6.0, 7.0, 8.0]
    pd.DataFrame(row).to_csv(path / f"ba_{var_key}.csv", index=False)


def test_r99p_days_levels_start_at_zero():
    vcfg = pb.cfg.VARIABLES["r99p_days"]
    levels = pb.auto_levels({"historical": np.array([4.0, 6.0, 9.0, 12.0, 15.0])}, vcfg)
    assert levels[0] == 0.0


def test_figure_builds_from_csv(tmp_path):
    _write_csv(tmp_path, "tmean")
    lons, lats, results = pb.load_results_from_csv("tmean", tmp_path)
    vcfg = pb.cfg.VARIABLES["tmean"]
    fig = pb.make_figure(results, lons, lats, vcfg, pb.auto_levels(results, vcfg),
                         coast_lines=[(np.array([25.27, 25.271]), np.array([37.39, 37.391]))])
    assert len(fig.axes) == 8   # 7 panels + colorbar
    pb.plt.close(fig)
