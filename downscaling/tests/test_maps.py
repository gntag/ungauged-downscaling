"""Tests for downscaling/maps.py (coastline loader, grid helpers, style)."""
import geopandas as gpd
import matplotlib
import numpy as np
from shapely.geometry import LineString, MultiLineString

from downscaling import maps

matplotlib.use("Agg")


class TestGridHelpers:
    def test_values_to_grid_places_points_and_leaves_gaps_nan(self):
        lon = np.array([25.0, 25.1, 25.0])
        lat = np.array([37.0, 37.0, 37.2])
        lon_c, lat_c, grid = maps.values_to_grid(lon, lat, np.array([1.0, 2.0, 3.0]))
        assert list(lon_c) == [25.0, 25.1] and list(lat_c) == [37.0, 37.2]
        assert grid[0, 0] == 1.0 and grid[0, 1] == 2.0 and grid[1, 0] == 3.0
        assert np.isnan(grid[1, 1])

    def test_values_to_grid_absorbs_float_noise(self):
        lon = np.array([25.0, 25.0 + 1e-12])
        lat = np.array([37.0, 37.1])
        lon_c, _, _ = maps.values_to_grid(lon, lat, np.array([1.0, 2.0]))
        assert len(lon_c) == 1

    def test_edges_from_centers(self):
        assert np.allclose(maps.edges_from_centers([0.0, 1.0, 3.0]), [-0.5, 0.5, 2.0, 4.0])
        assert np.allclose(maps.edges_from_centers([2.0]), [1.5, 2.5])


def _write_lines(path):
    gdf = gpd.GeoDataFrame(
        {"id": [1, 2, 3]},
        geometry=[
            LineString([(25.26, 37.38), (25.27, 37.39)]),                   # inside
            MultiLineString([[(25.0, 37.0), (25.28, 37.40)],               # meets the box
                             [(26.0, 38.0), (26.1, 38.1)]]),               # far part, kept
            LineString([(20.0, 35.0), (20.1, 35.1)]),                      # outside
        ],
        crs="EPSG:4326",
    )
    gdf.to_file(path)


class TestCoastline:
    def test_records_meeting_the_box_are_split_into_parts(self, tmp_path):
        shp = tmp_path / "coast.shp"
        _write_lines(shp)
        lines = maps.read_s2coast_lines(25.25, 25.29, 37.37, 37.42, shp_path=shp)
        assert len(lines) == 3
        assert all(line.geom_type == "LineString" for line in lines)
        assert lines[0].coords[0] == (25.26, 37.38)

    def test_coastline_segments_are_coordinate_arrays(self, tmp_path):
        shp = tmp_path / "coast.shp"
        _write_lines(shp)
        segs = maps.coastline_segments([25.26, 25.28, 37.38, 37.41], shp_path=shp)
        assert len(segs) == 3
        lx, ly = segs[0]
        assert isinstance(lx, np.ndarray) and np.allclose(lx, [25.26, 25.27])

    def test_missing_shapefile_falls_back_to_natural_earth(self, tmp_path, monkeypatch):
        calls = []
        monkeypatch.setattr(maps, "_natural_earth_segments",
                            lambda *box: calls.append(box) or ["ne"])
        segs = maps.coastline_segments([25.26, 25.28, 37.38, 37.41],
                                       shp_path=tmp_path / "absent.shp")
        assert segs == ["ne"]
        assert np.allclose(calls[0], (25.25, 25.29, 37.37, 37.42))

    def test_empty_result_falls_back_too(self, tmp_path, monkeypatch):
        shp = tmp_path / "coast.shp"
        _write_lines(shp)
        monkeypatch.setattr(maps, "_natural_earth_segments", lambda *box: ["ne"])
        assert maps.coastline_segments([0.0, 0.1, 0.0, 0.1], shp_path=shp) == ["ne"]

    def test_default_path_is_under_config_s2coast_dir(self):
        from downscaling.config import S2COAST_DIR
        assert maps.s2coast_line_path() == S2COAST_DIR / "S2Coast-2023_Polyline_diss.shp"


def test_apply_map_style_sets_sizes():
    import matplotlib.pyplot as plt
    with plt.rc_context():
        maps.apply_map_style(9, 10, 9, 7, 150)
        assert plt.rcParams["font.size"] == 9
        assert plt.rcParams["xtick.labelsize"] == 7
        assert plt.rcParams["savefig.dpi"] == 150
        assert plt.rcParams["pdf.fonttype"] == 42
