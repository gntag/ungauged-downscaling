"""
Failure handling of the CDS download scripts (cerra_data/cerra_data.py,
land_mask/download_land_masks.py), with a fake CDS client: nothing is
downloaded and everything is written under tmp_path.
"""
import pytest

import cerra_data.cerra_data as cd
import land_mask.download_land_masks as lm


class FakeClient:
    """Writes a small file per request; fails requests matching `fail_on`."""

    def __init__(self, fail_on=(), partial=False):
        self.fail_on = fail_on
        self.partial = partial
        self.targets = []

    def retrieve(self, dataset, request, target):
        self.targets.append(target)
        name = str(request.get("variable"))
        if any(key in name for key in self.fail_on):
            if self.partial:
                with open(target, "wb") as f:
                    f.write(b"trunc")
            raise RuntimeError(f"CDS refused {name}")
        with open(target, "wb") as f:
            f.write(b"CDF-complete")


class TestCerraDownloads:
    def _run(self, monkeypatch, tmp_path, client):
        monkeypatch.setattr(cd.cdsapi, "Client", lambda: client)
        monkeypatch.setattr("sys.argv", ["prog", "--start-year", "2000", "--end-year", "2000",
                                         "--output-dir", str(tmp_path)])
        cd.main()

    def test_orography_failure_is_counted_and_exits_non_zero(self, monkeypatch, tmp_path, capsys):
        with pytest.raises(SystemExit) as exit_info:
            self._run(monkeypatch, tmp_path, FakeClient(fail_on=("orography",)))
        assert exit_info.value.code == 1
        out = capsys.readouterr().out
        assert "orography" in out and "All downloads completed successfully" not in out
        # the other downloads still ran
        assert (tmp_path / "total_precipitation" / "total_precipitation_2000.nc").exists()

    def test_any_variable_failure_exits_non_zero(self, monkeypatch, tmp_path):
        with pytest.raises(SystemExit) as exit_info:
            self._run(monkeypatch, tmp_path, FakeClient(fail_on=("total_precipitation",)))
        assert exit_info.value.code == 1

    def test_all_good_exits_cleanly(self, monkeypatch, tmp_path, capsys):
        self._run(monkeypatch, tmp_path, FakeClient())
        assert "All downloads completed successfully" in capsys.readouterr().out
        assert not list(tmp_path.rglob("*.part"))

    def test_interrupted_download_leaves_no_target(self, tmp_path):
        client = FakeClient(fail_on=("total_precipitation",), partial=True)
        with pytest.raises(RuntimeError):
            cd.download_forecast_variable_year(client, 2000, "total_precipitation",
                                               tmp_path, overwrite=False)
        target = tmp_path / "total_precipitation" / "total_precipitation_2000.nc"
        assert not target.exists()
        assert not target.with_name(target.name + ".part").exists()
        # a later run does not mistake anything for a finished file
        cd.download_forecast_variable_year(FakeClient(), 2000, "total_precipitation",
                                           tmp_path, overwrite=False)
        assert target.read_bytes() == b"CDF-complete"

    def test_stale_part_file_is_replaced(self, tmp_path):
        target = tmp_path / "2m_temperature" / "2000" / "2m_temperature_2000_01.nc"
        target.parent.mkdir(parents=True)
        target.with_name(target.name + ".part").write_bytes(b"old")
        client = FakeClient()
        cd.download_analysis_variable_month(client, 2000, 1, "2m_temperature",
                                            tmp_path, overwrite=False)
        assert target.read_bytes() == b"CDF-complete"
        assert client.targets == [str(target.with_name(target.name + ".part"))]
        assert not target.with_name(target.name + ".part").exists()


class TestLandMaskDownloads:
    def _run(self, monkeypatch, tmp_path, client, *extra):
        monkeypatch.setattr(lm.cdsapi, "Client", lambda: client)
        monkeypatch.setattr("sys.argv", ["prog", "--out-dir", str(tmp_path), *extra])
        lm.main()

    def test_cerra_failure_exits_non_zero(self, monkeypatch, tmp_path, capsys):
        with pytest.raises(SystemExit) as exit_info:
            self._run(monkeypatch, tmp_path, FakeClient(fail_on=("land_sea_mask",)),
                      "--skip-cordex")
        assert exit_info.value.code == 1
        assert "Done." not in capsys.readouterr().out

    def test_cordex_failure_exits_non_zero_after_trying_every_model(self, monkeypatch, tmp_path):
        client = FakeClient(fail_on=("land_area_fraction",))
        with pytest.raises(SystemExit) as exit_info:
            self._run(monkeypatch, tmp_path, client, "--skip-cerra")
        assert exit_info.value.code == 1
        assert len(client.targets) == 7

    def test_interrupted_download_leaves_no_target(self, tmp_path):
        client = FakeClient(fail_on=("land_area_fraction",), partial=True)
        params = lm._CORDEX_MODELS["ICHEC-EC-EARTH_DMI-HIRHAM5"]
        assert not lm.download_cordex_sftlf(client, "ICHEC-EC-EARTH_DMI-HIRHAM5", params,
                                            tmp_path)
        assert list(tmp_path.iterdir()) == []
        assert client.targets[0].endswith(".nc.part")

    def test_cerra_mask_goes_through_a_part_file(self, tmp_path):
        client = FakeClient()
        target = tmp_path / "cerra_lsm.nc"
        target.with_name(target.name + ".part").write_bytes(b"stale")
        assert lm.download_cerra_lsm(client, tmp_path)
        assert target.read_bytes() == b"CDF-complete"
        assert [p.name for p in tmp_path.iterdir()] == ["cerra_lsm.nc"]

    def test_success_exits_cleanly(self, monkeypatch, tmp_path, capsys):
        self._run(monkeypatch, tmp_path, FakeClient(), "--skip-cerra",
                  "--model", "ICHEC-EC-EARTH_DMI-HIRHAM5")
        assert "Done." in capsys.readouterr().out
