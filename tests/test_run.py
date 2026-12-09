import json
import warnings

import numpy as np
import pandas as pd
import pytest

from tailrisk import backtest, data, run
from tailrisk.engine import RiskModel


class DoubleQuantile(RiskModel):
    """Test double: vectorised empirical VaR/ES."""

    name = "double"
    measures = ("var", "es")

    def __init__(self, scale: float = 1.0):
        self.scale = scale

    def fit(self, train, rng):
        return np.sort(train)

    def predict(self, params, recent, alphas):
        out = {}
        for a in alphas:
            q = np.quantile(params, a)
            out[("var", a)] = -q * self.scale
            out[("es", a)] = -params[params <= q].mean() * self.scale
        return out

    def forecast_windows(self, windows, alphas):
        out = {}
        for a in alphas:
            q = np.quantile(windows, a, axis=1)
            mask = windows <= q[:, None]
            out[("var", a)] = -q * self.scale
            out[("es", a)] = -(windows * mask).sum(axis=1) / mask.sum(axis=1) * self.scale
        return out


SYMBOL = "IBM"
needs_data = pytest.mark.skipif(SYMBOL not in data.local_symbols(), reason="data not downloaded")


@needs_data
def test_end_to_end_with_test_double(tmp_path):
    models = {"double": DoubleQuantile(), "hdi_double": DoubleQuantile(scale=0.8)}
    res = run.main(["--symbols", SYMBOL, "--reports-dir", str(tmp_path), "--window", "250",
                    "--start", "2015-01-01", "--end", "2019-12-31"], models=models)
    bt = tmp_path / "backtest"
    for f in ("by_symbol.csv", "pooled.csv", "dm_pairwise.csv", "manifest.json"):
        assert (bt / f).exists()
    assert (tmp_path / "forecasts" / SYMBOL / "double.parquet").exists()

    table = pd.read_csv(bt / "by_symbol.csv")
    assert list(table.columns) == backtest.TABLE_COLUMNS
    assert len(table) == 2 * 3
    assert table.loc[table.method == "hdi_double", "is_hdi"].all()
    assert table["fz0"].notna().all()
    # the 0.8-scaled VaR must violate more often than the unscaled one
    r = table.pivot(index="alpha", columns="method", values="rate")
    assert (r["hdi_double"] >= r["double"]).all()

    m = json.loads((bt / "manifest.json").read_text())
    assert m["data"]["revision"] == data.REVISION
    assert m["config"]["window"] == 250 and set(m["methods"]) == set(models)
    assert m["methods"]["hdi_double"]["hyperparameters"]["scale"] == 0.8
    assert "git_commit" in m and m["timings_seconds"][f"{SYMBOL}/double"] >= 0
    assert res["dm"]["dm_stat"].notna().all()


@needs_data
def test_tables_only_rebuilds_identical_tables(tmp_path):
    models = {"double": DoubleQuantile(), "hdi_double": DoubleQuantile(scale=0.8)}
    run.main(["--symbols", SYMBOL, "--reports-dir", str(tmp_path), "--window", "250",
              "--start", "2015-01-01", "--end", "2019-12-31"], models=models)
    bt = tmp_path / "backtest"
    before = {f: (bt / f).read_bytes() for f in ("by_symbol.csv", "pooled.csv", "dm_pairwise.csv")}
    forecast_manifest = json.loads((bt / "manifest.json").read_text())
    (bt / "pooled.csv").write_text("stale")
    res = run.main(["--tables-only", "--reports-dir", str(tmp_path)])
    for f, content in before.items():
        assert (bt / f).read_bytes() == content, f
    m = json.loads((bt / "manifest.json").read_text())
    assert {k: v for k, v in m.items() if k != "tables"} ==         {k: v for k, v in forecast_manifest.items() if k != "tables"}
    assert set(m["tables"]) == {"created_utc", "git_commit", "git_dirty"}
    assert res["pooled"]["rate_bb_low"].notna().all()


def test_unimportable_methods_are_skipped_with_warning():
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        models = run.instantiate(["definitely_not_registered"])
    assert models == {}
    assert any("skipping" in str(x.message) for x in w)


@needs_data
def test_real_hdi_methods_produce_level_columns(tmp_path):
    pytest.importorskip("tailrisk.methods.hdi")
    from tailrisk import methods
    names = [n for n in ("hdi_empirical", "hdi_kde") if n in methods.available()]
    if not names:
        pytest.skip("no HDI methods registered")
    res = run.main(["--symbols", SYMBOL, "--methods", *names, "--reports-dir", str(tmp_path),
                    "--window", "250", "--start", "2017-01-01", "--end", "2019-12-31"])
    t = res["by_symbol"]
    assert set(t.method) == set(names)
    assert t[backtest.LEVEL_COLUMNS].notna().all().all()
    assert (t["level_mean"] <= 2 * t["alpha"]).all() and t["level_p"].between(0, 1).all()
    assert res["pooled"][backtest.LEVEL_COLUMNS].notna().all().all()


@needs_data
def test_n_jobs_gives_the_same_outputs(tmp_path):
    """``--n-jobs 2`` runs the forecasts in worker processes; files and tables equal the serial run."""
    names = ["historical", "gaussian", "hdi_empirical"]
    common = ["--symbols", SYMBOL, "--methods", *names, "--window", "250",
              "--start", "2015-01-01", "--end", "2019-12-31"]
    serial = run.main([*common, "--reports-dir", str(tmp_path / "serial")])
    parallel = run.main([*common, "--reports-dir", str(tmp_path / "parallel"), "--n-jobs", "2"])
    for name in names:
        pd.testing.assert_frame_equal(
            pd.read_parquet(tmp_path / "parallel" / "forecasts" / SYMBOL / f"{name}.parquet"),
            pd.read_parquet(tmp_path / "serial" / "forecasts" / SYMBOL / f"{name}.parquet"), check_exact=True)
    for key in ("by_symbol", "pooled", "dm"):
        pd.testing.assert_frame_equal(parallel[key], serial[key], check_exact=True)
    assert parallel["manifest"]["config"]["n_jobs"] == 2
    assert parallel["manifest"]["timings_seconds"] == {} and parallel["manifest"]["total_seconds"] > 0


def test_explicitly_named_methods_fail_loudly():
    with pytest.raises(RuntimeError, match="definitely_not_registered"):
        run.instantiate(["definitely_not_registered"], strict=True)


@needs_data
def test_manifest_git_state_is_read_before_outputs_are_written(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(run, "_git", lambda *a: calls.append((a, (tmp_path / "backtest").exists())) or "")
    run.main(["--symbols", SYMBOL, "--methods", "historical", "--reports-dir", str(tmp_path), "--window", "250",
              "--start", "2018-01-01", "--end", "2019-12-31"])
    status_calls = [written for args, written in calls if args[0] == "status"]
    assert status_calls == [False]
