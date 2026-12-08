import numpy as np
import pandas as pd
import pytest

from tailrisk import data


def _frame(close, volume):
    idx = pd.date_range("2020-12-21", periods=len(close), freq="B")
    return pd.DataFrame({"close": close, "volume": volume}, index=idx)


def test_stale_rows_are_zero_volume_repeats_of_the_previous_close():
    df = _frame([10.0, 11.0, 11.0, 11.0, 12.0, 12.0, 12.0],
                [100, 100, 0, 0, 100, 100, 0])
    # rows 2-3: forward-filled holidays; row 5: unchanged close but traded (kept); row 6: stale
    assert data.stale_rows(df).tolist() == [False, False, True, True, False, False, True]


def test_zero_volume_with_a_new_close_is_kept():
    df = _frame([10.0, 10.5], [100, 0])
    assert not data.stale_rows(df).any()


def test_dropping_stale_rows_keeps_the_total_log_return():
    df = _frame([10.0, 11.0, 11.0, 11.0, 12.0], [1, 1, 0, 0, 1])
    kept = df[~data.stale_rows(df)]
    r_all, r_kept = data.log_returns(df["close"]), data.log_returns(kept["close"])
    assert len(r_kept) == len(r_all) - 2 and (r_kept != 0).all()
    assert np.isclose(r_all.sum(), r_kept.sum())


@pytest.mark.skipif("DBK.DE" not in data.local_symbols(), reason="data not downloaded")
def test_dax_holidays_are_dropped_by_default():
    raw = data.load_ohlcv("DBK.DE", drop_stale=False)
    clean = data.load_ohlcv("DBK.DE")
    assert data.stale_rows(raw).sum() > 50 and not data.stale_rows(clean).any()
    assert not any((d.month, d.day) in {(12, 25), (12, 26)} for d in clean.index)


def test_download_universe_option(monkeypatch):
    from tailrisk import config
    seen = []
    monkeypatch.setattr(data, "download", lambda symbols: seen.extend(symbols) or [])
    data.main(["download", "--universe"])
    assert seen == list(config.UNIVERSE)
