import pandas as pd

from btcbacktest.data import load_prices, missing_days


def test_load_fills_missing_day(tmp_path):
    csv = tmp_path / "p.csv"
    pd.DataFrame({"date": ["2024-01-01", "2024-01-02", "2024-01-04"],
                  "close": [100, 110, 120]}).to_csv(csv, index=False)
    close = load_prices(csv)
    assert len(close) == 4 and close.loc["2024-01-03"] == 110      # no invented move
    assert len(missing_days(close)) == 0
