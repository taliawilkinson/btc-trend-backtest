"""Download daily Bitcoin prices to data/btc_usd_daily.csv.

Run once (needs internet):  python scripts/download_data.py
Tries Yahoo Finance first, then Coinbase. Re-run any time to refresh.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))   # run without installing

from btcbacktest.data import DATA_CSV, clean, download_coinbase, download_yahoo, missing_days, save


def main():
    for name, fn in (("Yahoo Finance BTC-USD (yfinance)", download_yahoo),
                     ("Coinbase Exchange BTC-USD daily candles", download_coinbase)):
        try:
            close = clean(fn())
            break
        except Exception as e:                       # network, rate limit, API change
            print(f"{name} failed: {e!r}")
    else:
        raise SystemExit("Both sources failed. Check your internet connection and try again.")
    save(close, name)
    gaps = missing_days(close)
    print(f"Saved {len(close)} days from {close.index[0].date()} to {close.index[-1].date()} "
          f"({name}) -> {DATA_CSV}")
    print(f"Missing calendar days: {len(gaps)}" + (f" e.g. {list(gaps[:5].date)}" if len(gaps) else ""))
    print(f"Last close: ${close.iloc[-1]:,.0f}")


if __name__ == "__main__":
    main()
