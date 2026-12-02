"""Download and load daily Bitcoin closing prices."""
import json
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA_CSV = ROOT / "data" / "btc_usd_daily.csv"


def _today_utc():
    return pd.Timestamp(datetime.now(timezone.utc).date())


def download_yahoo():
    """Full daily history of BTC-USD from Yahoo Finance (starts 2014-09-17)."""
    import yfinance as yf

    hist = yf.Ticker("BTC-USD").history(period="max", interval="1d", auto_adjust=False)
    if hist.empty:
        raise RuntimeError("Yahoo returned no rows")
    idx = pd.DatetimeIndex(hist.index)
    if idx.tz is not None:
        idx = idx.tz_convert("UTC").tz_localize(None)
    return pd.Series(hist["Close"].to_numpy(), index=idx.normalize(), name="close")


def download_coinbase(start="2015-07-20"):
    """Fallback: Coinbase Exchange public daily candles (no API key, 300 days per call)."""
    url = "https://api.exchange.coinbase.com/products/BTC-USD/candles"
    rows, t0, end = [], pd.Timestamp(start), _today_utc()
    while t0 < end:
        t1 = min(t0 + timedelta(days=299), end)
        q = f"{url}?granularity=86400&start={t0.isoformat()}Z&end={t1.isoformat()}Z"
        req = urllib.request.Request(q, headers={"User-Agent": "btcbacktest/0.1"})
        with urllib.request.urlopen(req, timeout=30) as r:
            rows += json.load(r)          # [time, low, high, open, close, volume]
        t0 = t1 + timedelta(days=1)
    df = pd.DataFrame(rows, columns=["time", "low", "high", "open", "close", "volume"])
    df["date"] = pd.to_datetime(df.time, unit="s")
    return df.drop_duplicates("date").set_index("date").close.sort_index()


def clean(close):
    """Sort, drop duplicates and today's unfinished candle, and check for gaps."""
    close = close[~close.index.duplicated(keep="last")].sort_index().astype(float)
    close = close[close.index < _today_utc()]          # today's bar is still moving
    close = close[close > 0].dropna()
    close.index.name = "date"
    close.name = "close"
    return close


def missing_days(close):
    """Calendar days with no price. Crypto trades every day, so this should be empty."""
    full = pd.date_range(close.index[0], close.index[-1], freq="D")
    return full.difference(close.index)


def save(close, source, path=DATA_CSV):
    path.parent.mkdir(parents=True, exist_ok=True)
    close.to_frame().to_csv(path, float_format="%.2f")
    (path.parent / "SOURCE.txt").write_text(
        f"source: {source}\ndownloaded: {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC\n"
        f"rows: {len(close)}\nfirst: {close.index[0].date()}\nlast: {close.index[-1].date()}\n"
    )


def load_prices(path=DATA_CSV):
    """Daily close as a pandas Series indexed by date. Gaps (if any) are forward-filled."""
    if not Path(path).exists():
        raise FileNotFoundError(f"{path} not found. Run: python scripts/download_data.py")
    close = pd.read_csv(path, parse_dates=["date"], index_col="date")["close"]
    close = close[~close.index.duplicated(keep="last")].sort_index()
    gaps = missing_days(close)
    if len(gaps):
        # Forward-fill = "price didn't change that day": a 0% return, no invented move.
        close = close.reindex(pd.date_range(close.index[0], close.index[-1], freq="D")).ffill()
        close.index.name = "date"
    return close
