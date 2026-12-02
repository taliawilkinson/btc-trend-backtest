# Data

`btc_usd_daily.csv` is created by `python scripts/download_data.py`. It is not committed.

- **Source:** Yahoo Finance, ticker `BTC-USD` (via the `yfinance` package). If Yahoo
  fails, the script falls back to Coinbase Exchange's public daily candles.
- **Columns:** `date` (UTC calendar day), `close` (USD price at 00:00 UTC the next day,
  i.e. the end of that UTC day).
- **History:** Yahoo starts on 17 Sep 2014. Coinbase starts in mid 2015.
- Crypto trades every day, so there are 365 rows a year and no weekends to skip.
  That is why returns are annualised with 365, not 252.
- The file `data/SOURCE.txt` records which source was used and when.
