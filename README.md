# Bitcoin trend-following backtest

Does a simple trend rule beat just holding Bitcoin, once you count trading costs
and test it on data it was never tuned on?

The rule: **hold Bitcoin when its price is above its N-day moving average,
otherwise hold cash.** N is chosen on 2015–2020 data only and then frozen. The
rule is tested on 2021 onwards, against buy-and-hold over exactly the same days.

> **Results:** run `python scripts/run_backtest.py`. It writes the full table to
> `results/summary.md` and the figures to `results/figures/`.
> *(This section gets the real numbers once the backtest has been run on
> downloaded data.)*

## Method

| Step | Choice | Why |
|---|---|---|
| Data | Daily BTC-USD close, Yahoo Finance (Coinbase as fallback), Sep 2014 onwards | Free, public, longest daily history |
| Signal | Close > N-day simple moving average → long, else cash | Classic trend rule. Long/flat only: no shorting or leverage |
| Timing | Decide at day *t*'s close, earn day *t+1*'s return | Avoids look-ahead bias (tested in `tests/test_signals.py`, `tests/test_engine.py`) |
| Costs | 10 bps per unit traded (a round trip costs 0.2%); also 0–100 bps | Typical exchange fee plus spread on a liquid pair |
| Tuning | N from {10, 20, 30, 50, 75, 100, 150, 200}, best in-sample Sharpe after costs | One choice, made once, before seeing test data |
| In-sample | Apr 2015 – Dec 2020 (after a 200-day warm-up) | |
| Out-of-sample | Jan 2021 – latest | Includes the 2021 peak, the 2022 crash and the 2023–25 recovery |
| Baseline | Buy-and-hold Bitcoin, same days, same cost model | The bar any timing rule must clear |
| Metrics | CAGR, volatility, Sharpe (0% risk-free), max drawdown, time in market, trades per year | Annualised with 365 days: crypto trades every day |

### Robustness checks

- **Bootstrap confidence intervals** for Sharpe and for the Sharpe difference vs
  buy-and-hold (circular block bootstrap, 20-day blocks, 2,000 resamples).
- **Walk-forward:** re-pick N every January using only earlier data, trade that
  year, repeat from 2017. Tests the whole *procedure*, not one lucky N.
- **Every lookback, in and out of sample:** is the chosen N on a plateau or a lucky spike?
- **Cost sensitivity and break-even cost.**
- **Momentum variant:** "past N-day return > 0" instead of a moving average.
- **Placebo test:** shift the strategy's exact trades to random dates 1,000 times.
  If the real timing isn't better than most shifted copies, the edge might just be luck.

## Quick start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install --upgrade pip && pip install -r requirements.txt
pytest                               # 17 tests on synthetic prices, no internet needed
python scripts/download_data.py      # downloads data/btc_usd_daily.csv
python scripts/run_backtest.py       # writes results/ (about 10 seconds)
```

## Layout

```
src/btcbacktest/  data.py  signals.py  engine.py  metrics.py  validation.py  plots.py
scripts/          download_data.py  run_backtest.py
tests/            one file per module (synthetic prices)
results/          summary.md, metrics.csv, other tables and figures (generated)
```

## Limitations

- **One asset, one rule family.** Bitcoin is also the survivor of thousands of
  coins (survivorship bias): testing on the one that made it flatters any long-biased rule.
- **Short history.** About 12 years, with only a few big boom-and-bust cycles. A trend rule
  makes most of its money in a handful of big moves, so results are noisy (see the CIs).
- **Cash earns 0%.** In reality cash earned 4–5% in 2023–25, which would help the
  strategy (it sits in cash about half the time) and lower both Sharpe ratios if subtracted as the risk-free rate.
- **Daily closes are a UTC-midnight snapshot** of an aggregated price, not a fill on a
  real exchange. No slippage model beyond the flat cost.
- **No tax**, and no funding, custody or exchange risk.
