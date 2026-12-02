"""Run every experiment and write results/ (metrics, tables, figures, summary.md).

    python scripts/run_backtest.py            # uses data/btc_usd_daily.csv
    python scripts/run_backtest.py --csv other.csv

Design (all decided BEFORE looking at out-of-sample results):
  * Strategy: long Bitcoin when the close is above its N-day moving average, else cash.
  * N is chosen from LOOKBACKS by best in-sample Sharpe (after costs).
  * In-sample: from the end of the longest warm-up to IS_END. Out-of-sample: OOS_START on.
  * Baseline: buy-and-hold Bitcoin over exactly the same days.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))   # run without installing

import argparse
from pathlib import Path

import pandas as pd

from btcbacktest import plots
from btcbacktest.data import DATA_CSV, load_prices
from btcbacktest.engine import backtest
from btcbacktest.metrics import summarize
from btcbacktest.signals import always_long, momentum, sma_trend
from btcbacktest.validation import (bootstrap_sharpe, lookback_grid, pick_lookback,
                                    placebo_shift, walk_forward)

LOOKBACKS = [10, 20, 30, 50, 75, 100, 150, 200]
COST_BPS = 10            # per unit traded: ~0.1% exchange fee + spread for a liquid BTC pair
COST_GRID = [0, 10, 25, 50, 75, 100]
IS_END, OOS_START = "2020-12-31", "2021-01-01"
WF_FIRST_YEAR = 2017
SEED = 0

ROOT = Path(__file__).resolve().parents[1]
OUT, FIG = ROOT / "results", ROOT / "results" / "figures"


def row(label, bt, bench=None, **extra):
    """Metrics + bootstrap CI for one backtest window; Sharpe difference vs `bench` if given."""
    m = {"experiment": label, **extra, **summarize(bt)}
    ci = bootstrap_sharpe(bt.net, None if bench is None else bench.net, seed=SEED)
    m |= {k: v for k, v in ci.items()}
    if bench is not None:
        m["sharpe_minus_buy_hold"] = m["sharpe"] - summarize(bench)["sharpe"]
    return m


def breakeven_cost(close, signal, start, bh_sharpe):
    """Smallest cost (bps, 1-bp steps) at which the strategy's Sharpe falls below buy-and-hold."""
    for c in range(0, 501):
        if summarize(backtest(close, signal, c).loc[start:])["sharpe"] < bh_sharpe:
            return c
    return None


def main(csv):
    OUT.mkdir(exist_ok=True)
    FIG.mkdir(exist_ok=True)
    close = load_prices(csv)
    is_start = (close.index[0] + pd.Timedelta(days=max(LOOKBACKS))).normalize()
    IS, OOS = slice(is_start, IS_END), slice(OOS_START, None)
    print(f"Data {close.index[0].date()} to {close.index[-1].date()} ({len(close)} days)")
    print(f"In-sample {is_start.date()} to {IS_END}; out-of-sample {OOS_START} to {close.index[-1].date()}")

    bh = backtest(close, always_long(close), COST_BPS)

    # 1. choose N in-sample only
    n_sma, _ = pick_lookback(close, sma_trend, LOOKBACKS, COST_BPS, is_start, IS_END)
    n_mom, _ = pick_lookback(close, momentum, LOOKBACKS, COST_BPS, is_start, IS_END)
    sma = sma_trend(close, n_sma)
    strat = backtest(close, sma, COST_BPS)
    print(f"Chosen in-sample: SMA lookback {n_sma}, momentum lookback {n_mom}")

    # 2. headline table
    wf, wf_choices = walk_forward(close, sma_trend, LOOKBACKS, COST_BPS, WF_FIRST_YEAR)
    wf_bh = bh.loc[wf.index]
    rows = [
        row("A. Buy-and-hold", bh[IS], period="in-sample", cost_bps=COST_BPS),
        row(f"B. SMA({n_sma}) trend", strat[IS], bh[IS], period="in-sample", lookback=n_sma, cost_bps=COST_BPS),
        row("A. Buy-and-hold", bh[OOS], period="out-of-sample", cost_bps=COST_BPS),
        row(f"B. SMA({n_sma}) trend", strat[OOS], bh[OOS], period="out-of-sample", lookback=n_sma, cost_bps=COST_BPS),
        row(f"C. SMA({n_sma}) trend, no costs", backtest(close, sma, 0)[OOS], bh[OOS],
            period="out-of-sample", lookback=n_sma, cost_bps=0),
        row(f"D. SMA({n_sma}) trend, 50 bps costs", backtest(close, sma, 50)[OOS], bh[OOS],
            period="out-of-sample", lookback=n_sma, cost_bps=50),
        row(f"E. Momentum({n_mom}) (return > 0)", backtest(close, momentum(close, n_mom), COST_BPS)[OOS],
            bh[OOS], period="out-of-sample", lookback=n_mom, cost_bps=COST_BPS),
        row("F. Walk-forward SMA (lookback re-picked each year)", wf, wf_bh,
            period=f"walk-forward {WF_FIRST_YEAR}+", lookback="yearly", cost_bps=COST_BPS),
        row("A. Buy-and-hold (walk-forward years)", wf_bh, period=f"walk-forward {WF_FIRST_YEAR}+",
            cost_bps=COST_BPS),
    ]
    metrics = pd.DataFrame(rows)
    metrics.to_csv(OUT / "metrics.csv", index=False, float_format="%.4f")

    # 3. robustness tables
    periods = {"in_sample": (is_start, IS_END), "out_of_sample": (OOS_START, None)}
    grid = lookback_grid(close, sma_trend, LOOKBACKS, COST_BPS, periods)
    grid_mom = lookback_grid(close, momentum, LOOKBACKS, COST_BPS, periods)
    grid.join(grid_mom, rsuffix="_momentum").to_csv(OUT / "lookback_grid.csv", float_format="%.3f")

    bh_oos_sharpe = summarize(bh[OOS])["sharpe"]
    costs = pd.DataFrame({c: {"strategy_sharpe": summarize(backtest(close, sma, c)[OOS])["sharpe"],
                              "strategy_cagr": summarize(backtest(close, sma, c)[OOS])["cagr"],
                              "buy_hold_sharpe": summarize(backtest(close, always_long(close), c)[OOS])["sharpe"]}
                          for c in COST_GRID}).T
    costs.index.name = "cost_bps"
    costs.to_csv(OUT / "cost_sensitivity.csv", float_format="%.3f")
    be = breakeven_cost(close, sma, OOS_START, bh_oos_sharpe)

    sims, real, p = placebo_shift(strat, OOS_START, None, cost_bps=COST_BPS, seed=SEED)
    pd.Series(sims, name="placebo_sharpe").to_csv(OUT / "placebo_sharpes.csv", index=False)

    yearly = pd.DataFrame({
        "strategy": strat.net.loc[is_start:].groupby(strat.loc[is_start:].index.year).apply(lambda r: (1 + r).prod() - 1),
        "buy_hold": bh.net.loc[is_start:].groupby(bh.loc[is_start:].index.year).apply(lambda r: (1 + r).prod() - 1),
        "time_in_market": strat.position.loc[is_start:].groupby(strat.loc[is_start:].index.year).mean(),
    })
    yearly.index.name = "year"
    yearly.to_csv(OUT / "yearly_returns.csv", float_format="%.4f")
    wf_choices.to_csv(OUT / "walk_forward_choices.csv", index=False, float_format="%.3f")

    # 4. figures
    plots.equity_and_drawdown(strat.net[OOS], bh.net[OOS], f"SMA({n_sma}) trend, 10 bps costs",
                              FIG / "equity_out_of_sample.png")
    plots.sharpe_by_lookback(grid, n_sma, summarize(bh[IS])["sharpe"], bh_oos_sharpe,
                             FIG / "sharpe_by_lookback.png")
    plots.placebo_hist(sims, real, bh_oos_sharpe, p, FIG / "placebo.png")
    plots.cost_curve(costs, FIG / "cost_sensitivity.png")

    # 5. plain-text summary
    write_summary(metrics, grid, costs, be, real, sims, p, yearly, wf_choices, n_sma, close, is_start)
    print((OUT / "summary.md").read_text())


def pct(x):
    return f"{100 * x:.1f}%"


def write_summary(metrics, grid, costs, be, real, sims, p, yearly, wf_choices, n_sma, close, is_start):
    m = metrics
    lines = [
        "# Results summary (generated by scripts/run_backtest.py)", "",
        f"Data: {close.index[0].date()} to {close.index[-1].date()}, {len(close)} daily closes. "
        f"In-sample {is_start.date()} to {IS_END}; out-of-sample {OOS_START} onwards. "
        f"Costs {COST_BPS} bps per unit traded unless stated. Sharpe uses a 0% risk-free rate.", "",
        f"Lookback chosen in-sample: **{n_sma} days**.", "",
        "| Experiment | Period | CAGR | Vol | Sharpe (95% CI) | Max DD | In market | Trades/yr |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for _, r in m.iterrows():
        lines.append(f"| {r.experiment} | {r.period} | {pct(r.cagr)} | {pct(r.vol)} | "
                     f"{r.sharpe:.2f} ({r.sharpe_lo:.2f} to {r.sharpe_hi:.2f}) | {pct(r.max_drawdown)} | "
                     f"{pct(r.time_in_market)} | {r.trades_per_year:.1f} |")
    lines += ["", "Sharpe difference vs buy-and-hold (block bootstrap 95% CI, same days):", ""]
    for _, r in m.dropna(subset=["sharpe_minus_buy_hold"]).iterrows():
        lines.append(f"- {r.experiment}, {r.period}: {r.sharpe_minus_buy_hold:+.2f} "
                     f"({r.diff_lo:+.2f} to {r.diff_hi:+.2f}); share of resamples where strategy is not better: {r.p_diff_le_0:.2f}")
    lines += ["", "Sharpe by lookback (after costs):", "", grid.round(2).to_markdown(), "",
              "Out-of-sample cost sensitivity:", "", costs.round(3).to_markdown(), "",
              "Break-even cost (out of sample): " + (
                  "strategy Sharpe stays above buy-and-hold up to 500 bps" if be is None else
                  "strategy Sharpe is below buy-and-hold even with zero costs" if be == 0 else
                  f"strategy Sharpe falls below buy-and-hold at {be} bps per trade"), "",
              f"Placebo (same trades shifted to random dates, {len(sims)} draws): strategy Sharpe {real:.2f}, "
              f"placebo median {pd.Series(sims).median():.2f}, p = {p:.3f}", "",
              "Calendar-year returns:", "", yearly.map(pct).to_markdown(), "",
              "Walk-forward lookback choices:", "", wf_choices.round(2).to_markdown(index=False), ""]
    (OUT / "summary.md").write_text("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=DATA_CSV)
    main(ap.parse_args().csv)
