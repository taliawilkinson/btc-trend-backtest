"""Performance metrics. Crypto trades 365 days a year, so annualise with 365."""
import numpy as np
import pandas as pd

DAYS_PER_YEAR = 365


def total_return(r):
    return float((1 + r).prod() - 1)


def cagr(r, periods=DAYS_PER_YEAR):
    """Compound annual growth rate: the constant yearly return giving the same end value."""
    years = len(r) / periods
    growth = float((1 + r).prod())
    return growth ** (1 / years) - 1 if growth > 0 else -1.0


def ann_vol(r, periods=DAYS_PER_YEAR):
    """Annualised volatility: daily std x sqrt(days per year) (assumes independent days)."""
    return float(r.std(ddof=1) * np.sqrt(periods))


def sharpe(r, periods=DAYS_PER_YEAR, rf_daily=0.0):
    """Annualised Sharpe ratio = mean(excess daily return) / std(daily return) x sqrt(365).

    We use a 0% risk-free rate (cash earns nothing in this backtest), so this is
    really a return / risk ratio. With UK/US cash rates of 4-5% in 2023-25 the
    true excess-return Sharpe would be lower for both the strategy and buy-and-hold.
    """
    x = r - rf_daily
    sd = x.std(ddof=1)
    return float(x.mean() / sd * np.sqrt(periods)) if sd > 0 else float("nan")


def drawdown(r):
    """Fall from the running peak of the equity curve, as a fraction (<= 0)."""
    eq = (1 + r).cumprod()
    return eq / eq.cummax() - 1


def max_drawdown(r):
    return float(drawdown(r).min())


def calmar(r, periods=DAYS_PER_YEAR):
    """CAGR divided by the size of the worst drawdown."""
    mdd = max_drawdown(r)
    return cagr(r, periods) / abs(mdd) if mdd < 0 else float("nan")


def summarize(bt, periods=DAYS_PER_YEAR):
    """One row of metrics for a backtest DataFrame (from engine.backtest), using net returns."""
    r = bt["net"]
    years = len(r) / periods
    trades = float((bt["turnover"] > 0).sum())
    return {
        "start": bt.index[0].date().isoformat(),
        "end": bt.index[-1].date().isoformat(),
        "years": round(years, 2),
        "total_return": total_return(r),
        "cagr": cagr(r, periods),
        "vol": ann_vol(r, periods),
        "sharpe": sharpe(r, periods),
        "max_drawdown": max_drawdown(r),
        "calmar": calmar(r, periods),
        "time_in_market": float(bt["position"].mean()),
        "trades_per_year": trades / years,
        "cost_drag": float(bt["cost"].sum() / years),   # simple sum of costs per year
    }
