"""Turn a signal into daily strategy returns, after trading costs."""
import pandas as pd


def backtest(close, signal, cost_bps=10.0):
    """Daily P&L of trading `signal` on `close`.

    Timing (this is where look-ahead bias usually sneaks in):
      * signal[t] is decided from the close of day t.
      * We trade at that close, so the position is held over t -> t+1 and
        earns the return of day t+1.  In code: position = signal.shift(1).
    Costs: every unit of change in the position (turnover) pays `cost_bps`
    basis points of the amount traded. Going cash -> fully long is a turnover
    of 1, so a full round trip (in and out) costs 2 x cost_bps.

    Returns a DataFrame with columns
      ret       Bitcoin's own daily return
      position  fraction of capital in Bitcoin during that day
      turnover  |change in position| on that day
      gross     position x ret
      cost      turnover x cost
      net       gross - cost  (what you actually earn)
    """
    signal = signal.reindex(close.index).fillna(0.0)
    ret = close.pct_change().fillna(0.0)
    position = signal.shift(1).fillna(0.0)
    turnover = position.diff().abs()
    turnover.iloc[0] = abs(position.iloc[0])
    gross = position * ret
    cost = turnover * cost_bps / 1e4
    return pd.DataFrame({"ret": ret, "position": position, "turnover": turnover,
                         "gross": gross, "cost": cost, "net": gross - cost})


def window(bt, start=None, end=None):
    """Slice a backtest to [start, end]. Signals were computed on full history,
    which is fine: each one only looks backwards, so the slice has no leakage
    and the start of the window isn't stuck in the warm-up period."""
    return bt.loc[start:end]


def equity(returns, start_value=1.0):
    """Growth of 1 unit of money from compounding daily returns."""
    return start_value * (1 + returns).cumprod()
