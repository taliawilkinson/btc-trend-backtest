"""Out-of-sample tools: parameter choice, walk-forward, bootstrap and a placebo test."""
import numpy as np
import pandas as pd

from .engine import backtest
from .metrics import sharpe


def lookback_grid(close, signal_fn, lookbacks, cost_bps, periods):
    """Sharpe of each lookback in each named period.

    periods: dict like {"in_sample": (start, end), "out_of_sample": (start, end)}.
    Returns a DataFrame indexed by lookback with one Sharpe column per period.
    """
    rows = {}
    for n in lookbacks:
        bt = backtest(close, signal_fn(close, n), cost_bps)
        rows[n] = {name: sharpe(bt.net.loc[a:b]) for name, (a, b) in periods.items()}
    out = pd.DataFrame(rows).T
    out.index.name = "lookback"
    return out


def pick_lookback(close, signal_fn, lookbacks, cost_bps, start, end):
    """The lookback with the best net Sharpe on [start, end]. Uses no data after `end`."""
    hist = close.loc[:end]                       # cut first: later prices cannot leak in
    scores = {n: sharpe(backtest(hist, signal_fn(hist, n), cost_bps).net.loc[start:end])
              for n in lookbacks}
    return max(scores, key=scores.get), scores


def walk_forward(close, signal_fn, lookbacks, cost_bps, first_test_year, train_start=None):
    """Re-pick the lookback once a year using only earlier data, then trade the next year.

    For each year Y from `first_test_year` to the last year in the data:
      1. pick the lookback with the best Sharpe on [train_start, 31 Dec Y-1]  (expanding window)
      2. trade year Y with that lookback
    The stitched-together year-Y returns are a fully out-of-sample track record
    of the whole procedure, including the parameter choice.
    """
    # Score every lookback on the same days: skip the longest rule's warm-up period.
    if train_start is None:
        train_start = close.index[0] + pd.Timedelta(days=max(lookbacks))
    pieces, choices = [], []
    for year in range(first_test_year, close.index[-1].year + 1):
        train_end = pd.Timestamp(year - 1, 12, 31)
        n, scores = pick_lookback(close, signal_fn, lookbacks, cost_bps, train_start, train_end)
        bt = backtest(close, signal_fn(close, n), cost_bps).loc[str(year)]
        pieces.append(bt)
        choices.append({"year": year, "lookback": n, "train_sharpe": scores[n]})
    wf = pd.concat(pieces)
    # If the chosen lookback changes on 1 Jan the position can jump; recompute
    # turnover across the joins so that switch pays its trading cost too.
    wf["turnover"] = wf["position"].diff().abs().fillna(wf["turnover"])
    cost_per_unit = cost_bps / 1e4
    wf["cost"] = wf["turnover"] * cost_per_unit
    wf["net"] = wf["gross"] - wf["cost"]
    return wf, pd.DataFrame(choices)


def _block_indices(n, block, rng):
    """Indices for one circular block-bootstrap sample of length n."""
    starts = rng.integers(0, n, size=int(np.ceil(n / block)))
    return (starts[:, None] + np.arange(block)[None, :]).ravel()[:n] % n


def bootstrap_sharpe(returns, other=None, n_boot=2000, block=20, seed=0):
    """Block-bootstrap the Sharpe ratio (and optionally the Sharpe difference vs `other`).

    Daily returns are not independent (volatility clusters, trends persist), so we
    resample blocks of `block` consecutive days instead of single days.
    The same blocks are used for both series (paired), so the difference
    keeps their day-by-day relationship.
    Returns a dict of 2.5% / 97.5% percentiles.
    """
    rng = np.random.default_rng(seed)
    a = np.asarray(returns)
    b = None if other is None else np.asarray(other)
    sa, sd = [], []
    for _ in range(n_boot):
        idx = _block_indices(len(a), block, rng)
        s1 = sharpe(pd.Series(a[idx]))
        sa.append(s1)
        if b is not None:
            sd.append(s1 - sharpe(pd.Series(b[idx])))
    out = {"sharpe_lo": np.percentile(sa, 2.5), "sharpe_hi": np.percentile(sa, 97.5)}
    if b is not None:
        out |= {"diff_lo": np.percentile(sd, 2.5), "diff_hi": np.percentile(sd, 97.5),
                "p_diff_le_0": float(np.mean(np.array(sd) <= 0))}
    return out


def placebo_shift(bt, start, end, n_draws=1000, min_shift=60, cost_bps=10.0, seed=0):
    """Placebo test: is the strategy's TIMING worth anything?

    Take the strategy's own position series and rotate it in time by a random
    number of days (circularly). This keeps exactly the same time in market,
    number of trades and length of each holding, but lines them up with the
    wrong days. If the real strategy isn't better than most rotated copies,
    its result could be luck rather than skill at timing.
    Returns (array of placebo Sharpes, real Sharpe, p-value).
    """
    rng = np.random.default_rng(seed)
    w = bt.loc[start:end]
    ret, pos = w["ret"].to_numpy(), w["position"].to_numpy()
    real = sharpe(w["net"])
    sims = []
    for _ in range(n_draws):
        k = rng.integers(min_shift, len(pos) - min_shift)
        p = np.roll(pos, k)
        turnover = np.abs(np.diff(p, prepend=p[0]))
        net = p * ret - turnover * cost_bps / 1e4
        sims.append(sharpe(pd.Series(net)))
    sims = np.array(sims)
    p_value = (1 + np.sum(sims >= real)) / (1 + n_draws)
    return sims, real, float(p_value)
