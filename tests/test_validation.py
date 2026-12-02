import numpy as np
import pandas as pd
import pytest

from btcbacktest.engine import backtest
from btcbacktest.signals import sma_trend
from btcbacktest.validation import bootstrap_sharpe, pick_lookback, placebo_shift, walk_forward
from btcbacktest.metrics import sharpe


def test_pick_lookback_ignores_data_after_end(random_walk):
    end = "2018-12-31"
    shocked = random_walk.copy()
    shocked.loc["2019-01-01":] = shocked.loc["2019-01-01":] * np.linspace(1, 50, len(shocked.loc["2019-01-01":]))
    a = pick_lookback(random_walk, sma_trend, [10, 50, 100], 10, "2017-06-01", end)
    b = pick_lookback(shocked, sma_trend, [10, 50, 100], 10, "2017-06-01", end)
    assert a == b


def test_walk_forward_covers_each_test_year_once(random_walk):
    wf, choices = walk_forward(random_walk, sma_trend, [10, 50], 10, first_test_year=2019)
    assert wf.index.is_unique
    assert wf.index[0] == pd.Timestamp("2019-01-01")
    assert list(choices.year) == sorted(set(wf.index.year))


def test_bootstrap_ci_contains_point_estimate(random_walk):
    r = random_walk.pct_change().dropna()
    ci = bootstrap_sharpe(r, n_boot=300)
    assert ci["sharpe_lo"] < sharpe(r) < ci["sharpe_hi"]


def test_placebo_keeps_time_in_market(random_walk):
    bt = backtest(random_walk, sma_trend(random_walk, 50), 10)
    sims, real, p = placebo_shift(bt, "2018-01-01", None, n_draws=50)
    assert len(sims) == 50 and 0 < p <= 1
    assert real == pytest.approx(sharpe(bt.net.loc["2018-01-01":]))
