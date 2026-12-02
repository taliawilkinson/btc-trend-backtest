import numpy as np
import pandas as pd
import pytest

from btcbacktest.engine import backtest
from btcbacktest.signals import always_long
from conftest import prices


def test_buy_and_hold_matches_price_return(random_walk):
    bt = backtest(random_walk, always_long(random_walk), cost_bps=0)
    # day 0 has no position yet (we buy at its close), afterwards we track the price exactly
    growth = (1 + bt.net).prod()
    assert growth == pytest.approx(random_walk.iloc[-1] / random_walk.iloc[0])


def test_position_is_signal_shifted_one_day():
    close = prices([100, 110, 121, 133.1])
    sig = pd.Series([0, 1, 1, 0], index=close.index, dtype=float)
    bt = backtest(close, sig, cost_bps=0)
    assert list(bt.position) == [0, 0, 1, 1]
    # signal flips on at day 1's close, so day 1's +10% is NOT earned, day 2's is
    assert bt.gross.iloc[1] == 0
    assert bt.gross.iloc[2] == pytest.approx(0.10)


def test_round_trip_costs_twice_the_rate():
    close = prices([100] * 6)                   # flat price: only costs matter
    sig = pd.Series([1, 1, 0, 0, 0, 0], index=close.index, dtype=float)
    bt = backtest(close, sig, cost_bps=25)
    assert bt.cost.sum() == pytest.approx(2 * 0.0025)
    assert bt.turnover.sum() == 2


def test_cash_earns_nothing(random_walk):
    bt = backtest(random_walk, pd.Series(0.0, index=random_walk.index), cost_bps=10)
    assert (bt.net == 0).all()


def test_costs_only_reduce_returns(random_walk):
    sig = (random_walk > random_walk.rolling(20).mean()).astype(float)
    a, b = backtest(random_walk, sig, 0), backtest(random_walk, sig, 20)
    assert (b.net <= a.net + 1e-15).all()
    assert np.allclose(a.gross, b.gross)
