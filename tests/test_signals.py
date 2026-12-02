import numpy as np

from btcbacktest.signals import momentum, sma_trend
from conftest import prices


def test_sma_trend_simple_case():
    close = prices([1, 2, 3, 4, 1])            # 3-day SMA: -, -, 2, 3, 2.67
    assert list(sma_trend(close, 3)) == [0, 0, 1, 1, 0]


def test_warmup_is_cash():
    close = prices(np.arange(1, 50))
    assert (sma_trend(close, 20).iloc[:19] == 0).all()
    assert (momentum(close, 20).iloc[:20] == 0).all()


def test_signals_do_not_look_ahead(random_walk):
    """Changing prices after day t must not change any signal up to day t."""
    t = 800
    shocked = random_walk.copy()
    shocked.iloc[t + 1:] *= 3.0                 # a huge future move
    for fn in (sma_trend, momentum):
        a, b = fn(random_walk, 50), fn(shocked, 50)
        assert a.iloc[: t + 1].equals(b.iloc[: t + 1])
