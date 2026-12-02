import numpy as np
import pandas as pd
import pytest

from btcbacktest import metrics as m


def test_max_drawdown_known_path():
    eq = pd.Series([100, 120, 60, 90, 130.0])
    r = eq.pct_change().dropna()
    assert m.max_drawdown(r) == pytest.approx(-0.5)        # 120 -> 60


def test_cagr_doubling_in_one_year():
    r = pd.Series(np.full(365, 2 ** (1 / 365) - 1))
    assert m.cagr(r) == pytest.approx(1.0)


def test_sharpe_scales_with_sqrt_days():
    rng = np.random.default_rng(0)
    r = pd.Series(rng.normal(0.001, 0.02, 2000))
    assert m.sharpe(r) == pytest.approx(r.mean() / r.std(ddof=1) * np.sqrt(365))


def test_sharpe_unchanged_by_leverage():
    """Holding half the position halves return and risk: same Sharpe. That's why we
    compare Sharpe and drawdown, not just CAGR, between strategies with different exposure."""
    rng = np.random.default_rng(1)
    r = pd.Series(rng.normal(0.001, 0.03, 1000))
    assert m.sharpe(0.5 * r) == pytest.approx(m.sharpe(r))
