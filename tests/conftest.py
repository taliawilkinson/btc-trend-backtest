import numpy as np
import pandas as pd
import pytest


def prices(values, start="2020-01-01"):
    return pd.Series(np.asarray(values, float), index=pd.date_range(start, periods=len(values), freq="D"),
                     name="close")


@pytest.fixture
def random_walk():
    """~4 years of BTC-like daily prices (70% annual vol), reproducible."""
    rng = np.random.default_rng(42)
    r = rng.normal(0.001, 0.037, 1500)
    return prices(10_000 * np.exp(np.cumsum(r)), start="2017-01-01")
