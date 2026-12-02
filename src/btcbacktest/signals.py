"""Trading signals. Each returns the position we WANT after seeing today's close.

1.0 = hold Bitcoin, 0.0 = hold cash. Long/flat only: no shorting, no leverage.
Every value at date t uses prices up to and including t, never later.
The engine shifts the signal by one day before trading on it.
"""
import pandas as pd


def sma_trend(close, lookback):
    """Long when today's close is above its `lookback`-day simple moving average.

    During the warm-up (fewer than `lookback` days of history) the average is
    undefined, so we stay in cash.
    """
    sma = close.rolling(lookback, min_periods=lookback).mean()
    return (close > sma).astype(float).where(sma.notna(), 0.0).rename(f"sma{lookback}")


def momentum(close, lookback):
    """Long when the past `lookback`-day return is positive (time-series momentum)."""
    past = close.pct_change(lookback)
    return (past > 0).astype(float).where(past.notna(), 0.0).rename(f"mom{lookback}")


def always_long(close):
    """Buy-and-hold as a 'signal': fully invested every day."""
    return pd.Series(1.0, index=close.index, name="buy_hold")
