"""Figures. Strategy = blue, buy-and-hold = orange, everything else grey."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .engine import equity
from .metrics import drawdown

BLUE, ORANGE, GREY, INK, INK2 = "#257de0", "#f47230", "#9a9a9a", "#191919", "#666666"


def _style(ax, title, ylabel=None):
    ax.set_title(title, loc="left", fontsize=12, color=INK)
    if ylabel:
        ax.set_ylabel(ylabel, color=INK2)
    ax.grid(True, color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bbbbbb")
    ax.tick_params(colors=INK2)


def _end_label(ax, x, y, text):
    ax.annotate(text, (x, y), xytext=(6, 0), textcoords="offset points",
                va="center", fontsize=9, color=INK)


def equity_and_drawdown(strat, bh, label, path):
    """Growth of $1 (log scale) on top, drawdown from peak underneath."""
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 6.5), sharex=True,
                                 gridspec_kw={"height_ratios": [2, 1]})
    for r, name, c in ((bh, "Buy-and-hold", ORANGE), (strat, label, BLUE)):
        eq = equity(r)
        a1.plot(eq.index, eq, color=c, lw=2, label=name)
        _end_label(a1, eq.index[-1], eq.iloc[-1], f"${eq.iloc[-1]:.2f}")
        dd = drawdown(r) * 100
        a2.plot(dd.index, dd, color=c, lw=1.5)
    a1.set_yscale("log")
    _style(a1, f"Growth of $1, out of sample ({strat.index[0]:%b %Y} to {strat.index[-1]:%b %Y})",
           "Value of $1 (log scale)")
    a1.legend(frameon=False, loc="upper left")
    _style(a2, "Drawdown from previous peak", "%")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def sharpe_by_lookback(grid, chosen, bh_is, bh_oos, path):
    """In-sample vs out-of-sample Sharpe for every lookback tried."""
    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(grid))
    w = 0.38
    ax.bar(x - w / 2 - 0.01, grid["in_sample"], w, color=GREY, label="In-sample (used to choose)")
    ax.bar(x + w / 2 + 0.01, grid["out_of_sample"], w, color=BLUE, label="Out-of-sample")
    ax.axhline(bh_is, color=GREY, ls="--", lw=1.5, label="Buy-and-hold, in-sample")
    ax.axhline(bh_oos, color=ORANGE, ls="--", lw=2, label="Buy-and-hold, out-of-sample")
    ax.set_xticks(x, [f"{n}{' *' if n == chosen else ''}" for n in grid.index])
    ax.set_xlabel("Moving-average lookback (days); * = chosen in-sample", color=INK2)
    _style(ax, "Sharpe ratio by lookback, after costs", "Sharpe")
    ax.legend(frameon=False, fontsize=9, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.18))
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def placebo_hist(sims, real, bh, p_value, path):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.hist(sims, bins=40, color=GREY, edgecolor="white", linewidth=1)
    ax.axvline(real, color=BLUE, lw=2.5)
    ax.axvline(bh, color=ORANGE, lw=2, ls="--")
    top = ax.get_ylim()[1]
    ax.annotate(f"Strategy {real:.2f}\n(p = {p_value:.3f})", (real, top * 0.9), xytext=(6, 0),
                textcoords="offset points", fontsize=9, color=INK,
                bbox=dict(fc="white", ec="none", alpha=0.9))
    ax.annotate(f"Buy-and-hold {bh:.2f}", (bh, top * 0.7), xytext=(6, 0),
                textcoords="offset points", fontsize=9, color=INK,
                bbox=dict(fc="white", ec="none", alpha=0.9))
    _style(ax, "Placebo: same trades, shifted to random dates (out of sample)", "Count")
    ax.set_xlabel("Sharpe ratio of shifted copy", color=INK2)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def cost_curve(costs, path):
    """Out-of-sample Sharpe as trading cost rises; where it crosses buy-and-hold."""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(costs.index, costs["strategy_sharpe"], color=BLUE, lw=2, marker="o", ms=6, label="Strategy")
    ax.plot(costs.index, costs["buy_hold_sharpe"], color=ORANGE, lw=2, ls="--", label="Buy-and-hold")
    _style(ax, "Out-of-sample Sharpe vs trading cost", "Sharpe")
    ax.set_xlabel("Cost per trade, basis points of amount traded (100 bps = 1%)", color=INK2)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
