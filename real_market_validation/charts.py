"""
real_market_validation/charts.py -- matplotlib chart generation for the
real-data validation + backtest report. Every chart is built from
either the real market panel, the real backtest result, or the real-
anchored validation report -- no placeholder/dummy data.
"""
from __future__ import annotations

import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

OUT_DIR = Path(__file__).resolve().parent.parent / "outputs" / "charts"
OUT_DIR.mkdir(parents=True, exist_ok=True)

NAVY = "#1b2a4a"
BLUE = "#2c6fbb"
TEAL = "#1a9988"
RED = "#c0392b"
GRAY = "#6b7280"
AMBER = "#d9852b"

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": "#333333",
    "axes.grid": True,
    "grid.color": "#e5e7eb",
    "grid.linewidth": 0.7,
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def sp500_history_chart(panel: pd.DataFrame) -> str:
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.plot(panel.index, panel["S"], color=NAVY, linewidth=1.1)
    ax.set_title("S&P 500 daily close, 2016-2026 (real, FRED series SP500)")
    ax.set_ylabel("Index level")
    ax.yaxis.set_major_formatter(mticker.StrMethodFormatter("{x:,.0f}"))
    fig.tight_layout()
    path = OUT_DIR / "01_sp500_history.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return str(path)


def vix_vs_realized_chart(panel: pd.DataFrame) -> str:
    fig, ax = plt.subplots(figsize=(9, 4.4))
    ax.plot(panel.index, panel["iv"] * 100, color=BLUE, linewidth=1.0, label="VIX (real, market-implied 30d vol)")
    ax.plot(panel.index, panel["rv21"] * 100, color=GRAY, linewidth=0.9, label="21-day realized vol (real, from S&P 500 returns)")
    ax.fill_between(panel.index, panel["iv"] * 100, panel["rv21"] * 100,
                     where=(panel["iv"] >= panel["rv21"]), color=TEAL, alpha=0.25, interpolate=True,
                     label="Positive premium (IV > RV)")
    ax.fill_between(panel.index, panel["iv"] * 100, panel["rv21"] * 100,
                     where=(panel["iv"] < panel["rv21"]), color=RED, alpha=0.25, interpolate=True,
                     label="Negative premium (IV < RV)")
    ax.set_title("Real volatility risk premium: VIX vs. trailing realized vol")
    ax.set_ylabel("Annualized vol (%)")
    ax.legend(loc="upper left", fontsize=8.5, frameon=False)
    fig.tight_layout()
    path = OUT_DIR / "02_vix_vs_realized.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return str(path)


def smile_and_local_vol_chart(surface, spot: float, T: float = 30 / 365) -> str:
    moneyness = np.linspace(0.85, 1.15, 61)
    strikes = spot * moneyness
    implied = [surface.implied_vol(k, T) * 100 for k in strikes]
    local = [surface.local_vol(k, T) * 100 for k in strikes]

    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.plot(moneyness, implied, color=BLUE, linewidth=2, label="Implied vol (fitted smile, real VIX-anchored)")
    ax.plot(moneyness, local, color=RED, linewidth=2, label="Local vol (Dupire, extracted from that smile)")
    ax.axvline(1.0, color=GRAY, linewidth=0.8, linestyle="--")
    ax.set_title("Today's real-anchored smile: implied vol vs. Dupire local vol")
    ax.set_xlabel("Moneyness (K / spot)")
    ax.set_ylabel("Annualized vol (%)")
    ax.legend(loc="upper right", fontsize=9, frameon=False)
    fig.tight_layout()
    path = OUT_DIR / "03_local_vol_surface.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return str(path)


def smile_risk_bar_chart(flat_price: float, flat_se: float, local_price: float, local_se: float, strike_pct: int = 90) -> str:
    fig, ax = plt.subplots(figsize=(5.6, 4.4))
    bars = ax.bar(
        ["Flat vol\n(ignores skew)", "Local vol\n(real skew-consistent)"],
        [flat_price, local_price],
        yerr=[flat_se * 1.96, local_se * 1.96],
        color=[GRAY, RED], width=0.55, capsize=6,
    )
    for b, v in zip(bars, [flat_price, local_price]):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.2f}", ha="center", va="bottom", fontsize=10, fontweight="bold")
    ax.set_title(f"Smile risk: {strike_pct}%-moneyness 1M put, MC-priced\n(same real spot/rate/div, only the vol input differs)")
    ax.set_ylabel("Price (index points)")
    fig.tight_layout()
    path = OUT_DIR / "04_smile_risk_gap.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return str(path)


def equity_curve_chart(daily_pnl: pd.Series, benchmark_log_ret: pd.Series) -> str:
    strat_nav = 100.0 + daily_pnl.cumsum()
    bench_nav = 100.0 * np.exp(benchmark_log_ret.cumsum())

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7.2), sharex=True, height_ratios=[2.3, 1])
    ax1.plot(bench_nav.index, bench_nav.values, color=GRAY, linewidth=1.1, label="S&P 500 buy & hold (real)")
    ax1b = ax1.twinx()
    ax1b.plot(strat_nav.index, strat_nav.values, color=NAVY, linewidth=1.6, label="Vol-signal strategy (NAV, delta-hedged)")
    ax1.set_title("Strategy NAV vs. S&P 500 buy-and-hold (both start at 100)")
    ax1.set_ylabel("S&P 500 buy-hold NAV", color=GRAY)
    ax1b.set_ylabel("Strategy NAV", color=NAVY)
    ax1b.grid(False)
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines1b, labels1b = ax1b.get_legend_handles_labels()
    ax1.legend(lines1 + lines1b, labels1 + labels1b, loc="upper left", fontsize=10.5, frameon=True, facecolor="white", framealpha=0.9)

    strat_dd = (strat_nav - strat_nav.cummax()) / strat_nav.cummax() * 100
    bench_dd = (bench_nav - bench_nav.cummax()) / bench_nav.cummax() * 100
    ax2.fill_between(strat_dd.index, strat_dd.values, 0, color=NAVY, alpha=0.55, label="Strategy drawdown")
    ax2.fill_between(bench_dd.index, bench_dd.values, 0, color=GRAY, alpha=0.35, label="Benchmark drawdown")
    ax2.set_ylabel("Drawdown (%)")
    ax2.legend(loc="lower left", fontsize=9.5, frameon=False)
    fig.tight_layout()
    path = OUT_DIR / "05_equity_and_drawdown.png"
    fig.savefig(path, dpi=170)
    plt.close(fig)
    return str(path)


def var_histogram_chart(daily_pnl: pd.Series, var95_hist: float, var95_param: float) -> str:
    active = daily_pnl[daily_pnl != 0].values
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.hist(active, bins=60, color=BLUE, alpha=0.75, edgecolor="white", linewidth=0.3)
    ax.axvline(-var95_hist, color=RED, linewidth=1.8, linestyle="-", label=f"Historical 95% VaR = {var95_hist:.2f} pts")
    ax.axvline(-var95_param, color=AMBER, linewidth=1.8, linestyle="--", label=f"Parametric 95% VaR = {var95_param:.2f} pts")
    ax.set_title("Daily P&L distribution on active trading days (real backtest)")
    ax.set_xlabel("Daily P&L (points on a 100-notional base)")
    ax.set_ylabel("Frequency")
    ax.legend(loc="upper left", fontsize=9, frameon=False)
    fig.tight_layout()
    path = OUT_DIR / "06_var_histogram.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return str(path)


def rolling_sharpe_chart(daily_pnl: pd.Series, window: int = 252) -> str:
    ret = daily_pnl / 100.0
    roll_mean = ret.rolling(window).mean()
    roll_std = ret.rolling(window).std(ddof=1)
    roll_sharpe = (roll_mean / roll_std) * math.sqrt(252)

    fig, ax = plt.subplots(figsize=(9, 3.8))
    ax.plot(roll_sharpe.index, roll_sharpe.values, color=TEAL, linewidth=1.2)
    ax.axhline(0, color=GRAY, linewidth=0.8)
    ax.fill_between(roll_sharpe.index, roll_sharpe.values, 0, color=TEAL, alpha=0.2)
    ax.set_title(f"Rolling {window}-trading-day Sharpe ratio (real backtest)")
    ax.set_ylabel("Sharpe (annualized)")
    fig.tight_layout()
    path = OUT_DIR / "07_rolling_sharpe.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return str(path)


def trade_signal_chart(panel: pd.DataFrame, trades) -> str:
    z = (panel["premium"] - panel["premium"].rolling(252).mean()) / panel["premium"].rolling(252).std(ddof=1)
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.plot(panel.index, z, color=GRAY, linewidth=0.8)
    ax.axhline(1.0, color=RED, linewidth=0.8, linestyle="--")
    ax.axhline(-1.0, color=TEAL, linewidth=0.8, linestyle="--")
    for t in trades:
        color = RED if t.side == -1 else TEAL
        ax.axvspan(t.entry_date, t.exit_date, color=color, alpha=0.18)
    ax.set_title("Real signal: IV-vs-RV premium z-score, and when the strategy traded\n(red = sold rich vol, teal = bought cheap vol)")
    ax.set_ylabel("Premium z-score")
    fig.tight_layout()
    path = OUT_DIR / "08_signal_and_trades.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return str(path)


def capital_equity_chart(daily_gross_pnl: pd.Series, daily_net_pnl: pd.Series, capital_usd: float) -> str:
    gross_nav = capital_usd + daily_gross_pnl.cumsum()
    net_nav = capital_usd + daily_net_pnl.cumsum()

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7), sharex=True, height_ratios=[2.3, 1])
    ax1.plot(gross_nav.index, gross_nav.values / 1e6, color=GRAY, linewidth=1.3, label="Gross (frictionless)")
    ax1.plot(net_nav.index, net_nav.values / 1e6, color=NAVY, linewidth=1.6, label="Net (after margin cap + transaction costs)")
    ax1.axhline(capital_usd / 1e6, color=GRAY, linewidth=0.7, linestyle=":")
    ax1.set_title(f"Capitalized strategy NAV on ${capital_usd/1e6:,.0f}M capital -- gross vs. net of costs")
    ax1.set_ylabel("NAV ($M)")
    ax1.legend(loc="upper left", fontsize=9.5, frameon=True, facecolor="white", framealpha=0.9)

    gross_dd = (gross_nav - gross_nav.cummax()) / gross_nav.cummax() * 100
    net_dd = (net_nav - net_nav.cummax()) / net_nav.cummax() * 100
    ax2.fill_between(gross_dd.index, gross_dd.values, 0, color=GRAY, alpha=0.4, label="Gross drawdown")
    ax2.fill_between(net_dd.index, net_dd.values, 0, color=NAVY, alpha=0.55, label="Net drawdown")
    ax2.set_ylabel("Drawdown (%)")
    ax2.legend(loc="lower left", fontsize=9, frameon=False)
    fig.tight_layout()
    path = OUT_DIR / "09_capital_equity.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return str(path)


def utilization_chart(daily_utilization: pd.Series, max_utilization: float) -> str:
    fig, ax = plt.subplots(figsize=(9, 3.8))
    util = daily_utilization.replace(0, np.nan)
    ax.plot(util.index, util.values * 100, color=BLUE, linewidth=1.1)
    ax.axhline(max_utilization * 100, color=RED, linewidth=1.2, linestyle="--", label=f"Capital cap ({max_utilization*100:.0f}%)")
    ax.fill_between(util.index, util.values * 100, 0, color=BLUE, alpha=0.15)
    ax.set_title("Margin utilization on active days (% of capital)")
    ax.set_ylabel("Utilization (%)")
    ax.set_ylim(0, max(max_utilization * 100 * 1.15, float(np.nanmax(util.values)) * 1.15 if util.notna().any() else 10))
    ax.legend(loc="upper left", fontsize=9, frameon=False)
    fig.tight_layout()
    path = OUT_DIR / "10_utilization.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return str(path)


def train_test_equity_chart(daily_pnl: pd.Series, split_date: str) -> str:
    nav = 100.0 + daily_pnl.cumsum()
    split_ts = pd.Timestamp(split_date)
    fig, ax = plt.subplots(figsize=(9.5, 4.4))
    train_nav = nav[nav.index < split_ts]
    test_nav = nav[nav.index >= split_ts]
    ax.plot(train_nav.index, train_nav.values, color=BLUE, linewidth=1.4, label="Train (parameters selected here)")
    ax.plot(test_nav.index, test_nav.values, color=NAVY, linewidth=1.6, label="Test (untouched -- parameters frozen)")
    ax.axvline(split_ts, color=RED, linewidth=1.0, linestyle="--", label=f"Split: {split_date}")
    ax.set_title("Out-of-sample split: same frozen parameters, before vs. after the split")
    ax.set_ylabel("Strategy NAV")
    ax.legend(loc="upper left", fontsize=9.5, frameon=False)
    fig.tight_layout()
    path = OUT_DIR / "11_train_test_equity.png"
    fig.savefig(path, dpi=155)
    plt.close(fig)
    return str(path)


def walk_forward_chart(folds) -> str:
    labels = [f"Fold {f.fold}\n{f.test_start.date()} to\n{f.test_end.date()}" for f in folds]
    reselected = [f.test_sharpe for f in folds]
    shipped = [f.shipped_config_test_sharpe for f in folds]
    x = np.arange(len(folds))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    ax.bar(x - width / 2, reselected, width, color=BLUE, label="Re-selected each fold (train-only)")
    ax.bar(x + width / 2, shipped, width, color=NAVY, label="Shipped config (fixed, never re-tuned)")
    ax.axhline(0, color=GRAY, linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("Test-fold Sharpe")
    ax.set_title("Walk-forward: out-of-sample Sharpe across 3 independent test windows")
    ax.legend(loc="upper right", fontsize=9, frameon=False)
    fig.tight_layout()
    path = OUT_DIR / "12_walk_forward.png"
    fig.savefig(path, dpi=155)
    plt.close(fig)
    return str(path)


def walk_forward_chart(folds, daily_pnl: pd.Series) -> str:
    nav = 100.0 + daily_pnl.cumsum()
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9.5, 6.6), height_ratios=[1.6, 1])

    ax1.plot(nav.index, nav.values, color=NAVY, linewidth=1.2)
    colors_cycle = [BLUE, TEAL, AMBER, RED]
    for f in folds:
        ax1.axvspan(f.test_start, f.test_end, color=colors_cycle[(f.fold - 1) % len(colors_cycle)], alpha=0.12)
        ax1.axvline(f.test_start, color=GRAY, linewidth=0.7, linestyle=":")
    ax1.set_title("Walk-forward folds over the real 10-year history (shipped strategy NAV)")
    ax1.set_ylabel("Strategy NAV")

    fold_labels = [f"Fold {f.fold}\n{f.test_start.strftime('%Y-%m')}\nto {f.test_end.strftime('%Y-%m')}" for f in folds]
    x = range(len(folds))
    w = 0.35
    ax2.bar([i - w / 2 for i in x], [f.test_sharpe for f in folds], width=w, color=BLUE, label="Fold-selected config")
    ax2.bar([i + w / 2 for i in x], [f.shipped_config_test_sharpe for f in folds], width=w, color=NAVY, label="Shipped (fixed) config")
    ax2.axhline(0, color=GRAY, linewidth=0.8)
    ax2.set_xticks(list(x))
    ax2.set_xticklabels(fold_labels, fontsize=8.5)
    ax2.set_ylabel("Test-period Sharpe")
    ax2.set_title("Out-of-sample Sharpe, per fold")
    ax2.legend(loc="upper right", fontsize=8.5, frameon=False)
    fig.tight_layout()
    path = OUT_DIR / "12_walk_forward.png"
    fig.savefig(path, dpi=155)
    plt.close(fig)
    return str(path)
