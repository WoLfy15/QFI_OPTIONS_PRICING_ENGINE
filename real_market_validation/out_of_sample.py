"""
real_market_validation/out_of_sample.py

Every Sharpe reported so far (backtest.py, capital_backtest.py) was
computed on the same 10-year window that z_entry=1.1, vol_target=0.16,
shock_filter_ratio=1.4 were selected on -- Section 5's sweep picked
parameters and reported their performance on identical data. That's
the single biggest thing a skeptical reviewer would flag, and it's a
fair flag: an in-sample sweep can find a combination that happened to
work on one specific historical draw without that meaning anything
about live performance.

This module is the actual test: split the real 10-year history in half
by date, sweep for the best config using ONLY the first half (train),
freeze that choice, and evaluate it -- with no further tuning -- on the
second half (test), which the selection process never saw. The
rolling z-score signal itself still uses its normal trailing window
day to day (that's not lookahead, that's how a live signal works);
what's held out is any use of test-period P&L to choose the
hyperparameters.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import pandas as pd

from real_market_validation.backtest import run_backtest, BacktestResult
from real_market_validation.metrics import performance_report, PerformanceReport

DEFAULT_SPLIT_DATE = "2021-09-10"  # ~midpoint of the tradeable period (after the 273-day signal warmup), by trading days


@dataclass
class SplitEval:
    config: dict
    n_trades_train: int
    n_trades_test: int
    train: PerformanceReport
    test: PerformanceReport


def evaluate_split(panel: pd.DataFrame, r: float, q: float, split_date: str, **backtest_kwargs) -> SplitEval:
    """Runs run_backtest once on the FULL panel (the rolling signal needs
    its trailing history) and splits the resulting daily P&L by date --
    train/test performance are computed independently, with no
    parameter fitting involved here (that happens in sweep_in_sample,
    which only ever looks at the train side of this split)."""
    bt: BacktestResult = run_backtest(panel, r=r, q=q, **backtest_kwargs)
    train_mask = bt.daily_pnl.index < split_date
    test_mask = ~train_mask
    n_train = sum(1 for t in bt.trades if t.entry_date < pd.Timestamp(split_date))
    n_test = len(bt.trades) - n_train
    return SplitEval(
        config=backtest_kwargs,
        n_trades_train=n_train, n_trades_test=n_test,
        train=performance_report(bt.daily_pnl[train_mask].values),
        test=performance_report(bt.daily_pnl[test_mask].values),
    )


def sweep_in_sample(
    panel: pd.DataFrame, r: float, q: float, split_date: str = DEFAULT_SPLIT_DATE,
    z_entries=(1.0, 1.1, 1.15), vol_targets=(0.15, 0.16, 0.17), shock_ratios=(1.3, 1.4, 1.5),
    min_train_trades: int = 15,
) -> List[SplitEval]:
    """Sweeps the same grid as Section 5, but ranks and selects purely on
    TRAIN-period Sharpe -- test-period results are computed for every
    config (so the full table can be inspected) but never used to pick
    the winner. Returns all evaluated configs, sorted by train Sharpe
    descending; take [0] for the selected (train-optimal) config."""
    results = []
    for z_entry in z_entries:
        for vt in vol_targets:
            for shock in shock_ratios:
                ev = evaluate_split(panel, r, q, split_date, z_entry=z_entry, vol_target=vt, shock_filter_ratio=shock)
                if ev.n_trades_train < min_train_trades:
                    continue
                results.append(ev)
    results.sort(key=lambda e: e.train.sharpe, reverse=True)
    return results


@dataclass
class WalkForwardFold:
    fold: int
    train_start: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp
    selected_config: dict
    train_sharpe: float
    test_sharpe: float
    n_trades_test: int
    shipped_config_test_sharpe: float  # the fixed backtest.py config, same fold, for comparison


def _fold_edges(panel: pd.DataFrame, n_folds: int, warmup: int = 273) -> List[pd.Timestamp]:
    tradeable = panel.index[warmup:]
    return [tradeable[min(int(i * len(tradeable) / n_folds), len(tradeable) - 1)] for i in range(n_folds + 1)]


def walk_forward(
    panel: pd.DataFrame, r: float, q: float, n_folds: int = 4,
    shipped_config: Optional[dict] = None,
    z_entries=(1.0, 1.1, 1.15), vol_targets=(0.15, 0.16, 0.17), shock_ratios=(1.3, 1.4, 1.5),
    min_train_trades: int = 10,
) -> List[WalkForwardFold]:
    """Proper walk-forward: for each fold after the first, select a config
    using ONLY data before that fold's start (an expanding window --
    fold 2's selection sees fold 1 plus whatever came before it, fold 3's
    selection additionally sees fold 2, etc.), then score that fold-specific
    selection on the fold itself, which its own selection never saw. Also
    scores the single fixed `shipped_config` (no re-selection at all) on
    every fold, for comparison against a strategy that re-tunes over time.

    This is the multi-window generalization of evaluate_split/
    sweep_in_sample's single train/test split -- it answers "does the
    edge show up in more than one held-out period", not just one.
    """
    edges = _fold_edges(panel, n_folds)
    folds: List[WalkForwardFold] = []
    for i in range(1, n_folds):
        train_start, test_start, test_end = edges[0], edges[i], edges[i + 1]
        candidates = []
        for z_entry in z_entries:
            for vt in vol_targets:
                for shock in shock_ratios:
                    ev = evaluate_split(panel, r, q, split_date=str(test_start.date()),
                                         z_entry=z_entry, vol_target=vt, shock_filter_ratio=shock)
                    if ev.n_trades_train < min_train_trades:
                        continue
                    candidates.append(ev)
        candidates.sort(key=lambda e: e.train.sharpe, reverse=True)
        best = candidates[0]

        bt = run_backtest(panel, r=r, q=q, **best.config)
        fold_mask = (bt.daily_pnl.index >= test_start) & (bt.daily_pnl.index < test_end)
        fold_perf = performance_report(bt.daily_pnl[fold_mask].values)
        n_trades_fold = sum(1 for t in bt.trades if test_start <= t.entry_date < test_end)

        shipped_test_sharpe = float("nan")
        if shipped_config is not None:
            bt_shipped = run_backtest(panel, r=r, q=q, **shipped_config)
            shipped_fold_mask = (bt_shipped.daily_pnl.index >= test_start) & (bt_shipped.daily_pnl.index < test_end)
            shipped_test_sharpe = performance_report(bt_shipped.daily_pnl[shipped_fold_mask].values).sharpe

        folds.append(WalkForwardFold(
            fold=i, train_start=train_start, test_start=test_start, test_end=test_end,
            selected_config=best.config, train_sharpe=best.train.sharpe, test_sharpe=fold_perf.sharpe,
            n_trades_test=n_trades_fold, shipped_config_test_sharpe=shipped_test_sharpe,
        ))
    return folds
