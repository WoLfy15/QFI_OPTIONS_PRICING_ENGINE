"""Regression tests for real_market_validation/capital_backtest.py's
Whalley-Wilmott banded rehedging (see that module's docstring, point 4).

Uses a small synthetic panel (not the real 10-year S&P/VIX history --
that's exercised end-to-end by real_market_validation/run_all.py and
is not re-fetched here) shaped exactly like data.load_market_panel()'s
output, so run_capitalized_backtest sees the same columns it expects
in production."""
import math

import numpy as np
import pandas as pd
import pytest

from real_market_validation.capital_backtest import CapitalPlan, run_capitalized_backtest


def _synthetic_panel(n=400, seed=7, vol_regime=0.20, jump_at=None, jump_mult=3.0) -> pd.DataFrame:
    """A mean-reverting-ish synthetic S&P/VIX-like panel with enough
    history for the 252-day z-score lookback plus several trades
    afterward. `jump_at`/`jump_mult` optionally spike realized vol
    partway through, to exercise the shock filter / regime variety --
    unused by the tests below but kept for future extension."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-01", periods=n)
    daily_vol = vol_regime / math.sqrt(252)
    rets = rng.normal(0, daily_vol, size=n)
    if jump_at is not None:
        rets[jump_at:jump_at + 10] *= jump_mult
    S = 100.0 * np.exp(np.cumsum(rets))
    vix_level = vol_regime + 0.03 * rng.standard_normal(n)  # noisy but centered near realized
    vix_level = np.clip(vix_level, 0.05, 1.5)

    df = pd.DataFrame({"S": S, "VIX": vix_level * 100.0}, index=dates)
    df["log_ret"] = np.log(df["S"] / df["S"].shift(1))
    df["rv21"] = df["log_ret"].rolling(21).std(ddof=1) * math.sqrt(252)
    df["iv"] = df["VIX"] / 100.0
    df["premium"] = df["iv"] - df["rv21"]
    return df.dropna()


def test_ww_band_off_matches_original_unconditional_daily_rehedge():
    """use_ww_band=False must reproduce the pre-existing behavior
    exactly: every non-final trade day rehedges. This is the safety
    net for the refactor -- the old code path must still be reachable
    and byte-for-byte identical in its costs/PnL."""
    panel = _synthetic_panel()
    plan = CapitalPlan(use_ww_band=False)
    result = run_capitalized_backtest(panel, r=0.03, q=0.01, plan=plan)
    assert result.n_possible_rehedges > 0
    assert result.n_rehedges == result.n_possible_rehedges  # every opportunity taken, as before


def test_ww_band_on_rehedges_no_more_often_than_off():
    """The core claim: banding can only reduce (or match) rehedge
    frequency relative to unconditional daily rehedging, never
    increase it -- the band is a strictly additive filter on top of
    the same daily opportunity set."""
    panel = _synthetic_panel()
    plan_off = CapitalPlan(use_ww_band=False)
    plan_on = CapitalPlan(use_ww_band=True)
    off = run_capitalized_backtest(panel, r=0.03, q=0.01, plan=plan_off)
    on = run_capitalized_backtest(panel, r=0.03, q=0.01, plan=plan_on)
    assert on.n_possible_rehedges == off.n_possible_rehedges  # same opportunity set
    assert on.n_rehedges <= off.n_possible_rehedges
    assert on.n_rehedges < off.n_rehedges  # strictly fewer on this panel/seed -- band actually binds somewhere


def test_ww_band_tighter_risk_aversion_rehedges_more_than_looser():
    """Monotonicity in the free preference parameter: a MORE
    risk-averse (higher ww_risk_aversion) desk should tolerate less
    drift and therefore rehedge at least as often as a less
    risk-averse one, holding everything else fixed -- matches
    friction_hedging.whalley_wilmott_band's own tested property
    (higher risk_aversion -> tighter band)."""
    panel = _synthetic_panel()
    tight = run_capitalized_backtest(panel, r=0.03, q=0.01, plan=CapitalPlan(use_ww_band=True, ww_risk_aversion=5000.0))
    loose = run_capitalized_backtest(panel, r=0.03, q=0.01, plan=CapitalPlan(use_ww_band=True, ww_risk_aversion=50.0))
    assert tight.n_rehedges >= loose.n_rehedges


def test_ww_band_reduces_hedge_cost_without_changing_entry_costs_or_trade_count():
    """Banding should only ever remove HEDGE-leg cost, never touch the
    number of trades entered or their entry (option-spread) cost --
    the signal and sizing are explicitly unchanged by this feature."""
    panel = _synthetic_panel()
    off = run_capitalized_backtest(panel, r=0.03, q=0.01, plan=CapitalPlan(use_ww_band=False))
    on = run_capitalized_backtest(panel, r=0.03, q=0.01, plan=CapitalPlan(use_ww_band=True))
    assert len(on.trades) == len(off.trades)
    for t_on, t_off in zip(on.trades, off.trades):
        assert t_on.entry_date == t_off.entry_date
        assert t_on.final_size == pytest.approx(t_off.final_size)
    # Total cost can only fall or stay flat (fewer hedge trades, same entry cost)
    assert on.daily_costs.sum() <= off.daily_costs.sum() + 1e-6


def test_capital_plan_default_is_banded():
    """The request this feature was built for: banded rehedging should
    be the out-of-the-box default, not an opt-in flag nobody sets."""
    assert CapitalPlan().use_ww_band is True
