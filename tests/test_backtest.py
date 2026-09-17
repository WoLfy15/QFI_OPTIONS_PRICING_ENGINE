"""Tests for real_market_validation/backtest.py's VRP backwardation
filter (module docstring point 3).

Uses a small synthetic panel, NOT the real 10-year S&P/VIX history.
This is deliberate: as documented at length in backtest.py's own
docstring, the filter is verified to never actually bind on the real
panel with the current entry signal -- that is a genuine, checked
finding about that specific dataset, not a bug. To prove the filter
ITSELF works correctly (fires when it should, respects its OFF switch,
behaves monotonically in its threshold), it needs a panel constructed
so the condition it's supposed to catch actually occurs at an entry
moment -- which the real data, checked directly, does not provide."""
import math

import numpy as np
import pandas as pd
import pytest

from real_market_validation.backtest import run_backtest


def _panel_with_engineered_backwardation(n=380, seed=3) -> pd.DataFrame:
    """A synthetic panel built so that AT LEAST ONE short-entry
    candidate (premium far above its trailing-year mean, i.e. z > 1.1)
    coincides with iv/rv21 sitting at or below 1.0 -- engineered
    directly rather than relying on a random walk to produce it by
    chance (checked directly against the real panel: it does not).

    The construction that actually works, and why: a z-score entry
    signal on premium=iv-rv21 requires premium to be ELEVATED versus
    its own trailing-year mean at the moment of entry. For that same
    moment to ALSO sit in backwardation (iv/rv21 <= 1, i.e. premium
    <= 0), the trailing-year baseline itself must already be low or
    negative -- an "elevated" premium relative to a depressed baseline
    can still be numerically small or negative in absolute terms. So
    the synthetic history runs at a chronically slightly-negative
    premium throughout (rv21 set a bit above iv on average) with tight
    noise (so the trailing std stays small and a same-sized move
    produces a large z-score), then a short window near the end lifts
    premium up to just-below-zero -- large relative to the depressed
    trailing mean, but still at or below the literal backwardation
    ratio."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-01", periods=n)
    S = 100.0 * np.exp(np.cumsum(rng.normal(0, 0.01, size=n)))

    iv = np.full(n, 0.12) + 0.005 * rng.standard_normal(n)
    rv21 = np.full(n, 0.135) + 0.005 * rng.standard_normal(n)  # chronically a bit ABOVE iv -> depressed trailing baseline
    iv = np.clip(iv, 0.06, 0.20)
    rv21 = np.clip(rv21, 0.06, 0.20)

    spike_at = n - 15
    iv[spike_at:spike_at + 8] = 0.132
    rv21[spike_at:spike_at + 8] = 0.138  # iv/rv21 ~= 0.957 at the spike -- genuine backwardation, ratio < 1.0

    df = pd.DataFrame({"S": S, "iv": iv, "rv21": rv21}, index=dates)
    df["log_ret"] = np.log(df["S"] / df["S"].shift(1)).fillna(0.0)
    df["premium"] = df["iv"] - df["rv21"]
    return df


def test_vrp_filter_off_recovers_original_behavior():
    """vrp_backwardation_ratio=None, vrp_compression_z=None must fully
    disable the filter -- the entry-candidate day should trade exactly
    as it would have before this feature existed."""
    panel = _panel_with_engineered_backwardation()
    bt_off = run_backtest(panel, r=0.03, q=0.01, vrp_backwardation_ratio=None, vrp_compression_z=None)
    assert len(bt_off.trades) > 0
    # At least one trade should have been entered on the engineered
    # backwardation day, since with the filter off nothing blocks it.
    entered_dates = {t.entry_date for t in bt_off.trades}
    backwardated_days = panel.index[panel["iv"] <= panel["rv21"]]
    assert len(entered_dates & set(backwardated_days)) > 0


def test_vrp_filter_on_blocks_the_engineered_backwardation_entry():
    """With the filter on (defaults), no short entry should ever occur
    on a day where iv/rv21 <= vrp_backwardation_ratio -- the exact
    condition the synthetic panel engineers."""
    panel = _panel_with_engineered_backwardation()
    bt_on = run_backtest(panel, r=0.03, q=0.01)  # defaults: filter on
    for t in bt_on.trades:
        if t.side == -1:
            ratio = t.entry_iv / t.entry_rv
            assert ratio > 1.0, f"short entry on {t.entry_date} at iv/rv21={ratio:.3f} should have been blocked"


def test_vrp_filter_removes_at_least_one_trade_on_engineered_panel():
    """The direct A/B: on a panel engineered to contain a backwardated
    short-entry candidate, turning the filter on must remove at least
    one trade relative to it being off -- the concrete, end-to-end
    proof that should_rehedge-style gating actually changes outcomes
    when its condition is real, unlike on the actual real-data panel."""
    panel = _panel_with_engineered_backwardation()
    bt_off = run_backtest(panel, r=0.03, q=0.01, vrp_backwardation_ratio=None, vrp_compression_z=None)
    bt_on = run_backtest(panel, r=0.03, q=0.01)
    assert len(bt_on.trades) < len(bt_off.trades)


def test_vrp_filter_only_affects_short_entries_never_long():
    """The filter must never itself be the reason a LONG entry (side=
    +1) doesn't happen -- it's explicitly scoped to short-vol entries
    only, matching the request and the shock_filter_ratio precedent
    it's modeled on. Checked directly rather than by comparing trade
    calendars between filter-on/off runs -- blocking an earlier SHORT
    shifts the entry timing of every later trade (the loop advances by
    trade_length after any trade, blocked or not), so the two runs'
    long-trade dates legitimately diverge downstream even with the
    filter correctly scoped; that cascading, not a bug, is why this
    test constructs a direct case instead.

    Direct case: engineer a LONG-entry candidate (z < -1.1, i.e. cheap
    vol) that ALSO happens to sit at iv/rv21 <= 1.0 -- if the filter
    were wrongly scoped (applied to both sides), this trade would be
    blocked; since it's correctly scoped to side==-1 only, it must
    still execute. The dip is placed exactly on a day the backtest
    loop's sequential decision-pointer actually visits on this
    baseline (computed directly below, not guessed at, since the loop
    advances by trade_length after every trade and a fixed offset could
    easily fall inside an already-open trade's holding window, where
    the pointer would skip over it entirely)."""
    lookback_z, lookback_rv, trade_length = 252, 21, 21
    rng = np.random.default_rng(11)
    n = 380
    dates = pd.bdate_range("2020-01-01", periods=n)
    S = 100.0 * np.exp(np.cumsum(rng.normal(0, 0.01, size=n)))
    iv = np.clip(np.full(n, 0.18) + 0.01 * rng.standard_normal(n), 0.08, 0.30)
    rv21 = np.clip(np.full(n, 0.11) + 0.005 * rng.standard_normal(n), 0.05, 0.20)

    # Find the decision days this exact baseline naturally visits
    # (before any engineered dip), so the dip can be placed on one of
    # them with room to spare before the panel ends.
    premium = pd.Series(iv - rv21, index=dates)
    z_preview = (premium - premium.rolling(lookback_z).mean()) / premium.rolling(lookback_z).std(ddof=1)
    zvals_preview = z_preview.values
    i, visited = lookback_z + lookback_rv, []
    while i < n - 1:
        visited.append(i)
        zi = zvals_preview[i]
        i += 1 if (np.isnan(zi) or -1.1 <= zi <= 1.1) else trade_length
    dip_at = visited[2]  # a decision day comfortably mid-series, not the last one
    assert dip_at + 8 < n - 1, "fixture needs more headroom after the chosen decision day"

    iv[dip_at:dip_at + 8] = 0.108
    rv21[dip_at:dip_at + 8] = 0.115  # iv/rv21 ~= 0.939 -- backwardated, but this must still trigger a LONG
    df = pd.DataFrame({"S": S, "iv": iv, "rv21": rv21}, index=dates)
    df["log_ret"] = np.log(df["S"] / df["S"].shift(1)).fillna(0.0)
    df["premium"] = df["iv"] - df["rv21"]

    # Confirm the engineered day is actually a long candidate before
    # asserting anything about the filter -- if this fails, it's the
    # fixture's premium math that needs fixing, not backtest.py.
    z_check = ((df["premium"] - df["premium"].rolling(lookback_z).mean())
               / df["premium"].rolling(lookback_z).std(ddof=1))
    assert z_check.iloc[dip_at] < -1.1, "fixture setup error: engineered day is not a long-entry candidate"
    assert (iv[dip_at] / rv21[dip_at]) <= 1.0, "fixture setup error: engineered day is not backwardated"

    bt_on = run_backtest(df, r=0.03, q=0.01)  # VRP filter on (defaults)
    dip_date = dates[dip_at]
    matching = [t for t in bt_on.trades if t.entry_date == dip_date]
    assert len(matching) == 1, "the engineered backwardated LONG candidate should still trade -- filter is short-only"
    assert matching[0].side == 1


def test_vrp_backwardation_ratio_monotonic():
    """A looser (higher) vrp_backwardation_ratio threshold should block
    at least as many trades as a stricter (lower) one -- e.g. 1.2 should
    catch everything 1.0 catches, plus possibly more (days where
    iv/rv21 is between 1.0 and 1.2, mildly but not fully backwardated)."""
    panel = _panel_with_engineered_backwardation()
    strict = run_backtest(panel, r=0.03, q=0.01, vrp_backwardation_ratio=1.0, vrp_compression_z=None)
    loose = run_backtest(panel, r=0.03, q=0.01, vrp_backwardation_ratio=1.2, vrp_compression_z=None)
    assert len(loose.trades) <= len(strict.trades)


def test_vrp_result_fields_recorded_on_backtest_result():
    """The thresholds actually used should be recorded on the
    BacktestResult for reproducibility, matching how every other
    parameter (z_entry, shock_filter_ratio, ...) is already recorded."""
    panel = _panel_with_engineered_backwardation()
    bt = run_backtest(panel, r=0.03, q=0.01, vrp_backwardation_ratio=0.95, vrp_compression_z=-1.5)
    assert bt.vrp_backwardation_ratio == 0.95
    assert bt.vrp_compression_z == -1.5
