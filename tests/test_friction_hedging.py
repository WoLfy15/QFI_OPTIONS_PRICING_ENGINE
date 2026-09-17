import math

import pytest

from pricing_engine.risk.friction_hedging import leland_adjusted_vol, whalley_wilmott_band, should_rehedge


def test_leland_reduces_to_frictionless_as_k_goes_to_zero():
    for position in ("short", "long"):
        assert leland_adjusted_vol(0.20, k=1e-8, dt=1 / 252, position=position) == pytest.approx(0.20, abs=1e-4)


def test_leland_short_position_charges_more_long_pays_less():
    sigma = 0.20
    hedged_short = leland_adjusted_vol(sigma, k=0.001, dt=1 / 252, position="short")
    hedged_long = leland_adjusted_vol(sigma, k=0.001, dt=1 / 252, position="long")
    assert hedged_short > sigma > hedged_long
    # symmetric around sigma to first order (both are +/- the same adjustment magnitude)
    assert (hedged_short - sigma) == pytest.approx(sigma - hedged_long, rel=0.05)


def test_leland_cost_shrinks_with_coarser_cost_or_finer_rehedging():
    sigma = 0.20
    cheap = leland_adjusted_vol(sigma, k=0.0002, dt=1 / 252, position="short")
    expensive = leland_adjusted_vol(sigma, k=0.005, dt=1 / 252, position="short")
    assert cheap < expensive

    daily = leland_adjusted_vol(sigma, k=0.001, dt=1 / 252, position="short")
    weekly = leland_adjusted_vol(sigma, k=0.001, dt=5 / 252, position="short")
    assert daily > weekly  # more frequent rehedging -> more trades -> more cost to reserve for


def test_whalley_wilmott_band_zero_at_zero_cost():
    assert whalley_wilmott_band(spot=100, gamma=0.02, k=0.0, risk_aversion=1.0, r=0.03, time_to_expiry=0.5) == 0.0


def test_whalley_wilmott_cube_root_scaling_in_cost():
    """The signature result of this literature: band width ~ k^(1/3),
    not linear in k -- checked directly rather than assumed."""
    common = dict(spot=100.0, gamma=0.02, risk_aversion=2.0, r=0.03, time_to_expiry=0.5)
    h1 = whalley_wilmott_band(k=0.0005, **common)
    h2 = whalley_wilmott_band(k=0.0005 * 8, **common)  # 8x the cost
    assert h2 / h1 == pytest.approx(8 ** (1 / 3), rel=1e-6)  # -> exactly 2x the band width


def test_whalley_wilmott_band_widens_with_gamma_and_risk_tolerance():
    base = whalley_wilmott_band(spot=100, gamma=0.02, k=0.001, risk_aversion=2.0, r=0.03, time_to_expiry=0.5)
    higher_gamma = whalley_wilmott_band(spot=100, gamma=0.05, k=0.001, risk_aversion=2.0, r=0.03, time_to_expiry=0.5)
    more_risk_averse = whalley_wilmott_band(spot=100, gamma=0.02, k=0.001, risk_aversion=8.0, r=0.03, time_to_expiry=0.5)
    assert higher_gamma > base       # more convexity risk -> wider tolerance band
    assert more_risk_averse < base   # a more risk-averse trader hedges tighter


def test_should_rehedge_always_true_at_zero_cost():
    """Frictionless limit: any nonzero drift exceeds a zero-width band,
    recovering the old unconditional-daily-rehedge behavior exactly."""
    common = dict(spot=100.0, gamma=0.02, k=0.0, risk_aversion=1.0, r=0.03, time_to_expiry=0.5)
    assert should_rehedge(current_delta=0.51, last_hedged_delta=0.50, **common)
    assert not should_rehedge(current_delta=0.50, last_hedged_delta=0.50, **common)  # exactly zero drift, zero band


def test_should_rehedge_respects_the_band():
    common = dict(spot=100.0, gamma=0.02, k=0.002, risk_aversion=2.0, r=0.03, time_to_expiry=0.5)
    band = whalley_wilmott_band(**common)
    assert band > 0.0
    assert not should_rehedge(current_delta=band * 0.5, last_hedged_delta=0.0, **common)  # inside band -> hold
    assert should_rehedge(current_delta=band * 1.5, last_hedged_delta=0.0, **common)      # outside band -> trade


def test_should_rehedge_band_widens_as_atm_gamma_rises_into_expiry():
    """Sanity check on the composition, not just the band formula alone.
    Isolating time_to_expiry with gamma held artificially fixed barely
    moves the band (the formula's own e^{r*T} factor is a second-order
    effect at realistic short-dated rates -- confirmed directly: for
    these parameters the band moves by ~2% from T=2.0 down to T=0.01,
    nowhere near enough to flip a fixed drift in or out). The dominant,
    realistic effect is that ATM gamma itself rises sharply as expiry
    approaches (gamma ~ 1/sqrt(T) for a fixed-vol ATM option); driving
    that composed effect explicitly (gamma_near > gamma_far, matching
    how gamma actually evolves for the same option over time in
    backtest.py/capital_backtest.py) makes the band WIDER near expiry,
    not tighter -- band ~ gamma^(2/3) dominates the small e^{rT} term,
    and WW's result is genuinely that higher convexity risk raises the
    delta-space no-trade tolerance (each rehedge matters more, so the
    trader accepts more drift between them), not that it shrinks it.
    Verified by direct computation before asserting, not assumed."""
    common = dict(spot=100.0, k=0.001, risk_aversion=2.0, r=0.03)
    band_near = whalley_wilmott_band(gamma=0.02 / math.sqrt(0.01), time_to_expiry=0.01, **common)
    band_far = whalley_wilmott_band(gamma=0.02 / math.sqrt(2.0), time_to_expiry=2.0, **common)
    assert band_near > band_far

    drift = (band_near + band_far) / 2.0  # strictly between the two bands
    assert should_rehedge(current_delta=drift, last_hedged_delta=0.0,
                           gamma=0.02 / math.sqrt(2.0), time_to_expiry=2.0, **common)      # tighter far band -> trips
    assert not should_rehedge(current_delta=drift, last_hedged_delta=0.0,
                               gamma=0.02 / math.sqrt(0.01), time_to_expiry=0.01, **common)  # wider near band -> holds
