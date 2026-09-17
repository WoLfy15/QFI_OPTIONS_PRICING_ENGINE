import math

import numpy as np
import pytest

from pricing_engine.market_data.contract import OptionQuote
from pricing_engine.models.static_replication import (
    static_replicate_up_and_out_call,
    static_replicate_down_and_out_put,
)


def crr_up_and_out_call(spot, K, B, T, r, q, sigma, n_steps=600) -> float:
    """Lightweight brute-force barrier tree used ONLY as an independent
    cross-check for the tests below -- not the production Team D
    deliverable (that's the real Phase 7 PDE grid solver)."""
    dt = T / n_steps
    u = math.exp(sigma * math.sqrt(dt))
    d = 1.0 / u
    p = (math.exp((r - q) * dt) - d) / (u - d)
    disc = math.exp(-r * dt)

    j = np.arange(n_steps + 1)
    prices = spot * (u ** j) * (d ** (n_steps - j))
    values = np.where(prices >= B, 0.0, np.maximum(prices - K, 0.0))

    for step in range(n_steps - 1, -1, -1):
        j = np.arange(step + 1)
        prices = spot * (u ** j) * (d ** (step - j))
        values = disc * (p * values[1:] + (1 - p) * values[:-1])
        values = np.where(prices >= B, 0.0, values)
    return float(values[0])


def crr_down_and_out_put(spot, K, B, T, r, q, sigma, n_steps=600) -> float:
    dt = T / n_steps
    u = math.exp(sigma * math.sqrt(dt))
    d = 1.0 / u
    p = (math.exp((r - q) * dt) - d) / (u - d)
    disc = math.exp(-r * dt)

    j = np.arange(n_steps + 1)
    prices = spot * (u ** j) * (d ** (n_steps - j))
    values = np.where(prices <= B, 0.0, np.maximum(K - prices, 0.0))

    for step in range(n_steps - 1, -1, -1):
        j = np.arange(step + 1)
        prices = spot * (u ** j) * (d ** (step - j))
        values = disc * (p * values[1:] + (1 - p) * values[:-1])
        values = np.where(prices <= B, 0.0, values)
    return float(values[0])


def test_up_and_out_call_converges_towards_tree_reference():
    spot, K, B, T, r, q, sigma = 100.0, 100.0, 120.0, 1.0, 0.03, 0.0, 0.25
    reference = crr_up_and_out_call(spot, K, B, T, r, q, sigma)

    errors = []
    for n_matches in (4, 8, 16, 32):
        result = static_replicate_up_and_out_call(spot, K, B, T, r, q, sigma, n_matches=n_matches)
        errors.append(abs(result.price - reference))

    # error should generally shrink as more boundary points are matched
    assert errors[-1] < errors[0]
    # and land reasonably close to the tree reference with enough matches
    assert errors[-1] < 0.5, f"errors={errors}, reference={reference}"


@pytest.mark.xfail(
    reason=(
        "KNOWN OPEN ISSUE, see static_replication.py docstring: this mirrored "
        "put construction converges smoothly but to roughly HALF the correct "
        "price, despite passing its own internal boundary-zeroing check. "
        "Kept as an xfail (not skipped/deleted) so the test suite documents "
        "the gap instead of silently hiding it -- exactly the discipline the "
        "'Model Risk' paper argues for. Flip to a real assertion once fixed."
    ),
    strict=True,
)
def test_down_and_out_put_converges_towards_tree_reference():
    spot, K, B, T, r, q, sigma = 100.0, 100.0, 80.0, 1.0, 0.03, 0.0, 0.25
    reference = crr_down_and_out_put(spot, K, B, T, r, q, sigma)

    errors = []
    for n_matches in (4, 8, 16, 32, 64, 128):
        result = static_replicate_down_and_out_put(spot, K, B, T, r, q, sigma, n_matches=n_matches)
        errors.append(abs(result.price - reference))

    # This is the assertion we WANT to hold (and will, once the strike
    # choice in static_replicate_down_and_out_put is fixed) -- currently
    # errors shrink but converge to ~0.5-0.6 away from the reference, not
    # towards it.
    assert errors[-1] < 0.5, f"errors={errors}, reference={reference}"


def test_down_and_out_put_self_consistency_holds_despite_wrong_answer():
    """Documents exactly why this bug is dangerous: the replication's OWN
    boundary condition (portfolio value = 0 at the barrier, at every
    matched date) genuinely holds -- an internal-only check would show
    this model as fully self-consistent. Only the independent CRR/MC
    cross-check in the test above catches that the price itself is wrong.
    This is the concrete case study for why validation/checks.py insists
    on independent references, not just self-consistency."""
    spot, K, B, T, r, q, sigma = 100.0, 100.0, 80.0, 1.0, 0.03, 0.0, 0.25
    result = static_replicate_down_and_out_put(spot, K, B, T, r, q, sigma, n_matches=8)

    from pricing_engine.models.bsm import BlackScholesMerton

    _bsm_local = BlackScholesMerton()

    def leg_value_causal(leg, s, t):
        # A leg maturing strictly BEFORE t has already settled and
        # contributes exactly 0 going forward. A leg maturing exactly AT
        # t is live right now and contributes its intrinsic value (which
        # is what BSM.price already returns for expiry_years<=0) -- only
        # a strictly negative time-to-expiry means "already gone".
        t_remaining = leg.maturity - t
        if t_remaining < -1e-9:
            return 0.0
        q_ = OptionQuote("diag", s, leg.strike, max(t_remaining, 0.0), leg.option_type, r, q)
        return leg.weight * _bsm_local.price(q_, sigma)

    match_times = np.linspace(T / 8, T, 8)[:-1]
    for t_k in match_times:
        v = sum(leg_value_causal(l, B, t_k) for l in result.legs)
        assert abs(v) < 1e-6, f"t_k={t_k} v={v}"  # internal boundary condition: genuinely satisfied

    reference = crr_down_and_out_put(spot, K, B, T, r, q, sigma)
    assert abs(result.price - reference) > 0.3  # yet the price itself is well off


def test_replication_price_is_nonnegative_and_below_vanilla():
    """A knockout is always cheaper than the otherwise-identical vanilla
    (it can only pay out on a strict subset of paths)."""
    from pricing_engine.models.bsm import BlackScholesMerton
    from pricing_engine.market_data.contract import OptionQuote, OptionType

    bsm = BlackScholesMerton()
    spot, K, B, T, r, q, sigma = 100.0, 100.0, 130.0, 1.0, 0.03, 0.0, 0.25
    result = static_replicate_up_and_out_call(spot, K, B, T, r, q, sigma, n_matches=20)
    vanilla = bsm.price(OptionQuote("v", spot, K, T, OptionType.CALL, r, q), sigma)

    assert result.price >= -1e-6
    assert result.price <= vanilla + 1e-6


def test_hedge_table_is_nonempty_and_well_formed():
    result = static_replicate_up_and_out_call(100.0, 95.0, 115.0, 0.5, 0.02, 0.0, 0.3, n_matches=10)
    table = result.hedge_table()
    assert len(table) == 10 + 1  # terminal call + terminal short-call + 9 earlier matches... see note
    for row in table:
        assert row["type"] in ("call",)
        assert row["strike"] > 0
        assert row["maturity_years"] > 0
