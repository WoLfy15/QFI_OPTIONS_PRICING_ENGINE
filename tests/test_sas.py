import math

import numpy as np
import pytest

from pricing_engine.market_data.contract import OptionQuote, OptionType
from pricing_engine.risk.sas import build_rnhd, strike_adjusted_spread


def _synthetic_returns(n_days=1500, annual_vol=0.20, annual_drift=0.06, seed=11):
    rng = np.random.default_rng(seed)
    daily_vol = annual_vol / math.sqrt(252)
    daily_drift = (annual_drift - 0.5 * annual_vol ** 2) / 252
    return rng.normal(daily_drift, daily_vol, n_days)


def test_rnhd_reprices_forward_exactly():
    spot, r, q, T = 100.0, 0.03, 0.0, 0.25
    returns = _synthetic_returns()
    rnhd = build_rnhd(spot, returns, T, r, q)
    forward = spot * math.exp((r - q) * T)
    replicated_forward = float(np.dot(rnhd.q_probabilities, rnhd.scenario_prices))
    assert replicated_forward == pytest.approx(forward, rel=1e-6)
    assert rnhd.q_probabilities.sum() == pytest.approx(1.0, abs=1e-10)
    assert (rnhd.q_probabilities >= 0).all()


def test_rnhd_zero_tilt_when_empirical_mean_already_matches_forward():
    """If the historical drift already implies E[S]=forward with no tilt
    needed, lambda should come out ~0 and Q should equal the empirical P."""
    spot, r, q, T = 100.0, 0.03, 0.0, 1.0
    # construct returns whose empirical mean cumulative return is exactly
    # the risk-neutral drift, so no tilting should be required. Extra
    # trailing days beyond the 1-year horizon just add more overlapping
    # windows -- doesn't change the horizon-return distribution's mean.
    n_days = 600
    daily_vol = 0.20 / math.sqrt(252)
    rng = np.random.default_rng(3)
    shocks = rng.normal(0, daily_vol, n_days)
    shocks -= shocks.mean()  # zero out empirical daily drift
    target_total_drift = (r - q - 0.5 * 0.20 ** 2) * T
    returns = shocks + target_total_drift / 252
    rnhd = build_rnhd(spot, returns, T, r, q, trading_days_per_year=252)
    # Overlapping-window construction means the horizon-return sample mean
    # isn't EXACTLY the target drift even with zero-mean daily shocks
    # (edge days are represented in fewer windows than middle days), so
    # this checks "small" rather than "exactly zero".
    assert abs(rnhd.lam) < 0.02


def test_sas_is_zero_when_market_iv_equals_historical_fair_iv():
    """If we build a market quote whose price EXACTLY matches the RNHD fair
    price, SAS should be ~0 by construction."""
    from pricing_engine.models.bsm import BlackScholesMerton
    from pricing_engine.calibration.iv_solver import solve_implied_vol

    bsm = BlackScholesMerton()
    spot, r, q, T = 100.0, 0.02, 0.0, 0.5
    returns = _synthetic_returns(n_days=2000)
    rnhd = build_rnhd(spot, returns, T, r, q)

    strike = 105.0
    fair_price = rnhd.call_price(strike, r, T)
    fair_iv = solve_implied_vol(bsm, OptionQuote("x", spot, strike, T, OptionType.CALL, r, q), fair_price).implied_vol

    quote = OptionQuote("x", spot, strike, T, OptionType.CALL, r, q)
    sas = strike_adjusted_spread(quote, market_implied_vol=fair_iv, daily_log_returns=returns)
    assert sas == pytest.approx(0.0, abs=1e-4)


def test_sas_positive_when_market_iv_richer_than_history():
    from pricing_engine.calibration.iv_solver import solve_implied_vol
    from pricing_engine.models.bsm import BlackScholesMerton

    bsm = BlackScholesMerton()
    spot, r, q, T = 100.0, 0.02, 0.0, 0.5
    returns = _synthetic_returns(n_days=2000)
    rnhd = build_rnhd(spot, returns, T, r, q)
    strike = 90.0
    fair_price = rnhd.put_price(strike, r, T)
    fair_iv = solve_implied_vol(bsm, OptionQuote("x", spot, strike, T, OptionType.PUT, r, q), fair_price).implied_vol

    rich_iv = fair_iv + 0.05  # market pricing this put 5 vol points rich vs. history
    quote = OptionQuote("x", spot, strike, T, OptionType.PUT, r, q)
    sas = strike_adjusted_spread(quote, market_implied_vol=rich_iv, daily_log_returns=returns)
    assert sas > 0
