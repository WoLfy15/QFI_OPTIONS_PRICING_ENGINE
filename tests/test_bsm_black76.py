import math

import pytest

from pricing_engine.market_data.contract import OptionQuote, OptionType
from pricing_engine.models.bsm import BlackScholesMerton
from pricing_engine.models.black76 import Black76

bsm = BlackScholesMerton()
b76 = Black76()


def fd_greeks(model, quote, sigma, bump_s=1e-4, bump_sigma=1e-4, bump_t=1e-5, bump_r=1e-5):
    up_s = model.price(quote.with_(spot=quote.spot * (1 + bump_s)), sigma)
    dn_s = model.price(quote.with_(spot=quote.spot * (1 - bump_s)), sigma)
    mid = model.price(quote, sigma)
    delta = (up_s - dn_s) / (2 * quote.spot * bump_s)
    gamma = (up_s - 2 * mid + dn_s) / ((quote.spot * bump_s) ** 2)

    up_v = model.price(quote, sigma + bump_sigma)
    dn_v = model.price(quote, sigma - bump_sigma)
    vega = (up_v - dn_v) / (2 * bump_sigma)

    t_dn = quote.expiry_years - bump_t
    theta = (model.price(quote.with_(expiry_years=t_dn), sigma) - mid) / bump_t

    up_r = model.price(quote.with_(risk_free_rate=quote.risk_free_rate + bump_r), sigma)
    dn_r = model.price(quote.with_(risk_free_rate=quote.risk_free_rate - bump_r), sigma)
    rho = (up_r - dn_r) / (2 * bump_r)

    return {"delta": delta, "gamma": gamma, "vega": vega, "theta": theta, "rho": rho}


@pytest.mark.parametrize("otype", [OptionType.CALL, OptionType.PUT])
def test_bsm_greeks_match_finite_difference(otype):
    q = OptionQuote("TEST", spot=100.0, strike=105.0, expiry_years=0.75, option_type=otype,
                     risk_free_rate=0.04, dividend_yield=0.015)
    sigma = 0.22
    analytic = bsm.greeks(q, sigma)
    numeric = fd_greeks(bsm, q, sigma)
    assert analytic["delta"] == pytest.approx(numeric["delta"], abs=1e-3)
    assert analytic["gamma"] == pytest.approx(numeric["gamma"], abs=1e-3)
    assert analytic["vega"] == pytest.approx(numeric["vega"], abs=1e-2)
    assert analytic["theta"] == pytest.approx(numeric["theta"], abs=5e-2)
    assert analytic["rho"] == pytest.approx(numeric["rho"], abs=1e-2)


@pytest.mark.parametrize("otype", [OptionType.CALL, OptionType.PUT])
def test_black76_greeks_match_finite_difference(otype):
    q = OptionQuote("FUT", spot=80.0, strike=75.0, expiry_years=0.5, option_type=otype,
                     risk_free_rate=0.035, dividend_yield=0.0)
    sigma = 0.35
    analytic = b76.greeks(q, sigma)
    numeric = fd_greeks(b76, q, sigma)
    assert analytic["delta"] == pytest.approx(numeric["delta"], abs=1e-3)
    assert analytic["gamma"] == pytest.approx(numeric["gamma"], abs=1e-3)
    assert analytic["vega"] == pytest.approx(numeric["vega"], abs=1e-2)
    assert analytic["theta"] == pytest.approx(numeric["theta"], abs=5e-2)
    assert analytic["rho"] == pytest.approx(numeric["rho"], abs=1e-2)


def test_bsm_known_textbook_value():
    # Hull, "Options, Futures & Other Derivatives" worked example:
    # S=42, K=40, r=10%, sigma=20%, T=0.5, no dividend -> call ~= 4.76, put ~= 0.81
    q_call = OptionQuote("HULL", 42.0, 40.0, 0.5, OptionType.CALL, 0.10, 0.0)
    q_put = OptionQuote("HULL", 42.0, 40.0, 0.5, OptionType.PUT, 0.10, 0.0)
    assert bsm.price(q_call, 0.20) == pytest.approx(4.76, abs=0.01)
    assert bsm.price(q_put, 0.20) == pytest.approx(0.81, abs=0.01)


def test_put_call_parity_bsm():
    q_call = OptionQuote("PCP", 100.0, 95.0, 1.0, OptionType.CALL, 0.03, 0.02)
    q_put = OptionQuote("PCP", 100.0, 95.0, 1.0, OptionType.PUT, 0.03, 0.02)
    sigma = 0.25
    lhs = bsm.price(q_call, sigma) - bsm.price(q_put, sigma)
    rhs = 100.0 * math.exp(-0.02 * 1.0) - 95.0 * math.exp(-0.03 * 1.0)
    assert lhs == pytest.approx(rhs, abs=1e-8)


def test_black76_zero_carry_put_call_parity():
    q_call = OptionQuote("B76PCP", 50.0, 48.0, 1.0, OptionType.CALL, 0.02, 0.0)
    q_put = OptionQuote("B76PCP", 50.0, 48.0, 1.0, OptionType.PUT, 0.02, 0.0)
    sigma = 0.3
    lhs = b76.price(q_call, sigma) - b76.price(q_put, sigma)
    rhs = math.exp(-0.02 * 1.0) * (50.0 - 48.0)
    assert lhs == pytest.approx(rhs, abs=1e-8)
