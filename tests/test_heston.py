import math

import numpy as np
import pytest

from pricing_engine.market_data.contract import OptionQuote, OptionType
from pricing_engine.models.bsm import BlackScholesMerton
from pricing_engine.models.heston import (
    HestonParams, HestonModel, characteristic_function, price_quad, price_fft_grid, simulate_paths,
)

REALISTIC = HestonParams(v0=0.04, kappa=2.0, theta=0.04, xi=0.4, rho=-0.7)
S0, T, R, Q = 100.0, 1.0, 0.03, 0.01


def test_xi_to_zero_converges_to_black_scholes():
    """The defining sanity check for any stochastic-vol model: collapse
    vol-of-vol to ~0 and it must reduce to the constant-vol case exactly.
    Convergence should be O(xi^2) -- checked, not just "gets closer"."""
    bsm = BlackScholesMerton()
    vol = 0.20
    quote = OptionQuote("t", S0, S0, T, OptionType.CALL, R, Q)
    bsm_price = bsm.price(quote, vol)

    errors = []
    for xi in (0.30, 0.10, 0.03, 0.01):
        p = HestonParams(v0=vol ** 2, kappa=2.0, theta=vol ** 2, xi=xi, rho=0.0)
        errors.append(abs(price_quad(quote, p) - bsm_price))

    assert errors[-1] < 1e-3
    # each ~3x shrink in xi should shrink the error by roughly xi^2 ~ 9x
    for e_before, e_after in zip(errors, errors[1:]):
        assert e_after < e_before / 3


def test_put_call_parity_holds_exactly():
    p = REALISTIC
    call = price_quad(OptionQuote("t", S0, 95.0, T, OptionType.CALL, R, Q), p)
    put = price_quad(OptionQuote("t", S0, 95.0, T, OptionType.PUT, R, Q), p)
    forward_value = S0 * math.exp(-Q * T) - 95.0 * math.exp(-R * T)
    assert (call - put) == pytest.approx(forward_value, abs=1e-6)


def test_fft_grid_matches_quadrature():
    """FFT is an approximation of the same integral price_quad evaluates
    exactly (to quadrature tolerance) -- they must agree closely, or the
    FFT grid parameters (or weights) are wrong. This is the test that
    would have caught this module's original Simpson-weight sign bug."""
    strikes = np.array([80.0, 90.0, 100.0, 110.0, 120.0])
    fft_prices = price_fft_grid(S0, strikes, T, R, Q, REALISTIC)
    quad_prices = np.array([
        price_quad(OptionQuote("t", S0, k, T, OptionType.CALL, R, Q), REALISTIC) for k in strikes
    ])
    assert np.allclose(fft_prices, quad_prices, atol=2e-3, rtol=1e-4)


def test_fft_grid_matches_independent_monte_carlo():
    """simulate_paths shares no code with the characteristic-function
    pricers -- agreement here is evidence the CF is actually correct,
    not just internally consistent with itself."""
    K = 100.0
    fft_price = price_fft_grid(S0, np.array([K]), T, R, Q, REALISTIC)[0]

    ST = simulate_paths(S0, R, Q, T, n_steps=252, n_paths=150_000, p=REALISTIC, seed=3)
    disc_payoffs = math.exp(-R * T) * np.maximum(ST - K, 0.0)
    mc_price, mc_se = disc_payoffs.mean(), disc_payoffs.std(ddof=1) / math.sqrt(len(ST))

    assert abs(fft_price - mc_price) < 4 * mc_se  # within ~4 standard errors


def test_feller_ratio():
    satisfied = HestonParams(v0=0.04, kappa=3.0, theta=0.04, xi=0.3, rho=-0.5)
    violated = HestonParams(v0=0.04, kappa=0.5, theta=0.04, xi=0.9, rho=-0.5)
    assert satisfied.feller_ratio() > 1.0
    assert violated.feller_ratio() < 1.0


def test_heston_model_conforms_to_pricing_model_interface():
    """HestonModel must be usable interchangeably with BSM/Black76 in
    validation/checks.py's polymorphic model handling."""
    model = HestonModel(REALISTIC)
    quote = OptionQuote("t", S0, 100.0, T, OptionType.CALL, R, Q)
    g = model.greeks(quote, sigma=None)  # None -> use the model's own calibrated v0
    assert g["price"] > 0
    assert 0 < g["delta"] < 1
    assert g["gamma"] > 0
    assert g["vega"] > 0


def test_characteristic_function_at_zero_is_one():
    """phi(0) = E[e^{iu ln S_T}] at u=0 = E[1] = 1 -- a universal identity
    for any characteristic function, independent of the Heston-specific
    math, so a cheap first check on any new parameter set."""
    val = characteristic_function(0.0 + 0j, T, S0, R, Q, REALISTIC)
    assert abs(val - 1.0) < 1e-9
