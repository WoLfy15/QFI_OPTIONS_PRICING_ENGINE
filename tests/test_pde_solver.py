import math

import numpy as np
import pytest

from pricing_engine.market_data.contract import OptionQuote, OptionType
from pricing_engine.models.bsm import BlackScholesMerton
from pricing_engine.models.pde_solver import price_pde_at_spot, _thomas_solve

bsm = BlackScholesMerton()
S0, K, T, R, VOL = 100.0, 100.0, 1.0, 0.05, 0.25


def test_thomas_solve_matches_dense_linear_algebra():
    """The Thomas algorithm is just an O(n) specialization of a general
    linear solve for tridiagonal systems -- must agree with numpy's
    dense solver on a random well-conditioned tridiagonal matrix."""
    rng = np.random.default_rng(0)
    n = 30
    diag = rng.uniform(4, 6, n)          # strongly diagonally dominant -> well-conditioned
    lower = rng.uniform(-1, 1, n)
    upper = rng.uniform(-1, 1, n)
    rhs = rng.uniform(-1, 1, n)

    A = np.diag(diag) + np.diag(upper[:-1], 1) + np.diag(lower[1:], -1)
    expected = np.linalg.solve(A, rhs)
    got = _thomas_solve(lower, diag, upper, rhs)
    assert np.allclose(got, expected, atol=1e-9)


def test_european_pde_converges_to_black_scholes():
    quote = OptionQuote("t", S0, K, T, OptionType.CALL, R, 0.02)
    bsm_price = bsm.price(quote, VOL)
    errors = [abs(price_pde_at_spot(quote, VOL, n_space=n, n_time=n) - bsm_price) for n in (100, 200, 400)]
    assert errors[-1] < 0.01
    # Crank-Nicolson is second order -> doubling resolution should cut error by ~4x
    for e_coarse, e_fine in zip(errors, errors[1:]):
        assert e_fine < e_coarse / 2.5


def test_american_call_equals_european_when_no_dividend():
    """Classic result: with q=0, early exercise of a call is never
    optimal (you'd give up remaining time value for nothing), so
    American == European exactly."""
    quote = OptionQuote("t", S0, K, T, OptionType.CALL, R, 0.0)
    euro = price_pde_at_spot(quote, VOL, american=False)
    amer = price_pde_at_spot(quote, VOL, american=True)
    assert amer == pytest.approx(euro, abs=1e-4)


def test_american_put_has_positive_early_exercise_premium():
    """Puts always carry a real early-exercise premium, dividends or not
    -- the mirror-image case to the call result above."""
    quote = OptionQuote("t", S0, K, T, OptionType.PUT, R, 0.0)
    euro = price_pde_at_spot(quote, VOL, american=False)
    amer = price_pde_at_spot(quote, VOL, american=True)
    assert amer > euro + 1e-3


@pytest.mark.parametrize("K_test,opt_type", [
    (80, OptionType.CALL), (100, OptionType.CALL), (120, OptionType.CALL),
    (80, OptionType.PUT), (100, OptionType.PUT), (120, OptionType.PUT),
])
def test_american_dominates_european_and_intrinsic(K_test, opt_type):
    """American >= European (more rights, can't be worth less) and
    American >= intrinsic value (can always exercise now) -- both
    model-independent inequalities, checked across moneyness with a
    dividend present so calls also carry a real early-exercise premium."""
    quote = OptionQuote("t", S0, float(K_test), T, opt_type, R, 0.04)
    euro = price_pde_at_spot(quote, VOL, american=False)
    amer = price_pde_at_spot(quote, VOL, american=True)
    intrinsic = max(S0 - K_test, 0.0) if opt_type == OptionType.CALL else max(K_test - S0, 0.0)
    assert amer >= euro - 1e-8
    assert amer >= intrinsic - 1e-6
