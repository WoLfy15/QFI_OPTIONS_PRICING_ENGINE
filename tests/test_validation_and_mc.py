import numpy as np
import pytest

from pricing_engine.models.bsm import BlackScholesMerton
from pricing_engine.validation import checks

bsm = BlackScholesMerton()


def test_bsm_passes_its_own_validation_suite():
    for result in checks.run_bsm_suite(bsm):
        assert result.passed, repr(result)


def test_no_arbitrage_bounds_catches_a_broken_model():
    class BrokenModel:
        def price(self, quote, sigma):
            return quote.spot * 10  # obviously violates the upper bound

        def vega(self, quote, sigma):
            return 1.0

    result = checks.no_arbitrage_bounds(BrokenModel(), spot=100.0, strike=100.0, T=1.0, r=0.02, q=0.0, sigma=0.2)
    assert not result.passed


def test_american_geq_european_flags_a_violation():
    result = checks.american_geq_european(american_price=4.0, european_price=5.0)
    assert not result.passed
    result_ok = checks.american_geq_european(american_price=5.5, european_price=5.0)
    assert result_ok.passed


def test_convergence_check_detects_non_convergent_series():
    good = checks.convergence_check([10, 50, 200], [1.5, 1.1, 1.01], reference_price=1.0, tol=0.05)
    assert good.passed

    bad = checks.convergence_check([10, 50, 200], [1.5, 1.4, 1.35], reference_price=1.0, tol=0.05)
    assert not bad.passed


def test_mc_european_matches_bsm_under_flat_vol():
    """The local-vol MC engine, run with a flat vol_func, must reduce to
    the plain BSM price -- the same 'collapse to a known closed form'
    discipline the Model Risk paper asks for, applied to Team D's engine."""
    from pricing_engine.market_data.contract import OptionQuote, OptionType
    from pricing_engine.models.local_vol_mc import price_european, flat_vol_func

    spot, K, T, r, q, sigma = 100.0, 100.0, 0.5, 0.03, 0.01, 0.2
    analytic = bsm.price(OptionQuote("x", spot, K, T, OptionType.CALL, r, q), sigma)
    mc = price_european(spot, K, r, q, T, n_steps=50, n_paths=60000, vol_func=flat_vol_func(sigma), option_type="call")
    lo, hi = mc.ci95
    assert lo <= analytic <= hi, f"analytic={analytic}, mc={mc.price}+/-{mc.std_error}, ci95=({lo},{hi})"
