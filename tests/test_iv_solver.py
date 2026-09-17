import pytest

from pricing_engine.market_data.contract import OptionQuote, OptionType
from pricing_engine.models.bsm import BlackScholesMerton
from pricing_engine.calibration.iv_solver import solve_implied_vol, IVSolverError

bsm = BlackScholesMerton()


def test_iv_solver_roundtrip_newton():
    q = OptionQuote("IV", 100.0, 100.0, 1.0, OptionType.CALL, 0.03, 0.01)
    true_sigma = 0.27
    target = bsm.price(q, true_sigma)
    result = solve_implied_vol(bsm, q, target)
    assert result.implied_vol == pytest.approx(true_sigma, abs=1e-6)


@pytest.mark.parametrize("true_sigma", [0.05, 0.15, 0.6, 1.2])
def test_iv_solver_roundtrip_various_vols(true_sigma):
    # Struck close to the forward on purpose: deep ITM/OTM quotes have
    # near-zero vega (see test_iv_inversion_is_ill_conditioned_deep_itm
    # below), so recovering sigma from price is only well-posed near the
    # money -- this is a known property of IV inversion, not a solver bug.
    q = OptionQuote("IV", 50.0, 51.0, 0.25, OptionType.PUT, 0.02, 0.0)
    target = bsm.price(q, true_sigma)
    result = solve_implied_vol(bsm, q, target)
    assert result.implied_vol == pytest.approx(true_sigma, abs=1e-5)


def test_iv_inversion_is_ill_conditioned_deep_itm():
    """Documents a real numerical-method limitation rather than hiding it
    (per the Model Risk paper's 'never ignore a small discrepancy'
    principle): a deep-ITM, low-vol quote has vega numerically
    indistinguishable from zero, so many different sigmas reprice to the
    same target within price tolerance, even though the recovered sigma
    is far from the true one. The solver is doing its job -- matching
    price to tolerance -- the inversion itself just isn't well-posed here.
    Production IV surfaces should be built from OTM quotes only (put-call
    parity converts an ITM quote to its OTM counterpart) for exactly this
    reason."""
    q = OptionQuote("IV", 50.0, 60.0, 0.25, OptionType.PUT, 0.02, 0.0)
    true_sigma = 0.05
    target = bsm.price(q, true_sigma)
    result = solve_implied_vol(bsm, q, target)
    # price-level agreement holds even though sigma-level agreement does not
    assert bsm.price(q, result.implied_vol) == pytest.approx(target, abs=1e-6)
    assert bsm.vega(q, true_sigma) < 1e-6  # confirms the ill-conditioning cause


def test_iv_solver_rejects_unbracketed_price():
    q = OptionQuote("IV", 100.0, 100.0, 1.0, OptionType.CALL, 0.03, 0.01)
    with pytest.raises(IVSolverError):
        solve_implied_vol(bsm, q, target_price=1000.0)  # above upper no-arb bound
