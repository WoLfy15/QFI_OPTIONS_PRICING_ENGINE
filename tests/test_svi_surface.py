"""Tests for pricing_engine/calibration/local_vol_surface.py's SVISlice
(Gatheral raw SVI) and its arbitrage-free-surface checks
(SVISlice.butterfly_arbitrage_check, LocalVolatilitySurface.
calendar_arbitrage_check) -- see that module's docstring for the
Gatheral-Jacquier "Arbitrage-free SVI volatility surfaces" (2014)
formulas being implemented.

Ground-truth recovery is checked against a self-constructed, numerically
verified arbitrage-free parameter set rather than a parameter set
recalled from a paper, since arbitrage-free-ness is exactly the property
under test and should be independently confirmed, not assumed."""
import math

import numpy as np
import pytest

from pricing_engine.market_data.contract import MarketSmilePoint
from pricing_engine.calibration.local_vol_surface import SVISlice, SmileSlice, LocalVolatilitySurface, SliceLike

# Constructed and independently verified (see local_vol_surface.py's
# SVISlice docstring): b*(1+|rho|)=0.055 (well under the Roger-Lee
# necessary threshold of 2) and a+b*sigma*sqrt(1-rho^2)=0.0549>0
# (w(k)>=0 everywhere).
_KNOWN_GOOD_PARAMS = dict(a=0.04, b=0.05, rho=0.1, m=0.0, sigma=0.3)


def _smile_points(forward, T, params, strikes=None, noise=0.0, seed=0):
    """Sample a MarketSmilePoint list from a known raw-SVI parameter
    set (optionally with noise), for use as SVISlice.fit's input."""
    strikes = strikes if strikes is not None else [forward * m for m in (0.6, 0.75, 0.85, 0.93, 1.0, 1.07, 1.15, 1.3, 1.5)]
    rng = np.random.default_rng(seed)
    pts = []
    for K in strikes:
        k = math.log(K / forward)
        x = k - params["m"]
        w = params["a"] + params["b"] * (params["rho"] * x + math.sqrt(x * x + params["sigma"] ** 2))
        iv = math.sqrt(max(w, 1e-10) / T) + noise * rng.standard_normal()
        pts.append(MarketSmilePoint(strike=K, expiry_years=T, implied_vol=iv))
    return pts


def test_svi_fit_recovers_known_arbitrage_free_parameters():
    """Fitting SVISlice to exact (noiseless) points sampled from a
    known-good raw-SVI parameter set should recover those parameters
    closely -- the ground-truth-recovery check any calibration routine
    needs before being trusted on real, noisy market data."""
    forward, T = 100.0, 0.75
    pts = _smile_points(forward, T, _KNOWN_GOOD_PARAMS, noise=0.0)
    fitted = SVISlice.fit(forward=forward, expiry_years=T, points=pts)
    assert fitted.a == pytest.approx(_KNOWN_GOOD_PARAMS["a"], abs=1e-3)
    assert fitted.b == pytest.approx(_KNOWN_GOOD_PARAMS["b"], abs=1e-3)
    assert fitted.rho == pytest.approx(_KNOWN_GOOD_PARAMS["rho"], abs=1e-2)
    assert fitted.m == pytest.approx(_KNOWN_GOOD_PARAMS["m"], abs=1e-2)
    assert fitted.sigma == pytest.approx(_KNOWN_GOOD_PARAMS["sigma"], abs=1e-2)


def test_svi_fit_tracks_noisy_realistic_smile_closely():
    """On a smile with realistic quoting noise (0.2 vol points), the
    fit should track market IVs closely at every input strike -- not
    exact (it's a 5-parameter fit to noisy data, not interpolation),
    but well within a few noise-widths."""
    forward, T = 5000.0, 0.5
    strikes = [3500, 4000, 4500, 4750, 5000, 5250, 5500, 6000, 6500]
    # Skewed synthetic "true" smile, not itself raw-SVI-shaped, to
    # confirm the fit is a reasonable APPROXIMATION of a realistic
    # smile, not just exact recovery of its own functional form.
    rng = np.random.default_rng(4)
    pts = []
    for K in strikes:
        k = math.log(K / forward)
        true_iv = 0.18 - 0.15 * min(k, 0) + 0.04 * max(k, 0) + 0.08 * k * k
        pts.append(MarketSmilePoint(strike=K, expiry_years=T, implied_vol=true_iv + 0.002 * rng.standard_normal()))
    fitted = SVISlice.fit(forward=forward, expiry_years=T, points=pts)
    for p in pts:
        assert abs(fitted.iv(p.strike) - p.implied_vol) < 0.01  # within 1 vol point of a 0.2-vol-pt-noisy quote


def test_svi_fit_rejects_too_few_points():
    forward, T = 100.0, 0.5
    pts = _smile_points(forward, T, _KNOWN_GOOD_PARAMS, strikes=[90, 100, 110, 120])  # only 4, need >=5
    with pytest.raises(ValueError):
        SVISlice.fit(forward=forward, expiry_years=T, points=pts)


def test_butterfly_check_passes_on_known_good_slice():
    slice_ = SVISlice(expiry_years=0.5, forward=100.0, **_KNOWN_GOOD_PARAMS)
    check = slice_.butterfly_arbitrage_check()
    assert check.passed
    assert check.measured >= 0.0


def test_butterfly_check_fails_on_constructed_violating_slice():
    """A slice built directly (bypassing SVISlice.fit's own guard,
    which would reject this) with b*(1+|rho|) far above the 4.0
    sufficient-condition threshold should be caught as a real butterfly
    violation, not silently passed -- proves the check can actually
    fail, not just always pass."""
    bad_slice = SVISlice(expiry_years=0.5, forward=100.0, a=0.02, b=3.0, rho=0.9, m=0.0, sigma=0.1)
    check = bad_slice.butterfly_arbitrage_check()
    assert not check.passed
    assert check.measured < 0.0


def test_svi_fit_never_returns_a_slice_that_fails_its_own_butterfly_check():
    """The fit's internal guard (b<0 / |rho|>=1 / negative floor all
    penalized in the objective) should mean every slice SVISlice.fit
    actually returns passes its own butterfly check -- checked across
    several different smile shapes and maturities, not just the one
    known-good fixture. Smiles here are smooth (a genuine quadratic in
    k, no kink) since raw SVI's w(k) is provably convex everywhere
    (w''(k) = b*sigma^2/(...)^1.5 >= 0 for b>=0) and cannot match a
    smile with a concave region by construction -- see
    test_svi_fit_raises_clear_error_on_an_unfittable_smile below for
    that failure mode being tested directly and honestly, rather than
    avoided here by accident."""
    forward = 100.0
    for T, skew_mult in [(0.1, 1.0), (0.25, -1.0), (1.0, 1.0), (2.0, -1.0)]:
        rng = np.random.default_rng(int(T * 100) + 1)
        strikes = [forward * m for m in (0.6, 0.75, 0.85, 0.93, 1.0, 1.07, 1.15, 1.3, 1.5)]
        pts = []
        for K in strikes:
            k = math.log(K / forward)
            iv = 0.15 + skew_mult * 0.06 * k + 0.05 * k * k  # smooth (linear+quadratic in k, no kink)
            pts.append(MarketSmilePoint(strike=K, expiry_years=T, implied_vol=max(iv, 0.03) + 0.001 * rng.standard_normal()))
        fitted = SVISlice.fit(forward=forward, expiry_years=T, points=pts)
        check = fitted.butterfly_arbitrage_check()
        assert check.passed, f"T={T}: fit returned a slice that fails its own butterfly check ({check.detail})"


def test_svi_fit_raises_clear_error_on_an_unfittable_smile():
    """Raw SVI's total variance w(k) is provably convex everywhere
    (w''(k) = b*sigma^2/((k-m)^2+sigma^2)^1.5 >= 0 whenever b>=0, which
    the fit itself enforces) -- so a smile whose OWN total-variance
    curve has a genuinely concave region cannot be matched by any valid
    raw-SVI slice, no matter how good the optimizer is. This is checked
    here directly (confirmed independently with a cubic-spline curvature
    estimate before relying on the fit's own behavior, so the test isn't
    just trusting the code under test to diagnose itself): a smile with
    a sharp kink at k=0 (iv = 0.15 + 0.08*min(k,0) + 0.05*k^2) at a very
    short maturity produces exactly such a region, and the fit should
    raise a clear, diagnosable RuntimeError rather than silently return
    a poor or invalid fit."""
    from scipy.interpolate import CubicSpline

    forward, T = 100.0, 0.1
    strikes = [forward * m for m in (0.6, 0.75, 0.85, 0.93, 1.0, 1.07, 1.15, 1.3, 1.5)]
    k_arr, w_arr, pts = [], [], []
    for K in strikes:
        k = math.log(K / forward)
        iv = max(0.15 + 0.08 * min(k, 0) + 0.05 * k * k, 0.03)
        k_arr.append(k)
        w_arr.append(iv * iv * T)
        pts.append(MarketSmilePoint(strike=K, expiry_years=T, implied_vol=iv))

    # Independent confirmation this target is genuinely non-convex in w(k)
    # before asserting anything about SVISlice's behavior on it.
    cs = CubicSpline(np.array(k_arr), np.array(w_arr))
    kk = np.linspace(min(k_arr), max(k_arr), 200)
    assert (cs(kk, 2) < -1e-6).any(), "test setup error: fixture is not actually non-convex in w(k)"

    with pytest.raises(RuntimeError, match="SVI fit failed"):
        SVISlice.fit(forward=forward, expiry_years=T, points=pts)


def test_calendar_check_passes_on_normal_increasing_term_structure():
    forward = 5000.0
    s_short = SVISlice.fit(forward, 0.25, _smile_points(forward, 0.25, _KNOWN_GOOD_PARAMS, seed=1))
    params_long = dict(_KNOWN_GOOD_PARAMS, a=_KNOWN_GOOD_PARAMS["a"] + 0.01)  # slightly higher level at longer T
    s_long = SVISlice.fit(forward, 1.0, _smile_points(forward, 1.0, params_long, seed=2))
    surface = LocalVolatilitySurface(spot=forward, r=0.03, q=0.01, slices=[s_short, s_long])
    check = surface.calendar_arbitrage_check()
    assert check.passed


def test_calendar_check_fails_on_deliberately_inverted_term_structure():
    """Direct proof the check can detect a real violation: a short-
    dated slice with artificially inflated total variance relative to
    a longer-dated slice must be flagged, not passed."""
    forward = 5000.0
    params_short_high = dict(_KNOWN_GOOD_PARAMS, a=_KNOWN_GOOD_PARAMS["a"] + 0.30)  # much richer short end
    s_short = SVISlice.fit(forward, 0.25, _smile_points(forward, 0.25, params_short_high, seed=1))
    params_long_low = dict(_KNOWN_GOOD_PARAMS, a=_KNOWN_GOOD_PARAMS["a"] - 0.03)
    s_long = SVISlice.fit(forward, 1.0, _smile_points(forward, 1.0, params_long_low, seed=2))
    surface = LocalVolatilitySurface(spot=forward, r=0.03, q=0.01, slices=[s_short, s_long])
    check = surface.calendar_arbitrage_check()
    assert not check.passed
    assert check.measured > 0.0


def test_local_vol_surface_accepts_svislice_and_smileslice_interchangeably():
    """LocalVolatilitySurface's SliceLike protocol should accept either
    slice type, including a MIX of both in the same surface -- proves
    the surface/Dupire-extraction code genuinely didn't need to change
    to support SVISlice, as the module docstring claims."""
    forward = 100.0
    svi_slice = SVISlice.fit(forward, 0.25, _smile_points(forward, 0.25, _KNOWN_GOOD_PARAMS, seed=1))
    smile_pts = [MarketSmilePoint(strike=k, expiry_years=1.0, implied_vol=0.20) for k in (70, 85, 100, 115, 130)]
    smile_slice = SmileSlice.fit(forward, 1.0, smile_pts)
    assert isinstance(svi_slice, SliceLike)
    assert isinstance(smile_slice, SliceLike)
    surface = LocalVolatilitySurface(spot=forward, r=0.03, q=0.0, slices=[svi_slice, smile_slice])
    iv_mid = surface.implied_vol(strike=100.0, t=0.6)  # interpolated maturity between the two slices
    assert 0.05 < iv_mid < 1.0  # sanity bound, not a precise value -- just confirms it runs and returns something plausible
