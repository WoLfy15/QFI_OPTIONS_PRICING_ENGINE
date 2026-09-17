import numpy as np

from pricing_engine.market_data.contract import MarketSmilePoint
from pricing_engine.calibration.local_vol_surface import SmileSlice, LocalVolatilitySurface
from pricing_engine.models.local_vol_mc import price_asian, price_european, flat_vol_func, local_vol_func


def _skewed_surface(spot=100.0, r=0.02, q=0.0):
    forward1 = spot * np.exp((r - q) * 0.5)
    forward2 = spot * np.exp((r - q) * 1.0)

    def pts(forward, T):
        strikes = [forward * m for m in (0.75, 0.9, 1.0, 1.1, 1.25)]
        ivs = [0.30, 0.24, 0.20, 0.17, 0.15]  # pronounced negative skew
        return [MarketSmilePoint(k, T, iv) for k, iv in zip(strikes, ivs)]

    s1 = SmileSlice.fit(forward1, 0.5, pts(forward1, 0.5))
    s2 = SmileSlice.fit(forward2, 1.0, pts(forward2, 1.0))
    surface = LocalVolatilitySurface(spot=spot, r=r, q=q, slices=[s1, s2])
    surface.build_lookup_grid(s_min=50, s_max=180, n_s=50, n_t=20)
    return surface


def test_local_vol_mc_reprices_atm_vanilla_close_to_its_own_calibration_input():
    """Sanity anchor: pricing the ATM vanilla under the local vol surface
    via Monte Carlo should land close to the ATM implied vol's BSM price
    it was calibrated from (local vol integrates back to the fitted
    smile at each maturity by construction)."""
    from pricing_engine.market_data.contract import OptionQuote, OptionType
    from pricing_engine.models.bsm import BlackScholesMerton

    spot, r, q, T = 100.0, 0.02, 0.0, 1.0
    surface = _skewed_surface(spot, r, q)
    atm_iv = surface.implied_vol(spot, T)
    bsm = BlackScholesMerton()
    analytic = bsm.price(OptionQuote("x", spot, spot, T, OptionType.CALL, r, q), atm_iv)

    mc = price_european(spot, spot, r, q, T, n_steps=60, n_paths=80000, vol_func=local_vol_func(surface))
    lo, hi = mc.price - 3 * mc.std_error, mc.price + 3 * mc.std_error
    assert lo <= analytic <= hi, f"analytic={analytic} mc={mc.price}+/-{mc.std_error}"


def test_local_vol_vs_flat_vol_asian_shows_smile_risk():
    """The actual 'smile risk' demo: price the SAME OTM Asian call under
    (a) a flat vol equal to the ATM level and (b) the calibrated local
    vol surface. With a skewed smile, these should differ meaningfully --
    quantifying exactly what a flat-vol Team D engine silently misses."""
    spot, r, q, T = 100.0, 0.02, 0.0, 1.0
    surface = _skewed_surface(spot, r, q)
    atm_vol = surface.implied_vol(spot, T)

    strike = 115.0  # OTM call, in the low-local-vol wing of a negative skew
    flat = price_asian(spot, strike, r, q, T, n_steps=60, n_paths=80000, vol_func=flat_vol_func(atm_vol))
    local = price_asian(spot, strike, r, q, T, n_steps=60, n_paths=80000, vol_func=local_vol_func(surface))

    # Both prices should be legitimate (non-negative, sensibly bounded)...
    assert flat.price >= 0
    assert local.price >= 0
    # ...but a flat-ATM-vol model should NOT price this the same as the
    # smile-consistent local vol model -- that gap IS the smile risk.
    combined_se = (flat.std_error ** 2 + local.std_error ** 2) ** 0.5
    assert abs(flat.price - local.price) > 3 * combined_se
