import numpy as np
import pytest

from pricing_engine.market_data.contract import MarketSmilePoint
from pricing_engine.calibration.local_vol_surface import SmileSlice, LocalVolatilitySurface


def _flat_smile(forward, T, flat_iv=0.2, strikes=None):
    strikes = strikes or [forward * m for m in (0.7, 0.85, 1.0, 1.15, 1.3)]
    pts = [MarketSmilePoint(strike=k, expiry_years=T, implied_vol=flat_iv) for k in strikes]
    return SmileSlice.fit(forward, T, pts)


def test_flat_smile_gives_flat_local_vol():
    """With a perfectly flat implied vol surface (no skew, no term
    structure), Dupire local vol must reduce back to that same flat
    number everywhere -- the textbook consistency check."""
    spot, r, q = 100.0, 0.03, 0.0
    s1 = _flat_smile(forward=spot * np.exp((r - q) * 0.5), T=0.5, flat_iv=0.22)
    s2 = _flat_smile(forward=spot * np.exp((r - q) * 1.0), T=1.0, flat_iv=0.22)
    surface = LocalVolatilitySurface(spot=spot, r=r, q=q, slices=[s1, s2])

    for K in (85.0, 95.0, 100.0, 105.0, 115.0):
        for T in (0.6, 0.75, 0.9):
            lv = surface.local_vol(K, T)
            assert lv == pytest.approx(0.22, abs=0.01), f"K={K} T={T} lv={lv}"


def test_skewed_smile_produces_downward_sloping_local_vol():
    """Standard equity-index-style negative skew (higher vol for lower
    strikes) should produce local vol that is even MORE downward-sloping
    in strike than the implied vol itself -- this is the well-known
    'local vol moves about twice as fast as implied vol' rule of thumb
    from 'The Local Volatility Surface' (Derman-Kani-Zou 1995)."""
    spot, r, q = 100.0, 0.03, 0.0
    forward1 = spot * np.exp((r - q) * 0.5)
    forward2 = spot * np.exp((r - q) * 1.0)

    def skewed_points(forward, T):
        strikes = [forward * m for m in (0.8, 0.9, 1.0, 1.1, 1.2)]
        ivs = [0.28, 0.24, 0.20, 0.18, 0.17]  # negative skew
        return [MarketSmilePoint(k, T, iv) for k, iv in zip(strikes, ivs)]

    s1 = SmileSlice.fit(forward1, 0.5, skewed_points(forward1, 0.5))
    s2 = SmileSlice.fit(forward2, 1.0, skewed_points(forward2, 1.0))
    surface = LocalVolatilitySurface(spot=spot, r=r, q=q, slices=[s1, s2])

    T = 0.75
    lv_low = surface.local_vol(85.0, T)
    lv_atm = surface.local_vol(100.0, T)
    lv_high = surface.local_vol(115.0, T)

    assert lv_low > lv_atm > lv_high  # downward sloping, same sense as the smile

    iv_low = surface.implied_vol(85.0, T)
    iv_high = surface.implied_vol(115.0, T)
    # local vol slope should be steeper than implied vol slope (rule of thumb: ~2x)
    lv_slope = lv_low - lv_high
    iv_slope = iv_low - iv_high
    assert lv_slope > iv_slope


def test_lookup_grid_matches_direct_computation():
    spot, r, q = 100.0, 0.02, 0.0
    forward1 = spot * np.exp((r - q) * 0.5)
    forward2 = spot * np.exp((r - q) * 1.0)
    s1 = _flat_smile(forward1, 0.5, flat_iv=0.25)
    s2 = _flat_smile(forward2, 1.0, flat_iv=0.25)
    surface = LocalVolatilitySurface(spot=spot, r=r, q=q, slices=[s1, s2])
    surface.build_lookup_grid(s_min=70, s_max=130, n_s=30, n_t=15)

    for K, T in [(90.0, 0.6), (100.0, 0.75), (110.0, 0.9)]:
        direct = surface.local_vol(K, T)
        fast = surface.fast_local_vol(K, T)
        assert fast == pytest.approx(direct, abs=0.01)
