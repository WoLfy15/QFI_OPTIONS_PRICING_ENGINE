"""
real_market_validation/validate_real.py

"Prove trueness" -- but concretely: run the engine's OWN existing
validation/checks.py suite, calibration/iv_solver.py, calibration/
local_vol_surface.py and risk/sas.py, unmodified, with today's real
market snapshot (real SPX spot, real VIX, real risk-free rate, real
dividend yield -- see data.py / DATA_SOURCES.md) and real historical
S&P 500 returns as inputs, instead of the synthetic fixtures the
existing tests/ suite uses. Nothing here changes the engine code; it
only changes what numbers are fed into it.

The local vol surface built in step 4 below uses SVISlice
(arbitrage-free raw SVI) -- see local_vol_surface.py's module docstring
for the full motivation and math. This adds three checks to the
`checks` list this module returns: butterfly (cross-strike) arbitrage
on each fitted maturity slice, and calendar (cross-maturity) arbitrage
across the two-slice surface. Their actual pass/fail result on this
real-anchored surface is reported plainly by run_all.py's report.

Scope note on Black-76: Black-76 prices options on a FUTURES/forward
level, not spot, and this session's real data is index-SPOT (SP500,
VIX), not a real futures curve. Running checks.py's generic
put_call_parity against Black76 would need q set equal to r as a
workaround (Black76 ignores q; its parity relation is exp(-rT)(F-K),
which only matches checks.py's S*exp(-qT)-K*exp(-rT) formula when
q=r) -- that workaround is noted here rather than silently baked in,
and is not exercised in this module. Black-76 is validated on its own
project.md unit test on the packaged pricing_engine.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List

import numpy as np

from pricing_engine.market_data.contract import MarketSmilePoint, OptionQuote, OptionType
from pricing_engine.models.bsm import BlackScholesMerton
from pricing_engine.calibration.iv_solver import solve_implied_vol
from pricing_engine.calibration.local_vol_surface import SVISlice, LocalVolatilitySurface
from pricing_engine.models.local_vol_mc import price_european, flat_vol_func, local_vol_func
from pricing_engine.risk.sas import build_rnhd, strike_adjusted_spread
from pricing_engine.validation.checks import run_bsm_suite, CheckResult

from real_market_validation.data import (
    TODAY_SPOT, TODAY_VIX, RISK_FREE_RATE, DIVIDEND_YIELD, todays_smile_points,
)

_bsm = BlackScholesMerton()


@dataclass
class RealValidationReport:
    checks: List[CheckResult]
    iv_roundtrip_input_vol: float
    iv_roundtrip_recovered_vol: float
    iv_roundtrip_error: float
    sas_atm_value: float
    sas_market_iv: float
    sas_historical_fair_iv: float
    local_vol_atm: float
    local_vol_90pct_put_strike: float
    local_vol_90pct_put_value: float
    smile_risk_flat_price: float
    smile_risk_flat_stderr: float
    smile_risk_local_price: float
    smile_risk_local_stderr: float
    smile_risk_gap_pct: float
    surface: LocalVolatilitySurface = field(repr=False, default=None)


def run(daily_log_returns: np.ndarray, rnhd_lookback: int = 504) -> RealValidationReport:
    spot, vol, r, q = TODAY_SPOT, TODAY_VIX / 100.0, RISK_FREE_RATE, DIVIDEND_YIELD
    T_1m = 30 / 365

    # 1) Existing validation suite, real market parameters ------------
    checks = run_bsm_suite(_bsm, spot=spot, T=T_1m, r=r, q=q, sigma=vol)

    # 2) IV solver round-trip on real parameters -----------------------
    atm_call = OptionQuote("real", spot, spot, T_1m, OptionType.CALL, r, q)
    real_price = _bsm.price(atm_call, vol)
    iv_res = solve_implied_vol(_bsm, atm_call, real_price)

    # 3) SAS on a real ATM quote using real historical returns ---------
    recent_returns = daily_log_returns[-rnhd_lookback:]
    sas_val = strike_adjusted_spread(atm_call, market_implied_vol=vol, daily_log_returns=recent_returns)
    rnhd = build_rnhd(spot=spot, daily_log_returns=recent_returns, T=T_1m, r=r, q=q)
    fair_price = rnhd.call_price(spot, r, T_1m)
    fair_iv = solve_implied_vol(_bsm, atm_call, fair_price).implied_vol

    # 4) Real-anchored local vol surface + smile risk on an OTM put ----
    # SVISlice (arbitrage-free raw SVI) is the smile fit used here --
    # see local_vol_surface.py's module docstring for why, and its
    # SVISlice.fit docstring specifically for what fitting on exactly
    # these 5 stylized strikes per maturity (todays_smile_points'
    # output) looks like in practice.
    pts_1m, pts_3m = todays_smile_points(spot=spot, atm_vol=vol)
    fwd_1m = spot * math.exp((r - q) * T_1m)
    fwd_3m = spot * math.exp((r - q) * (90 / 365))
    slice_1m = SVISlice.fit(fwd_1m, T_1m, pts_1m)
    slice_3m = SVISlice.fit(fwd_3m, 90 / 365, pts_3m)
    surface = LocalVolatilitySurface(spot, r, q, [slice_1m, slice_3m])
    surface.build_lookup_grid(s_min=spot * 0.6, s_max=spot * 1.4, n_s=50, n_t=20)

    # Arbitrage-free-surface checks, reported alongside the existing
    # BSM validation suite -- these are exactly what raw SVI buys over
    # a bare quadratic fit (see local_vol_surface.py for the underlying
    # math and the actual pass/fail result on this real-anchored
    # surface).
    checks.append(slice_1m.butterfly_arbitrage_check())
    checks.append(slice_3m.butterfly_arbitrage_check())
    checks.append(surface.calendar_arbitrage_check())

    otm_strike = round(spot * 0.90, 2)
    lv_atm = surface.local_vol(spot, T_1m)
    lv_otm = surface.local_vol(otm_strike, T_1m)

    n_steps, n_paths = 60, 40_000
    flat_res = price_european(spot, otm_strike, r, q, T_1m, n_steps, n_paths, flat_vol_func(vol), option_type="put")
    local_res = price_european(spot, otm_strike, r, q, T_1m, n_steps, n_paths, local_vol_func(surface), option_type="put")
    gap_pct = (local_res.price - flat_res.price) / flat_res.price * 100.0

    return RealValidationReport(
        checks=checks,
        iv_roundtrip_input_vol=vol, iv_roundtrip_recovered_vol=iv_res.implied_vol,
        iv_roundtrip_error=abs(iv_res.implied_vol - vol),
        sas_atm_value=sas_val, sas_market_iv=vol, sas_historical_fair_iv=fair_iv,
        local_vol_atm=lv_atm, local_vol_90pct_put_strike=otm_strike, local_vol_90pct_put_value=lv_otm,
        smile_risk_flat_price=flat_res.price, smile_risk_flat_stderr=flat_res.std_error,
        smile_risk_local_price=local_res.price, smile_risk_local_stderr=local_res.std_error,
        smile_risk_gap_pct=gap_pct, surface=surface,
    )
