"""
real_market_validation/friction_hedging_backtest.py

Applies pricing_engine/risk/friction_hedging.py to the actual shipped
strategy (backtest.py), not a toy example -- two changes, each isolated
so its effect can be measured on its own:

  1. Whalley-Wilmott banded rehedging: instead of rehedging every single
     day (what backtest.py and capital_backtest.py both do), only
     rehedge when delta has drifted outside a no-trade band around the
     last hedge point. Fewer rehedges -> fewer transaction costs, at the
     cost of some tracking error -- exactly the tradeoff the band is
     designed to manage.
  2. Leland-adjusted entry pricing: the straddle's initial premium is
     priced with sigma_hat (elevated, since the strategy is net short
     gamma more often than long -- see backtest.py's trade mix) instead
     of the raw market vol, so the strategy's own P&L accounting
     reflects that it should be charging/reserving for expected hedging
     costs, not assuming frictionless BSM pricing was ever the "fair"
     starting point.

Both reuse backtest.py's exact signal (z-score entries) and vol-targeted
sizing unchanged -- only the hedging mechanics inside each trade differ.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from pricing_engine.market_data.contract import OptionQuote, OptionType
from pricing_engine.models.bsm import BlackScholesMerton
from pricing_engine.risk.friction_hedging import leland_adjusted_vol, whalley_wilmott_band

_bsm = BlackScholesMerton()


@dataclass
class FrictionHedgeResult:
    daily_pnl: pd.Series
    n_rehedge_events: int
    n_possible_rehedge_days: int
    hedge_cost_bps: float


def run_friction_aware_backtest(
    panel: pd.DataFrame, r: float, q: float,
    z_entry: float = 1.1, trade_length: int = 21, lookback_rv: int = 21, lookback_z: int = 252,
    vol_target: float = 0.16, size_min: float = 0.4, size_max: float = 2.5,
    shock_filter_ratio: float = 1.4, shock_lookback: int = 5,
    hedge_cost_bps: float = 0.00005, use_ww_band: bool = True, ww_risk_aversion: float = 1000.0,
    use_leland_pricing: bool = False, leland_k: float = 0.00005,
) -> FrictionHedgeResult:
    """Structurally the same loop as backtest.run_backtest, with two
    additions: (a) a rehedge is only executed when |delta drift| exceeds
    the WW band (use_ww_band=True) instead of unconditionally every day,
    and (b) hedge transaction costs (hedge_cost_bps, same convention as
    capital_backtest.py) are charged whenever a rehedge does happen --
    this module needs its own cost accounting because the whole point is
    comparing cost paid under fewer, band-triggered rehedges."""
    df = panel.copy()
    premium = df["premium"]
    z = (premium - premium.rolling(lookback_z).mean()) / premium.rolling(lookback_z).std(ddof=1)
    df["z"] = z
    rv_change = df["rv21"] / df["rv21"].shift(shock_lookback)

    dates = df.index
    S = df["S"].values
    iv = df["iv"].values
    zvals = df["z"].values
    rv_change_vals = rv_change.values
    n = len(df)

    daily_pnl = np.zeros(n)
    n_rehedges = 0
    n_possible = 0

    i = lookback_z + lookback_rv
    T0 = trade_length / 252.0

    while i < n - 1:
        zi = zvals[i]
        if np.isnan(zi):
            i += 1
            continue
        if zi > z_entry:
            side = -1
        elif zi < -z_entry:
            side = +1
        else:
            i += 1
            continue

        if side == -1:
            rv_chg = rv_change_vals[i]
            if not np.isnan(rv_chg) and rv_chg > shock_filter_ratio:
                i += 1
                continue

        size = min(max(vol_target / max(iv[i], 1e-4), size_min), size_max)

        j_end = min(i + trade_length, n - 1)
        S0 = S[i]
        K = 100.0
        vol0 = max(iv[i], 1e-4)
        entry_vol = leland_adjusted_vol(vol0, leland_k, 1 / 252, "short" if side == -1 else "long") if use_leland_pricing else vol0

        call0 = OptionQuote("fh", 100.0, K, T0, OptionType.CALL, r, q)
        put0 = OptionQuote("fh", 100.0, K, T0, OptionType.PUT, r, q)
        price0 = _bsm.price(call0, entry_vol) + _bsm.price(put0, entry_vol)
        delta0 = _bsm.delta(call0, entry_vol) + _bsm.delta(put0, entry_vol)

        cash = -side * price0
        hedge_shares = -side * delta0
        cash -= hedge_shares * 100.0
        prev_val = side * price0 + hedge_shares * 100.0 + cash
        last_hedged_delta = delta0

        for k_step in range(i, j_end):
            t_next = k_step + 1
            s_norm_next = 100.0 * S[t_next] / S0
            vol_next = max(iv[t_next], 1e-4)
            T_next = max(T0 - (t_next - i) / 252.0, 1e-6)

            call_n = OptionQuote("fh", s_norm_next, K, T_next, OptionType.CALL, r, q)
            put_n = OptionQuote("fh", s_norm_next, K, T_next, OptionType.PUT, r, q)
            price_next = _bsm.price(call_n, vol_next) + _bsm.price(put_n, vol_next)

            cash *= math.exp(r / 252.0)
            port_val = side * price_next + hedge_shares * s_norm_next + cash
            step_pnl = (port_val - prev_val) * size
            daily_pnl[t_next] += step_pnl

            if t_next < j_end:
                delta_n = _bsm.delta(call_n, vol_next) + _bsm.delta(put_n, vol_next)
                n_possible += 1

                do_rehedge = True
                if use_ww_band:
                    gamma_n = _bsm.gamma(call_n, vol_next) + _bsm.gamma(put_n, vol_next)
                    band = whalley_wilmott_band(s_norm_next, gamma_n, hedge_cost_bps, ww_risk_aversion, r, T_next)
                    drift = abs((-side * delta_n) - last_hedged_delta)
                    do_rehedge = drift > band

                if do_rehedge:
                    new_hedge_shares = -side * delta_n
                    traded = abs(new_hedge_shares - hedge_shares)
                    hedge_cost_pts = hedge_cost_bps * traded * s_norm_next
                    daily_pnl[t_next] -= hedge_cost_pts * size
                    cash -= (new_hedge_shares - hedge_shares) * s_norm_next
                    hedge_shares = new_hedge_shares
                    last_hedged_delta = new_hedge_shares
                    n_rehedges += 1

                prev_val = side * price_next + hedge_shares * s_norm_next + cash
            else:
                prev_val = port_val

        i = j_end

    return FrictionHedgeResult(
        daily_pnl=pd.Series(daily_pnl, index=dates), n_rehedge_events=n_rehedges,
        n_possible_rehedge_days=n_possible, hedge_cost_bps=hedge_cost_bps,
    )
