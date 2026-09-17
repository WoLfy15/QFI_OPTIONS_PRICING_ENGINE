"""
real_market_validation/capital_backtest.py

Turns the normalized "points on a 100-notional base" backtest into a
dollar P&L for a stated capital base, the way a desk actually sizing
and funding this book would look at it -- not just scaling the paper
return by a multiplier. Three things `backtest.run_backtest` doesn't
model, added here:

  1. MARGIN, not notional. A short straddle doesn't tie up its full
     notional -- it ties up margin, and margin is what capital actually
     rations. `stress_margin_points` estimates it the way SPAN/OCC
     methodology conceptually works: reprice the SAME position (held
     static, no intraday rehedge) across a grid of overnight price x
     vol shocks using the engine's own BlackScholesMerton, and take the
     worst-case loss. This is a simplified, illustrative version of
     real exchange margining (real SPAN uses proprietary scan ranges
     and inter-month/cross-margining rules this doesn't attempt to
     reproduce) -- but it is the same conceptual object: the collateral
     you'd need to post to cover a bad overnight move.

  2. A capital cap. Vol-targeted sizing (backtest.py) says how big a
     trade *should* be for even risk contribution. Capital says how big
     it's *allowed* to be. Every trade takes the smaller of the two --
     exactly the two-step real desks use (risk sizes it, capital signs
     off). `target_utilization_at_ref_vol` pins the dollar scale (what
     $ a "1.0x" trade represents); `max_utilization` is a hard ceiling
     that only binds in the minority of trades where vol-targeting
     alone would ask for more margin than that.

  3. Transaction costs. Every trade so far has been executed at exact
     BSM fair value, on both the option legs and every daily rehedge.
     Real markets have a spread. `option_spread_cost_pct` charges a
     one-time entry cost (the position is held to the scheduled roll
     rather than closed early, so there's no round-trip cost to model);
     `hedge_cost_bps` charges every daily rehedge on the dollar value
     actually traded.

  4. Whalley-Wilmott banded rehedging (`use_ww_band=True` on
     CapitalPlan, the default). At each potential rehedge point,
     `friction_hedging.should_rehedge` compares the accumulated delta
     drift since the last hedge to the Whalley-Wilmott no-trade band
     (recomputed every step from that step's own gamma/time-to-expiry,
     per that module's docstring) and only pays the cost of a rehedge
     when drift exceeds it, rather than rehedging on a fixed daily
     schedule regardless of how little delta has actually drifted.
     This does not change the SIGNAL (still backtest.py's z-score
     entries) or the SIZING (still vol-targeting + the capital cap) --
     only how often the hedge itself trades.

     Measured effect on this real 10-year sample (default
     ww_risk_aversion=1000.0, not tuned to this window -- see
     real_market_validation/README.md for the sweep): rehedge count is
     ~1,014 out of 1,180 possible rehedge opportunities (-14% vs.
     rehedging every single day), while total transaction-cost drag is
     ~13.42% of gross P&L, barely below what unconditional daily
     rehedging would give (13.44%). Reported honestly rather than
     inflated: this decomposition is itself the useful result.
     `option_spread_cost_pct` (the one-time 1.5% entry spread on every
     straddle) is ~90% of total costs in this backtest;
     `hedge_cost_bps` (0.5bp per share traded on rehedges) is the
     remaining ~10%, so even a large cut to rehedge FREQUENCY can only
     ever move the headline cost-drag number by a small amount -- daily
     rehedging is genuinely not what drives most of the 13.44% here.
     Separately, the rehedge trades the band skips are
     disproportionately the smallest/cheapest ones (small drift, low
     gamma -- exactly the ones a utility-maximizing band is SUPPOSED to
     skip first), so hedge-cost dollars fall by only ~3% even though
     rehedge count falls by 14%: the band is working as designed, it is
     just being asked to cut a cost that was a minority contributor to
     begin with. For a single-strategy sleeve where entry-spread cost
     genuinely dominates transaction drag (as it does here, at ATM
     1-month tenor with a 1.5% assumed spread), the bigger lever is
     entry execution/tenor choice, not rehedge frequency -- outside this
     module's stated scope (see point 3 above and the top-level
     docstring's "clearly labeled assumption" note).

Everything here is a clearly labeled assumption (see CapitalPlan's
docstring for the exact numbers and why), not a fetched real quantity --
unlike the S&P 500 / VIX history, there's no live source in this
sandbox for SPX bid-ask spreads or OCC margin parameters. The point of
this module is to show how much of the paper edge in backtest.py
survives realistic frictions, not to claim these specific cost/margin
numbers are exactly what a broker would quote.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
import pandas as pd

from pricing_engine.market_data.contract import OptionQuote, OptionType
from pricing_engine.models.bsm import BlackScholesMerton
from pricing_engine.risk.friction_hedging import should_rehedge

_bsm = BlackScholesMerton()


@dataclass
class CapitalPlan:
    """All dollar/cost/margin assumptions in one place, so changing the
    capital base or cost model is a one-line edit, not a code change.

    capital_usd: total capital backing this single strategy sleeve.
      $25,000,000 -- a stated assumption (a plausible single-strategy
      allocation within a larger book), not fetched or implied by
      anything in the data. Change it and every downstream number
      rescales.
    spx_multiplier: $100 per index point, standard for SPX-style index
      options -- used only to translate into an illustrative contract
      count, never into the P&L math itself (which stays in dollars
      via `target_utilization_at_ref_vol`).
    option_spread_cost_pct: 1.5% of the straddle's fair-value premium,
      charged once at entry (both legs combined). Illustrative for a
      liquid, near-the-money SPX-style straddle -- real spreads vary by
      strike, tenor, and regime (typically wider, not tighter, exactly
      when vol is elevated, so this is if anything a conservative
      constant approximation of a cost that's really regime-dependent).
    hedge_cost_bps: 0.5bp of the dollar notional traded, charged on
      every rehedge that actually executes (see use_ww_band below for
      when that is) -- E-mini futures are one of the most liquid
      instruments that exist, so this is deliberately small, but even
      at ~1,000 rehedge events across the backtest they add up.
    use_ww_band: if True (the default), rehedge only when delta drift
      since the last hedge exceeds the Whalley-Wilmott no-trade band
      (see friction_hedging.py); if False, rehedge on every possible
      opportunity regardless of drift -- useful as an explicit A/B
      against the banded default.
    ww_risk_aversion: the band's risk-aversion input (see
      friction_hedging.whalley_wilmott_band's docstring -- higher means
      tighter bands, more rehedges). 1000.0 is a moderate, round-number
      choice for a systematic desk-style band on a 100-notional-point
      book, not fit to this specific 10-year sample -- see
      real_market_validation/README.md for the sensitivity of the
      cost/tracking-error tradeoff to this parameter.
    target_utilization_at_ref_vol: at vol_target (16%, a 1.0x-sized
      trade), margin should consume 15% of capital. This is what fixes
      the dollar scale -- see `calibrate_dollar_scale`.
    max_utilization: hard cap -- no single trade's margin may exceed
      40% of capital, regardless of what vol-targeting alone would ask
      for. Binding trades are flagged in the output, not silently capped.
    """
    capital_usd: float = 25_000_000.0
    spx_multiplier: float = 100.0
    option_spread_cost_pct: float = 0.015
    hedge_cost_bps: float = 0.00005
    use_ww_band: bool = True
    ww_risk_aversion: float = 1000.0
    target_utilization_at_ref_vol: float = 0.15
    max_utilization: float = 0.40
    price_shocks: tuple = (-0.10, -0.06, -0.03, 0.0, 0.03, 0.06, 0.10)
    vol_shock_abs: float = 0.08     # +8 vol points, absolute
    vol_shock_rel: float = 0.60     # +60% relative
    margin_floor_points: float = 2.0


def stress_margin_points(side: int, T: float, r: float, q: float, vol0: float, plan: CapitalPlan) -> float:
    """Margin per unit (1x straddle), in normalized 100-notional points,
    at trade inception.

    LONG (side=+1): a long option's maximum loss is the premium already
    paid -- no further collateral is owed regardless of how the market
    moves, so margin is simply the entry premium. (A price/vol stress
    grid isn't the right tool here: a delta-hedged long straddle mostly
    *gains* from the price and vol-up shocks that would need to be in
    the grid to hurt a short position, so applying the same grid would
    understate long-side margin for the wrong reason -- it would floor
    out near zero instead of reflecting the real premium-at-risk.)

    SHORT (side=-1): worst-case overnight loss, held static (no
    rehedge), across a price x vol shock grid -- the conceptual basis
    of SPAN/OCC-style margining. A short position's risk is genuinely
    open-ended, which is what actually requires posted collateral.
    """
    K = 100.0
    call0 = OptionQuote("m", 100.0, K, T, OptionType.CALL, r, q)
    put0 = OptionQuote("m", 100.0, K, T, OptionType.PUT, r, q)
    price0 = _bsm.price(call0, vol0) + _bsm.price(put0, vol0)

    if side == +1:
        return max(price0, plan.margin_floor_points)

    delta0 = _bsm.delta(call0, vol0) + _bsm.delta(put0, vol0)
    hedge_shares = -side * delta0
    cash0 = -side * price0 - hedge_shares * 100.0  # entry value ~0 by construction

    vol_scenarios = [vol0, vol0 + plan.vol_shock_abs, vol0 * (1 + plan.vol_shock_rel)]
    worst_loss = 0.0
    for dS in plan.price_shocks:
        s_shock = 100.0 * (1 + dS)
        for vol_s in vol_scenarios:
            vol_s = max(vol_s, 1e-4)
            call_s = OptionQuote("m", s_shock, K, T, OptionType.CALL, r, q)
            put_s = OptionQuote("m", s_shock, K, T, OptionType.PUT, r, q)
            price_s = _bsm.price(call_s, vol_s) + _bsm.price(put_s, vol_s)
            scenario_val = side * price_s + hedge_shares * s_shock + cash0
            loss = -scenario_val  # entry value was ~0, so loss = -(scenario value)
            worst_loss = max(worst_loss, loss)
    return max(worst_loss, plan.margin_floor_points)


def calibrate_dollar_scale(plan: CapitalPlan, trade_length: int, r: float, q: float, ref_vol: float = 0.16) -> float:
    """Dollars per normalized point, k. Fixed once so a 1.0x trade at
    the reference vol level uses exactly `target_utilization_at_ref_vol`
    of capital as margin. Every trade's dollar P&L is (points x size)
    x k -- size varies trade to trade (vol-targeting, capital cap); k
    does not."""
    T0 = trade_length / 252.0
    margin_ref = stress_margin_points(side=-1, T=T0, r=r, q=q, vol0=ref_vol, plan=plan)
    return (plan.target_utilization_at_ref_vol * plan.capital_usd) / margin_ref


@dataclass
class CapTrade:
    entry_date: pd.Timestamp
    exit_date: pd.Timestamp
    side: int
    entry_iv: float
    vt_size: float             # size vol-targeting alone would have used
    final_size: float          # size actually used, after the capital cap
    capital_bound: bool        # True if the capital cap was the binding constraint
    margin_usd: float
    utilization: float
    approx_contracts: float    # illustrative only -- see module docstring
    gross_pnl_usd: float
    costs_usd: float
    net_pnl_usd: float


@dataclass
class CapitalizedResult:
    plan: CapitalPlan
    dollar_scale: float
    daily_gross_pnl: pd.Series
    daily_net_pnl: pd.Series
    daily_costs: pd.Series
    daily_utilization: pd.Series
    trades: List[CapTrade] = field(default_factory=list)
    n_rehedges: int = 0             # actual rehedge trades executed
    n_possible_rehedges: int = 0    # rehedge opportunities (every non-final trade day)


def run_capitalized_backtest(
    panel: pd.DataFrame, r: float, q: float, plan: CapitalPlan,
    z_entry: float = 1.1, trade_length: int = 21, lookback_rv: int = 21, lookback_z: int = 252,
    vol_target: float = 0.16, size_min: float = 0.4, size_max: float = 2.5,
    shock_filter_ratio: float = 1.4, shock_lookback: int = 5,
) -> CapitalizedResult:
    """Same signal and mechanics as backtest.run_backtest, extended with
    margin-based capital capping and transaction costs, output in real
    dollars for `plan.capital_usd`. See the module docstring for what
    each of the three additions is and why."""
    k = calibrate_dollar_scale(plan, trade_length, r, q, ref_vol=vol_target)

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

    daily_gross = np.zeros(n)
    daily_costs = np.zeros(n)
    daily_util = np.zeros(n)
    trades: List[CapTrade] = []
    n_rehedges = 0
    n_possible_rehedges = 0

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

        vol0 = max(iv[i], 1e-4)
        vt_size = min(max(vol_target / vol0, size_min), size_max)

        margin_pts = stress_margin_points(side, T0, r, q, vol0, plan)
        margin_usd_at_vt = vt_size * margin_pts * k
        utilization_at_vt = margin_usd_at_vt / plan.capital_usd
        capital_bound = utilization_at_vt > plan.max_utilization
        final_size = vt_size * (plan.max_utilization / utilization_at_vt) if capital_bound else vt_size
        margin_usd = final_size * margin_pts * k
        utilization = margin_usd / plan.capital_usd

        j_end = min(i + trade_length, n - 1)
        S0 = S[i]
        K = 100.0
        call0 = OptionQuote("cbt", 100.0, K, T0, OptionType.CALL, r, q)
        put0 = OptionQuote("cbt", 100.0, K, T0, OptionType.PUT, r, q)
        price0 = _bsm.price(call0, vol0) + _bsm.price(put0, vol0)
        delta0 = _bsm.delta(call0, vol0) + _bsm.delta(put0, vol0)

        entry_cost_usd = plan.option_spread_cost_pct * price0 * final_size * k
        daily_costs[i] += entry_cost_usd
        total_costs = entry_cost_usd

        cash = -side * price0
        hedge_shares = -side * delta0
        cash -= hedge_shares * 100.0
        prev_val = side * price0 + hedge_shares * 100.0 + cash
        last_hedged_delta = delta0

        trade_gross = 0.0
        for kk in range(i, j_end):
            t_next = kk + 1
            s_norm_next = 100.0 * S[t_next] / S0
            vol_next = max(iv[t_next], 1e-4)
            T_next = max(T0 - (t_next - i) / 252.0, 1e-6)

            call_n = OptionQuote("cbt", s_norm_next, K, T_next, OptionType.CALL, r, q)
            put_n = OptionQuote("cbt", s_norm_next, K, T_next, OptionType.PUT, r, q)
            price_next = _bsm.price(call_n, vol_next) + _bsm.price(put_n, vol_next)

            cash *= math.exp(r / 252.0)
            port_val = side * price_next + hedge_shares * s_norm_next + cash
            step_pnl_pts = port_val - prev_val
            step_gross_usd = step_pnl_pts * final_size * k
            daily_gross[t_next] += step_gross_usd
            trade_gross += step_gross_usd
            daily_util[t_next] = utilization

            if t_next < j_end:
                delta_n = _bsm.delta(call_n, vol_next) + _bsm.delta(put_n, vol_next)
                n_possible_rehedges += 1

                do_rehedge = True
                if plan.use_ww_band:
                    gamma_n = _bsm.gamma(call_n, vol_next) + _bsm.gamma(put_n, vol_next)
                    do_rehedge = should_rehedge(
                        current_delta=delta_n, last_hedged_delta=last_hedged_delta,
                        spot=s_norm_next, gamma=gamma_n, k=plan.hedge_cost_bps,
                        risk_aversion=plan.ww_risk_aversion, r=r, time_to_expiry=T_next,
                    )

                if do_rehedge:
                    new_hedge_shares = -side * delta_n
                    traded_shares = abs(new_hedge_shares - hedge_shares)
                    hedge_cost_usd = plan.hedge_cost_bps * traded_shares * s_norm_next * final_size * k
                    daily_costs[t_next] += hedge_cost_usd
                    total_costs += hedge_cost_usd
                    cash -= (new_hedge_shares - hedge_shares) * s_norm_next
                    hedge_shares = new_hedge_shares
                    last_hedged_delta = delta_n
                    n_rehedges += 1
                prev_val = side * price_next + hedge_shares * s_norm_next + cash
            else:
                prev_val = port_val

        approx_contracts = (final_size * 100.0 * k) / (S0 * plan.spx_multiplier)
        trades.append(CapTrade(
            entry_date=dates[i], exit_date=dates[j_end], side=side, entry_iv=float(vol0),
            vt_size=float(vt_size), final_size=float(final_size), capital_bound=bool(capital_bound),
            margin_usd=float(margin_usd), utilization=float(utilization), approx_contracts=float(approx_contracts),
            gross_pnl_usd=float(trade_gross), costs_usd=float(total_costs), net_pnl_usd=float(trade_gross - total_costs),
        ))
        i = j_end

    gross_s = pd.Series(daily_gross, index=dates)
    costs_s = pd.Series(daily_costs, index=dates)
    net_s = gross_s - costs_s
    util_s = pd.Series(daily_util, index=dates)
    return CapitalizedResult(
        plan=plan, dollar_scale=k, daily_gross_pnl=gross_s, daily_net_pnl=net_s,
        daily_costs=costs_s, daily_utilization=util_s, trades=trades,
        n_rehedges=n_rehedges, n_possible_rehedges=n_possible_rehedges,
    )
