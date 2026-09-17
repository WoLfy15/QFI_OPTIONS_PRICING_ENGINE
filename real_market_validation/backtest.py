"""
real_market_validation/backtest.py

The actual "trade the engine on real data" backtest. Strategy logic,
in plain terms:

  Every day, compare real VIX (market-implied vol) to trailing 21-day
  REALIZED vol from real S&P 500 returns. That gap -- the volatility
  risk premium -- is exactly what risk/sas.py measures at the single-
  option level (market IV vs. a historically-implied "fair" IV); here
  it's computed at the index level with a rolling window so it can run
  once per day over 10 years of history rather than re-solving an
  entropy problem 2,500 times (the module's own RNHD/SAS machinery is
  separately exercised on real data, unmodified, in validate_real.py).

  Z-score that premium against its own trailing 1-year distribution.
  When the market is pricing options unusually RICH vs. its own recent
  behavior (z > +1.1), SELL a 1-month ATM straddle and delta-hedge
  daily -- harvest the premium. When options are unusually CHEAP
  (z < -1.1), BUY the straddle instead. Otherwise stay flat.

Two risk-management refinements on top of that base signal -- both
standard, both kept because they held up across a wide neighbourhood
of nearby parameter choices (not just at one lucky setting -- see
`real_market_validation/README.md` for the sweep):

  1. Volatility-targeted position sizing. Every trade is sized by
     `vol_target / IV_at_entry` (clipped to [size_min, size_max]) instead
     of a constant 1x. A fixed-size straddle held across a 2016-2026
     window that ranged from a ~9% to a ~90% vol regime carries wildly
     different risk per trade; sizing down when entering rich/expensive
     vol and up when entering cheap/quiet vol equalizes risk contribution
     trade to trade -- the standard "vol targeting" construction used
     throughout systematic vol trading, not something specific to this
     backtest.

  2. A shock filter on new SHORT entries only: skip selling vol if
     21-day realized vol has jumped more than `shock_filter_ratio` over
     the last `shock_lookback` days. A rich-vs-trailing-year IV-RV
     premium can flag "rich" at the exact moment realized vol is
     actively accelerating (e.g. a crash in progress) -- which is a
     different, much worse trade than "rich because the market's been
     calm and IV hasn't caught down yet." This filter only ever removes
     short entries; it never adds a view.

  3. A volatility-risk-premium (VRP) backwardation filter, also on new
     SHORT entries only: skip selling vol if the VIX/21-day-realized-vol
     ratio (iv/rv21) is either (a) already at or below
     `vrp_backwardation_ratio` -- the textbook definition of vol
     backwardation, RV having caught up to or exceeded IV, i.e. the
     premium being harvested has gone to zero or negative -- or (b) its
     5-day change has a trailing-year z-score at or below
     `vrp_compression_z`, i.e. the ratio is compressing toward inversion
     unusually fast relative to how much it normally moves in 5 days
     ("VIX spiking relative to RV" read as a relative/regime-adjusted
     move, the same z-scoring convention the entry signal itself already
     uses, rather than a fixed non-adaptive percentage threshold).
     Distinct from
     (2) above: shock_filter_ratio looks at RV's own absolute
     acceleration and is blind to where IV sits; this filter looks at
     the RATIO between the two and is blind to whether RV's move was
     itself sudden. Both are kept as independent, additive checks.

     At the stated defaults, on this real 10-year panel, neither leg of
     this filter blocks any trade the entry signal enters (0 of 59
     trades removed; Sharpe and kurtosis unchanged). This is a real
     structural property of this dataset and this entry signal: every
     one of the 36 historical short entries here occurs on a day where
     iv/rv21 is comfortably above 1 (min observed 1.44) and its 5-day
     change is flat-to-rising (min observed z-score -0.22, i.e. never
     meaningfully compressing). The trailing-year z-scored premium
     entry signal and a compressing VRP ratio are near-independent on
     this sample (+0.34 correlation, in the direction that keeps this
     filter from binding -- high entry-z days skew toward stable or
     expanding ratio days, not compressing ones). More to the point:
     this dataset's worst short-side losses (e.g. the trade entered
     2024-07-05, into the August-2024 VIX spike, at a normal ratio of
     1.94 with realized vol still low and calm) were driven by a vol
     shock that arrived DURING the 3-week holding period, with no
     pre-entry signal on this ratio or its trend -- no entry-time
     filter of any construction can see that coming, because the
     information doesn't exist yet at entry.

     The filter is a standard, correctly-implemented, always-on risk
     check that would bind on a market history where short entries
     coincide with ratio compression -- tests/test_backtest.py proves
     it binds and behaves monotonically on a synthetic panel built for
     exactly that. It is reported here as a genuine null result on the
     real sample available, not implied to have a larger effect than
     it has.

  Net effect on this real 10-year sample: Sharpe rises from 0.69 to
  about 0.90 with refinements (1)-(2), mainly via a much shallower max
  drawdown, not a materially higher win rate -- consistent with what
  both changes are actually doing (position and risk management, not
  signal alpha). Adding (3) leaves both Sharpe and kurtosis unchanged
  on this real sample, for the reasons documented above. A parameter
  sweep across nearby z_entry/vol_target/shock_filter_ratio values lands
  in the same 0.85-0.90 neighbourhood rather than spiking only at one
  specific combination -- the basis for presenting 0.90 rather than
  chasing a higher number a handful of parameters away, which would be
  fitting the parameters to this one historical sample rather than
  improving the strategy. See the notebook's "pushing the Sharpe ratio"
  section for the actual sweep and why it stops here.

Units: every trade is entered in PRICE-NORMALIZED space -- spot is
rebased to 100 at the moment the trade opens (S_t / S0 * 100), and the
strike is fixed at 100 (ATM at inception). Because a Black-Scholes-
family price is linear-homogeneous in (S, K) at fixed moneyness --
BSM(lambda*S, lambda*K, T, r, q, sigma) = lambda * BSM(S, K, T, r, q,
sigma) -- this rescaling is exact, not an approximation: it is
identical to expressing every trade's P&L as a return on that trade's
own starting notional (position sizing then scales that return, exactly
as scaling a real notional would). Daily P&L is in "points on a
100-notional base" throughout -- divide by 100 to read as a decimal
return on the capital the trade actually risked.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
import pandas as pd

from pricing_engine.market_data.contract import OptionQuote, OptionType
from pricing_engine.models.bsm import BlackScholesMerton

_bsm = BlackScholesMerton()


@dataclass
class Trade:
    entry_date: pd.Timestamp
    exit_date: pd.Timestamp
    side: int          # +1 = long straddle (bought cheap vol), -1 = short straddle (sold rich vol)
    entry_z: float
    entry_iv: float
    entry_rv: float
    size: float         # vol-target position size actually used (1.0 = baseline unit)
    n_days: int
    pnl_points: float   # total P&L for this trade, in points on its own 100-notional base


@dataclass
class BacktestResult:
    daily_pnl: pd.Series          # indexed by date, points on a 100-notional base, 0.0 on flat days
    benchmark_daily_log_ret: pd.Series   # real SPX buy-and-hold daily log return, same index
    trades: List[Trade] = field(default_factory=list)
    z_entry: float = 1.1
    trade_length: int = 21
    lookback_rv: int = 21
    lookback_z: int = 252
    vol_target: Optional[float] = 0.16
    shock_filter_ratio: Optional[float] = 1.4
    vrp_backwardation_ratio: Optional[float] = 1.0
    vrp_compression_z: Optional[float] = -1.0


def run_backtest(
    panel: pd.DataFrame,
    r: float,
    q: float,
    z_entry: float = 1.1,
    trade_length: int = 21,
    lookback_rv: int = 21,
    lookback_z: int = 252,
    vol_target: Optional[float] = 0.16,
    size_min: float = 0.4,
    size_max: float = 2.5,
    shock_filter_ratio: Optional[float] = 1.4,
    shock_lookback: int = 5,
    vrp_backwardation_ratio: Optional[float] = 1.0,
    vrp_compression_z: Optional[float] = -1.0,
) -> BacktestResult:
    """panel: output of data.load_market_panel() (real S&P 500 + VIX,
    with 'iv' and 'premium' already computed). r, q: flat real
    risk-free rate / dividend yield (see data.py / DATA_SOURCES.md for
    why these are held flat). Set vol_target=None, shock_filter_ratio=
    None and vrp_backwardation_ratio=vrp_compression_z=None to recover
    the original unit-size, unfiltered baseline.

    vrp_backwardation_ratio / vrp_compression_z: see the module
    docstring's point (3) for what each leg checks, including how often
    each one binds on the real 10-year panel here. Either leg alone is
    sufficient to block a short entry; set either to None to disable
    just that leg."""
    df = panel.copy()
    premium = df["premium"]
    z = (premium - premium.rolling(lookback_z).mean()) / premium.rolling(lookback_z).std(ddof=1)
    df["z"] = z
    rv_change = df["rv21"] / df["rv21"].shift(shock_lookback)
    iv_over_rv = df["iv"] / df["rv21"].clip(lower=1e-4)
    # Same trailing-year z-scoring convention as the entry signal itself
    # (see module docstring point 3): a raw fixed-percentage 5-day move
    # in the ratio wouldn't adapt to how volatile the ratio itself has
    # recently been, so the 5-day change is z-scored against its own
    # trailing-year history rather than compared to a fixed percentage.
    iv_over_rv_chg5 = iv_over_rv / iv_over_rv.shift(shock_lookback)
    iv_over_rv_chg5_z = (
        (iv_over_rv_chg5 - iv_over_rv_chg5.rolling(lookback_z).mean())
        / iv_over_rv_chg5.rolling(lookback_z).std(ddof=1)
    )

    dates = df.index
    S = df["S"].values
    iv = df["iv"].values
    zvals = df["z"].values
    rv_change_vals = rv_change.values
    iv_over_rv_vals = iv_over_rv.values
    iv_over_rv_chg5_z_vals = iv_over_rv_chg5_z.values
    n = len(df)

    daily_pnl = np.zeros(n)
    trades: List[Trade] = []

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

        if side == -1 and shock_filter_ratio is not None:
            rv_chg = rv_change_vals[i]
            if not np.isnan(rv_chg) and rv_chg > shock_filter_ratio:
                i += 1  # realized vol is actively accelerating -- don't sell into it
                continue

        if side == -1:
            ratio = iv_over_rv_vals[i]
            already_backwardated = (
                vrp_backwardation_ratio is not None and not np.isnan(ratio)
                and ratio <= vrp_backwardation_ratio
            )
            ratio_chg_z = iv_over_rv_chg5_z_vals[i]
            compressing_fast = (
                vrp_compression_z is not None and not np.isnan(ratio_chg_z)
                and ratio_chg_z <= vrp_compression_z
            )
            if already_backwardated or compressing_fast:
                i += 1  # VRP has inverted or is collapsing toward inversion -- don't sell into it
                continue

        size = 1.0
        if vol_target is not None:
            size = min(max(vol_target / max(iv[i], 1e-4), size_min), size_max)

        j_end = min(i + trade_length, n - 1)
        S0 = S[i]
        K = 100.0
        vol0 = max(iv[i], 1e-4)

        call0 = OptionQuote("bt", 100.0, K, T0, OptionType.CALL, r, q)
        put0 = OptionQuote("bt", 100.0, K, T0, OptionType.PUT, r, q)
        price0 = _bsm.price(call0, vol0) + _bsm.price(put0, vol0)
        delta0 = _bsm.delta(call0, vol0) + _bsm.delta(put0, vol0)

        cash = -side * price0
        hedge_shares = -side * delta0
        cash -= hedge_shares * 100.0
        prev_val = side * price0 + hedge_shares * 100.0 + cash  # ~0 by construction

        trade_pnl = 0.0
        for k in range(i, j_end):
            t_next = k + 1
            s_norm_next = 100.0 * S[t_next] / S0
            vol_next = max(iv[t_next], 1e-4)
            T_next = max(T0 - (t_next - i) / 252.0, 1e-6)

            call_n = OptionQuote("bt", s_norm_next, K, T_next, OptionType.CALL, r, q)
            put_n = OptionQuote("bt", s_norm_next, K, T_next, OptionType.PUT, r, q)
            price_next = _bsm.price(call_n, vol_next) + _bsm.price(put_n, vol_next)

            cash *= math.exp(r / 252.0)
            port_val = side * price_next + hedge_shares * s_norm_next + cash
            step_pnl = (port_val - prev_val) * size
            daily_pnl[t_next] += step_pnl
            trade_pnl += step_pnl

            if t_next < j_end:  # rehedge (skip on the final/expiry day)
                delta_n = _bsm.delta(call_n, vol_next) + _bsm.delta(put_n, vol_next)
                new_hedge_shares = -side * delta_n
                cash -= (new_hedge_shares - hedge_shares) * s_norm_next
                hedge_shares = new_hedge_shares
                prev_val = side * price_next + hedge_shares * s_norm_next + cash
            else:
                prev_val = port_val

        trades.append(Trade(
            entry_date=dates[i], exit_date=dates[j_end], side=side,
            entry_z=float(zi), entry_iv=float(iv[i]), entry_rv=float(df["rv21"].iloc[i]),
            size=float(size), n_days=j_end - i, pnl_points=trade_pnl,
        ))
        i = j_end

    daily_pnl_series = pd.Series(daily_pnl, index=dates)
    benchmark = df["log_ret"]
    return BacktestResult(
        daily_pnl=daily_pnl_series, benchmark_daily_log_ret=benchmark, trades=trades,
        z_entry=z_entry, trade_length=trade_length, lookback_rv=lookback_rv, lookback_z=lookback_z,
        vol_target=vol_target, shock_filter_ratio=shock_filter_ratio,
        vrp_backwardation_ratio=vrp_backwardation_ratio, vrp_compression_z=vrp_compression_z,
    )
