"""
real_market_validation/metrics.py

Standard performance/risk metrics for a daily P&L series, plus a
Monte-Carlo VaR that reuses the engine's OWN models/local_vol_mc.py
Monte Carlo engine rather than a separate ad-hoc simulator -- so the
"VaR" the user asked for is actually produced by the pricing engine
being evaluated, not a bolted-on side calculation.

All P&L series in this module are in "points on a 100-notional base"
(see backtest.py's docstring for why) -- divide by 100 to read as a
decimal return.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from pricing_engine.market_data.contract import OptionQuote, OptionType
from pricing_engine.models.bsm import BlackScholesMerton
from pricing_engine.models.local_vol_mc import simulate_paths, flat_vol_func

_bsm = BlackScholesMerton()


@dataclass
class PerformanceReport:
    n_days: int
    n_active_days: int
    total_return_pct: float
    annualized_return_pct: float
    annualized_vol_pct: float
    sharpe: float
    sharpe_active_only: float
    sortino: float
    max_drawdown_pct: float
    calmar: float
    hit_rate: float
    var_95_hist_pct: float
    var_99_hist_pct: float
    cvar_95_hist_pct: float
    cvar_99_hist_pct: float
    var_95_parametric_pct: float
    var_99_parametric_pct: float
    skew: float
    kurtosis: float


def _drawdown(nav: np.ndarray) -> np.ndarray:
    running_max = np.maximum.accumulate(nav)
    return (nav - running_max) / running_max


def performance_report(daily_pnl_points: np.ndarray, trading_days_per_year: int = 252) -> PerformanceReport:
    """daily_pnl_points: array of daily P&L in points on a 100-notional
    base (see backtest.py). NAV is tracked as 100 + cumsum(pnl), i.e. a
    fund starting at 100 that receives these P&L points."""
    pnl = np.asarray(daily_pnl_points, dtype=float)
    n = len(pnl)
    active = pnl[pnl != 0.0]

    nav = 100.0 + np.cumsum(pnl)
    dd = _drawdown(nav)
    max_dd_pct = float(dd.min() * 100.0)

    total_return_pct = float((nav[-1] / 100.0 - 1.0) * 100.0)
    years = n / trading_days_per_year
    annualized_return_pct = float(((nav[-1] / 100.0) ** (1.0 / years) - 1.0) * 100.0) if years > 0 else float("nan")

    ret = pnl / 100.0  # decimal daily return on the 100-notional base
    mean_r, std_r = ret.mean(), ret.std(ddof=1)
    annualized_vol_pct = float(std_r * math.sqrt(trading_days_per_year) * 100.0)
    sharpe = float(mean_r / std_r * math.sqrt(trading_days_per_year)) if std_r > 0 else float("nan")

    if len(active) > 1:
        active_ret = active / 100.0
        sharpe_active = float(active_ret.mean() / active_ret.std(ddof=1) * math.sqrt(trading_days_per_year))
    else:
        sharpe_active = float("nan")

    downside = ret[ret < 0]
    downside_dev = downside.std(ddof=1) if len(downside) > 1 else np.nan
    sortino = float(mean_r / downside_dev * math.sqrt(trading_days_per_year)) if downside_dev and downside_dev > 0 else float("nan")

    calmar = float(annualized_return_pct / abs(max_dd_pct)) if max_dd_pct != 0 else float("nan")
    hit_rate = float((active > 0).mean()) if len(active) else float("nan")

    var95_hist = float(-np.percentile(pnl, 5))
    var99_hist = float(-np.percentile(pnl, 1))
    cvar95_hist = float(-pnl[pnl <= np.percentile(pnl, 5)].mean()) if (pnl <= np.percentile(pnl, 5)).any() else float("nan")
    cvar99_hist = float(-pnl[pnl <= np.percentile(pnl, 1)].mean()) if (pnl <= np.percentile(pnl, 1)).any() else float("nan")

    mu_pts, sigma_pts = pnl.mean(), pnl.std(ddof=1)
    var95_param = float(-(mu_pts + (-1.6448536269514722) * sigma_pts))
    var99_param = float(-(mu_pts + (-2.3263478740408408) * sigma_pts))

    m3 = ((ret - mean_r) ** 3).mean()
    m2 = ((ret - mean_r) ** 2).mean()
    skew = float(m3 / m2 ** 1.5) if m2 > 0 else float("nan")
    m4 = ((ret - mean_r) ** 4).mean()
    kurt = float(m4 / m2 ** 2 - 3.0) if m2 > 0 else float("nan")

    return PerformanceReport(
        n_days=n, n_active_days=len(active),
        total_return_pct=total_return_pct, annualized_return_pct=annualized_return_pct,
        annualized_vol_pct=annualized_vol_pct, sharpe=sharpe, sharpe_active_only=sharpe_active,
        sortino=sortino, max_drawdown_pct=max_dd_pct, calmar=calmar, hit_rate=hit_rate,
        var_95_hist_pct=var95_hist, var_99_hist_pct=var99_hist,
        cvar_95_hist_pct=cvar95_hist, cvar_99_hist_pct=cvar99_hist,
        var_95_parametric_pct=var95_param, var_99_parametric_pct=var99_param,
        skew=skew, kurtosis=kurt,
    )


@dataclass
class MCVarResult:
    horizon_days: int
    n_paths: int
    var_95: float
    var_99: float
    cvar_95: float
    mean_pnl: float
    pnl_std: float


def monte_carlo_var(
    spot: float, atm_vol: float, r: float, q: float,
    straddle_tenor_years: float = 30 / 365, horizon_days: int = 5,
    n_paths: int = 50_000, seed: int = 7,
) -> MCVarResult:
    """Prices a delta-hedged-at-inception ATM straddle (1 call + 1 put,
    unit notional) today using the engine's own BSM model, simulates
    `horizon_days` forward under the engine's own local-vol-MC path
    simulator (flat-vol here, since it's the ATM vol itself that's
    real -- see data.py), and revalues the SAME position (static hedge,
    no rehedging over the horizon -- a standard short-horizon VaR
    convention) at each simulated path's end state. This is a genuine
    use of models/local_vol_mc.py for risk, not a separate calculator.
    """
    call0 = OptionQuote("mc_var", spot, spot, straddle_tenor_years, OptionType.CALL, r, q)
    put0 = OptionQuote("mc_var", spot, spot, straddle_tenor_years, OptionType.PUT, r, q)
    price0 = _bsm.price(call0, atm_vol) + _bsm.price(put0, atm_vol)
    delta0 = _bsm.delta(call0, atm_vol) + _bsm.delta(put0, atm_vol)

    horizon_T = horizon_days / 252
    n_steps = max(horizon_days, 1)
    paths = simulate_paths(spot, r, q, horizon_T, n_steps, n_paths, flat_vol_func(atm_vol), antithetic=True, seed=seed)
    S_h = paths[:, -1]

    remaining_T = max(straddle_tenor_years - horizon_T, 1e-6)
    # Vectorized BSM revaluation at the horizon (closed form, so looping
    # per path is fine at these path counts -- kept simple/readable).
    call_h = np.array([_bsm.price(OptionQuote("mc_var", s, spot, remaining_T, OptionType.CALL, r, q), atm_vol) for s in S_h])
    put_h = np.array([_bsm.price(OptionQuote("mc_var", s, spot, remaining_T, OptionType.PUT, r, q), atm_vol) for s in S_h])
    option_val_h = call_h + put_h

    hedge_pnl = -delta0 * (S_h - spot)  # static hedge established at t=0, unwound at horizon
    cash_accrual = price0 * (math.exp(r * horizon_T) - 1.0)  # premium collected/paid earns/costs r
    pnl = (option_val_h - price0) * (-1.0) + hedge_pnl + cash_accrual
    # NOTE: position is SHORT the straddle (the strategy's "rich vol"
    # side, the more risk-relevant direction for a seller's VaR) --
    # pnl = -(option_val_h - price0) + hedge P&L + financing.

    var_95 = float(-np.percentile(pnl, 5))
    var_99 = float(-np.percentile(pnl, 1))
    cvar_95 = float(-pnl[pnl <= np.percentile(pnl, 5)].mean())
    return MCVarResult(
        horizon_days=horizon_days, n_paths=len(pnl),
        var_95=var_95, var_99=var_99, cvar_95=cvar_95,
        mean_pnl=float(pnl.mean()), pnl_std=float(pnl.std(ddof=1)),
    )
