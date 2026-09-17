"""
real_market_validation/run_all.py -- orchestrates the full pipeline and
writes outputs/metrics.json + outputs/charts/*.png. Run with:
    PYTHONPATH=. python3 real_market_validation/run_all.py
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from real_market_validation import data, validate_real, charts
from real_market_validation.backtest import run_backtest
from real_market_validation.capital_backtest import CapitalPlan, run_capitalized_backtest
from real_market_validation.out_of_sample import sweep_in_sample, evaluate_split, walk_forward, DEFAULT_SPLIT_DATE
from real_market_validation.metrics import performance_report, monte_carlo_var

OUT_DIR = Path(__file__).resolve().parent.parent / "outputs"


def main() -> dict:
    print("[1/9] Loading real market panel (S&P 500 + VIX)...")
    panel = data.load_market_panel()
    print(f"      {len(panel)} real trading days, {panel.index.min().date()} -> {panel.index.max().date()}")

    print("[2/9] Running engine validation suite on real market snapshot...")
    val = validate_real.run(panel["log_ret"].values)
    for c in val.checks:
        print("     ", c)

    print("[3/9] Running 10-year real-data backtest...")
    bt = run_backtest(panel, r=data.RISK_FREE_RATE, q=data.DIVIDEND_YIELD)
    print(f"      {len(bt.trades)} trades, {(bt.daily_pnl != 0).sum()} active days / {len(bt.daily_pnl)} total")

    print("[4/9] Computing performance & risk metrics...")
    perf = performance_report(bt.daily_pnl.values)

    rf_daily = data.RISK_FREE_RATE / 252
    bench_excess = bt.benchmark_daily_log_ret.values - rf_daily
    bench_sharpe = float(bench_excess.mean() / bench_excess.std(ddof=1) * math.sqrt(252))
    bench_nav = 100 * np.exp(np.cumsum(bt.benchmark_daily_log_ret.values))
    bench_total_return = float(bench_nav[-1] / 100 - 1) * 100
    years = len(bt.daily_pnl) / 252
    bench_ann_return = float((bench_nav[-1] / 100) ** (1 / years) - 1) * 100
    bench_dd = (bench_nav - np.maximum.accumulate(bench_nav)) / np.maximum.accumulate(bench_nav)
    bench_max_dd = float(bench_dd.min()) * 100

    mc_var = monte_carlo_var(spot=100.0, atm_vol=data.TODAY_VIX / 100, r=data.RISK_FREE_RATE, q=data.DIVIDEND_YIELD)

    print("[5/9] Running capitalized backtest ($25M capital, margin, transaction costs)...")
    plan = CapitalPlan()
    cap = run_capitalized_backtest(panel, r=data.RISK_FREE_RATE, q=data.DIVIDEND_YIELD, plan=plan)
    cap_gross_pts = cap.daily_gross_pnl / plan.capital_usd * 100
    cap_net_pts = cap.daily_net_pnl / plan.capital_usd * 100
    perf_cap_gross = performance_report(cap_gross_pts.values)
    perf_cap_net = performance_report(cap_net_pts.values)
    util_active = cap.daily_utilization[cap.daily_utilization > 0]
    n_capital_bound = sum(1 for t in cap.trades if t.capital_bound)
    print(f"      gross Sharpe {perf_cap_gross.sharpe:.3f} -> net Sharpe {perf_cap_net.sharpe:.3f} after "
          f"${cap.daily_costs.sum():,.0f} in costs ({cap.daily_costs.sum()/cap.daily_gross_pnl.sum()*100:.1f}% of gross)")

    print("[6/9] Running out-of-sample validation (parameters selected on train half only)...")
    oos_results = sweep_in_sample(panel, r=data.RISK_FREE_RATE, q=data.DIVIDEND_YIELD)
    shipped_split = evaluate_split(panel, r=data.RISK_FREE_RATE, q=data.DIVIDEND_YIELD, split_date=DEFAULT_SPLIT_DATE,
                                    z_entry=bt.z_entry, vol_target=bt.vol_target, shock_filter_ratio=bt.shock_filter_ratio)
    test_sharpes_sorted = sorted((e.test.sharpe for e in oos_results), reverse=True)
    shipped_test_rank = test_sharpes_sorted.index(shipped_split.test.sharpe) + 1 if shipped_split.test.sharpe in test_sharpes_sorted else None
    print(f"      shipped config: train Sharpe {shipped_split.train.sharpe:.3f} -> test Sharpe {shipped_split.test.sharpe:.3f} "
          f"(rank {shipped_test_rank}/{len(oos_results)} by test Sharpe among swept configs)")

    print("[6b/9] Walk-forward: 3 independent out-of-sample folds...")
    wf_folds = walk_forward(panel, r=data.RISK_FREE_RATE, q=data.DIVIDEND_YIELD, n_folds=4,
                             shipped_config={"z_entry": bt.z_entry, "vol_target": bt.vol_target, "shock_filter_ratio": bt.shock_filter_ratio})
    for f in wf_folds:
        print(f"      fold {f.fold} [{f.test_start.date()} -> {f.test_end.date()}): "
              f"re-selected Sharpe {f.test_sharpe:.3f}, shipped-config Sharpe {f.shipped_config_test_sharpe:.3f}")

    print("[7/9] Generating charts...")
    chart_paths = {
        "sp500_history": charts.sp500_history_chart(panel),
        "vix_vs_realized": charts.vix_vs_realized_chart(panel),
        "local_vol_surface": charts.smile_and_local_vol_chart(val.surface, data.TODAY_SPOT),
        "smile_risk_gap": charts.smile_risk_bar_chart(
            val.smile_risk_flat_price, val.smile_risk_flat_stderr,
            val.smile_risk_local_price, val.smile_risk_local_stderr,
        ),
        "equity_and_drawdown": charts.equity_curve_chart(bt.daily_pnl, bt.benchmark_daily_log_ret),
        "var_histogram": charts.var_histogram_chart(bt.daily_pnl, perf.var_95_hist_pct, perf.var_95_parametric_pct),
        "rolling_sharpe": charts.rolling_sharpe_chart(bt.daily_pnl),
        "signal_and_trades": charts.trade_signal_chart(panel, bt.trades),
        "capital_equity": charts.capital_equity_chart(cap.daily_gross_pnl, cap.daily_net_pnl, plan.capital_usd),
        "utilization": charts.utilization_chart(cap.daily_utilization, plan.max_utilization),
        "train_test_equity": charts.train_test_equity_chart(bt.daily_pnl, DEFAULT_SPLIT_DATE),
        "walk_forward": charts.walk_forward_chart(wf_folds, bt.daily_pnl),
    }

    print("[8/9] Writing outputs/metrics.json...")
    results = {
        "data_window": {"start": str(panel.index.min().date()), "end": str(panel.index.max().date()), "n_days": len(panel)},
        "today_snapshot": {
            "date": data.TODAY_DATE, "spx_spot": data.TODAY_SPOT, "vix": data.TODAY_VIX,
            "risk_free_rate": data.RISK_FREE_RATE, "dividend_yield": data.DIVIDEND_YIELD,
        },
        "validation_checks": [
            {"name": c.name, "passed": c.passed, "measured": c.measured, "tolerance": c.tolerance, "detail": c.detail}
            for c in val.checks
        ],
        "iv_solver_roundtrip": {
            "input_vol": val.iv_roundtrip_input_vol, "recovered_vol": val.iv_roundtrip_recovered_vol,
            "abs_error": val.iv_roundtrip_error,
        },
        "sas_real": {
            "market_iv_pct": val.sas_market_iv * 100, "historical_fair_iv_pct": val.sas_historical_fair_iv * 100,
            "sas_vol_pts": val.sas_atm_value * 100,
        },
        "local_vol": {
            "atm_pct": val.local_vol_atm * 100,
            "strike_90pct": val.local_vol_90pct_put_strike, "local_vol_90pct_strike_pct": val.local_vol_90pct_put_value * 100,
        },
        "smile_risk_90pct_put": {
            "flat_vol_price": val.smile_risk_flat_price, "flat_vol_stderr": val.smile_risk_flat_stderr,
            "local_vol_price": val.smile_risk_local_price, "local_vol_stderr": val.smile_risk_local_stderr,
            "relative_gap_pct": val.smile_risk_gap_pct,
        },
        "backtest": {
            "n_trades": len(bt.trades), "n_short_rich_vol": sum(1 for t in bt.trades if t.side == -1),
            "n_long_cheap_vol": sum(1 for t in bt.trades if t.side == 1),
            "z_entry": bt.z_entry, "trade_length_days": bt.trade_length,
        },
        "performance": perf.__dict__,
        "benchmark_spx_buy_hold": {
            "total_return_pct": bench_total_return, "annualized_return_pct": bench_ann_return,
            "max_drawdown_pct": bench_max_dd, "sharpe_excess_of_rf": bench_sharpe,
        },
        "monte_carlo_var_5day": {
            "var_95_pct_notional": mc_var.var_95, "var_99_pct_notional": mc_var.var_99,
            "cvar_95_pct_notional": mc_var.cvar_95, "n_paths": mc_var.n_paths,
        },
        "capitalized": {
            "capital_usd": plan.capital_usd, "dollar_scale_per_point": cap.dollar_scale,
            "option_spread_cost_pct": plan.option_spread_cost_pct, "hedge_cost_bps": plan.hedge_cost_bps,
            "target_utilization_at_ref_vol": plan.target_utilization_at_ref_vol, "max_utilization": plan.max_utilization,
            "gross_pnl_usd": float(cap.daily_gross_pnl.sum()), "total_costs_usd": float(cap.daily_costs.sum()),
            "net_pnl_usd": float(cap.daily_net_pnl.sum()),
            "costs_pct_of_gross": float(cap.daily_costs.sum() / cap.daily_gross_pnl.sum() * 100),
            "n_trades": len(cap.trades), "n_capital_bound": n_capital_bound,
            "utilization_mean_pct": float(util_active.mean() * 100), "utilization_median_pct": float(util_active.median() * 100),
            "utilization_max_pct": float(util_active.max() * 100),
            "approx_contracts_min": float(min(t.approx_contracts for t in cap.trades)),
            "approx_contracts_median": float(sorted(t.approx_contracts for t in cap.trades)[len(cap.trades) // 2]),
            "approx_contracts_max": float(max(t.approx_contracts for t in cap.trades)),
            "performance_gross": perf_cap_gross.__dict__,
            "performance_net": perf_cap_net.__dict__,
            "var_95_usd_net": perf_cap_net.var_95_hist_pct / 100 * plan.capital_usd,
            "var_99_usd_net": perf_cap_net.var_99_hist_pct / 100 * plan.capital_usd,
            "cvar_95_usd_net": perf_cap_net.cvar_95_hist_pct / 100 * plan.capital_usd,
            "cvar_99_usd_net": perf_cap_net.cvar_99_hist_pct / 100 * plan.capital_usd,
        },
        "out_of_sample": {
            "split_date": DEFAULT_SPLIT_DATE,
            "shipped_config": {"z_entry": bt.z_entry, "vol_target": bt.vol_target, "shock_filter_ratio": bt.shock_filter_ratio},
            "shipped_train_sharpe": shipped_split.train.sharpe, "shipped_test_sharpe": shipped_split.test.sharpe,
            "shipped_train_trades": shipped_split.n_trades_train, "shipped_test_trades": shipped_split.n_trades_test,
            "shipped_test_rank_of": [shipped_test_rank, len(oos_results)],
            "n_configs_swept": len(oos_results),
            "train_optimal_config": oos_results[0].config,
            "train_optimal_train_sharpe": oos_results[0].train.sharpe, "train_optimal_test_sharpe": oos_results[0].test.sharpe,
            "sweep_table": [
                {"z_entry": e.config["z_entry"], "vol_target": e.config["vol_target"], "shock_filter_ratio": e.config["shock_filter_ratio"],
                 "train_sharpe": e.train.sharpe, "test_sharpe": e.test.sharpe,
                 "n_trades_train": e.n_trades_train, "n_trades_test": e.n_trades_test}
                for e in oos_results
            ],
            "walk_forward_folds": [
                {"fold": f.fold, "train_start": str(f.train_start.date()), "test_start": str(f.test_start.date()),
                 "test_end": str(f.test_end.date()), "selected_config": f.selected_config,
                 "train_sharpe": f.train_sharpe, "test_sharpe": f.test_sharpe, "n_trades_test": f.n_trades_test,
                 "shipped_config_test_sharpe": f.shipped_config_test_sharpe}
                for f in wf_folds
            ],
        },
        "chart_paths": chart_paths,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_DIR / "metrics.json", "w") as f:
        json.dump(results, f, indent=2, default=str)

    print("[9/9] Done. Metrics written to", OUT_DIR / "metrics.json")
    return results


if __name__ == "__main__":
    main()
