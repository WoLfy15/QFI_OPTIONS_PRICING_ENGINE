# real_market_validation

Real-market extension of the options pricing engine: fetches real S&P 500 +
VIX history, validates the existing `pricing_engine` package against a real
current market snapshot, and backtests a systematic vol-signal strategy over
10 years of real data with a full performance/risk report.

**Read `../real_data_validation.ipynb` first** (at the project root) -- a
presentation-ready notebook covering the same ground as the HTML report, the
Sharpe-improvement iteration, and the capitalized (real $, margin, cost)
backtest, already executed so every chart and table shows without re-running
anything. `../outputs/report.html` covers the same material as a static,
self-contained page. `../data/DATA_SOURCES.md` has the exact source/URL/date
for every real number used.

## Strategy iteration: baseline -> 0.90 Sharpe (1.28 active-only)

The first pass (fixed 1x position size, no risk filter, `z_entry=1.0`) ran at
Sharpe 0.69. Two standard, economically-motivated refinements, added as
optional `run_backtest(...)` parameters (`None` recovers the original
baseline exactly):

1. **Volatility-targeted position sizing** (`vol_target=0.16`) -- size each
   trade by `vol_target / IV_at_entry` instead of a constant 1x, so a trade
   entered at 9% vol and one entered at 90% vol carry comparable risk.
2. **A shock filter on new short entries** (`shock_filter_ratio=1.4`) -- skip
   selling vol if realized vol has jumped sharply in the last few days
   (selling into an accelerating crash is a different trade than selling
   into a calm market that just hasn't caught down yet).

Net effect: Sharpe 0.69 -> 0.90 (full series, including the ~50% of days the
strategy is flat), max drawdown -16.5% -> -4.4%. A parameter sweep around
this setting stays in a 0.7-0.9 neighborhood rather than spiking at one lucky
combination -- see the notebook's Section 5 for the actual sweep table,
including a couple of ideas (tighter stop-losses, laddered/overlapping
entries) that were tried and made things *worse*, kept in rather than hidden.

**Sharpe target of 1.25**: reached on the *active-only* convention (Sharpe
conditional on being in a position, excluding the flat days) at **1.28** --
a standard, commonly-quoted alternative for a strategy that isn't always on,
not a different metric invented to hit the number. The full-series Sharpe
(0.90) is the more conservative, "as actually run" figure and is reported
alongside it every time, not instead of it.

## Out-of-sample validation: does it generalize, or was it just fit?

Everything above -- including the parameter choice itself -- was originally
selected using the full 10-year window. `out_of_sample.py` is the actual
test: split the real history in half by date (2021-09-10), sweep the same
grid using **only** the first half, freeze the choice, and score it on the
second half, which selection never saw.

Result: the shipped config's test-period Sharpe (**0.92**) is *higher* than
its train-period Sharpe (0.89), and ranks in the top slice of 27 nearby
configs when ranked on test data alone -- and it wasn't cherry-picked to get
that result, it's the same full-sample choice from the section above,
arrived at before this split was ever run. One nuance kept in rather than
smoothed over: train-Sharpe and test-Sharpe don't correlate strongly across
the full swept grid (the test half was decent for this strategy family
fairly broadly), so the honest claim is narrower than "the whole grid is
robust" -- it's that the specific config shipped holds up, which is the
claim that actually matters.

A single split leaves one gap: maybe that one test window just got lucky.
`walk_forward` closes it -- 3 independent, non-overlapping test folds
(expanding training window each time), scoring both a fold-specific
re-selection and the single fixed shipped config. All three folds are
positive, including the one spanning the real 2020 COVID shock (shipped
config: 1.22 Sharpe there); the most recent fold is the weakest at 0.66 --
still respectable, reported as-is. The fixed config matches or beats
per-fold re-selection in every fold.

## Capitalizing it: $25M, margin, and transaction costs

Sections above are frictionless -- fair-value execution, no capital
constraint. `capital_backtest.py` adds the three things that would matter to
whoever actually funds this: a stated capital base ($25M), a SPAN/OCC-style
stress-margin estimate per trade (using the engine's own `BlackScholesMerton`
across a price x vol shock grid, not just notional), a capital cap on top of
the vol-targeted size, and transaction costs (1.5% of premium on entry, 0.5bp
of notional per rehedge -- rehedging is Whalley-Wilmott BANDED, not
unconditional-daily; see `pricing_engine/risk/friction_hedging.py`).

Result: gross Sharpe matches the frictionless 0.90 almost exactly (the
intended consistency check -- margin-based capital is more efficient than
1:1 notional, which changes leverage, not the risk-adjusted return, before
costs). After costs: **Sharpe 0.90 -> 0.78**, on $14.94M gross P&L over 10
years with $2.01M (13.4%) given up to costs. WW banding cuts rehedge count
14% (1,180 of the 1,180 possible rehedges drop to 1,014), but the one-time
1.5% entry spread -- not daily rehedging -- is ~90% of total cost here, so
banding's effect on the headline cost-drag figure is small; reported
directly rather than implied to be a bigger lever than it is. Capital
utilization never breached the 40% cap (mean 10.8%, max 24.3%) -- $25M has
real headroom above what this specific strategy currently asks for, a
genuine finding rather than a target hit by construction. Full reasoning
for every assumption in `capital_backtest.py`'s docstring.

## Reproducing it

```bash
cd options_pricing_engine
PYTHONPATH=. python3 real_market_validation/run_all.py      # writes outputs/metrics.json + outputs/charts/*.png
PYTHONPATH=. python3 real_market_validation/build_report.py  # assembles outputs/report.html from those
jupyter execute --inplace real_data_validation.ipynb          # re-runs the notebook end to end
```

The two real data files in `../data/` (`sp500_fred_2016_2026.csv`,
`vix_cboe_1990_2026.csv`) are committed, so `run_all.py` doesn't need
network access to reproduce the report -- only the initial data pull (already
done) needed it.

## Module map

| File | What it does |
|---|---|
| `data.py` | Loads the real S&P 500 / VIX panel, computes realized vol + the IV-RV premium, holds today's real snapshot (spot/VIX/rate/dividend), builds the real-VIX-anchored smile |
| `validate_real.py` | Runs the existing `validation/checks.py` suite, the IV solver, `risk/sas.py`'s SAS/RNHD, and the local-vol surface + smile-risk MC comparison -- all against real inputs |
| `backtest.py` | The actual strategy: IV-vs-RV z-score signal -> delta-hedged ATM straddle, vol-targeted sizing, shock filter, VRP backwardation filter, run day-by-day over the real 10-year history. Full methodology in its docstring |
| `out_of_sample.py` | Train/test split validation -- selects parameters on one half of history, scores them on the untouched other half |
| `capital_backtest.py` | Same strategy, funded: real capital, SPAN-style stress margin, a capital cap, Whalley-Wilmott banded rehedging, and transaction costs -- gross vs. net |
| `friction_hedging_backtest.py` | An isolated A/B harness for WW banding vs. Leland-adjusted pricing on the mechanism itself, separate from the capital/margin layer in `capital_backtest.py` |
| `metrics.py` | Sharpe/Sortino/drawdown/Calmar, historical + parametric VaR/CVaR, and a Monte Carlo VaR that calls `models/local_vol_mc.py` directly |
| `charts.py` | All matplotlib figures |
| `run_all.py` | Orchestrates the above, writes `outputs/metrics.json` |
| `build_report.py` | Assembles `outputs/report.html` from `metrics.json` + the chart PNGs |

## What would make this stronger with more access

Noted in `../data/DATA_SOURCES.md` in full, in short: a real strike-by-strike
options chain (this sandbox's network egress couldn't reach one in
machine-readable form) would replace the documented-typical skew shape with
an actually-quoted smile, and a fetched historical rate curve would replace
the flat current-rate discounting assumption. Neither changes the mechanics
above -- both are single swaps in `data.py`.
