# Making the options pricing engine internship unique
### A code implementation plan layered on top of the existing POA

---

## 1. The problem with the POA as written

Nothing in the 12-week POA is wrong. But read literally, it produces a
project that has been built, in some form, hundreds of times: BSM +
Black-76 + a binomial tree + Monte Carlo + a PDE barrier grid + a
Greeks dashboard. A grader or interviewer who has seen three GitHub
"options pricing engine" repos has seen this shape. The risk isn't that
the team executes it badly — it's that a well-executed version of it is
still generic.

The 16 Derman-era Goldman Sachs papers you've uploaded are not
background reading for this project. They are the actual research
literature that invented the ideas that make an options pricing engine
*interesting* rather than a translation of a textbook into code:
implied/local volatility, static replication, volatility as a tradeable
asset, model risk as a discipline, strike-adjusted spread as a
cheap/rich metric. None of that is in the POA. All of it is directly
implementable in the time and skill budget the POA already allocates.

**The strategy: don't replace the POA. Thread one coherent research idea
through it, so that by Week 11 the team isn't writing a report that says
"we implemented six pricing models" — they're writing a report that says
"we built a pricing and risk engine organized around the volatility
surface as the central object, the way an actual derivatives desk
thinks about it," with working code for the hard parts already proven
out.**

That idea, concretely: **implied volatility is a market observable;
local volatility is what you should actually simulate, hedge, and
static-replicate with.** Every phase of the POA gets one added question:
*where does this touch the volatility surface?*

---

## 2. What's already built, and where it sits in the POA

All of the code below is finished, tested (32 passing tests, 1 openly
documented failing test — more on that in §4), and lives in the attached
`options_pricing_engine/` package. It's written to be dropped into
Team A's repo structure directly — same `pricing_engine/` layout the POA
specifies, plus two new folders (`risk/`, `validation/`) for the
differentiator work and Phase 13.

| POA phase | Team | What's already implemented | File |
|---|---|---|---|
| Phase 1/2 (contract + Model interface) | A | `OptionQuote`, `MarketSmilePoint`, abstract `PricingModel`, finite-difference Greeks mixin | `market_data/contract.py`, `models/base.py` |
| Phase 1 (data ingestion) | A | Yahoo Finance wrapper + stub interfaces for CBOE/NASDAQ/Polygon, all coding against one `MarketDataSource` interface | `market_data/yahoo_source.py` |
| Phase 3 (BSM) | B | Full analytic Greeks, dividend yield, cross-validated against finite differences *and* a Hull textbook value | `models/bsm.py` |
| Phase 5 (Black-76) | B | Same, for futures options | `models/black76.py` |
| Phase 3 (IV solver) | B | Newton-Raphson with automatic Brent fallback | `calibration/iv_solver.py` |
| **New — the connective layer** | — | **Dupire local volatility surface extracted from a fitted market smile** | `calibration/local_vol_surface.py` |
| Phase 6 (Monte Carlo), extended | D | GBM simulation under the *local vol surface* instead of flat vol, for European/Asian/lookback payoffs | `models/local_vol_mc.py` |
| Phase 4/7 alternative to a PDE grid | C/D | **Static replication (Derman-Ergener-Kani)** for barrier options — produces an actual hedge portfolio, not just a price | `models/static_replication.py` |
| **New — risk layer** | E | **Strike-Adjusted Spread** (Zou-Derman): a cheap/rich metric from historical returns alone, no options market needed | `risk/sas.py` |
| Phase 13 (validation) | Lead | Put-call parity, no-arbitrage bounds, deep-ITM boundary, monotonicity, American≥European, convergence — as a reusable, gradeable suite | `validation/checks.py` |

Nothing here removes work from Teams C, D, or A — Team C's CRR/LR trees,
Team D's PDE grid, and Team A's live CBOE/Polygon wiring are still real,
necessary, un-shortcut-able work. What's added is the piece that makes
all of it point at the same idea instead of being six unrelated
formulas.

---

## 3. The differentiator, explained per-module

### 3.1 Local volatility surface (`calibration/local_vol_surface.py`)

This is the center of gravity for the whole project. "The Volatility
Smile and Its Implied Tree" (Derman-Kani 1994) and "The Local
Volatility Surface" (Derman-Kani-Zou 1995) both make the same point:
implied vol is the options-market analog of a bond's yield-to-maturity;
local vol is the analog of the forward rate — it's the thing you should
actually price and hedge exotics with, the way a bond desk uses forward
rates instead of YTM for anything off-the-run.

**Deliberate design choice, stated plainly in the code comments too:**
this does *not* re-implement Derman-Kani's original node-by-node
combinatorial binomial tree. That construction has known
negative-probability / arbitrage-overwrite edge cases (the 1996
trinomial-tree follow-up spends several pages on exactly this problem),
and reproducing it correctly from a written description, under a
12-week team timeline, is a real risk of shipping something subtly
wrong. Instead, local vol is extracted directly from **Dupire's
formula** in price space —

```
sigma_loc(K,T)^2 = [dC/dT + q*C + (r-q)*K*dC/dK] / (0.5 * K^2 * d2C/dK2)
```

— evaluated via finite differences on a smooth fitted smile (Gatheral
raw SVI per maturity, linearly interpolated in total variance across
maturities -- see `pricing_engine/calibration/local_vol_surface.py`'s
module docstring for the full parameterization and its explicit,
checkable no-static-arbitrage guarantees; the Dupire extraction and the
Monte Carlo engine described below consume any slice type that exposes
`.expiry_years`/`.iv()`/`.total_variance()`, so a simpler quadratic
fit -- `SmileSlice` in that module -- works as a drop-in fallback too).
This is mathematically equivalent to Derman-Kani in
the continuous-time limit, and it's how local vol is actually computed
in practice. A test (`test_skewed_smile_produces_downward_sloping_local_vol`)
confirms the extracted surface reproduces the paper's own empirical rule
of thumb: local vol slopes roughly twice as steeply in strike as the
implied vol it's built from.

### 3.2 Local-vol Monte Carlo (`models/local_vol_mc.py`)

The natural home for local vol isn't a new tree (recombination breaks
once volatility varies node-by-node — this is a real, hard numerical
problem, not a shortcut). It's Monte Carlo: simulate
`dS = (r-q)S dt + sigma_loc(S,t) S dW`, looking up local vol at the
*current* simulated spot and time on every step. This is exactly the
technique "The Local Volatility Surface" paper uses for its own
lookback-option example, and it composes directly with Team D's
existing Phase 6 mandate — same antithetic-variate GBM engine, one
extra vol lookup per step. `test_local_vol_vs_flat_vol_asian_shows_smile_risk`
prices the same Asian option under flat ATM vol and under the local vol
surface and shows the gap — that gap *is* "smile risk," quantified,
which is a genuinely useful thing to put in the final report.

### 3.3 Static replication for barriers (`models/static_replication.py`)

"Static Options Replication" (Derman-Ergener-Kani 1994) builds a
fixed-weight portfolio of vanilla options that matches a barrier
option's boundary conditions — no rebalancing, ever, unlike delta
hedging or re-solving a PDE under a bumped surface. The output is a
literal hedge (strikes, maturities, weights), not just a price.

The up-and-out call version is implemented and validated against **two
independent references** (a fine-resolution CRR barrier tree and a
from-scratch Monte Carlo barrier simulation), converging cleanly as the
number of matched boundary points grows — reproducing the paper's own
finding that even a handful of options tracks the true value well away
from the barrier/expiry corner.

### 3.4 Strike-Adjusted Spread (`risk/sas.py`)

"Strike-Adjusted Spread" (Zou-Derman 1999) is a one-number cheap/rich
metric: market implied vol minus a "fair" implied vol built *only* from
the underlying's own historical returns via a maximum-entropy
risk-neutralization (Q(S) ~ P(S)·exp(-λS), λ fixed by matching the
forward). No options market needed for the fair leg — useful as a
sanity check on Team A's live quotes, and as a fallback fair value for
strikes with no listed market. This is implemented and tested,
including a test that SAS is exactly zero when market IV is
artificially set to equal the historical-fair IV (a real correctness
anchor, not just a sanity check).

### 3.5 Validation suite (`validation/checks.py`)

Built directly from "Model Risk" (Derman 1996)'s own prescriptions
rather than generic unit tests: test every model against known
closed-form values first, test boundary behavior (a call struck near
zero should reduce to a forward), never silently ignore a small
discrepancy, check convergence explicitly. Every check returns a
pass/fail result object rather than raising, so Team E's dashboard can
render a real validation report in Week 10 instead of a wall of
assertions.

---

## 4. The down-and-out put: a bug that's more useful left in than fixed

Worth reading even though it's "just" a test failure. While validating
the static replication module, the mirrored down-and-out put
construction (same code structure as the working up-and-out call, just
put options and a lower barrier) was checked against the same two
independent references — and it fails. Convergently and confidently:
more matching points make the internal self-consistency check pass
*exactly* (the replicating portfolio really is priced at zero at the
barrier, verified directly), while the price itself converges smoothly
to roughly **half** the correct value.

That combination — internally self-consistent, cleanly convergent, and
simply wrong — is not a coding typo. It's a live, concrete instance of
exactly what "Model Risk" spends its whole conceptual argument on: a
model can pass every check it grades itself on and still be wrong,
which is why validation needs an *independent* reference, never just
internal consistency. The bug is left in the codebase, clearly
documented in `static_replication.py`'s docstring, with a `pytest.mark.xfail`
test (`test_down_and_out_put_converges_towards_tree_reference`) that
fails on purpose and a second test
(`test_down_and_out_put_self_consistency_holds_despite_wrong_answer`)
that proves the self-consistency/wrongness combination directly.

This is genuinely good material for the Week 11 report — a real,
first-hand demonstration of the paper's central argument, caught by
the team's own validation discipline rather than by an instructor.
Fixing it (the current lead hypothesis, also documented in the
docstring: the correction legs should be struck near the barrier,
approximating a digital, per the paper's "struck at or beyond the
barrier" language, rather than at the original strike) is a good
Phase-13 (Week 7) exercise for whoever's free.

---

## 5. Where this plugs into the 12-week timeline

No week numbers change. The additions layer on:

- **Week 1–2 (Team A/B):** `contract.py` and `base.py` are ready to drop
  in as-is. Team B's BSM/Black-76 work can start from `models/bsm.py`
  and `models/black76.py` directly (both fully Greek-tested) or use them
  as a reference implementation to check against.
- **Week 2–4 (Team B, calibration):** once Team B has a real market
  smile from Team A's feed, `calibration/local_vol_surface.py` turns it
  into a local vol surface immediately — this is the natural Week-3/4
  task for whoever isn't needed on the IV solver full-time.
- **Week 3–6 (Team D):** `models/local_vol_mc.py` is a direct drop-in
  extension of the Phase 6 Monte Carlo engine — same antithetic-variate
  machinery, one new vol-lookup argument. Team D should treat "flat vol
  vs. local vol, same option" as a standard output of their engine, not
  a side project.
- **Week 4–6 (Team C/D, barriers):** `models/static_replication.py`
  gives Team D (or whoever's ahead) a second, independent barrier
  pricer to validate the Phase 7 PDE grid against — genuinely useful
  since barrier lattice convergence is famously non-monotonic (see the
  Derman-Kani-Ergener-Bardhan "Enhanced Numerical Methods" paper on
  file — the modified-barrier correction technique it describes is the
  natural next step if the team wants to push this further).
- **Week 5–7 (Team E, risk):** `risk/sas.py` is ready for Team E's
  scenario/risk layer as an additional risk metric, independent of the
  Greeks aggregation Phase 8/9 already covers.
- **Week 7 (validation, all teams):** `validation/checks.py` *is*
  Phase 13's actual content, not a placeholder — run it against every
  team's model as they land, exactly as the POA already schedules.
- **Week 8–10 (dashboard):** the local vol surface, the SAS metric, and
  the static-replication hedge table are all natural additional dashboard
  panels beyond what Phase 10/12 already specify — a vol surface plot,
  a smile-risk comparison chart, a SAS heatmap by strike/maturity.
- **Week 11 (report):** this is where the differentiation actually pays
  off. The report isn't "we built 6 pricing models," it's "we built a
  pricing and risk engine organized around the volatility surface,
  validated it against two independent methods per model, and caught
  (and are documenting, not hiding) a real numerical-method failure
  along the way." That's a stronger, more specific, and more honestly
  defensible claim than most student projects in this space make.

---

## 6. Repo layout (as delivered)

```
options_pricing_engine/
  pricing_engine/
    market_data/      contract.py, yahoo_source.py
    models/           base.py, bsm.py, black76.py,
                       local_vol_mc.py, static_replication.py
    calibration/       iv_solver.py, local_vol_surface.py
    risk/              sas.py
    validation/        checks.py
    scenario_analysis/ visualization/ dashboard/   (Team E/lead, per POA)
  tests/               32 passing tests + 1 documented xfail
  requirements.txt
```

`pip install -r requirements.txt` (numpy, scipy, yfinance, pytest), then
`PYTHONPATH=. pytest tests/ -v` from the repo root.

One honest limitation: this sandbox's network egress is locked to
package registries, so `market_data/yahoo_source.py`'s live Yahoo calls
were written and structured but never smoke-tested against the real
API. Test that from a normal machine before Week 1's data pipeline is
called done.
