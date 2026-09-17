# options_pricing_engine

Multi-team options pricing engine (internship POA) with a local-volatility
research layer threaded through it. See `PLAN.md` for the full strategy
and paper-to-code mapping. **See `real_data_validation.ipynb` for the full
real-market validation, backtest, and MFE-level model extensions covered
below** -- already executed, so it opens with every chart and table filled
in.

## Setup

```bash
pip install -r requirements.txt
PYTHONPATH=. pytest tests/ -v
```

Expected: 79 passed, 4 skipped, 1 xfailed (documented known issue, see
`pricing_engine/models/static_replication.py`). The 4 skipped are the C++ engine's
tests (`tests/test_cpp_engine.py`), skipped automatically if
`cpp_engine/build/` hasn't been built yet -- see `cpp_engine/README.md`.

## MFE-level extensions

Six substantial additions beyond the original internship POA, each
independently cross-validated (not just implemented) -- see
`real_data_validation.ipynb` Section 10 for all six applied to real
data, or the module docstrings below for the full mathematical writeup:

| Extension | Where | Validated by |
|---|---|---|
| Heston (1993) stochastic volatility -- characteristic function, Carr-Madan FFT + quadrature pricing, an independent SDE Monte Carlo simulator, and a Levenberg-Marquardt calibration pipeline | `pricing_engine/models/heston.py`, `pricing_engine/calibration/heston_calibration.py` | `tests/test_heston.py` -- xi->0 BSM limit, put-call parity, FFT vs. quadrature vs. independent MC agreement, synthetic-smile parameter recovery |
| Crank-Nicolson / PSOR finite-difference PDE solver, European and American, with Rannacher damping and a Thomas-algorithm tridiagonal solve | `pricing_engine/models/pde_solver.py` | `tests/test_pde_solver.py` -- confirmed O(h^2) convergence to closed-form BSM, American >= European >= intrinsic, American call = European call when q=0 |
| Leland (1985) transaction-cost-adjusted volatility and Whalley-Wilmott (1997) asymptotic no-trade hedging bands -- the default rehedging discipline in the capitalized backtest | `pricing_engine/risk/friction_hedging.py`, `real_market_validation/capital_backtest.py`, `real_market_validation/friction_hedging_backtest.py` (an isolated A/B harness on the mechanism itself) | `tests/test_friction_hedging.py` and `tests/test_capital_backtest.py` -- k->0 limit, cube-root cost scaling, unconditional-daily rehedging recovered exactly with banding off; applied result documented in `capital_backtest.py`'s own docstring: banding cuts rehedge count 14%, though total cost drag only falls from 13.44% to 13.42% since one-time entry spread, not daily rehedging, is ~90% of this backtest's transaction cost |
| C++20 Monte Carlo core (OpenMP-parallel standard MC + Sobol/Brownian-bridge QMC), bound into Python via pybind11 | `cpp_engine/` | `tests/test_cpp_engine.py` plus an isolated Brownian-motion covariance check on the bridge construction before QMC was layered on top -- see `cpp_engine/README.md` |
| Gatheral raw-SVI arbitrage-free volatility surface (quasi-explicit two-stage fit) -- the default smile parameterization in the real-data validation pipeline, with explicit butterfly (Gatheral-Jacquier g(k)>=0) and calendar (total variance non-decreasing in T) arbitrage checks | `pricing_engine/calibration/local_vol_surface.py` (`SVISlice`, `SVISlice.butterfly_arbitrage_check`, `LocalVolatilitySurface.calendar_arbitrage_check`) | `tests/test_svi_surface.py` -- ground-truth parameter recovery, a 220-combination stress test across maturities/skews/seeds, both checks proven to correctly PASS a valid surface and FAIL a deliberately-broken one |
| Volatility-risk-premium (VRP) backwardation filter on new short-vol entries (blocks selling volatility when VIX/21-day-realized-vol is at or below 1, or compressing fast relative to its own trailing-year history) | `real_market_validation/backtest.py` | `tests/test_backtest.py` -- proven to correctly bind on a synthetic panel engineered so the condition occurs, and scoped correctly to short entries only; on the real 10-year sample this filter has zero effect, a structural property of how the entry signal is built rather than a bug (see that module's own docstring) |

## Quick tour

```python
from pricing_engine.market_data.contract import OptionQuote, OptionType
from pricing_engine.models.bsm import BlackScholesMerton

bsm = BlackScholesMerton()
q = OptionQuote("SPY", spot=580, strike=590, expiry_years=0.25,
                option_type=OptionType.CALL, risk_free_rate=0.045, dividend_yield=0.013)
print(bsm.greeks(q, sigma=0.16))
```

```python
from pricing_engine.market_data.contract import MarketSmilePoint
from pricing_engine.calibration.local_vol_surface import SmileSlice, LocalVolatilitySurface

# per-maturity smile points -> fitted slice -> local vol surface
# SmileSlice (a quadratic-in-log-moneyness fit) is the simplest way to
# get a slice with as few as 3 strikes, shown here for a minimal example.
# real_market_validation/validate_real.py uses SVISlice (Gatheral raw
# SVI, needs >=5 strikes) instead, since it admits an explicit,
# checkable no-static-arbitrage condition SmileSlice does not -- see
# local_vol_surface.py's module docstring.
slice_1m = SmileSlice.fit(forward=581.0, expiry_years=0.083, points=[
    MarketSmilePoint(strike=560, expiry_years=0.083, implied_vol=0.19),
    MarketSmilePoint(strike=580, expiry_years=0.083, implied_vol=0.16),
    MarketSmilePoint(strike=600, expiry_years=0.083, implied_vol=0.145),
])
# ... build a second slice at a later maturity, then:
# surface = LocalVolatilitySurface(spot=581, r=0.045, q=0.013, slices=[slice_1m, slice_2m])
# surface.local_vol(strike=590, t=0.1)
```

See `tests/` for a full worked example of every module, including the
smile-risk demo (`test_smile_risk_demo.py`) that prices the same option
under flat vol vs. the calibrated local vol surface.
