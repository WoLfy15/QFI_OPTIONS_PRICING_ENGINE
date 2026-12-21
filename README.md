# Quantitative Derivatives Pricing & Risk Engine

**A research-oriented computational finance library for option valuation, volatility-surface construction, numerical methods, transaction-cost-aware hedging, and empirical strategy validation.**

\<p align="left">   \<img src="[https://img.shields.io/badge/Python-Quantitative%20Research-3776AB?logo=python&logoColor=white](https://img.shields.io/badge/Python-Quantitative%20Research-3776AB?logo=python\&logoColor=white)" alt="Python" />   \<img src="[https://img.shields.io/badge/C%2B%2B-20-00599C?logo=cplusplus&logoColor=white](https://img.shields.io/badge/C%2B%2B-20-00599C?logo=cplusplus\&logoColor=white)" alt="C++20" />   \<img src="[https://img.shields.io/badge/Methods-Stochastic%20Models%20%7C%20PDEs%20%7C%20Monte%20Carlo-6A5ACD](https://img.shields.io/badge/Methods-Stochastic%20Models%20%7C%20PDEs%20%7C%20Monte%20Carlo-6A5ACD)" alt="Methods" />   \<img src="[https://img.shields.io/badge/License-MIT-green.svg](https://img.shields.io/badge/License-MIT-green.svg)" alt="MIT License" /> \</p>

**Repository:** [github.com/WoLfy15/OPTIONS_PRICING_ENGINE](https://github.com/WoLfy15/OPTIONS_PRICING_ENGINE)
**Author:** Jenil Paghdar
**Research areas:** Derivatives pricing · Stochastic volatility · Volatility surfaces · Numerical methods · Model validation · Quantitative risk

---

## Overview

This project develops a modular options-pricing and quantitative-risk engine around a central research question:

> **How can market-implied volatility information be converted into internally consistent pricing, simulation, hedging, and risk measurements, and how robust are the resulting models when tested beyond their calibration data?**

The library brings together classical derivatives models, volatility-surface calibration, numerical pricing methods, transaction-cost-aware hedging, and a real-market validation pipeline. The goal is not simply to implement several textbook formulas. It is to make different modelling approaches comparable, test their numerical behaviour, expose their assumptions, and assess how modelling choices affect downstream risk and strategy results.

The project includes:

- Analytical pricing for equity and futures options.
- Stochastic-volatility and local-volatility models.
- Implied-volatility calibration and arbitrage diagnostics.
- Finite-difference pricing for European and American options.
- Monte Carlo and quasi-Monte Carlo simulation in Python and C++20.
- Static replication and transaction-cost-aware hedging methods.
- Reproducible empirical studies using historical S&P 500 and Cboe VIX observations.
- Chronological out-of-sample, walk-forward, and capital-constrained strategy evaluation.

## Research contributions

The repository extends a conventional options-pricing implementation with six connected research and engineering components.

| Component                  | Method                                               | Implementation                                                                                          | Validation focus                                                                     |
| -------------------------- | ---------------------------------------------------- | ------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------ |
| Stochastic volatility      | Heston model                                         | Characteristic function, Carr–Madan FFT and quadrature, independent Monte Carlo simulation, calibration | BSM limiting case, put–call parity, independent-pricer agreement, parameter recovery |
| Local volatility           | Dupire equation and Gatheral raw SVI                 | Smile fitting, local-volatility extraction, maturity interpolation                                      | Butterfly and calendar-arbitrage diagnostics; stress tests across fitted surfaces    |
| Numerical PDE              | Crank–Nicolson, Rannacher damping and PSOR           | European and American option solver; Thomas tridiagonal solver                                          | Convergence, exercise bounds and known limiting cases                                |
| Static replication         | Derman–Ergener–Kani framework                        | Replicating portfolios for barrier-style payoffs                                                        | Pricing and replication consistency checks; documented known limitation              |
| Hedging under frictions    | Leland adjustment and Whalley–Wilmott no-trade bands | Transaction-cost-aware hedge rules                                                                      | Limiting behaviour, cost scaling and isolated A/B experiments                        |
| Computational acceleration | C++20, OpenMP, Sobol sequences and Brownian bridge   | Python interface through pybind11                                                                       | Agreement with analytical benchmarks and convergence-rate comparison                 |

The extensions are designed to interact. For example, the calibrated volatility surface feeds local-volatility simulation; the same pricing library is reused by the risk and validation modules; and the hedging model is carried into the capital-constrained backtest.

## Architecture

```mermaid
flowchart TD
    A[Market data and option contracts] --> B[Pricing and calibration layer]
    B --> C[Volatility surface]
    B --> D[Analytical and stochastic models]
    C --> E[Local-volatility extraction]
    D --> F[Pricing and Greeks]
    E --> G[Local-volatility Monte Carlo]
    F --> H[Risk and hedging layer]
    G --> H
    H --> I[Empirical strategy validation]
    I --> J[Out-of-sample and capital-constrained reports]
    K[Validation suite] -. checks .-> B
    K -. checks .-> C
    K -. checks .-> D
    K -. checks .-> E
    K -. checks .-> G
```

### Repository structure

```text
OPTIONS_PRICING_ENGINE/
├── pricing_engine/
│   ├── market_data/       # Option contracts, market-smile inputs, data adapters
│   ├── models/            # BSM, Black-76, Heston, local-vol MC, PDE, static replication
│   ├── calibration/       # Implied-volatility solver, Heston calibration, SVI/local vol
│   ├── risk/              # Strike-adjusted spread and transaction-cost-aware hedging
│   ├── validation/        # No-arbitrage, boundary, parity and convergence checks
│   ├── scenario_analysis/ # Scenario-oriented analysis
│   └── visualization/     # Visualization utilities
├── cpp_engine/            # C++20 Monte Carlo and Sobol/Brownian-bridge QMC engine
├── real_market_validation/
│   ├── data.py            # Historical market panel and validation inputs
│   ├── validate_real.py   # Real-market pricing and surface checks
│   ├── backtest.py        # Historical volatility-risk-premium strategy study
│   ├── out_of_sample.py   # Train/test and walk-forward evaluation
│   ├── capital_backtest.py# Capital, margin and transaction-cost accounting
│   ├── metrics.py         # Performance and tail-risk measures
│   └── run_all.py         # Reproducible study runner
├── data/                  # Bundled historical S&P 500 and VIX observations
├── tests/                 # Unit, numerical, calibration and strategy tests
├── PLAN.md                # Design rationale and paper-to-code mapping
└── real_data_validation.ipynb  # End-to-end research notebook
```

---

## Quantitative methods

### 1. Analytical option pricing

The engine implements:

- **Black–Scholes–Merton (BSM):** European equity-option prices and analytical Greeks, including dividend yield.
- **Black–76:** options on forwards and futures.
- **Implied-volatility inversion:** Newton–Raphson with a Brent-method fallback when the Newton iteration is unsuitable.

The common `OptionQuote` and pricing-model interfaces allow models to be evaluated using a consistent contract representation rather than separate ad hoc inputs.

### 2. Heston stochastic-volatility model

The Heston model represents variance as a stochastic state variable:

[
\begin{aligned}
dS_t &= (r-q)S_t,dt + \sqrt{v_t}S_t,dW_t^S,\\
dv_t &= \kappa(\theta-v_t),dt + \xi\sqrt{v_t},dW_t^v,\\
d\langle W^S,W^v\rangle_t &= \rho,dt.
\end{aligned}
]

Two independent pricing routes are implemented:

1. A characteristic-function approach using the numerically stable Little Heston Trap representation, with Carr–Madan Fourier pricing by quadrature and FFT.
2. An independently implemented full-truncation Euler Monte Carlo simulator for the Heston stochastic differential equations.

The calibration pipeline uses a Levenberg–Marquardt procedure to fit model parameters to an option-smile input. Independent pricing routes provide a useful cross-check: agreement between FFT, quadrature and simulation is stronger evidence than testing a single implementation against itself.

### 3. Implied-volatility surface and Dupire local volatility

The calibration layer supports two smile representations:

- `SmileSlice`: a quadratic fit in log-moneyness, retained as a lightweight reference and fallback.
- `SVISlice`: Gatheral's raw Stochastic-Volatility-Inspired parameterization of total variance.

For the SVI representation, the project implements diagnostics for butterfly arbitrage and calendar consistency. The fitted surface is then used to extract local volatility through the Dupire relation:

[
\sigma\_{\mathrm{loc}}^2(K,T)=
\frac{\partial_T C + qC +(r-q)K\partial_K C}
{\tfrac{1}{2}K^2\partial\_{KK}C}.
]

The resulting local-volatility function is used by the Monte Carlo engine to simulate paths under a state- and time-dependent volatility input rather than a single constant volatility assumption.

### 4. Finite-difference PDE solver

The PDE solver works in log-spot coordinates and supports European and American exercise. Its numerical scheme combines:

- Crank–Nicolson time stepping.
- Initial Rannacher damping to reduce oscillations near the payoff kink.
- A Thomas algorithm for the tridiagonal linear system.
- Projected Successive Over-Relaxation (PSOR) for the American early-exercise constraint.

The tests examine convergence against closed-form BSM values and structural inequalities, including the relationship between American value, European value and intrinsic value.

### 5. Static replication and transaction-cost-aware hedging

The risk layer includes:

- Derman–Ergener–Kani-style static replication for barrier-option payoffs.
- The Zou–Derman Strike-Adjusted Spread (SAS), a historical-return-based diagnostic for assessing option richness or cheapness.
- Leland's transaction-cost-adjusted volatility framework.
- Whalley–Wilmott asymptotic no-trade bands, which avoid automatically re-hedging every small delta movement when trading is costly.

The hedging implementation is evaluated both in unit tests and in a separate A/B harness. The empirical study records an important distinction: reducing hedge frequency does not necessarily remove the dominant source of total trading costs when entry spreads account for most of the cost burden.

### 6. C++20 Monte Carlo and quasi-Monte Carlo

The optional C++ extension provides:

- Standard Monte Carlo path generation with OpenMP parallelization.
- Sobol low-discrepancy sequences.
- Brownian-bridge construction for quasi-Monte Carlo path generation.
- Python bindings through pybind11.

The C++ implementation is checked against closed-form BSM values and put–call parity. The QMC tests estimate the error-convergence slope across multiple path counts rather than relying on a single speed or accuracy comparison.

---

## Empirical validation on historical market data

The repository includes a separate validation study using bundled historical market observations. The data files and their provenance are documented in [`data/DATA_SOURCES.md`](data/DATA_SOURCES.md).

| Series                      | Source                                                                 | Coverage recorded in the repository | Use                                                              |
| --------------------------- | ---------------------------------------------------------------------- | ----------------------------------- | ---------------------------------------------------------------- |
| S&P 500 daily close         | [FRED series SP500](https://fred.stlouisfed.org/series/SP500)          | 2016-02-12 to 2026-02-11            | Underlying price history and realized-volatility estimates       |
| Cboe VIX daily observations | [FRED series VIXCLS](https://fred.stlouisfed.org/series/VIXCLS) / Cboe | 1990-01-02 to 2026-08-17            | Market-observed, approximately 30-day index-volatility reference |

The analysis computes realized volatility, compares it with the VIX-based implied-volatility reference, and evaluates a volatility-risk-premium signal over the historical sample.

### Strategy evaluation: reported results

The validation study documents the following results for its specified signal and parameterization:

| Evaluation                                       |                      Reported result | Interpretation                                                           |
| ------------------------------------------------ | -----------------------------------: | ------------------------------------------------------------------------ |
| Initial frictionless configuration               | Sharpe 0.69; maximum drawdown −16.5% | Baseline configuration                                                   |
| Volatility-targeted sizing plus shock filter     |  Sharpe 0.90; maximum drawdown −4.4% | Improved full-series historical simulation                               |
| Chronological train period                       |                          Sharpe 0.89 | Parameter-selection period in the documented split                       |
| Untouched test period                            |                          Sharpe 0.92 | Held-out period using the frozen configuration                           |
| Capital-constrained version, after modeled costs |                          Sharpe 0.78 | Includes the documented capital, margin and transaction-cost assumptions |

The study also reports three non-overlapping walk-forward test folds with positive Sharpe ratios; the weakest reported fold is 0.66. Full details, intermediate experiments and less successful variants are retained in the research documentation rather than omitted from the project narrative.

**How to interpret these numbers:** these are historical simulation results, not evidence of a live trading record or a guaranteed future edge. The headline full-series Sharpe is reported alongside train/test and cost-adjusted results to avoid presenting the most favourable convention in isolation.

### Capital, margin and execution-cost analysis

The capitalized backtest adds a stated $25 million capital base, a stress-based margin estimate, a capital-use constraint, and explicit transaction-cost assumptions. The documented configuration applies:

- 1.5% of option premium as an entry-cost assumption.
- 0.5 basis points of notional per re-hedge.
- Whalley–Wilmott banded re-hedging rather than unconditional daily re-hedging.
- A 40% capital-utilization ceiling.

In the reported run, the gross Sharpe of 0.90 falls to 0.78 after modeled costs. Average capital utilization is reported as 10.8%, with a maximum of 24.3%. These results illustrate why transaction costs and capital constraints need to be evaluated as part of the strategy rather than added as an afterthought.

### Risk and performance statistics

The reporting layer calculates:

- Annualized return and volatility.
- Sharpe, active-day Sharpe, Sortino and Calmar ratios.
- Maximum drawdown and hit rate.
- Historical and parametric Value at Risk (VaR).
- Historical Conditional Value at Risk (CVaR).
- Skewness and kurtosis.

A Monte Carlo VaR path uses the project's local-volatility simulation engine, keeping the risk calculation connected to the pricing model being evaluated.

---

## Model validation and testing

The validation philosophy is to test mathematical properties and limiting cases, not only whether functions execute without errors.

Examples include:

- Put–call parity and no-arbitrage bounds.
- Deep-in-the-money boundary behaviour.
- Monotonicity of option prices with respect to strike.
- American-option value relative to European value and intrinsic value.
- Heston's zero-vol-of-vol limit relative to BSM.
- Agreement between Heston FFT, quadrature and independent Monte Carlo implementations.
- PDE convergence under grid refinement.
- SVI parameter recovery and deliberate butterfly/calendar-arbitrage violations.
- Friction-hedging limiting behaviour and transaction-cost scaling.
- Monte Carlo and QMC comparisons against analytical benchmarks.

The repository currently documents a test run of **79 passed, 4 skipped and 1 expected failure**. The skipped tests are associated with the optional C++ extension when it has not been built; the expected failure is a documented known issue in static replication. Re-run the commands below to confirm the status for your current environment and commit.

---

## Reproducibility

### 1. Clone and install the Python dependencies

```bash
git clone https://github.com/WoLfy15/OPTIONS_PRICING_ENGINE.git
cd OPTIONS_PRICING_ENGINE

python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Run the test suite

```bash
PYTHONPATH=. pytest tests/ -v
```

### 3. Run the real-market validation study

```bash
PYTHONPATH=. python real_market_validation/run_all.py
PYTHONPATH=. python real_market_validation/build_report.py
```

The repository includes the historical data files used by the study, so the principal validation run can be reproduced without downloading the historical series again. See [`data/DATA_SOURCES.md`](data/DATA_SOURCES.md) for source details, date ranges and documented approximations.

### 4. Open the research notebook

Open [`real_data_validation.ipynb`](real_data_validation.ipynb) in Jupyter or VS Code. It brings together the real-market validation, model extensions, backtest iterations and capitalized results.

### 5. Optional: build the C++ extension

The C++ extension requires a C++20 compiler, CMake 3.15+, Boost.Random and pybind11. A tested build path is documented in [`cpp_engine/README.md`](cpp_engine/README.md).

```bash
pip install pybind11
cd cpp_engine
mkdir -p build
cd build
cmake -DCMAKE_PREFIX_PATH="$(python -c 'import pybind11; print(pybind11.get_cmake_dir())')" ..
cmake --build . --config Release
```

For the detailed benchmark and validation procedure, see [`cpp_engine/README.md`](cpp_engine/README.md) and run `python benchmark.py` from the `cpp_engine` directory after building the extension.

---

## Data assumptions and limitations

A credible quantitative project should make the boundary between observed data, model outputs and simplifying assumptions explicit. This repository therefore records the following limitations.

1. **No bundled historical strike-by-strike option order book.** The historical strategy study uses real S&P 500 closes and real VIX observations, but option quotes are reconstructed with BSM from the underlying and volatility reference. A documented, stylized equity-index skew and a simplified spread model are used. The resulting options P&L is a model-based reconstruction, not realized historical option fills.
2. **VIX is not a full implied-volatility surface.** The bundled VIX series provides a market-observed index-volatility reference around a 30-day horizon. It does not supply historical per-strike skew or a full tenor structure. The illustrative surface used for local-volatility demonstrations is explicitly anchored to the observed ATM reference but uses a documented stylized wing shape and maturity adjustment.
3. **Flat historical discount rate.** The historical backtest uses a fixed 3.79% risk-free-rate assumption rather than a daily historical yield curve. This is a simplification in discounting and sensitivity calculations.
4. **Historical index proxy scope.** VIX is appropriate as an index-volatility reference for the S&P 500 study; it should not be treated as a substitute for single-stock implied volatility, particularly around company-specific events.
5. **Backtest results are assumption-dependent.** Modeled spreads, execution costs, margin approximations and reconstructed option prices affect the resulting performance statistics. The reported Sharpe ratios should be interpreted as research diagnostics for the specified simulation, not as audited live performance.
6. **Static replication has a documented known issue.** The relevant expected-failure test and module documentation should be reviewed before using that component in further work.

The data provenance document distinguishes observed series from approximations at the point where the data enters the validation pipeline. This distinction is intentional and should be preserved when extending the project.

---

## Research extensions

Several natural next research directions follow from the current implementation:

- Replace the reconstructed historical option surface with a licensed historical options dataset containing synchronized bid/ask quotes by strike and expiry.
- Replace the fixed historical discount-rate assumption with a dated zero curve.
- Test local-volatility and Heston calibration stability across multiple market regimes and genuinely observed volatility surfaces.
- Extend the model-risk study to compare calibration error, hedging error and risk-measure sensitivity under competing dynamics.
- Investigate the effect of jumps, stochastic rates and more realistic volatility-surface dynamics on hedging and tail risk.
- Benchmark the C++ implementation on multi-core hardware and publish hardware, compiler, path-count and error details with the results.

These are research directions, not claims about functionality already completed.

## Selected literature

The implementation is informed by the following foundational work. The associated module documentation describes how each method is translated into code and tested.

- Black, F. and Scholes, M. (1973). *The Pricing of Options and Corporate Liabilities*. Journal of Political Economy.
- Merton, R. C. (1973). *Theory of Rational Option Pricing*. Bell Journal of Economics and Management Science.
- Heston, S. L. (1993). *A Closed-Form Solution for Options with Stochastic Volatility with Applications to Bond and Currency Options*. Review of Financial Studies.
- Dupire, B. (1994). *Pricing with a Smile*. Risk.
- Derman, E. and Kani, I. (1994). *The Volatility Smile and Its Implied Tree*. Risk.
- Gatheral, J. and Jacquier, A. (2014). *Arbitrage-free SVI volatility surfaces*. Quantitative Finance.
- Leland, H. E. (1985). *Option Pricing and Replication with Transactions Costs*. Journal of Finance.
- Whalley, A. E. and Wilmott, P. (1997). *An Asymptotic Analysis of an Optimal Hedging Model for Option Pricing with Transaction Costs*. Mathematical Finance.
- Zou, J. and Derman, E. (1999). *Strike-Adjusted Spreads*. Goldman Sachs quantitative research.

## License

This project is distributed under the [MIT License](LICENSE).

## Author

**Jenil Paghdar**
B.Tech (Computer Science) + MBA, Nirma University
Interests: Quantitative Finance, Derivatives Research, Stochastic Modelling and Computational Methods
[GitHub](https://github.com/WoLfy15) · [LinkedIn](https://linkedin.com/in/jenil-paghdar-ab6b12321)

---

*This repository is an academic and research-engineering project. It is not investment advice, and its historical simulations are not a representation or guarantee of future trading performance.*
