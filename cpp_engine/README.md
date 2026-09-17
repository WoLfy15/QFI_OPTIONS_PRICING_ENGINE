# cpp_engine

C++20 port of the Monte Carlo path pricer (`pricing_engine/models/local_vol_mc.py`),
with two additions the Python version doesn't have: OpenMP-parallel path
generation, and a Sobol-sequence + Brownian-bridge quasi-Monte Carlo (QMC)
pricer with meaningfully faster convergence than standard MC.

## Building

```bash
cd cpp_engine
mkdir -p build && cd build
cmake -DCMAKE_PREFIX_PATH=$(python3 -c "import pybind11; print(pybind11.get_cmake_dir())") ..
make -j$(nproc)
```

Needs: a C++20 compiler (built and tested against g++ 13), CMake >= 3.15,
Boost (`libboost-random-dev` -- used for a tested Sobol engine rather than a
hand-rolled direction-number table), and `pip install pybind11`. Produces
`qf_cpp_engine*.so` in `build/`, importable directly:

```python
import sys; sys.path.insert(0, "cpp_engine/build")
import qf_cpp_engine as cpp
result = cpp.price_european_mc(spot=100, strike=100, r=0.03, q=0.01, T=1.0,
                                 sigma=0.20, option_type=cpp.OptionType.Call,
                                 n_paths=1_000_000, n_steps=252)
print(result.price, result.std_error)
```

## What's validated, and how (`tests/test_cpp_engine.py`, plus standalone
checks during development)

- **Brownian bridge**, in isolation, before any QMC was layered on top:
  fed 2M paths of plain pseudo-random N(0,1) draws through
  `BrownianBridge::build_path` and checked the output reproduces
  Var(W(t))=t and Cov(W(s),W(t))=min(s,t) for several (s,t) pairs -- the
  full covariance structure of Brownian motion, not just marginals.
- **Standard MC vs. closed-form BSM**: within the reported confidence
  interval.
- **QMC vs. closed-form BSM**: `test_qmc_convergence_rate_beats_theoretical_mc_rate`
  fits log(error) against log(N) across 4 path counts and checks the
  slope is meaningfully steeper than -0.5 (standard MC's theoretical
  rate) -- empirically closer to -0.9 in practice, i.e. close to the
  "near O(N^-1)" claim, not just "smaller error at one specific N",
  which could happen even at the same underlying rate.
- **Put-call parity** on the MC engine, independent of both of the above.

## Honest benchmark note: single-core sandbox

The environment this was built in reports 1 available CPU core to the
Python process (`os.sched_getaffinity(0)` returns `{0}`, and setting
`OMP_NUM_THREADS` higher doesn't change wall-clock time), even though
`nproc` sometimes reports more -- a container/cgroup limit on what's
actually schedulable, not a code issue. What *was* measured here: **C++
(single-threaded) vs. the existing pure-Python engine, ~10x faster** for
the same path/step count. The OpenMP parallelization
(`#pragma omp parallel for` over paths, one independent RNG stream per
thread -- see `monte_carlo.cpp`) is real, compiles, and runs correctly;
its *additional* multi-core speedup on top of that 10x could not be
empirically measured in this sandbox and is not claimed as a specific
number here. On a normal multi-core machine, path generation is
embarrassingly parallel (each path is fully independent), so scaling
with core count should be close to linear up to memory-bandwidth
limits -- run `python3 benchmark.py` on real hardware to measure it
directly rather than trusting an estimate.

## Files

| File | What it does |
|---|---|
| `include/brownian_bridge.hpp`, `src/brownian_bridge.cpp` | Path decomposition via successive gap-bisection, independent of QMC |
| `include/monte_carlo.hpp`, `src/monte_carlo.cpp` | Standard MC (OpenMP) and QMC (Boost Sobol + the bridge above) |
| `src/bindings.cpp` | pybind11 module definition |
| `benchmark.py` | Speed + accuracy comparison: Python engine vs. C++ MC vs. C++ QMC |
