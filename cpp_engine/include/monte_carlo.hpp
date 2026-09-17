// cpp_engine/include/monte_carlo.hpp
//
// C++ port of the pricing engine's Monte Carlo path (models/local_vol_mc.py
// in the Python package), built for two things the Python version can't do:
//
//   1. Speed via OpenMP: path generation is embarrassingly parallel (each
//      path is independent), parallelized here with a per-thread RNG stream
//      so results don't depend on thread count or scheduling -- see
//      test_monte_carlo.py's determinism check.
//   2. Quasi-Monte Carlo: standard Monte Carlo error shrinks as O(N^-1/2);
//      a low-discrepancy (Sobol) sequence, combined with a Brownian bridge
//      construction that concentrates a path's large-scale structure into
//      the first few (highest-quality) Sobol dimensions, can approach
//      O(N^-1) for smooth payoffs -- benchmarked directly against standard
//      MC in benchmark.py, not just asserted.
//
// Boost.Random's sobol engine is used for the QMC point set rather than a
// hand-rolled direction-number table -- a well-tested library
// implementation, not a reimplementation of something easy to get subtly
// wrong (this project has already found and fixed one such bug in the
// Heston FFT's Simpson-rule weights; the lesson taken from that is to
// reach for a tested library where one exists, not to save on precisely
// this kind of code).
#pragma once

#include <vector>
#include <cstdint>

namespace qfengine {

struct MCResult {
    double price;
    double std_error;
    double elapsed_seconds;
};

enum class OptionType { Call, Put };

// Standard Monte Carlo, OpenMP-parallel over paths. GBM (constant vol) --
// the same dynamics as the Python engine's flat_vol_func path.
MCResult price_european_mc(
    double spot, double strike, double r, double q, double T, double sigma,
    OptionType type, long n_paths, int n_steps, bool antithetic, uint64_t seed
);

// Quasi-Monte Carlo: Sobol sequence in n_steps dimensions, each dimension
// mapped through the inverse standard normal CDF, then assembled into a
// price path via a Brownian bridge (see brownian_bridge.hpp) rather than
// a naive dimension-to-timestep assignment.
MCResult price_european_qmc(
    double spot, double strike, double r, double q, double T, double sigma,
    OptionType type, long n_paths, int n_steps
);

}  // namespace qfengine
