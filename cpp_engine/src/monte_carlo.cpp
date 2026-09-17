// cpp_engine/src/monte_carlo.cpp
#include "monte_carlo.hpp"
#include "brownian_bridge.hpp"

#include <boost/random/sobol.hpp>
#include <boost/random/uniform_01.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <random>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace qfengine {

namespace {

inline double payoff(double S_T, double K, OptionType type) {
    return type == OptionType::Call ? std::max(S_T - K, 0.0) : std::max(K - S_T, 0.0);
}

// Acklam's rational approximation to the inverse standard normal CDF --
// double-precision accurate to ~1e-9, the standard choice for mapping
// Sobol's U(0,1) points to normal draws (Boost has no built-in inverse-
// normal, and a full erf-inversion is overkill for this accuracy level).
inline double inverse_normal_cdf(double p) {
    static const double a[] = {-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
                                1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00};
    static const double b[] = {-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
                                6.680131188771972e+01, -1.328068155288572e+01};
    static const double c[] = {-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
                                -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00};
    static const double d[] = {7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
                                3.754408661907416e+00};
    const double p_low = 0.02425, p_high = 1.0 - p_low;
    double q, r;
    if (p < p_low) {
        q = std::sqrt(-2.0 * std::log(p));
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
               ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0);
    } else if (p <= p_high) {
        q = p - 0.5;
        r = q * q;
        return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q /
               (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0);
    } else {
        q = std::sqrt(-2.0 * std::log(1.0 - p));
        return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
               ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0);
    }
}

}  // namespace

MCResult price_european_mc(
    double spot, double strike, double r, double q, double T, double sigma,
    OptionType type, long n_paths, int n_steps, bool antithetic, uint64_t seed
) {
    auto t_start = std::chrono::steady_clock::now();
    double dt = T / n_steps;
    double drift = (r - q - 0.5 * sigma * sigma) * dt;
    double vol_step = sigma * std::sqrt(dt);

    long n_sim = antithetic ? n_paths / 2 : n_paths;
    std::vector<double> payoffs(n_sim * (antithetic ? 2 : 1));

#pragma omp parallel
    {
        uint64_t thread_seed = seed;
#ifdef _OPENMP
        thread_seed += 1000003ULL * static_cast<uint64_t>(omp_get_thread_num());
#endif
        std::mt19937_64 rng(thread_seed);
        std::normal_distribution<double> normal(0.0, 1.0);

#pragma omp for
        for (long p = 0; p < n_sim; ++p) {
            double log_s = std::log(spot);
            double log_s_anti = log_s;
            for (int step = 0; step < n_steps; ++step) {
                double z = normal(rng);
                log_s += drift + vol_step * z;
                if (antithetic) log_s_anti += drift - vol_step * z;
            }
            payoffs[p] = payoff(std::exp(log_s), strike, type);
            if (antithetic) payoffs[n_sim + p] = payoff(std::exp(log_s_anti), strike, type);
        }
    }

    double disc = std::exp(-r * T);
    double mean = 0.0;
    for (double x : payoffs) mean += x;
    mean /= payoffs.size();
    double var = 0.0;
    for (double x : payoffs) var += (x - mean) * (x - mean);
    var /= (payoffs.size() - 1);

    double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    return MCResult{disc * mean, disc * std::sqrt(var / payoffs.size()), elapsed};
}

MCResult price_european_qmc(
    double spot, double strike, double r, double q, double T, double sigma,
    OptionType type, long n_paths, int n_steps
) {
    auto t_start = std::chrono::steady_clock::now();
    double dt = T / n_steps;
    double drift = (r - q - 0.5 * sigma * sigma) * dt;

    std::vector<double> times(n_steps);
    for (int i = 0; i < n_steps; ++i) times[i] = (i + 1) * dt;
    BrownianBridge bridge(times);

    boost::random::sobol sobol_engine(static_cast<std::size_t>(n_steps));
    boost::random::uniform_01<boost::random::sobol&> sobol_uniform(sobol_engine);

    std::vector<double> payoffs(n_paths);
    std::vector<double> u(n_steps), z(n_steps);
    for (long p = 0; p < n_paths; ++p) {
        for (int d = 0; d < n_steps; ++d) {
            u[d] = sobol_uniform();
            u[d] = std::min(std::max(u[d], 1e-10), 1.0 - 1e-10);  // keep inverse-CDF finite
            z[d] = inverse_normal_cdf(u[d]);
        }
        std::vector<double> w = bridge.build_path(z);
        double log_s = std::log(spot) + drift / dt * times[n_steps - 1] + sigma * w[n_steps - 1];
        // (drift accumulates linearly with time, so drift*n_steps == drift/dt*T; written this way to
        //  reuse `drift` -- the per-step drift constant -- without re-deriving a separate total-drift term)
        payoffs[p] = payoff(std::exp(log_s), strike, type);
    }

    double disc = std::exp(-r * T);
    double mean = 0.0;
    for (double x : payoffs) mean += x;
    mean /= payoffs.size();
    double var = 0.0;
    for (double x : payoffs) var += (x - mean) * (x - mean);
    var /= (payoffs.size() - 1);

    double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    // std_error here is the naive MC-style estimate -- QMC's TRUE error
    // does not follow this formula (that is the whole point of QMC), it is
    // reported only as a rough, conservative reference point; benchmark.py
    // measures QMC's actual convergence rate empirically instead.
    return MCResult{disc * mean, disc * std::sqrt(var / payoffs.size()), elapsed};
}

}  // namespace qfengine
