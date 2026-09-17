// cpp_engine/include/brownian_bridge.hpp
//
// Decomposes a standard Brownian motion path W(t_1),...,W(t_n) (0 < t_1 <
// ... < t_n) into a sequence of conditionally-independent Gaussian draws,
// ordered so that the FIRST draw fixes the terminal point W(t_n), the
// SECOND fixes the midpoint given the endpoints, and so on -- each new
// point is the midpoint of the largest remaining unconstructed gap,
// conditioned on its two (already-constructed) neighbors via the standard
// Brownian-bridge conditional law:
//
//   W(u) | W(s)=a, W(t)=b  ~  Normal( a + (u-s)/(t-s)*(b-a),  (u-s)(t-u)/(t-s) )
//
// The point of this ordering (rather than just using draw i for time t_i
// directly) is what makes pairing with a low-discrepancy sequence useful:
// Sobol points are highest-quality in their first few dimensions and
// degrade in later ones, so putting a path's largest-scale structure
// (the endpoint, then the midpoint, ...) into those early dimensions is
// where a low-discrepancy sequence actually buys something over plain
// pseudo-random draws.
//
// Deliberately separated from monte_carlo.cpp/qmc so BrownianBridge's own
// correctness -- does feeding it i.i.d. N(0,1) draws reproduce
// Var(W(t))=t and Cov(W(s),W(t))=min(s,t) -- can be tested in isolation
// from the Sobol machinery (tests/test_brownian_bridge.py).
#pragma once

#include <vector>

namespace qfengine {

class BrownianBridge {
public:
    // times: t_1 < ... < t_n, the path's observation times (t=0 is implicit,
    // not included).
    explicit BrownianBridge(const std::vector<double>& times);

    // normals[k] is the k-th standard normal draw (dimension k of whatever
    // sequence -- pseudo-random or Sobol -- is driving the path). Returns
    // W(t_1),...,W(t_n) in TIME order (not construction order).
    std::vector<double> build_path(const std::vector<double>& normals) const;

    int n_steps() const { return n_; }

private:
    int n_;
    std::vector<double> times_;
    std::vector<int> bridge_index_;   // which time-index is constructed at bridge-step k
    std::vector<int> left_index_;     // neighboring already-constructed index, or -1 for t=0
    std::vector<int> right_index_;
    std::vector<double> left_weight_;
    std::vector<double> right_weight_;
    std::vector<double> std_dev_;
};

}  // namespace qfengine
