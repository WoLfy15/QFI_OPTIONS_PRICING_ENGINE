// cpp_engine/src/brownian_bridge.cpp
#include "brownian_bridge.hpp"
#include <cmath>
#include <stdexcept>

namespace qfengine {

BrownianBridge::BrownianBridge(const std::vector<double>& times) : times_(times) {
    n_ = static_cast<int>(times_.size());
    if (n_ < 1) throw std::invalid_argument("BrownianBridge needs at least one time point");

    bridge_index_.assign(n_, 0);
    left_index_.assign(n_, 0);
    right_index_.assign(n_, 0);
    left_weight_.assign(n_, 0.0);
    right_weight_.assign(n_, 0.0);
    std_dev_.assign(n_, 0.0);

    std::vector<int> constructed(n_, 0);  // 0 = not yet constructed

    // Bridge-step 0: the terminal point, conditioned only on W(0)=0.
    constructed[n_ - 1] = 1;
    bridge_index_[0] = n_ - 1;
    left_index_[0] = -1;
    right_index_[0] = n_ - 1;
    std_dev_[0] = std::sqrt(times_[n_ - 1]);
    left_weight_[0] = 0.0;
    right_weight_[0] = 0.0;

    // Remaining steps: repeatedly fill the leftmost still-unconstructed gap
    // with its midpoint, conditioned on its (already-constructed) left and
    // right neighbors. Re-scanning from the start each time is O(n^2)
    // overall for the bridge SETUP (done once per option, not once per
    // path), which is negligible next to the O(n_paths * n_steps) path
    // generation this bridge is reused for.
    for (int step = 1; step < n_; ++step) {
        int l = 0;
        while (l < n_ && constructed[l] != 0) ++l;
        int r = l;
        while (r < n_ && constructed[r] == 0) ++r;
        int mid = (l + r) / 2;

        constructed[mid] = 1;
        bridge_index_[step] = mid;
        left_index_[step] = l - 1;   // -1 means "t=0, W=0"
        right_index_[step] = r;

        double t_left = (l == 0) ? 0.0 : times_[l - 1];
        double t_right = times_[r];
        double t_mid = times_[mid];

        left_weight_[step] = (t_right - t_mid) / (t_right - t_left);
        right_weight_[step] = (t_mid - t_left) / (t_right - t_left);
        std_dev_[step] = std::sqrt((t_mid - t_left) * (t_right - t_mid) / (t_right - t_left));
    }
}

std::vector<double> BrownianBridge::build_path(const std::vector<double>& normals) const {
    std::vector<double> w(n_, 0.0);  // W(t_1..t_n), by TIME index

    // Step 0: terminal point.
    w[bridge_index_[0]] = std_dev_[0] * normals[0];

    for (int step = 1; step < n_; ++step) {
        int idx = bridge_index_[step];
        int li = left_index_[step];
        int ri = right_index_[step];
        double left_val = (li == -1) ? 0.0 : w[li];
        double right_val = w[ri];
        double mean = left_weight_[step] * left_val + right_weight_[step] * right_val;
        w[idx] = mean + std_dev_[step] * normals[step];
    }
    return w;
}

}  // namespace qfengine
