"""
cpp_engine/benchmark.py -- run from the cpp_engine/ directory after building:
    PYTHONPATH=.. python3 benchmark.py
"""
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "build"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import qf_cpp_engine as cpp
from pricing_engine.models.local_vol_mc import price_european, flat_vol_func


def bsm_call(S, K, r, q, T, sigma):
    d1 = (math.log(S / K) + (r - q + 0.5 * sigma ** 2) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    N = lambda x: 0.5 * (1 + math.erf(x / math.sqrt(2)))
    return S * math.exp(-q * T) * N(d1) - K * math.exp(-r * T) * N(d2)


def main():
    S, K, r, q, T, sigma = 100.0, 100.0, 0.03, 0.01, 1.0, 0.20
    ref = bsm_call(S, K, r, q, T, sigma)
    n_steps = 252
    print(f"BSM closed-form reference: {ref:.6f}\n")

    print("=== Speed: Python engine vs. C++ MC (single-threaded sandbox) ===")
    for n_paths in (100_000, 500_000):
        t0 = time.time()
        py = price_european(S, K, r, q, T, n_steps, n_paths, flat_vol_func(sigma), option_type="call")
        py_time = time.time() - t0

        cpp_r = cpp.price_european_mc(S, K, r, q, T, sigma, cpp.OptionType.Call, n_paths, n_steps, True, 42)

        print(f"n_paths={n_paths:>7,}  Python: {py.price:.4f} in {py_time:6.3f}s   "
              f"C++: {cpp_r.price:.4f} in {cpp_r.elapsed_seconds:6.3f}s   speedup: {py_time/cpp_r.elapsed_seconds:5.1f}x")

    print("\n=== Accuracy: standard MC vs. QMC at equal path count ===")
    print(f"{'n_paths':>10} {'MC abs err':>12} {'QMC abs err':>12} {'QMC/MC ratio':>13}")
    for n_paths in (20_000, 80_000, 320_000, 1_280_000):
        mc = cpp.price_european_mc(S, K, r, q, T, sigma, cpp.OptionType.Call, n_paths, 64, True, 7)
        qmc = cpp.price_european_qmc(S, K, r, q, T, sigma, cpp.OptionType.Call, n_paths, 64)
        mc_err, qmc_err = abs(mc.price - ref), abs(qmc.price - ref)
        print(f"{n_paths:>10,} {mc_err:>12.6f} {qmc_err:>12.6f} {qmc_err/max(mc_err,1e-12):>13.4f}")


if __name__ == "__main__":
    main()
