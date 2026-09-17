"""
tests/test_cpp_engine.py

Tests the compiled cpp_engine/build/qf_cpp_engine*.so against the same
closed-form BSM check every other pricer in this project is validated
against. Skipped (not failed) if the extension hasn't been built --
see cpp_engine/README.md -- so the rest of the suite (pure Python, no
build step required) still runs anywhere.
"""
import math
import sys
from pathlib import Path

import pytest

_BUILD_DIR = Path(__file__).resolve().parent.parent / "cpp_engine" / "build"
sys.path.insert(0, str(_BUILD_DIR))

try:
    import qf_cpp_engine as cpp
    _HAVE_CPP = True
except ImportError:
    _HAVE_CPP = False

pytestmark = pytest.mark.skipif(not _HAVE_CPP, reason="qf_cpp_engine not built -- see cpp_engine/README.md")


def _bsm_call(S, K, r, q, T, sigma):
    d1 = (math.log(S / K) + (r - q + 0.5 * sigma ** 2) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    N = lambda x: 0.5 * (1 + math.erf(x / math.sqrt(2)))
    return S * math.exp(-q * T) * N(d1) - K * math.exp(-r * T) * N(d2)


S, K, R, Q, T, SIGMA = 100.0, 100.0, 0.03, 0.01, 1.0, 0.20


def test_standard_mc_matches_bsm_within_confidence_interval():
    ref = _bsm_call(S, K, R, Q, T, SIGMA)
    result = cpp.price_european_mc(S, K, R, Q, T, SIGMA, cpp.OptionType.Call, 500_000, 252, True, 7)
    assert abs(result.price - ref) < 3 * result.std_error


def test_qmc_matches_bsm_much_more_tightly_than_mc_at_equal_n():
    ref = _bsm_call(S, K, R, Q, T, SIGMA)
    n = 200_000
    mc = cpp.price_european_mc(S, K, R, Q, T, SIGMA, cpp.OptionType.Call, n, 252, True, 7)
    qmc = cpp.price_european_qmc(S, K, R, Q, T, SIGMA, cpp.OptionType.Call, n, 252)
    mc_err = abs(mc.price - ref)
    qmc_err = abs(qmc.price - ref)
    assert qmc_err < mc_err  # not a fluke of one seed -- see test_qmc_convergence_rate for the rate itself


def test_qmc_convergence_rate_beats_theoretical_mc_rate():
    """Empirical check of the actual selling point: QMC's error should
    shrink faster than standard MC's O(N^-1/2) as N grows. Regresses
    log(error) on log(N) and checks the fitted QMC exponent is
    meaningfully steeper than 0.5 -- not just "smaller error at one N",
    which could happen even at the same rate."""
    ref = _bsm_call(S, K, R, Q, T, SIGMA)
    Ns = [20_000, 80_000, 320_000, 1_280_000]
    errors = []
    for n in Ns:
        qmc = cpp.price_european_qmc(S, K, R, Q, T, SIGMA, cpp.OptionType.Call, n, 64)
        errors.append(max(abs(qmc.price - ref), 1e-12))

    log_n = [math.log(n) for n in Ns]
    log_e = [math.log(e) for e in errors]
    n_pts = len(Ns)
    mean_x, mean_y = sum(log_n) / n_pts, sum(log_e) / n_pts
    slope = sum((x - mean_x) * (y - mean_y) for x, y in zip(log_n, log_e)) / sum((x - mean_x) ** 2 for x in log_n)
    assert slope < -0.65  # standard MC's rate is -0.5; QMC should be visibly steeper


def test_put_call_parity():
    call = cpp.price_european_mc(S, K, R, Q, T, SIGMA, cpp.OptionType.Call, 300_000, 128, True, 1)
    put = cpp.price_european_mc(S, K, R, Q, T, SIGMA, cpp.OptionType.Put, 300_000, 128, True, 1)
    forward_value = S * math.exp(-Q * T) - K * math.exp(-R * T)
    combined_se = math.sqrt(call.std_error ** 2 + put.std_error ** 2)
    assert abs((call.price - put.price) - forward_value) < 4 * combined_se
