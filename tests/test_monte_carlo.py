"""Tests for src.monte_carlo — batch simulation and scenario runner."""
import numpy as np
import pytest
from src.words import enumerate_words, build_word_metadata
from src.scenarios import Scenario, compute_expected_class, build_sigma_pure_leading
from src.monte_carlo import simulate_batch, run_scenario
from src.g_functions import g_constant


def _make_scenario(
    N: int,
    rho: float,
    beta: float,
    M: int = 300,
    n_batches: int = 3,
    dt: float = 1.0 / 64,
    family: str = "classical",
    seed: int = 42,
    d: int = 0,
) -> tuple:
    n_letters = 2 + d
    lambda_letters = np.zeros(n_letters)
    words = enumerate_words(N=N, n_letters=n_letters)
    meta = build_word_metadata(words, lambda_letters)
    sigma = build_sigma_pure_leading(meta["word_to_idx"], N, beta)
    expected = compute_expected_class(N, rho, sigma, meta["word_to_idx"], d)
    sc = Scenario(
        scenario_id=f"test_N{N}_rho{rho}_b{beta}_d{d}",
        family=family,
        T=1.0,
        dt=dt,
        N=N,
        rho=rho,
        lambda_letters=lambda_letters,
        g_type="constant",
        sigma=sigma,
        Xi_type="empty",
        path_count=M,
        batch_count=n_batches,
        threshold_grid=[2.0, 4.0, 8.0],
        seed=seed,
        d=d,
        expected_martingale=expected,
    )
    return sc, meta


# ---------------------------------------------------------------------------
# simulate_batch tests
# ---------------------------------------------------------------------------

def test_price_positive_always():
    sc, meta = _make_scenario(N=2, rho=0.8, beta=1.0)
    res = simulate_batch(sc, meta, sc.sigma, g_constant(), batch_id=0, M_batch=200)
    assert np.all(res["S_T"] > 0), "Prices must be strictly positive"


def test_N1_martingale_ET_close_to_1():
    """N=1 is always martingale; E[S_T] ≈ 1."""
    sc, meta = _make_scenario(N=1, rho=0.8, beta=1.0, M=2000, n_batches=5, seed=123)
    res = simulate_batch(sc, meta, sc.sigma, g_constant(), batch_id=0, M_batch=2000)
    mean_ST = np.mean(res["S_T"])
    assert abs(mean_ST - 1.0) < 0.15, f"N=1: E[S_T] should be ~1, got {mean_ST:.4f}"


def test_rho0_no_explosion():
    """ρ=0 → auxiliary drift = 0 → no explosion at any threshold."""
    sc, meta = _make_scenario(N=3, rho=0.0, beta=1.0, M=500, n_batches=1)
    res = simulate_batch(sc, meta, sc.sigma, g_constant(), batch_id=0, M_batch=500)
    p_large = np.mean(res["hit_threshold"][:, -1])  # largest threshold
    assert p_large < 0.05, f"ρ=0 should not explode, p={p_large:.4f}"


def test_hit_threshold_monotone_in_threshold():
    """P(hit n1) >= P(hit n2) for n1 <= n2."""
    sc, meta = _make_scenario(N=4, rho=0.8, beta=1.0, M=400, n_batches=1)
    res = simulate_batch(sc, meta, sc.sigma, g_constant(), batch_id=0, M_batch=400)
    p_hits = res["hit_threshold"].mean(axis=0)
    for i in range(len(p_hits) - 1):
        assert p_hits[i] >= p_hits[i + 1] - 1e-6, (
            f"Threshold monotonicity violated: {p_hits}"
        )


def test_output_shapes():
    sc, meta = _make_scenario(N=2, rho=0.5, beta=1.0)
    M_batch = 150
    res = simulate_batch(sc, meta, sc.sigma, g_constant(), batch_id=0, M_batch=M_batch)
    n_thresh = len(sc.threshold_grid)
    assert res["S_T"].shape == (M_batch,)
    assert res["logS"].shape == (M_batch,)
    assert res["hit_threshold"].shape == (M_batch, n_thresh)
    assert res["max_U"].shape == (M_batch,)
    assert res["tau_n"].shape == (M_batch, n_thresh)


def test_tau_n_ordering():
    """tau_n for lower threshold <= tau_n for higher threshold."""
    sc, meta = _make_scenario(N=4, rho=0.8, beta=1.0, M=200, n_batches=1)
    res = simulate_batch(sc, meta, sc.sigma, g_constant(), batch_id=0, M_batch=200)
    tau_n = res["tau_n"]  # (M, n_thresh)
    for i in range(tau_n.shape[1] - 1):
        assert np.all(tau_n[:, i] <= tau_n[:, i + 1] + 1e-12), (
            "Lower threshold must be hit first"
        )


def test_max_U_ge_zero():
    sc, meta = _make_scenario(N=2, rho=0.8, beta=1.0, M=100, n_batches=1)
    res = simulate_batch(sc, meta, sc.sigma, g_constant(), batch_id=0, M_batch=100)
    assert np.all(res["max_U"] >= 0.0)


# ---------------------------------------------------------------------------
# run_scenario tests
# ---------------------------------------------------------------------------

def test_run_scenario_returns_required_keys():
    sc, meta = _make_scenario(N=2, rho=0.0, beta=1.0, M=200, n_batches=2)
    raw = run_scenario(sc, meta, g_constant())
    required = {"mean_ST", "std_ST", "ci_ST", "p_n", "numerical_class"}
    for key in required:
        assert key in raw, f"Missing key: {key}"


def test_run_scenario_rho0_martingale_class():
    sc, meta = _make_scenario(N=3, rho=0.0, beta=1.0, M=400, n_batches=4, seed=77)
    raw = run_scenario(sc, meta, g_constant())
    assert raw["numerical_class"] == "martingale_consistent", (
        f"ρ=0 should be martingale_consistent, got {raw['numerical_class']}"
    )


def test_run_scenario_N1_martingale_class():
    sc, meta = _make_scenario(N=1, rho=0.8, beta=1.0, M=1000, n_batches=5, seed=88)
    raw = run_scenario(sc, meta, g_constant())
    assert raw["numerical_class"] == "martingale_consistent", (
        f"N=1 should be martingale_consistent, got {raw['numerical_class']}"
    )


def test_run_scenario_matches_theorem_rho0():
    sc, meta = _make_scenario(N=3, rho=0.0, beta=1.0, M=400, n_batches=4)
    raw = run_scenario(sc, meta, g_constant())
    assert raw["matches_theorem"] is True, "ρ=0 scenario should match theorem prediction"


def test_run_scenario_path_count_consistent():
    sc, meta = _make_scenario(N=2, rho=0.8, beta=1.0, M=300, n_batches=3)
    raw = run_scenario(sc, meta, g_constant())
    assert len(raw["S_T"]) == 300
