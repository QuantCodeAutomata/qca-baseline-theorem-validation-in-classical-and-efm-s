"""Tests for src.diagnostics — classification and summary utilities."""
import numpy as np
import pytest
import pandas as pd
from src.diagnostics import classify_numerical, build_results_table, summarize_results
from src.words import enumerate_words, build_word_metadata
from src.scenarios import Scenario, build_sigma_pure_leading, compute_expected_class


def _make_dummy_scenario(N: int = 2, rho: float = 0.8) -> Scenario:
    words = enumerate_words(N=N, n_letters=2)
    meta = build_word_metadata(words, np.array([0.0, 0.0]))
    sigma = build_sigma_pure_leading(meta["word_to_idx"], N, 1.0)
    expected = compute_expected_class(N, rho, sigma, meta["word_to_idx"], d=0)
    return Scenario(
        scenario_id="dummy",
        family="classical",
        T=1.0,
        dt=1.0 / 64,
        N=N,
        rho=rho,
        lambda_letters=np.zeros(2),
        g_type="constant",
        sigma=sigma,
        Xi_type="empty",
        path_count=100,
        batch_count=2,
        threshold_grid=[2.0, 4.0, 8.0],
        seed=0,
        d=0,
        expected_martingale=expected,
    )


# ---------------------------------------------------------------------------
# classify_numerical tests
# ---------------------------------------------------------------------------

def test_classify_martingale_clear():
    assert classify_numerical(p_n_large=0.02, ci_upper_ST=1.05) == "martingale_consistent"


def test_classify_slm_by_explosion():
    assert classify_numerical(p_n_large=0.25, ci_upper_ST=0.98) == "slm_consistent"


def test_classify_slm_by_price_below_1():
    # Low explosion but price CI upper < 0.999
    assert classify_numerical(p_n_large=0.02, ci_upper_ST=0.97) == "slm_consistent"


def test_classify_martingale_boundary_p():
    # p just below 0.05 and CI includes 1
    assert classify_numerical(p_n_large=0.049, ci_upper_ST=1.001) == "martingale_consistent"


def test_classify_slm_boundary_p():
    # p just above 0.10
    assert classify_numerical(p_n_large=0.101, ci_upper_ST=1.05) == "slm_consistent"


def test_classify_ambiguous():
    # Between the two thresholds
    result = classify_numerical(p_n_large=0.07, ci_upper_ST=1.005)
    assert result == "ambiguous"


def test_classify_output_is_string():
    for p in [0.01, 0.07, 0.20]:
        for ci in [0.95, 1.00, 1.05]:
            result = classify_numerical(p, ci)
            assert isinstance(result, str)
            assert result in {"martingale_consistent", "slm_consistent", "ambiguous"}


# ---------------------------------------------------------------------------
# build_results_table tests
# ---------------------------------------------------------------------------

def test_build_results_table_returns_dataframe():
    summaries = [{"a": 1, "b": 2}, {"a": 3, "b": 4}]
    df = build_results_table(summaries)
    assert isinstance(df, pd.DataFrame)
    assert df.shape == (2, 2)


def test_build_results_table_empty():
    df = build_results_table([])
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 0


# ---------------------------------------------------------------------------
# summarize_results tests
# ---------------------------------------------------------------------------

def test_summarize_results_has_required_keys():
    sc = _make_dummy_scenario(N=2, rho=0.8)
    M = 100
    raw = {
        "S_T": np.ones(M) * 0.9,
        "mean_ST": 0.9,
        "std_ST": 0.1,
        "ci_ST": (0.88, 0.92),
        "p_n": np.array([0.3, 0.2, 0.15]),
        "p_n_ci": (np.array([0.2, 0.1, 0.05]), np.array([0.4, 0.3, 0.25])),
        "max_U": np.random.rand(M) * 10,
        "numerical_class": "slm_consistent",
        "matches_theorem": True,
    }
    summary = summarize_results(sc, raw)
    for key in ["scenario_id", "mean_ST", "std_ST", "ci_lower_ST", "ci_upper_ST",
                "numerical_class", "expected_martingale", "matches_theorem"]:
        assert key in summary, f"Missing key: {key}"


def test_summarize_results_threshold_columns():
    sc = _make_dummy_scenario(N=2, rho=0.8)
    M = 50
    raw = {
        "S_T": np.ones(M),
        "mean_ST": 1.0,
        "std_ST": 0.05,
        "ci_ST": (0.99, 1.01),
        "p_n": np.array([0.05, 0.02, 0.01]),
        "p_n_ci": (np.array([0.0, 0.0, 0.0]), np.array([0.1, 0.05, 0.03])),
        "max_U": np.random.rand(M) * 5,
        "numerical_class": "martingale_consistent",
        "matches_theorem": True,
    }
    summary = summarize_results(sc, raw)
    for thr in [2.0, 4.0, 8.0]:
        assert f"p_hit_{thr}" in summary
