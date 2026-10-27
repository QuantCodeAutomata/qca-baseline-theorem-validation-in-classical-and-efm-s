"""Tests for src.efm_state — EFM signature state dynamics."""
import numpy as np
import pytest
from src.words import enumerate_words, build_word_metadata
from src.efm_state import init_state, eval_linear_form, update_state_original, update_state_auxiliary


@pytest.fixture
def meta_N2_classical():
    words = enumerate_words(N=2, n_letters=2)
    return words, build_word_metadata(words, np.array([0.0, 0.0]))


@pytest.fixture
def meta_N2_efm():
    words = enumerate_words(N=2, n_letters=2)
    return words, build_word_metadata(words, np.array([0.3, 0.7]))


@pytest.fixture
def meta_N3_classical():
    words = enumerate_words(N=3, n_letters=2)
    return words, build_word_metadata(words, np.array([0.0, 0.0]))


def test_init_state_empty_word_is_one(meta_N2_classical):
    _, meta = meta_N2_classical
    M = 10
    state = init_state(M, len(meta["lambda_w"]))
    assert state.shape == (M, len(meta["lambda_w"]))
    assert np.all(state[:, 0] == 1.0)
    assert np.all(state[:, 1:] == 0.0)


def test_eval_linear_form_pure_leading_at_t0(meta_N2_classical):
    words, meta = meta_N2_classical
    M = 5
    state = init_state(M, len(words))
    sigma = np.zeros(len(words))
    sigma[meta["word_to_idx"][(2, 2)]] = 1.0
    result = eval_linear_form(state, sigma)
    # At t=0 with empty initial state, Y^{22} = 0, so result = 0
    assert np.allclose(result, 0.0)


def test_eval_linear_form_empty_word_coeff(meta_N2_classical):
    words, meta = meta_N2_classical
    M = 4
    state = init_state(M, len(words))
    sigma = np.zeros(len(words))
    sigma[0] = 3.0  # coefficient on empty word = 3
    result = eval_linear_form(state, sigma)
    # Y^{empty} = 1, so result = 3.0 for all paths
    assert np.allclose(result, 3.0)


def test_empty_word_stays_one_after_update(meta_N2_classical):
    _, meta = meta_N2_classical
    M = 20
    state = init_state(M, len(meta["lambda_w"]))
    rng = np.random.default_rng(42)
    dt = 1.0 / 256
    for _ in range(100):
        dW = rng.standard_normal(M) * np.sqrt(dt)
        state = update_state_original(state, meta, dW, None, dt)
    assert np.allclose(state[:, 0], 1.0), "Empty word must remain 1 after updates"


def test_Y2_equals_W_for_lambda0_N1():
    """For λ=0, N=1: Y^{(2)}_t = W_t (Itô matches Stratonovich for linear SDE)."""
    words = enumerate_words(N=1, n_letters=2)
    meta = build_word_metadata(words, np.array([0.0, 0.0]))
    M = 500
    state = init_state(M, len(words))
    rng = np.random.default_rng(0)
    dt = 1.0 / 256
    W_cumsum = np.zeros(M)
    for _ in range(256):
        dW = rng.standard_normal(M) * np.sqrt(dt)
        W_cumsum += dW
        state = update_state_original(state, meta, dW, None, dt)
    Y2 = state[:, meta["word_to_idx"][(2,)]]
    assert np.allclose(Y2, W_cumsum, atol=1e-10), "Y^{(2)} must equal W_T for N=1, λ=0"


def test_Y1_equals_t_for_lambda0_N1():
    """For λ=0, N=1: Y^{(1)}_t = t (time integral)."""
    words = enumerate_words(N=1, n_letters=2)
    meta = build_word_metadata(words, np.array([0.0, 0.0]))
    M = 10
    state = init_state(M, len(words))
    dt = 1.0 / 64
    n_steps = 64
    rng = np.random.default_rng(0)
    for k in range(n_steps):
        dW = rng.standard_normal(M) * np.sqrt(dt)
        state = update_state_original(state, meta, dW, None, dt)
    Y1 = state[:, meta["word_to_idx"][(1,)]]
    expected_t = 1.0  # T=1
    assert np.allclose(Y1, expected_t, atol=1e-6), f"Y^{{(1)}} ≈ T, got mean={Y1.mean():.6f}"


def test_damping_reduces_state_magnitude(meta_N2_efm):
    """With high damping, state coordinates should be smaller than without damping."""
    words, meta_efm = meta_N2_efm
    meta_nodamp = build_word_metadata(words, np.array([0.0, 0.0]))
    M = 200
    rng = np.random.default_rng(1)
    dt = 1.0 / 256
    state_efm = init_state(M, len(words))
    state_nodamp = init_state(M, len(words))
    for _ in range(256):
        dW = rng.standard_normal(M) * np.sqrt(dt)
        state_efm = update_state_original(state_efm, meta_efm, dW, None, dt)
        state_nodamp = update_state_original(state_nodamp, meta_nodamp, dW, None, dt)
    # With same dW: damped state should have smaller |Y^{22}|
    idx_22 = meta_efm["word_to_idx"][(2, 2)]
    assert np.mean(np.abs(state_efm[:, idx_22])) < np.mean(np.abs(state_nodamp[:, idx_22]))


def test_rho0_no_auxiliary_drift(meta_N3_classical):
    """For ρ=0, auxiliary drift mu=0 → auxiliary state matches original state."""
    words, meta = meta_N3_classical
    M = 50
    state_orig = init_state(M, len(words))
    state_aux = init_state(M, len(words))
    rng = np.random.default_rng(7)
    dt = 1.0 / 128
    mu_zero = np.zeros(M)
    for _ in range(128):
        dW = rng.standard_normal(M) * np.sqrt(dt)
        state_orig = update_state_original(state_orig, meta, dW, None, dt)
        state_aux = update_state_auxiliary(state_aux, meta, mu_zero, dW, None, dt)
    # With same dW and mu=0: states should match exactly
    assert np.allclose(state_orig, state_aux, atol=1e-12)


def test_state_shape_preserved(meta_N2_efm):
    _, meta = meta_N2_efm
    M = 15
    n_words = len(meta["lambda_w"])
    state = init_state(M, n_words)
    dW = np.random.randn(M) * 0.01
    state2 = update_state_original(state, meta, dW, None, 0.01)
    assert state2.shape == (M, n_words)


def test_auxiliary_drift_increases_U_magnitude():
    """Positive ρ and positive sigma leading term should drive |U| upward on average."""
    words = enumerate_words(N=2, n_letters=2)
    meta = build_word_metadata(words, np.array([0.0, 0.0]))
    M = 1000
    state = init_state(M, len(words))
    rng = np.random.default_rng(99)
    dt = 1.0 / 256
    rho = 0.8
    sigma = np.zeros(len(words))
    sigma[meta["word_to_idx"][(2, 2)]] = 1.0
    U_final = np.zeros(M)
    for k in range(256):
        Sigma = state @ sigma  # linear form
        mu = rho * Sigma
        dW = rng.standard_normal(M) * np.sqrt(dt)
        state = update_state_auxiliary(state, meta, mu, dW, None, dt)
    U_final = state[:, meta["word_to_idx"][(2,)]]
    # In SLM regime (N=2, rho>0, beta=1 -> rho*beta > 0 -> SLM), U should grow
    assert np.mean(np.abs(U_final)) > 0.05, "U should grow in SLM regime"
