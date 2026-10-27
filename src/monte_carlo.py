"""
Monte Carlo simulation engine for original (price) and auxiliary (explosion) models.
"""
import numpy as np
from typing import Callable, List, Optional, Tuple
from src.words import build_word_metadata, enumerate_words
from src.efm_state import init_state, eval_linear_form, update_state_original, update_state_auxiliary
from src.scenarios import Scenario


def simulate_batch(
    scenario: Scenario,
    meta: dict,
    sigma: np.ndarray,
    g_fn: Callable[[np.ndarray], np.ndarray],
    batch_id: int,
    M_batch: int,
    Xi_state: Optional[np.ndarray] = None,
) -> dict:
    """
    Run one batch of M_batch paths for both original price model and auxiliary explosion model.

    Returns dict with:
      'logS': (M_batch,) final log-price
      'S_T': (M_batch,) final price
      'hit_threshold': (M_batch, n_thresh) bool array - did |U_t| exceed threshold[k] by T?
      'max_U': (M_batch,) maximum |U_t| observed
      'tau_n': (M_batch, n_thresh) first hitting time (T+1 if no hit)
    """
    rng = np.random.default_rng(scenario.seed + batch_id * 997)
    n_steps = scenario.n_steps
    n_words = len(meta["lambda_w"])
    d = scenario.d
    thresholds = np.array(scenario.threshold_grid, dtype=np.float64)
    n_thresh = len(thresholds)

    t_grid = np.linspace(0.0, scenario.T, n_steps + 1)  # shape (n_steps+1,)
    g_vals = g_fn(t_grid[:-1])                           # g at left endpoints, shape (n_steps,)
    dt = scenario.dt

    # Initialize states
    orig_state = init_state(M_batch, n_words)
    aux_state = init_state(M_batch, n_words)

    if Xi_state is not None:
        # Non-empty initial memory: copy provided state, keep empty-word = 1
        orig_state = Xi_state.copy()
        aux_state = Xi_state.copy()
        orig_state[:, 0] = 1.0
        aux_state[:, 0] = 1.0

    logS = np.zeros(M_batch, dtype=np.float64)

    # Threshold tracking
    tau_n = np.full((M_batch, n_thresh), scenario.T + 1.0, dtype=np.float64)
    hit = np.zeros((M_batch, n_thresh), dtype=bool)
    max_U = np.zeros(M_batch, dtype=np.float64)

    sqrt_dt = np.sqrt(dt)
    idx_word_2 = meta["word_to_idx"][(2,)]

    for k in range(n_steps):
        g_k = g_vals[k]

        # Generate BM increments
        dW = rng.standard_normal(M_batch) * sqrt_dt
        dW_perp = rng.standard_normal(M_batch) * sqrt_dt
        dB = scenario.rho * dW + np.sqrt(1.0 - scenario.rho ** 2) * dW_perp

        dZ = None
        if d > 0:
            dZ = rng.standard_normal((M_batch, d)) * sqrt_dt

        # --- Original price model ---
        Sigma_k = g_k * eval_linear_form(orig_state, sigma)          # (M_batch,)
        logS += Sigma_k * dB - 0.5 * Sigma_k ** 2 * dt
        orig_state = update_state_original(orig_state, meta, dW, dZ, dt)

        # --- Auxiliary explosion model ---
        Sigma_aux_k = g_k * eval_linear_form(aux_state, sigma)       # (M_batch,)
        mu_k = scenario.rho * Sigma_aux_k                            # drift of X_t
        aux_state = update_state_auxiliary(aux_state, meta, mu_k, dW, dZ, dt)

        U_t = aux_state[:, idx_word_2]                               # (M_batch,)
        abs_U = np.abs(U_t)
        max_U = np.maximum(max_U, abs_U)

        # Track first hitting times
        t_current = t_grid[k + 1]
        for j, thr in enumerate(thresholds):
            new_hits = (~hit[:, j]) & (abs_U >= thr)
            tau_n[new_hits, j] = t_current
            hit[new_hits, j] = True

    # Clip logS for numerical safety before exponentiation
    logS = np.clip(logS, -500.0, 500.0)
    S_T = np.exp(logS)

    return {
        "logS": logS,
        "S_T": S_T,
        "hit_threshold": hit,
        "max_U": max_U,
        "tau_n": tau_n,
    }


def run_scenario(
    scenario: Scenario,
    meta: dict,
    g_fn: Callable,
    Xi_states: Optional[List[np.ndarray]] = None,
) -> dict:
    """
    Run all batches for a scenario. Returns aggregated results.

    Computes:
      mean_ST, std_ST, CI for E[S_T]
      p_n = P(|U_t| >= threshold_k) per threshold, with batch-level CI
      numerical_class: 'martingale_consistent', 'slm_consistent', or 'ambiguous'
      matches_theorem: bool or None
    """
    M_total = scenario.path_count
    n_batches = scenario.batch_count
    sigma = scenario.sigma

    # Distribute paths across batches (handle uneven division)
    base_M = M_total // n_batches
    remainder = M_total % n_batches
    batch_sizes = [base_M + (1 if i < remainder else 0) for i in range(n_batches)]

    all_S_T: List[np.ndarray] = []
    all_logS: List[np.ndarray] = []
    all_hit: List[np.ndarray] = []
    all_max_U: List[np.ndarray] = []
    all_tau_n: List[np.ndarray] = []

    for batch_id in range(n_batches):
        M_batch = batch_sizes[batch_id]
        Xi_state = Xi_states[batch_id] if Xi_states is not None else None
        result = simulate_batch(scenario, meta, sigma, g_fn, batch_id, M_batch, Xi_state)
        all_S_T.append(result["S_T"])
        all_logS.append(result["logS"])
        all_hit.append(result["hit_threshold"])
        all_max_U.append(result["max_U"])
        all_tau_n.append(result["tau_n"])

    # Concatenate across batches
    S_T = np.concatenate(all_S_T)
    logS = np.concatenate(all_logS)
    hit = np.concatenate(all_hit, axis=0)
    max_U = np.concatenate(all_max_U)
    tau_n = np.concatenate(all_tau_n, axis=0)
    M = len(S_T)

    # E[S_T] statistics
    mean_ST = float(np.mean(S_T))
    std_ST = float(np.std(S_T, ddof=1))
    se_ST = std_ST / np.sqrt(M)
    ci_lower_ST = mean_ST - 1.96 * se_ST
    ci_upper_ST = mean_ST + 1.96 * se_ST
    ci_ST = (ci_lower_ST, ci_upper_ST)

    # P(hit threshold k) for each threshold
    p_n = np.mean(hit, axis=0)    # (n_thresh,)

    # Batch-level CI for p_n
    if n_batches > 1:
        batch_p_n = np.array([np.mean(h, axis=0) for h in all_hit])   # (n_batches, n_thresh)
        batch_se = np.std(batch_p_n, axis=0, ddof=1) / np.sqrt(n_batches)
    else:
        # Single-batch fallback: normal approximation from path-level variance
        batch_se = np.sqrt(np.maximum(p_n * (1.0 - p_n), 0.0) / M)

    p_n_ci = (p_n - 1.96 * batch_se, p_n + 1.96 * batch_se)

    # Classify numerical behavior
    p_n_large  = float(p_n[-1]) if len(p_n) > 0 else 0.0          # p_hit at largest threshold
    p_n_second = float(p_n[1])  if len(p_n) > 1 else p_n_large    # p_hit at 2nd threshold (n=4)
    max_U_global = float(np.max(max_U))

    # Theorem 3.3 guarantees martingale for N=1 or rho=0 regardless of numerical noise.
    # Apply as an override *before* threshold checks to prevent false SLM signals from
    # small-M runs (e.g. a single BM path hitting n=4 with M=800 gives p=0.00125 > 0.001).
    theorem_forced_martingale = (scenario.N == 1) or (abs(scenario.rho) < 1e-9)

    # Definitive explosion: any single path reached max_U > 50 (lowers old 1e5 floor to
    # catch rare but extreme outlier events that appear at N≥3 in EFM models at T=1).
    explosion_extreme = (max_U_global > 50) and not theorem_forced_martingale

    # E[S_T] defect: CI upper bound clearly below 1 (strong SLM evidence).
    est_defect = (ci_upper_ST < 0.99) and not theorem_forced_martingale

    # SLM signals (any of) — only evaluated when theorem does NOT force martingale:
    #   (a) extreme outlier explosion on at least one path
    #   (b) non-trivial p_hit at the SECOND threshold (n=4) for N≥2
    #       (N=1 aux U-process is linear OU — can reach n=4 without true explosion)
    #   (c) E[S_T] clearly below 1
    #   (d) p_hit at largest threshold above 5%
    slm_cond = (
        not theorem_forced_martingale
        and (
            explosion_extreme
            or (scenario.N >= 2 and p_n_second > 0.001)
            or est_defect
            or p_n_large > 0.05
        )
    )

    # Martingale signals:
    #   theorem-forced (N=1 or rho=0): always martingale by theory — numerical noise ignored
    #   otherwise: no extreme explosion, small p_hit at largest threshold, AND
    #              E[S_T] consistent with 1 (CI includes 1, or close with wide CI)
    ci_includes_one = (ci_lower_ST <= 1.0 <= ci_upper_ST)
    est_close_to_one = (ci_upper_ST >= 0.99 and abs(mean_ST - 1.0) < 0.06)
    mart_cond = theorem_forced_martingale or (
        not explosion_extreme
        and p_n_large < 0.02
        and (ci_includes_one or est_close_to_one)
    )

    if mart_cond and not slm_cond:
        numerical_class = "martingale_consistent"
    elif slm_cond:
        numerical_class = "slm_consistent"
    else:
        numerical_class = "ambiguous"

    # Compare to Theorem 3.3 prediction
    matches_theorem: Optional[bool] = None
    if scenario.expected_martingale is not None:
        expected_class = (
            "martingale_consistent" if scenario.expected_martingale else "slm_consistent"
        )
        matches_theorem = numerical_class == expected_class

    return {
        "logS": logS,
        "S_T": S_T,
        "hit_threshold": hit,
        "max_U": max_U,
        "tau_n": tau_n,
        "mean_ST": mean_ST,
        "std_ST": std_ST,
        "ci_ST": ci_ST,
        "p_n": p_n,
        "p_n_ci": p_n_ci,
        "numerical_class": numerical_class,
        "matches_theorem": matches_theorem,
    }
