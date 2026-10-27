"""
Experiment 1: Baseline theorem validation in classical and EFM signature
volatility models.

Tests Theorem 3.3 for d=0, Xi=empty, using:
  - Classical signature (lambda=0)
  - EFM-damped signature (lambda=(0.3,0.7))

For each (N, rho, beta, family) scenario, we:
  1. Simulate the original price model and compute E[S_T].
  2. Simulate the auxiliary U-process and compute P(|U_t| >= n).
  3. Classify numerically and compare to Theorem 3.3.
"""
import os
import sys
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.words import enumerate_words, build_word_metadata
from src.scenarios import Scenario, build_sigma_pure_leading, compute_expected_class
from src.monte_carlo import run_scenario
from src.diagnostics import summarize_results, print_scenario_summary, build_results_table
from src.g_functions import g_constant, g_sinusoidal

# ── reproducibility ──────────────────────────────────────────────────────────
BASE_SEED = 100
# ── grid parameters ─────────────────────────────────────────────────────────
Ns = [1, 2, 3, 4, 5]
RHOS = [-0.8, 0.0, 0.8]
BETAS = [-1.0, 1.0]
T = 1.0
DT = 1.0 / 128
M = 3000          # paths per scenario (increase to 20000+ for production)
N_BATCHES = 10
THRESHOLDS = [2.0, 4.0, 8.0, 16.0, 32.0]

FAMILIES = {
    "classical": np.array([0.0, 0.0]),    # lambda=0
    "efm":       np.array([0.1, 0.2]),    # EFM-damped (weaker lambda for T=1 detectability)
}

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def make_scenario(
    N: int,
    rho: float,
    beta: float,
    family: str,
    lambda_letters: np.ndarray,
    word_to_idx: dict,
    g_type: str,
    seed: int,
) -> Scenario:
    sigma = build_sigma_pure_leading(word_to_idx, N, beta)
    expected = compute_expected_class(N, rho, sigma, word_to_idx, d=0)
    return Scenario(
        scenario_id=f"exp1_{family}_N{N}_rho{rho:+.2f}_b{beta:+.1f}_{g_type}",
        family=family,
        T=T,
        dt=DT,
        N=N,
        rho=rho,
        lambda_letters=lambda_letters.copy(),
        g_type=g_type,
        sigma=sigma.copy(),
        Xi_type="empty",
        path_count=M,
        batch_count=N_BATCHES,
        threshold_grid=THRESHOLDS,
        seed=seed,
        d=0,
        expected_martingale=expected,
    )


def plot_pn_vs_threshold(summaries: pd.DataFrame, out_dir: str) -> None:
    """Plot P(hit n) vs threshold for representative scenarios."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    families_to_plot = ["classical", "efm"]
    for ax, fam in zip(axes, families_to_plot):
        sub = summaries[summaries["family"] == fam]
        # Separate martingale and SLM scenarios
        for _, row in sub.iterrows():
            label = f"N={row['N']},ρ={row['rho']:+.1f},β={row.get('beta','')} ({row['numerical_class'][:3]})"
            p_vals = [row.get(f"p_hit_{thr}", np.nan) for thr in THRESHOLDS]
            color = "steelblue" if row["numerical_class"] == "martingale_consistent" else "firebrick"
            ls = "-" if row.get("expected_martingale") else "--"
            ax.plot(THRESHOLDS, p_vals, marker="o", color=color, linestyle=ls,
                    alpha=0.6, linewidth=1.2, label=label)
        ax.set_title(f"P(|U_t| ≥ n) — {fam}")
        ax.set_xlabel("Threshold n")
        ax.set_ylabel("P(hit)")
        ax.set_yscale("log")
        ax.set_ylim(1e-4, 1.1)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=5, ncol=2)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "exp1_pn_vs_threshold.png"), dpi=120)
    plt.close()


def plot_EST_by_N(summaries: pd.DataFrame, out_dir: str) -> None:
    """Plot E[S_T] by N for classical and EFM."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, fam in zip(axes, ["classical", "efm"]):
        sub = summaries[summaries["family"] == fam]
        mart = sub[sub["expected_martingale"] == True]
        slm = sub[sub["expected_martingale"] == False]
        if len(mart):
            ax.scatter(mart["N"], mart["mean_ST"], color="steelblue", label="Theorem: martingale",
                       zorder=3, s=60, marker="o")
            for _, row in mart.iterrows():
                ax.vlines(row["N"] + 0.05 * (row["rho"] + 0.01),
                          row["ci_lower_ST"], row["ci_upper_ST"],
                          colors="steelblue", alpha=0.5, linewidth=2)
        if len(slm):
            ax.scatter(slm["N"], slm["mean_ST"], color="firebrick", label="Theorem: SLM",
                       zorder=3, s=60, marker="^")
            for _, row in slm.iterrows():
                ax.vlines(row["N"] + 0.05 * (row["rho"] + 0.01),
                          row["ci_lower_ST"], row["ci_upper_ST"],
                          colors="firebrick", alpha=0.5, linewidth=2)
        ax.axhline(1.0, color="gray", linestyle="--", linewidth=1, label="E[S_T]=1")
        ax.set_title(f"E[S_T] vs N — {fam}")
        ax.set_xlabel("N (truncation order)")
        ax.set_ylabel("E[S_T]")
        ax.legend(fontsize=8)
        ax.set_xticks(Ns)
        ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "exp1_EST_by_N.png"), dpi=120)
    plt.close()


def plot_U_paths(
    sc: Scenario,
    meta: dict,
    g_fn,
    n_show: int = 10,
    out_dir: str = RESULTS_DIR,
) -> None:
    """Plot a handful of U_t paths to visualize explosive vs non-explosive behavior."""
    from src.monte_carlo import simulate_batch
    res = simulate_batch(sc, meta, sc.sigma, g_fn, batch_id=0, M_batch=n_show)
    # Rerun but track full U trajectory (we'll simulate manually for a few paths)
    rng = np.random.default_rng(sc.seed + 99)
    n_steps = sc.n_steps
    t_grid = np.linspace(0.0, sc.T, n_steps + 1)
    dt = sc.dt
    sqrt_dt = np.sqrt(dt)
    from src.efm_state import init_state, update_state_auxiliary, eval_linear_form
    M_small = n_show
    state = init_state(M_small, len(meta["lambda_w"]))
    idx_u = meta["word_to_idx"][(2,)]
    U_paths = np.zeros((M_small, n_steps + 1))
    U_paths[:, 0] = 0.0
    for k in range(n_steps):
        dW = rng.standard_normal(M_small) * sqrt_dt
        Sigma_aux = sc.sigma @ np.eye(len(sc.sigma))  # placeholder
        mu_k = sc.rho * eval_linear_form(state, sc.sigma)
        state = update_state_auxiliary(state, meta, mu_k, dW, None, dt)
        U_paths[:, k + 1] = state[:, idx_u]

    fig, ax = plt.subplots(figsize=(9, 5))
    for i in range(M_small):
        ax.plot(t_grid, U_paths[i], alpha=0.55, linewidth=1.0)
    ax.axhline(0, color="gray", linewidth=0.7)
    ax.set_title(f"U_t paths — {sc.scenario_id}\n(Theorem: {'Martingale' if sc.expected_martingale else 'SLM'})")
    ax.set_xlabel("t")
    ax.set_ylabel("U_t")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fname = os.path.join(out_dir, f"exp1_Upaths_{sc.scenario_id[:50]}.png")
    plt.savefig(fname, dpi=100)
    plt.close()


def run_exp1() -> pd.DataFrame:
    print("=" * 70)
    print("EXPERIMENT 1 — Baseline theorem validation (d=0, Xi=empty)")
    print("=" * 70)
    summaries = []
    seed = BASE_SEED

    # Pre-build metadata for each N and family combination
    meta_cache = {}
    for fam, lam in FAMILIES.items():
        for N in Ns:
            key = (fam, N)
            words = enumerate_words(N=N, n_letters=2)
            meta_cache[key] = (words, build_word_metadata(words, lam))

    scenario_count = 0
    t0 = time.time()

    for fam, lam in FAMILIES.items():
        for N in Ns:
            words, meta = meta_cache[(fam, N)]
            g_fn = g_constant()
            for rho in RHOS:
                for beta in BETAS:
                    sc = make_scenario(N, rho, beta, fam, lam,
                                       meta["word_to_idx"], "constant", seed)
                    seed += 1
                    raw = run_scenario(sc, meta, g_fn)
                    summary = summarize_results(sc, raw)
                    # Store beta in summary for plotting
                    summary["beta"] = beta
                    summaries.append(summary)
                    print_scenario_summary(summary)
                    scenario_count += 1

    elapsed = time.time() - t0
    print(f"\nCompleted {scenario_count} scenarios in {elapsed:.1f}s")

    df = build_results_table(summaries)
    csv_path = os.path.join(RESULTS_DIR, "exp1_results.csv")
    df.to_csv(csv_path, index=False)
    print(f"Results saved to {csv_path}")

    # Plots
    try:
        plot_pn_vs_threshold(df, RESULTS_DIR)
        plot_EST_by_N(df, RESULTS_DIR)
        print("Plots saved to results/")
    except Exception as e:
        print(f"Warning: plot generation failed: {e}")

    # Plot U paths for one martingale and one SLM scenario
    try:
        for fam in FAMILIES:
            words, meta_u = meta_cache[(fam, 3)]
            # Martingale: N=3, rho=-0.8, beta=1 → rho*beta<0 → martingale
            sc_mart = make_scenario(3, -0.8, 1.0, fam, FAMILIES[fam],
                                    meta_u["word_to_idx"], "constant", 9999)
            plot_U_paths(sc_mart, meta_u, g_constant(), out_dir=RESULTS_DIR)
            # SLM: N=2, rho=0.8, beta=1
            words_n2, meta_n2 = meta_cache[(fam, 2)]
            sc_slm = make_scenario(2, 0.8, 1.0, fam, FAMILIES[fam],
                                   meta_n2["word_to_idx"], "constant", 9998)
            plot_U_paths(sc_slm, meta_n2, g_constant(), out_dir=RESULTS_DIR)
    except Exception as e:
        print(f"Warning: U-path plots failed: {e}")

    return df


def compute_match_rate(df: pd.DataFrame) -> float:
    valid = df[df["matches_theorem"].notna()].copy()
    valid["matches_theorem"] = valid["matches_theorem"].astype(bool)
    return float(valid["matches_theorem"].mean()) if len(valid) > 0 else float("nan")


if __name__ == "__main__":
    df = run_exp1()
    match_rate = compute_match_rate(df)
    # classification accuracy excluding ambiguous
    n_match = df["matches_theorem"].sum()
    n_total = df["matches_theorem"].notna().sum()
    print(f"\nTheorem match rate: {n_match}/{n_total} = {match_rate:.2%}")
    print(f"Ambiguous: {(df['numerical_class']=='ambiguous').sum()}")
    print("\nDone — results in results/exp1_results.csv")
