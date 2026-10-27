"""
Experiment 2: Robustness to auxiliary Brownian factors and mixed lower-order
signature coefficients.

Tests that the martingale/SLM classification depends only on N parity and
sign(rho * sigma^{2^otimes N}) even when:
  - d > 0 auxiliary BM factors are present
  - Lower-order and mixed-coordinate sigma coefficients are added

For each (N, d, rho, beta, sigma_family), theorem predicts the same class
as the pure-leading baseline as long as sigma^{2^otimes N} = beta unchanged.
"""
import os
import sys
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.words import enumerate_words, build_word_metadata
from src.scenarios import Scenario, build_sigma_pure_leading, build_sigma_mixed, compute_expected_class
from src.monte_carlo import run_scenario
from src.diagnostics import summarize_results, print_scenario_summary, build_results_table
from src.g_functions import g_constant

BASE_SEED = 200
Ns_BY_D = {1: [2, 3, 4, 5], 2: [2, 3, 4]}  # cap N=4 for d=2 (state dim ~341)
RHOS = [-0.8, 0.0, 0.8]
BETAS = [-1.0, 1.0]
Ds = [1, 2]
T = 1.0
DT = 1.0 / 256  # fine grid; theorem class is dt-invariant but SLM detection improves
M = 2000
N_BATCHES = 10
THRESHOLDS = [2.0, 4.0, 8.0, 16.0, 32.0]

LAMBDA_BY_D = {
    0: np.array([0.1, 0.2]),
    1: np.array([0.1, 0.2, 0.3]),
    2: np.array([0.1, 0.2, 0.3, 0.4]),
}

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def build_sigma_family(
    word_to_idx: dict, N: int, d: int, beta: float, family_label: str
) -> np.ndarray:
    """
    Build sigma coefficient vector for three coefficient families:
      A: pure leading monomial beta*e_{2^N}
      B: leading + lower-order time-letter-1 terms
      C: leading + lower-order mixed-Z terms (d>=1)

    Leading coefficient sigma^{2^otimes N} = beta always preserved.
    """
    if family_label == "A":
        return build_sigma_pure_leading(word_to_idx, N, beta)

    extra: dict = {}
    if family_label == "B":
        # Add (1, 2^{N-1}) and some shorter words involving letter 1
        if N >= 2:
            extra[tuple([1] + [2] * (N - 1))] = 0.2 * beta
        if N >= 3:
            extra[tuple([2] * (N - 2))] = 0.1 * beta  # shorter pure-2 word

    elif family_label == "C":
        # Add mixed terms involving auxiliary letters 3..2+d
        if d >= 1 and N >= 2:
            extra[tuple([3] + [2] * (N - 1))] = 0.15 * beta
        if d >= 1 and N >= 3:
            extra[tuple([2, 3] + [2] * (N - 2))] = 0.1 * beta
        if d >= 2 and N >= 2:
            extra[tuple([4] + [2] * (N - 1))] = 0.08 * beta

    return build_sigma_mixed(word_to_idx, N, beta, d, extra)


def make_scenario(
    N: int,
    d: int,
    rho: float,
    beta: float,
    family_label: str,
    word_to_idx: dict,
    sigma: np.ndarray,
    seed: int,
) -> Scenario:
    lam = LAMBDA_BY_D[d]
    expected = compute_expected_class(N, rho, sigma, word_to_idx, d)
    return Scenario(
        scenario_id=f"exp2_d{d}_N{N}_rho{rho:+.2f}_b{beta:+.1f}_fam{family_label}",
        family="efm",
        T=T,
        dt=DT,
        N=N,
        rho=rho,
        lambda_letters=lam.copy(),
        g_type="constant",
        sigma=sigma.copy(),
        Xi_type="empty",
        path_count=M,
        batch_count=N_BATCHES,
        threshold_grid=THRESHOLDS,
        seed=seed,
        d=d,
        expected_martingale=expected,
    )


def plot_invariance(df: pd.DataFrame, out_dir: str) -> None:
    """
    Check that classification is the same across coefficient families A, B, C
    for scenarios with the same (N, d, rho, beta).
    """
    # Pivot to show p_hit_32 by family for each (N,d,rho,beta)
    cols = ["N", "d", "rho", "expected_martingale"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, d_val in zip(axes, [1, 2]):
        sub = df[df["d"] == d_val]
        grouped = sub.groupby(["N", "rho", "expected_martingale"])
        for (N, rho, mart), grp in grouped:
            families_col = []
            p32_col = []
            for _, row in grp.iterrows():
                fam_label = row["scenario_id"].split("_fam")[-1]
                families_col.append(fam_label)
                p32_col.append(row.get("p_hit_32.0", row.get("p_hit_32", np.nan)))
            color = "steelblue" if mart else "firebrick"
            ax.scatter(families_col, p32_col, color=color,
                       label=f"N={N},ρ={rho:+.1f}",
                       alpha=0.7, s=40, zorder=3)

        ax.set_title(f"P(|U|≥32) by sigma family — d={d_val}")
        ax.set_xlabel("Sigma coefficient family")
        ax.set_ylabel("P(hit n=32)")
        ax.set_yscale("log")
        ax.set_ylim(1e-4, 1.1)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=5, ncol=2)

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "exp2_invariance_by_family.png"), dpi=120)
    plt.close()


def plot_classification_grid(df: pd.DataFrame, out_dir: str) -> None:
    """Heatmap of matches_theorem for (N, rho) x (d, family)."""
    fig, ax = plt.subplots(figsize=(12, 6))
    pivot = df.pivot_table(
        index=["N", "rho"],
        columns=["d", "scenario_id"],
        values="matches_theorem",
        aggfunc="first",
    )
    # Simplified: show mean match rate by (N, rho, d)
    df2 = df.copy()
    df2["matches"] = df2["matches_theorem"].astype(float)
    pt = df2.groupby(["N", "d"])["matches"].mean().unstack(level="d")
    sns_module = None
    try:
        import seaborn as sns
        sns.heatmap(pt, annot=True, fmt=".2f", vmin=0, vmax=1, cmap="RdYlGn",
                    ax=ax, cbar_kws={"label": "Match rate"})
        ax.set_title("Theorem match rate by N and d (Exp 2)")
        plt.tight_layout()
    except Exception:
        ax.set_title("Match rate heatmap (seaborn unavailable)")
    plt.savefig(os.path.join(out_dir, "exp2_match_heatmap.png"), dpi=120)
    plt.close()


def run_exp2() -> pd.DataFrame:
    print("=" * 70)
    print("EXPERIMENT 2 — Auxiliary BM factors and mixed sigma coefficients")
    print("=" * 70)
    summaries = []
    seed = BASE_SEED
    t0 = time.time()

    family_labels = ["A", "B", "C"]
    scenario_count = 0

    meta_cache = {}
    for d in Ds:
        for N in Ns_BY_D[d]:
            words = enumerate_words(N=N, n_letters=2 + d)
            meta_cache[(d, N)] = (words, build_word_metadata(words, LAMBDA_BY_D[d]))

    for d in Ds:
        for N in Ns_BY_D[d]:
            words, meta = meta_cache[(d, N)]
            g_fn = g_constant()
            for rho in RHOS:
                for beta in BETAS:
                    for fam_label in family_labels:
                        sigma = build_sigma_family(meta["word_to_idx"], N, d, beta, fam_label)
                        sc = make_scenario(N, d, rho, beta, fam_label, meta["word_to_idx"], sigma, seed)
                        seed += 1
                        raw = run_scenario(sc, meta, g_fn)
                        summary = summarize_results(sc, raw)
                        summary["beta"] = beta
                        summary["sigma_family"] = fam_label
                        summaries.append(summary)
                        print_scenario_summary(summary)
                        scenario_count += 1

    elapsed = time.time() - t0
    print(f"\nCompleted {scenario_count} scenarios in {elapsed:.1f}s")

    df = build_results_table(summaries)
    csv_path = os.path.join(RESULTS_DIR, "exp2_results.csv")
    df.to_csv(csv_path, index=False)
    print(f"Results saved to {csv_path}")

    try:
        import seaborn as sns
        plot_invariance(df, RESULTS_DIR)
        plot_classification_grid(df, RESULTS_DIR)
        print("Plots saved to results/")
    except Exception as e:
        print(f"Warning: plot generation failed: {e}")

    return df


def check_invariance(df: pd.DataFrame) -> dict:
    """
    For each (N, d, rho, beta) group across sigma families A,B,C:
    check that numerical_class is the same.
    Returns dict with fraction of groups showing invariance.
    """
    groups = df.groupby(["N", "d", "rho", "beta"])
    n_groups = 0
    n_invariant = 0
    for (N, d, rho, beta), grp in groups:
        classes = grp["numerical_class"].unique()
        n_groups += 1
        if len(classes) == 1:
            n_invariant += 1
        else:
            print(f"  NON-INVARIANT: N={N},d={d},rho={rho:+.1f},beta={beta:+.1f}: "
                  f"classes={list(classes)}")
    return {"n_groups": n_groups, "n_invariant": n_invariant,
            "invariance_rate": n_invariant / n_groups if n_groups > 0 else float("nan")}


if __name__ == "__main__":
    df = run_exp2()
    n_match = df["matches_theorem"].sum()
    n_total = df["matches_theorem"].notna().sum()
    print(f"\nTheorem match rate: {n_match}/{n_total} = {n_match/n_total:.2%}" if n_total else "N/A")
    inv = check_invariance(df)
    print(f"Invariance across sigma families: {inv['n_invariant']}/{inv['n_groups']} "
          f"({inv['invariance_rate']:.2%})")
    print("\nDone — results in results/exp2_results.csv")
