"""
Experiment 3: Stationary and random-initial-memory EFM signature models.

Tests that replacing empty deterministic memory with stationary random memory
(approximated via burn-in) does not alter the theorem's martingale classification.

For each scenario, two Xi configurations are compared:
  - 'empty'     : Xi = varnothing (deterministic, Y^w_0=0 for non-empty w)
  - 'stationary': Xi = EFM-signature over [-H,0], approximated by burn-in

The theorem predicts the same classification regardless of Xi type.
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
from src.scenarios import Scenario, build_sigma_pure_leading, compute_expected_class
from src.efm_state import init_state, update_state_original
from src.monte_carlo import run_scenario, simulate_batch
from src.diagnostics import summarize_results, print_scenario_summary, build_results_table
from src.g_functions import g_constant

BASE_SEED = 300
Ns = [1, 2, 3, 4, 5]
RHOS = [-0.8, 0.0, 0.8]
BETAS = [-1.0, 1.0]
T = 1.0
DT = 1.0 / 256  # fine forward grid; theorem class dt-invariant but SLM detection improves
DT_BURN = 1.0 / 32  # coarser step for burn-in — stationarity only needs rough integration
M = 2000
N_BATCHES = 10
THRESHOLDS = [2.0, 4.0, 8.0, 16.0, 32.0]

# EFM damping — must be strictly positive for stationary initialization
LAMBDA_LETTERS = np.array([0.1, 0.2])
LAMBDA_MIN = float(LAMBDA_LETTERS.min())

# Burn-in: exp(-lambda_min*H) ~ e^{-15} << 1e-5; doubled for sensitivity
H_BASE = 15.0 / LAMBDA_MIN           # 150 time units → 4800 steps at DT_BURN=1/32
H_DOUBLE = 2.0 * H_BASE              # 300 units; sensitivity check

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def generate_xi_burnin(
    meta: dict,
    H: float,
    dt: float,
    M: int,
    seed: int,
    d: int = 0,
) -> np.ndarray:
    """
    Approximate stationary Xi via H-length burn-in simulation.

    Starts from zero non-empty coordinates (Y^w_0=0 for |w|>=1, Y^{}_0=1)
    and evolves forward for H time units using the same EFM recursion.
    With strictly positive lambda and large H, the effect of the initial
    zero state decays exponentially and the resulting state is approximately
    stationary under the EFM-signature law.

    Parameters
    ----------
    meta : dict
        Word metadata from build_word_metadata.
    H : float
        Burn-in length in time units.
    dt : float
        Step size for burn-in simulation.
    M : int
        Number of paths (sample size for Xi).
    seed : int
        RNG seed for the burn-in BM.
    d : int
        Number of auxiliary BM dimensions.

    Returns
    -------
    np.ndarray, shape (M, n_words)
        Approximate stationary Xi state for each path.
    """
    n_steps_burn = max(1, int(round(H / dt)))
    sqrt_dt = np.sqrt(dt)
    rng = np.random.default_rng(seed)
    n_words = len(meta["lambda_w"])
    n_letters = 2 + d

    state = init_state(M, n_words)   # Y^{empty}=1, all others=0

    for _ in range(n_steps_burn):
        dW = rng.standard_normal(M) * sqrt_dt
        dZ = rng.standard_normal((M, d)) * sqrt_dt if d > 0 else None
        state = update_state_original(state, meta, dW, dZ, dt)

    # Ensure empty word always = 1
    state[:, 0] = 1.0
    return state


def split_into_batches(xi_all: np.ndarray, batch_sizes: list) -> list:
    """Split (M, n_words) Xi array into per-batch slices."""
    batches = []
    idx = 0
    for sz in batch_sizes:
        batches.append(xi_all[idx: idx + sz].copy())
        idx += sz
    return batches


def make_scenario(
    N: int,
    rho: float,
    beta: float,
    xi_type: str,
    word_to_idx: dict,
    seed: int,
) -> Scenario:
    sigma = build_sigma_pure_leading(word_to_idx, N, beta)
    expected = compute_expected_class(N, rho, sigma, word_to_idx, d=0)
    return Scenario(
        scenario_id=f"exp3_Xi{xi_type}_N{N}_rho{rho:+.2f}_b{beta:+.1f}",
        family="efm",
        T=T,
        dt=DT,
        N=N,
        rho=rho,
        lambda_letters=LAMBDA_LETTERS.copy(),
        g_type="constant",
        sigma=sigma.copy(),
        Xi_type=xi_type,
        path_count=M,
        batch_count=N_BATCHES,
        threshold_grid=THRESHOLDS,
        seed=seed,
        d=0,
        expected_martingale=expected,
    )


def xi_coordinate_summary(xi_all: np.ndarray, word_to_idx: dict, label: str) -> dict:
    """
    Compute mean and std of key Xi coordinates for diagnostics.
    """
    stats = {"label": label}
    for w in [(), (2,), (1,), (2, 2)]:
        if w in word_to_idx:
            col = xi_all[:, word_to_idx[w]]
            stats[f"Xi_{w}_mean"] = float(np.mean(col))
            stats[f"Xi_{w}_std"] = float(np.std(col))
    return stats


def plot_empty_vs_stationary(df: pd.DataFrame, out_dir: str) -> None:
    """Side-by-side comparison of E[S_T] for empty vs stationary Xi."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, N_plot in zip(axes, [2, 3]):
        sub = df[df["N"] == N_plot]
        for xi_type, marker, color in [("empty", "o", "steelblue"), ("stationary", "^", "darkorange")]:
            rows = sub[sub["Xi_type"] == xi_type]
            if rows.empty:
                continue
            expected_mart = rows["expected_martingale"].values
            x = np.arange(len(rows))
            ax.scatter(x[expected_mart == True], rows["mean_ST"].values[expected_mart == True],
                       marker=marker, color=color, s=60, label=f"Xi={xi_type}, th.mart",
                       zorder=4, alpha=0.8)
            ax.scatter(x[expected_mart == False], rows["mean_ST"].values[expected_mart == False],
                       marker=marker, color=color, s=60, facecolors="none",
                       label=f"Xi={xi_type}, th.SLM", zorder=4, alpha=0.8)
            for i, (_, row) in enumerate(rows.iterrows()):
                ax.vlines(x[i], row["ci_lower_ST"], row["ci_upper_ST"],
                          colors=color, alpha=0.4, linewidth=1.5)
        ax.axhline(1.0, color="gray", linestyle="--", linewidth=1)
        ax.set_title(f"E[S_T] — N={N_plot}, empty vs stationary Xi")
        ax.set_xlabel("Scenario index")
        ax.set_ylabel("E[S_T]")
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "exp3_empty_vs_stationary.png"), dpi=120)
    plt.close()


def plot_pn_comparison(df: pd.DataFrame, out_dir: str) -> None:
    """Compare p_hit_32 between empty and stationary Xi."""
    fig, ax = plt.subplots(figsize=(10, 5))
    sub_empty = df[df["Xi_type"] == "empty"].reset_index()
    sub_stat = df[df["Xi_type"] == "stationary"].reset_index()
    # Match by (N, rho, beta)
    if "beta" not in sub_empty.columns:
        sub_empty["beta"] = sub_empty["scenario_id"].str.extract(r"_b([+-]?\d+\.\d+)").astype(float)
        sub_stat["beta"] = sub_stat["scenario_id"].str.extract(r"_b([+-]?\d+\.\d+)").astype(float)

    p32_col = "p_hit_32.0" if "p_hit_32.0" in df.columns else "p_hit_32"
    merged = pd.merge(
        sub_empty[["N", "rho", "expected_martingale", p32_col]].rename(columns={p32_col: "p32_empty"}),
        sub_stat[["N", "rho", "expected_martingale", p32_col]].rename(columns={p32_col: "p32_stat"}),
        on=["N", "rho", "expected_martingale"],
        suffixes=("_e", "_s"),
    ).dropna()

    colors = merged["expected_martingale"].map({True: "steelblue", False: "firebrick"})
    ax.scatter(merged["p32_empty"], merged["p32_stat"], c=colors, s=60, alpha=0.8, zorder=3)
    lim = max(merged[["p32_empty", "p32_stat"]].max().max() * 1.05, 0.01)
    ax.plot([0, lim], [0, lim], "k--", linewidth=0.8, label="y=x")
    ax.set_xlabel("P(|U|≥32) — empty Xi")
    ax.set_ylabel("P(|U|≥32) — stationary Xi")
    ax.set_title("Explosion probability: empty vs stationary Xi")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "exp3_pn_empty_vs_stationary.png"), dpi=120)
    plt.close()


def run_exp3() -> pd.DataFrame:
    print("=" * 70)
    print("EXPERIMENT 3 — Stationary and random initial memory (d=0)")
    print("=" * 70)
    summaries = []
    seed = BASE_SEED
    t0 = time.time()
    scenario_count = 0

    meta_cache = {}
    for N in Ns:
        words = enumerate_words(N=N, n_letters=2)
        meta_cache[N] = (words, build_word_metadata(words, LAMBDA_LETTERS))

    xi_stats_list = []

    g_fn = g_constant()

    for N in Ns:
        words, meta = meta_cache[N]

        # ---- Generate approximate stationary Xi for all M paths ----
        print(f"\n  Generating stationary Xi for N={N} (H={H_BASE:.1f}, dt={DT:.4f})...")
        xi_seed = seed
        seed += 1
        xi_all = generate_xi_burnin(meta, H=H_BASE, dt=DT_BURN, M=M, seed=xi_seed, d=0)

        # Record Xi statistics
        xi_stats_list.append(xi_coordinate_summary(xi_all, meta["word_to_idx"], f"N={N}_H={H_BASE:.0f}"))

        # Burn-in sensitivity: H_DOUBLE
        xi_2h = generate_xi_burnin(meta, H=H_DOUBLE, dt=DT_BURN, M=M, seed=xi_seed + 10000, d=0)
        xi_stats_list.append(xi_coordinate_summary(xi_2h, meta["word_to_idx"], f"N={N}_H={H_DOUBLE:.0f}"))

        # Batch sizes and Xi batches
        base_M = M // N_BATCHES
        rem = M % N_BATCHES
        batch_sizes = [base_M + (1 if i < rem else 0) for i in range(N_BATCHES)]
        xi_batches = split_into_batches(xi_all, batch_sizes)

        for rho in RHOS:
            for beta in BETAS:
                # ---- Empty Xi baseline ----
                sc_empty = make_scenario(N, rho, beta, "empty", meta["word_to_idx"], seed)
                seed += 1
                raw_empty = run_scenario(sc_empty, meta, g_fn, Xi_states=None)
                s_empty = summarize_results(sc_empty, raw_empty)
                s_empty["beta"] = beta
                summaries.append(s_empty)
                print_scenario_summary(s_empty)
                scenario_count += 1

                # ---- Stationary Xi ----
                sc_stat = make_scenario(N, rho, beta, "stationary", meta["word_to_idx"], seed)
                seed += 1
                raw_stat = run_scenario(sc_stat, meta, g_fn, Xi_states=xi_batches)
                s_stat = summarize_results(sc_stat, raw_stat)
                s_stat["beta"] = beta
                summaries.append(s_stat)
                print_scenario_summary(s_stat)
                scenario_count += 1

    elapsed = time.time() - t0
    print(f"\nCompleted {scenario_count} scenarios in {elapsed:.1f}s")

    df = build_results_table(summaries)
    csv_path = os.path.join(RESULTS_DIR, "exp3_results.csv")
    df.to_csv(csv_path, index=False)
    print(f"Results saved to {csv_path}")

    # Save Xi statistics
    xi_stats_df = pd.DataFrame(xi_stats_list)
    xi_stats_df.to_csv(os.path.join(RESULTS_DIR, "exp3_xi_statistics.csv"), index=False)

    # Plots
    try:
        plot_empty_vs_stationary(df, RESULTS_DIR)
        plot_pn_comparison(df, RESULTS_DIR)
        print("Plots saved to results/")
    except Exception as e:
        print(f"Warning: plots failed: {e}")

    return df


def check_xi_robustness(df: pd.DataFrame) -> dict:
    """Check that classification is same for empty vs stationary Xi."""
    key_cols = ["N", "rho", "beta"]
    empty_df = df[df["Xi_type"] == "empty"][key_cols + ["numerical_class"]].reset_index(drop=True)
    stat_df = df[df["Xi_type"] == "stationary"][key_cols + ["numerical_class"]].reset_index(drop=True)
    merged = pd.merge(
        empty_df.rename(columns={"numerical_class": "class_empty"}),
        stat_df.rename(columns={"numerical_class": "class_stat"}),
        on=key_cols,
    )
    n = len(merged)
    n_match = int((merged["class_empty"] == merged["class_stat"]).sum())
    return {"n_compared": n, "n_match": n_match,
            "robustness_rate": n_match / n if n > 0 else float("nan")}


if __name__ == "__main__":
    df = run_exp3()
    n_match = int(df["matches_theorem"].sum())
    n_total = int(df["matches_theorem"].notna().sum())
    print(f"\nTheorem match rate: {n_match}/{n_total} = {n_match/n_total:.2%}" if n_total else "N/A")
    rob = check_xi_robustness(df)
    print(f"Xi robustness (empty vs stationary class match): "
          f"{rob['n_match']}/{rob['n_compared']} = {rob['robustness_rate']:.2%}")
    print("\nDone — results in results/exp3_results.csv")
