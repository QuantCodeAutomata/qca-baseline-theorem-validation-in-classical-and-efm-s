"""
Experiment 4: Forward-variance-adjusted time scaling and bounded nonconstant g(t).

Tests Theorem 3.3's invariance to the shape of the deterministic time-scaling
function g(t), including:
  (a) constant g(t) = 1
  (b) sinusoidal g(t) = 1 + 0.25*sin(2*pi*t/T)  [bounded positive, min=0.75]
  (c) forward-variance-adjusted g(t) = sqrt(xi_0(t)) / sqrt(m2(t))
      where m2(t) = E[<sigma, Y_t^lambda>^2] estimated by pilot MC
      and xi_0(t) = 0.04*(1 + 0.5*t) is a prescribed forward-variance curve

The theorem predicts the same classification regardless of g shape as long
as g is strictly positive and bounded on [0,T].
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
from src.efm_state import init_state, eval_linear_form, update_state_original
from src.monte_carlo import run_scenario
from src.diagnostics import summarize_results, print_scenario_summary, build_results_table
from src.g_functions import g_constant, g_sinusoidal, g_forward_variance

BASE_SEED = 400
Ns = [1, 2, 3, 4, 5]
RHOS = [-0.8, 0.0, 0.8]
BETAS = [-1.0, 1.0]
T = 1.0
DT = 1.0 / 256  # fine grid matches exp1/exp2 for dt-convergence comparability
M = 2000
N_BATCHES = 10
THRESHOLDS = [2.0, 4.0, 8.0, 16.0, 32.0]

LAMBDA_LETTERS = np.array([0.1, 0.2])  # EFM damping — lowered for T=1 detectability

# Pilot MC for forward-variance estimation
PILOT_M = 3000
PILOT_SEED = 999

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def xi0_func(t: np.ndarray) -> np.ndarray:
    """Forward variance curve: xi_0(t) = 0.04*(1 + 0.5*t). Always positive on [0,T]."""
    return 0.04 * (1.0 + 0.5 * np.asarray(t, dtype=np.float64))


def estimate_m2_pilot(
    meta: dict,
    sigma: np.ndarray,
    t_grid: np.ndarray,
    dt: float,
    M_pilot: int,
    seed: int,
    d: int = 0,
) -> np.ndarray:
    """
    Pilot Monte Carlo to estimate m2(t_k) = E[<sigma, Y_t^lambda>^2] at each t_k.

    Uses g=1 for the pilot (since m2 is for the unnormalized process).
    Returns array of shape (len(t_grid),) with m2 estimates.
    """
    n_steps = len(t_grid) - 1
    sqrt_dt = np.sqrt(dt)
    rng = np.random.default_rng(seed)
    n_words = len(meta["lambda_w"])

    state = init_state(M_pilot, n_words)
    m2 = np.zeros(len(t_grid), dtype=np.float64)
    m2[0] = float(np.mean(eval_linear_form(state, sigma) ** 2))

    for k in range(n_steps):
        dW = rng.standard_normal(M_pilot) * sqrt_dt
        dZ = rng.standard_normal((M_pilot, d)) * sqrt_dt if d > 0 else None
        state = update_state_original(state, meta, dW, dZ, dt)
        lf = eval_linear_form(state, sigma)
        m2[k + 1] = float(np.mean(lf ** 2))

    return m2


def build_g_forward_variance(
    meta: dict,
    sigma: np.ndarray,
    T: float,
    dt: float,
    N_steps: int,
    seed: int,
    d: int = 0,
) -> callable:
    """
    Build the forward-variance-adjusted g(t).

    1. Run pilot MC to estimate m2(t) = E[<sigma, Y_t>^2] with g=1.
    2. Compute g_fv(t) = sqrt(xi_0(t)) / sqrt(m2(t)).
    3. Return an interpolating callable.
    """
    t_grid = np.linspace(0.0, T, N_steps + 1)
    m2 = estimate_m2_pilot(meta, sigma, t_grid, dt, PILOT_M, seed, d=d)
    xi0 = xi0_func(t_grid)
    # Clip m2 from below to avoid division by zero
    m2 = np.maximum(m2, 1e-12)
    g_vals = np.sqrt(xi0) / np.sqrt(m2)
    # Ensure positivity of g
    g_vals = np.maximum(g_vals, 1e-4)
    return g_forward_variance(m2_grid=m2, t_grid=t_grid, xi0_grid=xi0)


def make_scenario(
    N: int,
    rho: float,
    beta: float,
    g_type: str,
    word_to_idx: dict,
    seed: int,
) -> Scenario:
    sigma = build_sigma_pure_leading(word_to_idx, N, beta)
    expected = compute_expected_class(N, rho, sigma, word_to_idx, d=0)
    return Scenario(
        scenario_id=f"exp4_gtype_{g_type}_N{N}_rho{rho:+.2f}_b{beta:+.1f}",
        family="efm",
        T=T,
        dt=DT,
        N=N,
        rho=rho,
        lambda_letters=LAMBDA_LETTERS.copy(),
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


def plot_g_comparison(df: pd.DataFrame, out_dir: str) -> None:
    """Compare E[S_T] and p_hit_32 across g types for fixed N and rho."""
    g_types = ["constant", "sinusoidal", "forward_variance"]
    colors = {"constant": "steelblue", "sinusoidal": "darkorange", "forward_variance": "seagreen"}
    p32_col = "p_hit_32.0" if "p_hit_32.0" in df.columns else "p_hit_32"

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    ax0, ax1 = axes

    for g_type in g_types:
        sub = df[df["g_type"] == g_type]
        mart = sub[sub["expected_martingale"] == True]
        slm = sub[sub["expected_martingale"] == False]
        c = colors[g_type]
        if len(mart):
            ax0.scatter(mart["N"] + 0.05 * g_types.index(g_type),
                        mart["mean_ST"], color=c, s=60, label=f"{g_type}(mart)", alpha=0.8)
        if len(slm):
            ax0.scatter(slm["N"] + 0.05 * g_types.index(g_type),
                        slm["mean_ST"], color=c, s=60, marker="^", label=f"{g_type}(SLM)", alpha=0.8)

        x_vals = mart["N"].values + 0.05 * g_types.index(g_type)
        if len(mart) and p32_col in mart.columns:
            ax1.scatter(mart["N"] + 0.05 * g_types.index(g_type),
                        mart[p32_col], color=c, s=60, alpha=0.8)
        if len(slm) and p32_col in slm.columns:
            ax1.scatter(slm["N"] + 0.05 * g_types.index(g_type),
                        slm[p32_col], color=c, s=60, marker="^", alpha=0.8)

    ax0.axhline(1.0, color="gray", linestyle="--", linewidth=1)
    ax0.set_title("E[S_T] vs N — by g type")
    ax0.set_xlabel("N")
    ax0.set_ylabel("E[S_T]")
    ax0.set_xticks(Ns)
    ax0.legend(fontsize=6, ncol=2)
    ax0.grid(True, alpha=0.3)

    ax1.set_title("P(|U|≥32) vs N — by g type")
    ax1.set_xlabel("N")
    ax1.set_ylabel("P(|U|≥32)")
    ax1.set_yscale("log")
    ax1.set_ylim(1e-4, 1.1)
    ax1.set_xticks(Ns)
    ax1.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "exp4_g_comparison.png"), dpi=120)
    plt.close()


def plot_xi0_fit(t_grid: np.ndarray, m2: np.ndarray, g_fv: np.ndarray,
                 out_dir: str, N: int) -> None:
    """Plot xi_0(t) vs estimated m2(t)*g_fv(t)^2 to check forward-variance calibration."""
    xi0 = xi0_func(t_grid)
    g_sq = g_fv ** 2
    fitted = m2 * g_sq
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(t_grid, xi0, "k-", label="xi_0(t) target", linewidth=2)
    ax.plot(t_grid, fitted, "r--", label="m2(t)*g_fv(t)^2 fitted", linewidth=2)
    ax.plot(t_grid, m2, "b:", label="m2(t) pilot (g=1)", linewidth=1.5)
    ax.set_title(f"Forward-variance fit — N={N}")
    ax.set_xlabel("t")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"exp4_fwdvar_fit_N{N}.png"), dpi=120)
    plt.close()


def run_exp4() -> pd.DataFrame:
    print("=" * 70)
    print("EXPERIMENT 4 — Nonconstant g(t) and forward-variance adjustment")
    print("=" * 70)
    summaries = []
    seed = BASE_SEED
    t0_total = time.time()
    scenario_count = 0

    meta_cache = {}
    for N in Ns:
        words = enumerate_words(N=N, n_letters=2)
        meta_cache[N] = (words, build_word_metadata(words, LAMBDA_LETTERS))

    g_fn_map = {
        "constant": g_constant,
        "sinusoidal": g_sinusoidal,
    }

    for N in Ns:
        words, meta = meta_cache[N]
        n_steps = int(round(T / DT))
        t_grid = np.linspace(0.0, T, n_steps + 1)

        # Build forward-variance g for each (N, beta) pair
        # We use one representative sigma for the pilot (beta=1, N)
        sigma_pilot = build_sigma_pure_leading(meta["word_to_idx"], N, 1.0)
        pilot_seed = PILOT_SEED + N * 100
        print(f"\n  Pilot MC for forward-variance g (N={N})...")
        t_pilot = time.time()
        m2_est = estimate_m2_pilot(meta, sigma_pilot, t_grid, DT, PILOT_M, pilot_seed, d=0)
        xi0 = xi0_func(t_grid)
        m2_safe = np.maximum(m2_est, 1e-12)
        g_fv_vals = np.sqrt(xi0) / np.sqrt(m2_safe)
        g_fv_vals = np.maximum(g_fv_vals, 1e-4)
        g_fv_fn = g_forward_variance(m2_grid=m2_safe, t_grid=t_grid, xi0_grid=xi0)
        print(f"    Done in {time.time() - t_pilot:.2f}s. g_fv range: [{g_fv_vals.min():.3f}, {g_fv_vals.max():.3f}]")

        # Save forward-variance fit plot
        try:
            plot_xi0_fit(t_grid, m2_est, g_fv_vals, RESULTS_DIR, N)
        except Exception as e:
            print(f"    Warning: fwdvar plot failed: {e}")

        for rho in RHOS:
            for beta in BETAS:
                sigma = build_sigma_pure_leading(meta["word_to_idx"], N, beta)

                for g_type, g_builder in [("constant", g_constant),
                                           ("sinusoidal", g_sinusoidal),
                                           ("forward_variance", None)]:
                    g_fn = g_fv_fn if g_type == "forward_variance" else g_builder(T=T)

                    sc = make_scenario(N, rho, beta, g_type, meta["word_to_idx"], seed)
                    seed += 1
                    raw = run_scenario(sc, meta, g_fn)
                    summary = summarize_results(sc, raw)
                    summary["beta"] = beta
                    summaries.append(summary)
                    print_scenario_summary(summary)
                    scenario_count += 1

    elapsed = time.time() - t0_total
    print(f"\nCompleted {scenario_count} scenarios in {elapsed:.1f}s")

    df = build_results_table(summaries)
    csv_path = os.path.join(RESULTS_DIR, "exp4_results.csv")
    df.to_csv(csv_path, index=False)
    print(f"Results saved to {csv_path}")

    try:
        plot_g_comparison(df, RESULTS_DIR)
        print("Plots saved to results/")
    except Exception as e:
        print(f"Warning: plots failed: {e}")

    return df


def check_g_invariance(df: pd.DataFrame) -> dict:
    """
    For each (N, rho, beta) group across g types, check classification invariance.
    """
    groups = df.groupby(["N", "rho", "beta"])
    n_groups = 0
    n_invariant = 0
    for key, grp in groups:
        classes = grp["numerical_class"].unique()
        n_groups += 1
        if len(classes) == 1:
            n_invariant += 1
        else:
            print(f"  NON-INVARIANT N={key[0]}, rho={key[1]:+.1f}, beta={key[2]:+.1f}: "
                  f"{list(classes)}")
    return {"n_groups": n_groups, "n_invariant": n_invariant,
            "invariance_rate": n_invariant / n_groups if n_groups else float("nan")}


if __name__ == "__main__":
    df = run_exp4()
    n_match = int(df["matches_theorem"].sum())
    n_total = int(df["matches_theorem"].notna().sum())
    print(f"\nTheorem match rate: {n_match}/{n_total} = {n_match/n_total:.2%}" if n_total else "N/A")
    inv = check_g_invariance(df)
    print(f"g-invariance (same class across g types): "
          f"{inv['n_invariant']}/{inv['n_groups']} = {inv['invariance_rate']:.2%}")
    print("\nDone — results in results/exp4_results.csv")
