"""
Diagnostics, aggregation, and classification utilities.
"""
import numpy as np
import pandas as pd
from typing import List, Dict
from src.scenarios import Scenario


def summarize_results(scenario: Scenario, raw: dict) -> dict:
    """
    Compute summary statistics from raw batch results.
    Returns dict suitable for building a results DataFrame.
    """
    M = int(len(raw["S_T"]))
    ci_lower_ST, ci_upper_ST = raw["ci_ST"]
    p_n: np.ndarray = raw["p_n"]                # (n_thresh,)
    p_n_ci_lower, p_n_ci_upper = raw["p_n_ci"]  # each (n_thresh,)
    max_U: np.ndarray = raw["max_U"]

    summary: Dict = {
        # Scenario identity
        "scenario_id": scenario.scenario_id,
        "family": scenario.family,
        "N": scenario.N,
        "rho": scenario.rho,
        "T": scenario.T,
        "dt": scenario.dt,
        "g_type": scenario.g_type,
        "d": scenario.d,
        "Xi_type": scenario.Xi_type,
        "seed": scenario.seed,
        "M": M,
        # E[S_T]
        "mean_ST": raw["mean_ST"],
        "std_ST": raw["std_ST"],
        "ci_lower_ST": float(ci_lower_ST),
        "ci_upper_ST": float(ci_upper_ST),
        # U-process summary
        "mean_max_U": float(np.mean(max_U)),
        "p95_max_U": float(np.percentile(max_U, 95)),
        "max_max_U": float(np.max(max_U)),
        # Classification
        "numerical_class": raw["numerical_class"],
        "expected_martingale": scenario.expected_martingale,
        "matches_theorem": raw.get("matches_theorem"),
    }

    # Per-threshold hit probabilities and their CIs
    for k, thr in enumerate(scenario.threshold_grid):
        col = f"p_hit_{thr}"
        summary[col] = float(p_n[k]) if k < len(p_n) else float("nan")
        summary[f"{col}_ci_lower"] = (
            float(p_n_ci_lower[k]) if k < len(p_n_ci_lower) else float("nan")
        )
        summary[f"{col}_ci_upper"] = (
            float(p_n_ci_upper[k]) if k < len(p_n_ci_upper) else float("nan")
        )

    return summary


def classify_numerical(p_n_large: float, ci_upper_ST: float) -> str:
    """
    Classify as 'martingale_consistent' or 'slm_consistent' or 'ambiguous'.

    p_n_large: P(|U_t| hits largest threshold) estimated from MC
    ci_upper_ST: upper 95% CI bound for E[S_T]

    Rules:
      martingale_consistent : p_n_large < 0.05  AND  ci_upper_ST >= 0.999
      slm_consistent        : p_n_large > 0.10  OR   ci_upper_ST <  0.999
      ambiguous             : otherwise
    """
    if p_n_large < 0.05 and ci_upper_ST >= 0.999:
        return "martingale_consistent"
    if p_n_large > 0.10 or ci_upper_ST < 0.999:
        return "slm_consistent"
    return "ambiguous"


def build_results_table(summaries: List[dict]) -> pd.DataFrame:
    """Stack summaries into a results DataFrame."""
    return pd.DataFrame(summaries)


def print_scenario_summary(summary: dict) -> None:
    """Pretty-print a scenario summary to stdout."""
    sep = "-" * 60
    print(sep)
    print(f"Scenario : {summary.get('scenario_id', 'N/A')}")
    print(
        f"  family={summary.get('family')}, N={summary.get('N')}, "
        f"rho={summary.get('rho')}, g_type={summary.get('g_type')}, "
        f"d={summary.get('d')}"
    )
    print(f"  M={summary.get('M')}, T={summary.get('T')}, dt={summary.get('dt')}")
    print()
    mean_ST = summary.get("mean_ST", float("nan"))
    std_ST = summary.get("std_ST", float("nan"))
    ci_lo = summary.get("ci_lower_ST", float("nan"))
    ci_hi = summary.get("ci_upper_ST", float("nan"))
    print(f"  E[S_T]  = {mean_ST:.5f}  ±  {std_ST:.5f}")
    print(f"  95% CI  : [{ci_lo:.5f}, {ci_hi:.5f}]")
    print()

    # Threshold hit probabilities
    for key, val in summary.items():
        if key.startswith("p_hit_") and not key.endswith(("_ci_lower", "_ci_upper")):
            thr_str = key[len("p_hit_"):]
            ci_lo_p = summary.get(f"{key}_ci_lower", float("nan"))
            ci_hi_p = summary.get(f"{key}_ci_upper", float("nan"))
            print(
                f"  P(|U| >= {thr_str:>8}) = {val:.4f}  "
                f"CI: [{ci_lo_p:.4f}, {ci_hi_p:.4f}]"
            )

    print()
    mean_max = summary.get("mean_max_U", float("nan"))
    p95_max = summary.get("p95_max_U", float("nan"))
    max_max = summary.get("max_max_U", float("nan"))
    print(
        f"  max |U| : mean={mean_max:.3f}, p95={p95_max:.3f}, max={max_max:.3f}"
    )
    print()

    num_cls = summary.get("numerical_class", "N/A")
    print(f"  Numerical class : {num_cls}")

    exp_mart = summary.get("expected_martingale")
    if exp_mart is not None:
        theorem_str = "martingale" if exp_mart else "strict local martingale"
        print(f"  Theorem predicts: {theorem_str}")
        matches = summary.get("matches_theorem")
        match_str = str(matches) if matches is not None else "N/A"
        print(f"  Matches theorem : {match_str}")
    print(sep)
