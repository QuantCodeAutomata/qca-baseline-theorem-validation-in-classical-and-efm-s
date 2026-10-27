"""
Scenario configuration dataclass and factory functions.
"""
import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


@dataclass
class Scenario:
    scenario_id: str
    family: str           # 'classical' or 'efm'
    T: float
    dt: float
    N: int
    rho: float
    lambda_letters: np.ndarray  # per-letter damping, shape (n_letters,)
    g_type: str           # 'constant', 'sinusoidal', 'forward_variance'
    sigma: np.ndarray     # coefficient vector, shape (num_words,)
    Xi_type: str          # 'empty'
    path_count: int
    batch_count: int
    threshold_grid: List[float]
    seed: int
    d: int                # number of auxiliary BM factors (n_letters = 2 + d)
    # Derived
    expected_martingale: Optional[bool] = None  # from Theorem 3.3

    @property
    def n_letters(self) -> int:
        return 2 + self.d

    @property
    def n_steps(self) -> int:
        return int(round(self.T / self.dt))


def compute_expected_class(
    N: int, rho: float, sigma: np.ndarray, word_to_idx: dict, d: int
) -> bool:
    """
    Theorem 3.3 prediction: S is martingale iff N=1 or rho=0,
    or (N>=2 and N odd and rho*sigma^{2^{otimes N}} < 0).
    Returns True if martingale, False if strict local martingale.
    sigma^{2^{otimes N}} is the coefficient of word (2,2,...,2) of length N.
    """
    if N == 1 or abs(rho) < 1e-10:
        return True

    top_word = tuple([2] * N)
    if top_word not in word_to_idx:
        return True  # word not in vocabulary => coefficient is 0 => martingale

    leading_coeff = sigma[word_to_idx[top_word]]
    return (N % 2 == 1) and (rho * leading_coeff < 0)


def build_sigma_pure_leading(word_to_idx: dict, N: int, beta: float) -> np.ndarray:
    """sigma = beta * e_{2^{otimes N}}."""
    sigma = np.zeros(len(word_to_idx), dtype=np.float64)
    top_word = tuple([2] * N)
    if top_word in word_to_idx:
        sigma[word_to_idx[top_word]] = beta
    return sigma


def build_sigma_mixed(
    word_to_idx: dict, N: int, beta: float, d: int, coeffs: Dict[Tuple, float]
) -> np.ndarray:
    """Build sigma from explicit word->coefficient dict plus the leading term."""
    sigma = np.zeros(len(word_to_idx), dtype=np.float64)
    # Place leading term first so explicit coeffs can override if needed
    top_word = tuple([2] * N)
    if top_word in word_to_idx:
        sigma[word_to_idx[top_word]] = beta
    for word, coeff in coeffs.items():
        if word in word_to_idx:
            sigma[word_to_idx[word]] = coeff
    return sigma


def make_exp1_scenarios(
    word_to_idx: dict,
    sigma_lookup: np.ndarray,
    Ns: List[int],
    rhos: List[float],
    betas: List[float],
    families: List[str],
    g_types: List[str],
    T: float,
    dt: float,
    M: int,
    n_batches: int,
    thresholds: List[float],
    base_seed: int,
) -> List[Scenario]:
    """Factory: generate all experiment-1 scenarios (d=0, Xi=empty).

    ``word_to_idx`` must cover all words up to max(Ns) for n_letters=2.
    For each (N, beta) sigma is built via ``build_sigma_pure_leading``; any
    words of length > N receive zero weight automatically.
    ``sigma_lookup`` is accepted for API compatibility but not used here.
    """
    d = 0
    n_letters = 2  # d=0
    lambda_letters = np.zeros(n_letters, dtype=np.float64)

    scenarios: List[Scenario] = []
    seed = base_seed

    for N in Ns:
        for rho in rhos:
            for beta in betas:
                sigma = build_sigma_pure_leading(word_to_idx, N, beta)
                expected = compute_expected_class(N, rho, sigma, word_to_idx, d)

                for family in families:
                    for g_type in g_types:
                        scenario_id = (
                            f"exp1_N{N}_rho{rho:+.3f}_beta{beta:+.3f}"
                            f"_{family}_{g_type}"
                        )
                        scen = Scenario(
                            scenario_id=scenario_id,
                            family=family,
                            T=T,
                            dt=dt,
                            N=N,
                            rho=rho,
                            lambda_letters=lambda_letters.copy(),
                            g_type=g_type,
                            sigma=sigma.copy(),
                            Xi_type="empty",
                            path_count=M,
                            batch_count=n_batches,
                            threshold_grid=list(thresholds),
                            seed=seed,
                            d=d,
                            expected_martingale=expected,
                        )
                        scenarios.append(scen)
                        seed += 1

    return scenarios
