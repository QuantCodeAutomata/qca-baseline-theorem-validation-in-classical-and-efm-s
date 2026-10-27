# Repository: EFM-Signature Monte Carlo

## Overview
Numerical study of the martingale / strict-local-martingale (SLM) dichotomy for
EFM (Exponential Functional of a Marked process) / path-signature driven stochastic
volatility models.

## Source layout (`src/`)
| Module | Purpose |
|---|---|
| `words.py` | BFS word enumeration + metadata (parent, Ito-corr index, lambda sums) |
| `efm_state.py` | Vectorised Euler-Maruyama for original & auxiliary signature state |
| `g_functions.py` | Factory functions for g(t): constant, sinusoidal, forward-variance |
| `scenarios.py` | `Scenario` dataclass + Theorem-3.3 classifier + scenario factories |
| `monte_carlo.py` | `simulate_batch` + `run_scenario` (multi-batch aggregation) |
| `diagnostics.py` | Summary stats, classification, DataFrame builder, pretty-printer |

## Key design decisions

### words.py
- `enumerate_words(N, n_letters)` returns list starting with `()` (empty word), then
  all words of length 1, 2, …, N in lexicographic-within-level (BFS) order.
- `ito_corr_idx[w]` is the **grandparent** index iff `w[-1] >= 2` AND `w[-2] == w[-1]`,
  else `-1`.  Encodes the Ito–Stratonovich correction `+0.5 * Y^{grandparent} dt`.
- `lambda_w[w]` = `sum_{j in w} lambda_letters[j-1]`.

### efm_state.py
- State array shape: `(M, num_words)`.  Column 0 is always the empty-word coordinate
  and is kept equal to 1 throughout.
- Vectorisation strategy: pre-compute float64 masks for letter-1, letter-2, ito-correction;
  small loop (d iterations) for letter-j words with j ≥ 3.
- Safe parent / ito indexing: `np.where(idx >= 0, idx, 0)` to avoid negative fancy indices;
  masks zero out contributions of the empty-word's "parent".
- Explosion suppression: `np.clip(new_state, -1e15, 1e15)` after each step, then reset
  column 0 to 1.0.

### monte_carlo.py
- **Original model**: state driven by `dW`; log-price updated via `logS += Σ*dB - 0.5Σ²dt`
  where `dB = ρ dW + √(1-ρ²) dW_perp`.
- **Auxiliary model**: state driven by `dX = μ dt + dW` where `μ = ρ * g * <σ, Y^{aux}>`.
  Tracks `U_t = Y^{(2)}_{aux}` for explosion detection.
- Seeds per batch: `scenario.seed + batch_id * 997` for reproducibility.
- `run_scenario` distributes `path_count` evenly across `batch_count` batches (remainder
  assigned to early batches); provides batch-mean CI for hit probabilities.

### scenarios.py
- `make_exp1_scenarios` always builds sigma via `build_sigma_pure_leading` for each
  `(N, beta)` pair; `sigma_lookup` parameter is accepted for API compatibility but
  not used in experiment-1 scenarios.
- `lambda_letters = zeros(2)` is used as default for experiment-1 (undamped case).

### Classification rules
| Criterion | Class |
|---|---|
| `p_n_large < 0.05` AND `ci_lower ≤ 1 ≤ ci_upper` | `martingale_consistent` |
| `p_n_large > 0.10` OR `ci_upper < 0.999` | `slm_consistent` |
| otherwise | `ambiguous` |

`classify_numerical(p_n_large, ci_upper_ST)` uses only the upper CI bound (simpler
public API); `run_scenario` uses both bounds for full CI check.

## Dependencies
- Python ≥ 3.10, numpy, pandas (all standard; no optional extras required).
- No GPU / Cython acceleration; fully CPU-based numpy vectorisation.
