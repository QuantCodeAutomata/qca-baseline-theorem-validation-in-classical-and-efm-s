# Baseline Theorem Validation in Classical and EFM Signature Volatility Models

## Overview

This repository numerically validates **Theorem 3.3** for EFM (Exponential Forgetting Memory)
signature stochastic volatility models. The theorem classifies the asset price process
`S_t` as a **true martingale** or a **strict local martingale** depending solely on:

- Truncation order parity `N` (odd vs even)
- Sign of `ρ × σ^{2⊗N}` (correlation × leading signature coefficient)

The theorem is robust to EFM damping (`λ > 0`), auxiliary Brownian factors (`d > 0`),
lower-order signature coefficients, nonconstant time-scaling `g(t)`, and random initial
memory `Ξ`.

## Four Experiments

| ID | Title | Key Test |
|----|-------|---------|
| Exp 1 | Baseline validation (`d=0`, `Ξ=∅`) | Classical (`λ=0`) & EFM (`λ>0`) |
| Exp 2 | Auxiliary BM factors & mixed coefficients | `d ∈ {1,2}`, mixed `σ` |
| Exp 3 | Stationary/random initial memory | Burn-in approximation of `Ξ = Ŷ_{-∞,0}^λ` |
| Exp 4 | Nonconstant `g(t)` robustness | Sinusoidal + forward-variance-adjusted `g(t)` |

## Theorem 3.3 Classification

| Condition | Martingale? |
|-----------|-------------|
| `N = 1` | ✓ Yes |
| `ρ = 0` | ✓ Yes |
| `N ≥ 2`, `ρ ≠ 0`, `N` odd, `ρ·σ^{2⊗N} < 0` | ✓ Yes |
| All other `N ≥ 2`, `ρ ≠ 0` cases | ✗ Strict Local Martingale |

## Numerical Diagnostics

1. **Auxiliary explosion criterion** (Theorem 3.7): `P(τ^U_n ≤ T)` for thresholds `n ∈ {2,4,8,16,32}`
2. **Direct price estimate**: `E[S_T]` vs 1 with 95% CIs

## Repository Structure

```
src/           Core modules (words, EFM state, Monte Carlo, diagnostics)
exp/           Experiment runners (exp1.py – exp4.py)
tests/         pytest test suite
data/          (Empty — no empirical data used; all drivers are simulated)
results/       Tables, plots, RESULTS.md summary
```

## Quick Start

```bash
pip install -r requirements.txt

# Run experiments
python exp/exp1.py
python exp/exp2.py
python exp/exp3.py
python exp/exp4.py

# Run tests
pytest tests/ -v
```

## Key Implementation Notes

- **Itô-form Euler-Maruyama** with analytically derived Stratonovich corrections
- **Vectorized** over Monte Carlo paths (`numpy` arrays of shape `(M, num_words)`)
- **Log-space** tracking of price to prevent overflow
- Words stored as `tuple[int]` in breadth-first order; word `(2,2,...,2)` of length `N` is the leading term

## Results

See `results/RESULTS.md` for full classification tables and plots.
