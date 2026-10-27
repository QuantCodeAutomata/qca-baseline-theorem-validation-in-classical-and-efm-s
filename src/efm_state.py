"""
EFM-signature state simulator using Ito-form Euler-Maruyama discretization.

The truncated EFM-signature state Y = (Y^w)_{|w|<=N} satisfies:
  Y^{empty} = 1  (always)
  dY^w = -lam_w*Y^w dt + Y^{parent(w)} dt    if last_letter(w) == 1 (time append)
  dY^w = (-lam_w*Y^w + ito_corr) dt + Y^{parent(w)} dX_j  if last_letter(w) == j >= 2

where ito_corr = 0.5 * Y^{parent(parent(w))} if parent(w) also ends in j, else 0.

For the original model: X_2 = W (standard BM), X_j = Z^{j-2} for j>=3.
For the auxiliary model: X_2 = X (= rho*int mu ds + W), X_j = Z^{j-2} for j>=3.

Vectorized over M paths: state arrays have shape (M, num_words).
"""
import numpy as np
from typing import Optional


def init_state(M: int, num_words: int) -> np.ndarray:
    """Initialize state: Y^empty=1, all others=0. Shape (M, num_words)."""
    state = np.zeros((M, num_words), dtype=np.float64)
    state[:, 0] = 1.0
    return state


def eval_linear_form(state: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """Compute <sigma, state> = sum_w sigma_w * Y^w. Returns shape (M,)."""
    return state @ sigma


def _make_masks(meta: dict):
    """Pre-extract float64 masks and safe indices from metadata."""
    last_letter = meta["last_letter"]
    ito_corr_idx = meta["ito_corr_idx"]
    parent_idx = meta["parent_idx"]

    safe_parent_idx = np.where(parent_idx >= 0, parent_idx, 0).astype(np.int32)
    safe_ito_idx = np.where(ito_corr_idx >= 0, ito_corr_idx, 0).astype(np.int32)

    letter1_mask = (last_letter == 1).astype(np.float64)   # (num_words,)
    letter2_mask = (last_letter == 2).astype(np.float64)   # (num_words,)
    ito_mask = (ito_corr_idx >= 0).astype(np.float64)      # (num_words,)

    return safe_parent_idx, safe_ito_idx, letter1_mask, letter2_mask, ito_mask


def update_state_original(
    state: np.ndarray,
    meta: dict,
    dW: np.ndarray,
    dZ: Optional[np.ndarray],
    dt: float,
) -> np.ndarray:
    """
    Ito Euler-Maruyama step for ORIGINAL model (second coordinate = W).

    Args:
        state: (M, num_words) current state
        meta: word metadata from build_word_metadata
        dW: (M,) increment for letter-2 coordinate (W)
        dZ: (M, d) increments for letters 3..2+d, or None if d=0
        dt: time step
    Returns:
        updated state (M, num_words)
    """
    lambda_w = meta["lambda_w"]          # (num_words,)
    last_letter = meta["last_letter"]    # (num_words,)

    safe_parent_idx, safe_ito_idx, letter1_mask, letter2_mask, ito_mask = _make_masks(meta)

    # Gather parent and ito-source states; shapes (M, num_words)
    parent_state = state[:, safe_parent_idx]
    ito_state = state[:, safe_ito_idx]

    # ---- Drift ----
    # Base damping: -lambda_w * Y^w * dt  (broadcasts (num_words,) over M rows)
    drift = -lambda_w * state * dt
    # Letter-1 words: add Y^{parent} * dt
    drift += parent_state * letter1_mask * dt
    # Ito correction for letter-j (j>=2) words whose parent ends in same j:
    # add 0.5 * Y^{grandparent} * dt
    drift += 0.5 * ito_state * ito_mask * dt

    # ---- Diffusion ----
    # Letter-2 words driven by dW: Y^{parent} * dW  (dW shape (M,) -> (M,1))
    diffusion = parent_state * letter2_mask * dW[:, np.newaxis]

    # Letter-j words (j>=3) driven by dZ[:, j-3]
    if dZ is not None:
        for j_idx in range(dZ.shape[1]):
            j = j_idx + 3
            letterj_mask = (last_letter == j).astype(np.float64)
            if letterj_mask.any():
                # dZ[:, j_idx] shape (M,) -> (M,1) via slice (M, 1)
                diffusion += parent_state * letterj_mask * dZ[:, j_idx : j_idx + 1]

    new_state = state + drift + diffusion
    # Enforce empty-word identity and clamp to suppress NaN propagation
    new_state[:, 0] = 1.0
    np.clip(new_state, -1e15, 1e15, out=new_state)
    new_state[:, 0] = 1.0
    return new_state


def update_state_auxiliary(
    state: np.ndarray,
    meta: dict,
    mu: np.ndarray,
    dW: np.ndarray,
    dZ: Optional[np.ndarray],
    dt: float,
) -> np.ndarray:
    """
    Ito Euler-Maruyama step for AUXILIARY model (second coordinate = X = int mu ds + W).
    dX = mu*dt + dW for the letter-2 coordinate.

    Args:
        state: (M, num_words) current state
        meta: word metadata
        mu: (M,) drift of X at current time step
        dW: (M,) W increment (= BM increment for the letter-2 driving noise)
        dZ: (M, d) or None
        dt: time step
    Returns:
        updated state (M, num_words)
    """
    lambda_w = meta["lambda_w"]          # (num_words,)
    last_letter = meta["last_letter"]    # (num_words,)

    safe_parent_idx, safe_ito_idx, letter1_mask, letter2_mask, ito_mask = _make_masks(meta)

    parent_state = state[:, safe_parent_idx]   # (M, num_words)
    ito_state = state[:, safe_ito_idx]         # (M, num_words)

    # ---- Drift ----
    drift = -lambda_w * state * dt
    drift += parent_state * letter1_mask * dt
    drift += 0.5 * ito_state * ito_mask * dt
    # Auxiliary model: dX_2 = mu*dt + dW, so letter-2 words gain Y^{parent}*mu*dt
    drift += parent_state * letter2_mask * mu[:, np.newaxis] * dt

    # ---- Diffusion ----
    # Letter-2 words: stochastic part of dX_2 = dW
    diffusion = parent_state * letter2_mask * dW[:, np.newaxis]

    # Letter-j words (j>=3): same as original (Z^{j-2} is shared)
    if dZ is not None:
        for j_idx in range(dZ.shape[1]):
            j = j_idx + 3
            letterj_mask = (last_letter == j).astype(np.float64)
            if letterj_mask.any():
                diffusion += parent_state * letterj_mask * dZ[:, j_idx : j_idx + 1]

    new_state = state + drift + diffusion
    new_state[:, 0] = 1.0
    np.clip(new_state, -1e15, 1e15, out=new_state)
    new_state[:, 0] = 1.0
    return new_state
