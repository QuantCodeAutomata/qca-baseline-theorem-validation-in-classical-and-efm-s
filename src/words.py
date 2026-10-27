"""
Word enumeration and metadata for truncated EFM/signature state space.

Word = tuple of ints from {1, 2, ..., n_letters}.
  Letter 1 = time coordinate
  Letter 2 = W (original) or X (auxiliary) – the key driving BM
  Letters 3..n_letters = independent auxiliary BMs Z^1,...

Enumeration order: breadth-first by word length.
"""
import itertools
from typing import Dict, List, Tuple
import numpy as np


def enumerate_words(N: int, n_letters: int) -> List[Tuple[int, ...]]:
    """Return all words of length 0..N over alphabet {1,...,n_letters} in BFS order."""
    words: List[Tuple[int, ...]] = [()]
    for length in range(1, N + 1):
        for word in itertools.product(range(1, n_letters + 1), repeat=length):
            words.append(word)
    return words


def build_word_metadata(words: List[Tuple[int, ...]], lambda_letters: np.ndarray) -> dict:
    """
    Return dict with keys:
      word_to_idx: dict  word -> int
      parent_idx:  np.ndarray int32  (parent index, -1 for empty word)
      last_letter: np.ndarray int32  (0 for empty word, j for words ending in j)
      lambda_w:    np.ndarray float64  (sum of lambda_letters along word)
      ito_corr_idx: np.ndarray int32  (index of parent(parent(w)) when applicable, else -1)
                   applicable iff last_letter[w] >= 2 AND last_letter[parent[w]] == last_letter[w]
      children:    List[List[int]]  children[i] = list of child word indices
    Damping convention: lambda_w = sum_{j in w} lambda_letters[j-1]
    """
    word_to_idx: Dict[Tuple[int, ...], int] = {w: i for i, w in enumerate(words)}
    n = len(words)

    parent_idx = np.full(n, -1, dtype=np.int32)
    last_letter = np.zeros(n, dtype=np.int32)
    lambda_w = np.zeros(n, dtype=np.float64)
    ito_corr_idx = np.full(n, -1, dtype=np.int32)
    children: List[List[int]] = [[] for _ in range(n)]

    for i, w in enumerate(words):
        if len(w) == 0:
            continue

        last_letter[i] = w[-1]
        lambda_w[i] = float(sum(lambda_letters[j - 1] for j in w))

        parent = w[:-1]
        p_idx = word_to_idx[parent]
        parent_idx[i] = p_idx
        children[p_idx].append(i)

        # Ito-Stratonovich correction:
        # Applicable when word ends in j >= 2 AND parent also ends in j.
        # ito_corr_idx[i] = index of grandparent = parent of parent.
        j = w[-1]
        if j >= 2 and len(w) >= 2:
            parent_last = w[-2]  # last letter of parent word
            if parent_last == j:
                grandparent = w[:-2]
                ito_corr_idx[i] = word_to_idx[grandparent]

    return {
        "word_to_idx": word_to_idx,
        "parent_idx": parent_idx,
        "last_letter": last_letter,
        "lambda_w": lambda_w,
        "ito_corr_idx": ito_corr_idx,
        "children": children,
    }
