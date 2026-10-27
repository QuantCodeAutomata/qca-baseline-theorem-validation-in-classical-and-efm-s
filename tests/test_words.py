"""Tests for src.words — word enumeration and metadata."""
import numpy as np
import pytest
from src.words import enumerate_words, build_word_metadata


def test_empty_word_is_first():
    words = enumerate_words(N=2, n_letters=2)
    assert words[0] == ()


def test_total_word_count_N2_d0():
    # 1 + 2 + 4 = 7
    words = enumerate_words(N=2, n_letters=2)
    assert len(words) == 7


def test_total_word_count_N3_d0():
    # 1 + 2 + 4 + 8 = 15
    words = enumerate_words(N=3, n_letters=2)
    assert len(words) == 15


def test_total_word_count_N5_d0():
    # 1+2+4+8+16+32 = 63
    words = enumerate_words(N=5, n_letters=2)
    assert len(words) == 63


def test_total_word_count_N2_d1():
    # alphabet 3: 1 + 3 + 9 = 13
    words = enumerate_words(N=2, n_letters=3)
    assert len(words) == 13


def test_total_word_count_N3_d1():
    # 1 + 3 + 9 + 27 = 40
    words = enumerate_words(N=3, n_letters=3)
    assert len(words) == 40


def test_parent_of_level1_words_is_empty():
    words = enumerate_words(N=2, n_letters=2)
    meta = build_word_metadata(words, np.array([0.3, 0.7]))
    idx_empty = meta["word_to_idx"][()]
    for w in [(1,), (2,)]:
        idx_w = meta["word_to_idx"][w]
        assert meta["parent_idx"][idx_w] == idx_empty


def test_parent_idx_empty_word_is_minus_one():
    words = enumerate_words(N=2, n_letters=2)
    meta = build_word_metadata(words, np.array([0.3, 0.7]))
    assert meta["parent_idx"][0] == -1


def test_last_letter_empty_word_is_zero():
    words = enumerate_words(N=2, n_letters=2)
    meta = build_word_metadata(words, np.array([0.3, 0.7]))
    assert meta["last_letter"][meta["word_to_idx"][()]] == 0


def test_last_letter_various():
    words = enumerate_words(N=2, n_letters=2)
    meta = build_word_metadata(words, np.array([0.3, 0.7]))
    assert meta["last_letter"][meta["word_to_idx"][(1,)]] == 1
    assert meta["last_letter"][meta["word_to_idx"][(2,)]] == 2
    assert meta["last_letter"][meta["word_to_idx"][(1, 2)]] == 2
    assert meta["last_letter"][meta["word_to_idx"][(2, 1)]] == 1
    assert meta["last_letter"][meta["word_to_idx"][(2, 2)]] == 2


def test_lambda_w_classical_all_zero():
    words = enumerate_words(N=3, n_letters=2)
    meta = build_word_metadata(words, np.array([0.0, 0.0]))
    assert np.allclose(meta["lambda_w"], 0.0)


def test_lambda_w_efm_values():
    words = enumerate_words(N=2, n_letters=2)
    meta = build_word_metadata(words, np.array([0.3, 0.7]))
    w2i = meta["word_to_idx"]
    assert abs(meta["lambda_w"][w2i[(2, 2)]] - 1.4) < 1e-10
    assert abs(meta["lambda_w"][w2i[(1, 2)]] - 1.0) < 1e-10
    assert abs(meta["lambda_w"][w2i[(2, 1)]] - 1.0) < 1e-10
    assert abs(meta["lambda_w"][w2i[(1, 1)]] - 0.6) < 1e-10
    assert abs(meta["lambda_w"][w2i[(2,)]] - 0.7) < 1e-10
    assert abs(meta["lambda_w"][w2i[(1,)]] - 0.3) < 1e-10
    assert abs(meta["lambda_w"][w2i[()]] - 0.0) < 1e-10


def test_ito_corr_idx_for_22():
    # (2,2): parent is (2,) which ends in 2 == last_letter(22)=2 → grandparent is ()
    words = enumerate_words(N=2, n_letters=2)
    meta = build_word_metadata(words, np.array([0.3, 0.7]))
    idx_22 = meta["word_to_idx"][(2, 2)]
    idx_empty = meta["word_to_idx"][()]
    assert meta["ito_corr_idx"][idx_22] == idx_empty


def test_ito_corr_idx_for_12():
    # (1,2): parent is (1,) which ends in 1 ≠ 2 → no correction
    words = enumerate_words(N=2, n_letters=2)
    meta = build_word_metadata(words, np.array([0.3, 0.7]))
    assert meta["ito_corr_idx"][meta["word_to_idx"][(1, 2)]] == -1


def test_ito_corr_idx_for_222():
    # (2,2,2): parent is (2,2) ending in 2 → grandparent is (2,)
    words = enumerate_words(N=3, n_letters=2)
    meta = build_word_metadata(words, np.array([0.3, 0.7]))
    idx_222 = meta["word_to_idx"][(2, 2, 2)]
    idx_2 = meta["word_to_idx"][(2,)]
    assert meta["ito_corr_idx"][idx_222] == idx_2


def test_ito_corr_idx_level1_words_always_minus1():
    words = enumerate_words(N=3, n_letters=2)
    meta = build_word_metadata(words, np.array([0.3, 0.7]))
    for letter in [1, 2]:
        w = (letter,)
        idx = meta["word_to_idx"][w]
        assert meta["ito_corr_idx"][idx] == -1, f"Level-1 word {w} should have no ito_corr"


def test_word_to_idx_is_bijection():
    words = enumerate_words(N=4, n_letters=2)
    meta = build_word_metadata(words, np.array([0.3, 0.7]))
    w2i = meta["word_to_idx"]
    assert len(w2i) == len(words)
    assert set(w2i.keys()) == set(words)
    assert set(w2i.values()) == set(range(len(words)))


def test_children_consistency():
    words = enumerate_words(N=2, n_letters=2)
    meta = build_word_metadata(words, np.array([0.0, 0.0]))
    children = meta["children"]
    w2i = meta["word_to_idx"]
    # Empty word should have children (1,) and (2,)
    ch_empty = children[w2i[()]]
    assert w2i[(1,)] in ch_empty
    assert w2i[(2,)] in ch_empty
    # Level-N words have no children
    for w in [(1, 1), (1, 2), (2, 1), (2, 2)]:
        assert children[w2i[w]] == []
