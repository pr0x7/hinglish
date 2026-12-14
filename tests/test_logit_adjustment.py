"""Tests for the logit-adjustment protocol: formula, identity, selection."""

from __future__ import annotations

import numpy as np
import pytest

from experiment.logit_adjustment import (
    adjust,
    class_prior,
    mean_scores,
    select_tau,
    transition_counts,
)


def test_adjustment_subtracts_tau_log_prior():
    logits = np.array([[2.0, -1.0, 0.5, 0.0, 1.0, 3.0, -2.0, 0.25]])
    prior = [0.02, 0.07, 0.01, 0.05, 0.2, 0.5, 0.1, 0.05]
    result = adjust(logits, prior, 0.5)
    expected = logits - 0.5 * np.log(np.array(prior))
    assert np.allclose(result, expected)
    # rare classes are boosted relative to frequent ones
    assert result[0, 2] > logits[0, 2]


def test_tau_zero_is_the_identity():
    rng = np.random.default_rng(0)
    logits = rng.normal(size=(50, 8)).astype(np.float32)
    prior = (np.arange(1, 9) / 36).tolist()
    assert np.array_equal(adjust(logits, prior, 0.0), logits)


def test_zero_prior_is_rejected():
    with pytest.raises(ValueError, match="positive"):
        adjust(np.zeros((1, 8)), [0.0] + [1 / 7] * 7, 1.0)


def test_class_prior_counts_and_normalises():
    prior = class_prior(["joy", "joy", "neutral", "disgust", "joy"])
    assert prior.counts[:5] == (0, 0, 1, 0, 3)
    assert prior.counts[5] == 1
    assert pytest.approx(sum(prior.prior), rel=1e-12) == 1.0


def test_selection_takes_the_best_mean():
    rows = [
        {"tau": 0.0, "condition": "a", "val_macro_f1": 30.0},
        {"tau": 0.0, "condition": "b", "val_macro_f1": 30.0},
        {"tau": 0.5, "condition": "a", "val_macro_f1": 31.0},
        {"tau": 0.5, "condition": "b", "val_macro_f1": 31.0},
        {"tau": 1.0, "condition": "a", "val_macro_f1": 29.0},
        {"tau": 1.0, "condition": "b", "val_macro_f1": 29.0},
    ]
    assert select_tau(rows) == 0.5


def test_selection_breaks_ties_toward_the_smaller_tau():
    rows = [
        {"tau": 0.0, "condition": "a", "val_macro_f1": 31.0},
        {"tau": 0.0, "condition": "b", "val_macro_f1": 31.0},
        {"tau": 0.75, "condition": "a", "val_macro_f1": 31.0},
        {"tau": 0.75, "condition": "b", "val_macro_f1": 31.0},
        {"tau": 1.0, "condition": "a", "val_macro_f1": 30.0},
    ]
    assert select_tau(rows) == 0.0
    assert mean_scores(rows)[0.75] == pytest.approx(31.0)


def test_transition_counts_separate_corrections_from_new_errors():
    gold = [0, 1, 2, 3]
    before = [0, 0, 2, 3]  # second wrong, fourth right
    after = [0, 1, 1, 3]  # second corrected, third newly wrong
    counts = transition_counts(before, after, gold)
    assert counts == {
        "correct_before": 3,
        "correct_after": 3,
        "corrected": 1,
        "introduced": 1,
        "still_wrong": 0,
    }
