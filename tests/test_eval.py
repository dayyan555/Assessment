"""
Unit tests for Section 1.3 — Evaluation Metrics.
"""

import pytest
import numpy as np

from eval import (
    compute_cer,
    compute_wer,
    compute_sentence_f1,
    compute_composite,
    evaluate_sample,
    evaluate_batch,
    _tokenize,
    _token_overlap,
)


class TestCER:
    def test_identical_strings(self):
        assert compute_cer("hello world", "hello world") == 0.0

    def test_completely_different(self):
        cer = compute_cer("abc", "xyz")
        assert cer > 0

    def test_empty_ground_truth_empty_pred(self):
        assert compute_cer("", "") == 0.0

    def test_empty_ground_truth_nonempty_pred(self):
        assert compute_cer("", "hello") == 1.0

    def test_one_character_error(self):
        cer = compute_cer("hello", "hallo")
        assert 0 < cer < 1

    def test_non_standard_forms_preserved(self):
        # If OCR preserves the non-standard spelling, CER should be 0
        gt = "my frend sed hello"
        pred = "my frend sed hello"
        assert compute_cer(gt, pred) == 0.0

    def test_non_standard_forms_corrected(self):
        # If OCR "corrects" the spelling, CER should be > 0
        gt = "my frend sed hello"
        pred = "my friend said hello"
        assert compute_cer(gt, pred) > 0


class TestWER:
    def test_identical_strings(self):
        assert compute_wer("hello world", "hello world") == 0.0

    def test_one_word_different(self):
        wer = compute_wer("hello world", "hello earth")
        assert wer == 0.5  # 1 of 2 words wrong

    def test_empty_ground_truth(self):
        assert compute_wer("", "") == 0.0
        assert compute_wer("", "hello") == 1.0

    def test_extra_word(self):
        wer = compute_wer("hello world", "hello big world")
        assert wer > 0


class TestTokenOverlap:
    def test_identical_sets(self):
        assert _token_overlap({"a", "b", "c"}, {"a", "b", "c"}) == 1.0

    def test_no_overlap(self):
        assert _token_overlap({"a", "b"}, {"c", "d"}) == 0.0

    def test_partial_overlap(self):
        overlap = _token_overlap({"a", "b", "c"}, {"b", "c", "d"})
        assert 0 < overlap < 1
        # Intersection: {b, c} = 2, Union: {a, b, c, d} = 4
        assert overlap == pytest.approx(0.5)

    def test_empty_sets(self):
        assert _token_overlap(set(), set()) == 1.0
        assert _token_overlap(set(), {"a"}) == 0.0


class TestSentenceF1:
    def test_perfect_match(self):
        gt = ["I went to the store.", "She stayed home."]
        pred = ["I went to the store.", "She stayed home."]
        f1, precision, recall = compute_sentence_f1(gt, pred)
        assert f1 == 1.0
        assert precision == 1.0
        assert recall == 1.0

    def test_no_match(self):
        gt = ["I went to the store."]
        pred = ["The dog ran fast."]
        f1, precision, recall = compute_sentence_f1(gt, pred, match_threshold=0.5)
        assert f1 == 0.0

    def test_partial_match(self):
        gt = ["I went to the store.", "She stayed home.", "The dog ran."]
        pred = ["I went to the store.", "Something else entirely."]
        f1, precision, recall = compute_sentence_f1(gt, pred)
        # 1 of 3 GT matched, 1 of 2 pred matched
        assert 0 < f1 < 1

    def test_empty_inputs(self):
        f1, p, r = compute_sentence_f1([], [])
        assert f1 == 1.0

        f1, p, r = compute_sentence_f1([], ["hello"])
        assert f1 == 0.0

        f1, p, r = compute_sentence_f1(["hello"], [])
        assert f1 == 0.0

    def test_threshold_sensitivity(self):
        gt = ["I went to the big store yesterday."]
        pred = ["I went to the store."]
        # With low threshold, partial overlap should match
        f1_low, _, _ = compute_sentence_f1(gt, pred, match_threshold=0.3)
        # With high threshold, might not match
        f1_high, _, _ = compute_sentence_f1(gt, pred, match_threshold=0.9)
        assert f1_low >= f1_high


class TestComposite:
    def test_perfect_scores(self):
        composite = compute_composite(cer=0.0, wer=0.0, sentence_f1=1.0)
        assert composite == 1.0

    def test_worst_scores(self):
        composite = compute_composite(cer=1.0, wer=1.0, sentence_f1=0.0)
        assert composite == 0.0

    def test_weights_sum_to_one(self):
        # If all components are 0.5, composite should be 0.5
        composite = compute_composite(cer=0.5, wer=0.5, sentence_f1=0.5)
        # 0.4*(1-0.5) + 0.3*(1-0.5) + 0.3*0.5 = 0.2 + 0.15 + 0.15 = 0.5
        assert composite == pytest.approx(0.5)

    def test_cer_weighted_highest(self):
        # High CER should hurt more than high WER
        composite_high_cer = compute_composite(cer=0.8, wer=0.2, sentence_f1=0.8)
        composite_high_wer = compute_composite(cer=0.2, wer=0.8, sentence_f1=0.8)
        assert composite_high_wer > composite_high_cer

    def test_clamped_values(self):
        # CER/WER can exceed 1.0 in theory, should be clamped
        composite = compute_composite(cer=1.5, wer=1.5, sentence_f1=0.5)
        assert composite >= 0.0


class TestEvaluateSample:
    def test_basic_evaluation(self):
        gt = "I went to the store."
        pred = "I went to the store."
        gt_sents = ["I went to the store."]
        pred_sents = ["I went to the store."]

        result = evaluate_sample(gt, pred, gt_sents, pred_sents, "test_1")

        assert result.sample_id == "test_1"
        assert result.cer == 0.0
        assert result.wer == 0.0
        assert result.sentence_f1 == 1.0
        assert result.composite == 1.0

    def test_with_errors(self):
        gt = "my frend went to the store"
        pred = "my friend went to the store"

        result = evaluate_sample(gt, pred, [gt], [pred], "test_2")

        assert result.cer > 0
        assert result.wer > 0
        assert result.composite < 1.0


class TestEvaluateBatch:
    def test_batch_of_two(self):
        samples = [
            {
                "sample_id": "s1",
                "ground_truth": "Hello world.",
                "predicted": "Hello world.",
            },
            {
                "sample_id": "s2",
                "ground_truth": "My friend went.",
                "predicted": "My frend went.",
            },
        ]

        per_sample, aggregate = evaluate_batch(samples)

        assert len(per_sample) == 2
        assert aggregate.num_samples == 2
        assert aggregate.mean_cer >= 0
        assert aggregate.mean_wer >= 0

    def test_single_sample_batch(self):
        samples = [
            {
                "sample_id": "s1",
                "ground_truth": "Test sentence.",
                "predicted": "Test sentence.",
            }
        ]

        per_sample, aggregate = evaluate_batch(samples)
        assert len(per_sample) == 1
        assert aggregate.mean_cer == 0.0
        assert aggregate.std_cer == 0.0
