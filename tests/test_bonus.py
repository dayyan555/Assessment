"""
Unit tests for Section 4.1 — Source-Fidelity Score (SFS).

Tests cover:
- Non-standard form identification
- Preservation checking (preserved, normalized, missing)
- SFS computation (single sample and batch)
- Edge cases (empty text, no non-standard forms, all normalized)
"""

import pytest

from section4.bonus import (
    NonStandardForm,
    SFSResult,
    KNOWN_NON_STANDARD_FORMS,
    identify_non_standard_forms,
    check_preservation,
    compute_sfs,
    compute_sfs_batch,
)


class TestIdentifyNonStandardForms:
    def test_finds_known_forms(self):
        text = "My frend sed he wantd to go"
        forms = identify_non_standard_forms(text)
        found_words = {f.original for f in forms}
        assert "frend" in found_words
        assert "sed" in found_words
        assert "wantd" in found_words

    def test_standard_words_not_flagged(self):
        text = "I went to the store yesterday"
        forms = identify_non_standard_forms(text)
        assert len(forms) == 0

    def test_empty_text(self):
        forms = identify_non_standard_forms("")
        assert forms == []

    def test_position_tracking(self):
        text = "my frend is here"
        forms = identify_non_standard_forms(text)
        assert len(forms) == 1
        assert forms[0].original == "frend"
        assert forms[0].position > 0

    def test_standard_form_mapping(self):
        text = "becuz I sed so"
        forms = identify_non_standard_forms(text)
        form_map = {f.original: f.standard_form for f in forms}
        assert form_map["becuz"] == "because"
        assert form_map["sed"] == "said"

    def test_custom_known_forms(self):
        custom = {"helo": "hello", "wrld": "world"}
        text = "helo wrld"
        forms = identify_non_standard_forms(text, known_forms=custom)
        assert len(forms) == 2
        found_words = {f.original for f in forms}
        assert "helo" in found_words
        assert "wrld" in found_words

    def test_case_insensitive(self):
        text = "My Frend SED hello"
        forms = identify_non_standard_forms(text)
        found_words = {f.original for f in forms}
        assert "frend" in found_words
        assert "sed" in found_words

    def test_multiple_occurrences(self):
        text = "my frend and your frend"
        forms = identify_non_standard_forms(text)
        frend_forms = [f for f in forms if f.original == "frend"]
        assert len(frend_forms) == 2

    def test_all_categories_present(self):
        for form in identify_non_standard_forms("frend"):
            assert form.category == "spelling"


class TestCheckPreservation:
    def test_all_preserved(self):
        gt = "my frend sed hello"
        pred = "my frend sed hello"
        forms = identify_non_standard_forms(gt)
        result = check_preservation(gt, pred, forms)
        assert result.sfs == 1.0
        assert result.preserved == 2
        assert result.normalized == 0
        assert result.missing == 0

    def test_all_normalized(self):
        gt = "my frend sed hello"
        pred = "my friend said hello"
        forms = identify_non_standard_forms(gt)
        result = check_preservation(gt, pred, forms)
        assert result.sfs == 0.0
        assert result.preserved == 0
        assert result.normalized == 2

    def test_mixed_preservation(self):
        gt = "my frend sed hello"
        pred = "my frend said hello"
        forms = identify_non_standard_forms(gt)
        result = check_preservation(gt, pred, forms)
        assert result.sfs == 0.5
        assert result.preserved == 1
        assert result.normalized == 1

    def test_missing_words(self):
        gt = "my frend sed hello"
        pred = "my hello"
        forms = identify_non_standard_forms(gt)
        result = check_preservation(gt, pred, forms)
        assert result.missing == 2
        assert result.preserved == 0

    def test_no_non_standard_forms(self):
        result = check_preservation("hello world", "hello world", [])
        assert result.sfs == 1.0
        assert result.total_non_standard == 0

    def test_details_populated(self):
        gt = "frend"
        pred = "friend"
        forms = identify_non_standard_forms(gt)
        result = check_preservation(gt, pred, forms)
        assert len(result.details) == 1
        assert result.details[0]["form"] == "frend"
        assert result.details[0]["status"] == "normalized"


class TestComputeSFS:
    def test_perfect_fidelity(self):
        result = compute_sfs(
            "My frend sed he wantd to go",
            "My frend sed he wantd to go",
        )
        assert result.sfs == 1.0

    def test_zero_fidelity(self):
        result = compute_sfs(
            "My frend sed he wantd to go",
            "My friend said he wanted to go",
        )
        assert result.sfs == 0.0

    def test_no_non_standard_text(self):
        result = compute_sfs(
            "I went to the store",
            "I went to the store",
        )
        assert result.sfs == 1.0
        assert result.total_non_standard == 0

    def test_empty_strings(self):
        result = compute_sfs("", "")
        assert result.sfs == 1.0
        assert result.total_non_standard == 0

    def test_partial_fidelity(self):
        result = compute_sfs(
            "my frend playd basball yestarday",
            "my frend played baseball yesterday",
        )
        # frend preserved, playd/basball/yestarday normalized
        assert result.preserved == 1
        assert result.normalized == 3
        assert result.sfs == pytest.approx(0.25)

    def test_custom_known_forms(self):
        custom = {"helo": "hello"}
        result = compute_sfs("helo world", "hello world", known_forms=custom)
        assert result.sfs == 0.0
        assert result.normalized == 1


class TestComputeSFSBatch:
    def test_batch_of_two(self):
        samples = [
            {"ground_truth": "my frend", "predicted": "my frend"},
            {"ground_truth": "I sed no", "predicted": "I said no"},
        ]
        results, aggregate = compute_sfs_batch(samples)
        assert len(results) == 2
        assert results[0].sfs == 1.0
        assert results[1].sfs == 0.0
        # 1 preserved out of 2 total
        assert aggregate == 0.5

    def test_empty_batch(self):
        results, aggregate = compute_sfs_batch([])
        assert results == []
        assert aggregate == 1.0

    def test_all_preserved(self):
        samples = [
            {"ground_truth": "my frend sed hello", "predicted": "my frend sed hello"},
            {"ground_truth": "I wantd to go", "predicted": "I wantd to go"},
        ]
        results, aggregate = compute_sfs_batch(samples)
        assert aggregate == 1.0

    def test_all_normalized(self):
        samples = [
            {"ground_truth": "my frend", "predicted": "my friend"},
            {"ground_truth": "she sed", "predicted": "she said"},
        ]
        results, aggregate = compute_sfs_batch(samples)
        assert aggregate == 0.0

    def test_no_non_standard_forms_in_batch(self):
        samples = [
            {"ground_truth": "hello world", "predicted": "hello world"},
            {"ground_truth": "test sentence", "predicted": "test sentence"},
        ]
        results, aggregate = compute_sfs_batch(samples)
        assert aggregate == 1.0

    def test_single_sample_batch(self):
        samples = [
            {"ground_truth": "my frend playd", "predicted": "my friend played"},
        ]
        results, aggregate = compute_sfs_batch(samples)
        assert len(results) == 1
        assert aggregate == 0.0


class TestSFSResultStructure:
    def test_dataclass_fields(self):
        result = compute_sfs("frend", "frend")
        assert hasattr(result, "sfs")
        assert hasattr(result, "total_non_standard")
        assert hasattr(result, "preserved")
        assert hasattr(result, "normalized")
        assert hasattr(result, "missing")
        assert hasattr(result, "details")

    def test_sfs_rounded(self):
        result = compute_sfs(
            "frend sed wantd",
            "frend said wanted",
        )
        # 1 preserved out of 3 = 0.3333...
        assert result.sfs == pytest.approx(0.3333, abs=0.001)
