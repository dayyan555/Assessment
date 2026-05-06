"""
Unit tests for Section 2.2 — Agentic Classification Pipeline.

Tests cover:
- Normal batch with no Incompletes
- Batch with Incompletes triggering Embedded Agent
- Embedded Agent finds no embedded sentence
- Embedded Agent finds multiple embedded sentences
- Rate-limit retry (mock 429 response)
- Missing items in Classifier response (mock partial response)
"""

import json
import pytest
from unittest.mock import patch, MagicMock, AsyncMock
from typing import List

from section2.classifier import (
    ClassificationResult,
    EmbeddedResult,
    FinalResult,
    PipelineState,
    classify_batch,
    route_incompletes,
    handle_embedded,
    merge_results,
    should_run_embedded,
    _parse_classification_response,
    _parse_embedded_response,
    build_pipeline,
    _is_retryable_exception,
    _call_llm_with_retry,
)


# --- Test Data ---

SAMPLE_SENTENCES = [
    "My frend and me went to the stor.",
    "I wantd to go but my mom sed no.",
    "Wen I got home I playd with my dog.",
]

SAMPLE_WITH_INCOMPLETE = [
    "I went to the store.",
    "Becuz my mom.",
    "The big red one.",
]


# --- Test Parse Functions ---

class TestParseClassificationResponse:
    def test_valid_json_array(self):
        response = json.dumps([
            {"sentence": "Hello.", "classification": "Simple", "confidence": 0.9, "reasoning": "Single clause"},
            {"sentence": "Bye.", "classification": "Simple", "confidence": 0.85, "reasoning": "Single clause"},
        ])
        results = _parse_classification_response(response, ["Hello.", "Bye."])
        assert len(results) == 2
        assert results[0].classification == "Simple"
        assert results[1].confidence == 0.85

    def test_json_in_markdown_code_block(self):
        response = '```json\n[{"sentence": "Test.", "classification": "Simple", "confidence": 0.8, "reasoning": "ok"}]\n```'
        results = _parse_classification_response(response, ["Test."])
        assert len(results) == 1
        assert results[0].classification == "Simple"

    def test_invalid_json_returns_empty(self):
        response = "This is not valid JSON at all"
        results = _parse_classification_response(response, ["Test."])
        assert results == []

    def test_partial_response(self):
        """Only 2 results for 3 input sentences."""
        response = json.dumps([
            {"sentence": "A.", "classification": "Simple", "confidence": 0.9, "reasoning": "ok"},
            {"sentence": "B.", "classification": "Compound", "confidence": 0.8, "reasoning": "ok"},
        ])
        results = _parse_classification_response(response, ["A.", "B.", "C."])
        assert len(results) == 2


class TestParseEmbeddedResponse:
    def test_found_embedded(self):
        response = json.dumps({
            "found": True,
            "embedded_sentence": "my mom said I had to go",
            "classification": "Simple",
            "reasoning": "Subject + finite verb",
            "all_found": [{"sentence": "my mom said I had to go", "classification": "Simple"}],
        })
        result = _parse_embedded_response(response)
        assert result.found is True
        assert result.embedded_sentence == "my mom said I had to go"
        assert result.classification == "Simple"

    def test_not_found(self):
        response = json.dumps({
            "found": False,
            "embedded_sentence": None,
            "classification": None,
            "reasoning": "No finite verb present",
            "all_found": [],
        })
        result = _parse_embedded_response(response)
        assert result.found is False
        assert result.embedded_sentence is None

    def test_invalid_json(self):
        result = _parse_embedded_response("invalid json here")
        assert result.found is False


# --- Test Pipeline Nodes ---

class TestClassifyBatch:
    @patch("section2.classifier._call_llm_with_retry")
    @patch("section2.classifier.get_llm")
    def test_normal_batch_no_incompletes(self, mock_get_llm, mock_call):
        """All sentences classified as complete types."""
        mock_call.return_value = json.dumps([
            {"sentence": "My frend and me went to the stor.", "classification": "Simple", "confidence": 0.9, "reasoning": "Single clause with compound subject"},
            {"sentence": "I wantd to go but my mom sed no.", "classification": "Compound", "confidence": 0.85, "reasoning": "Two clauses joined by 'but'"},
            {"sentence": "Wen I got home I playd with my dog.", "classification": "Complex", "confidence": 0.88, "reasoning": "Subordinate 'when' clause"},
        ])
        mock_get_llm.return_value = MagicMock()

        state: PipelineState = {
            "sentences": SAMPLE_SENTENCES,
            "classification_results": [],
            "incomplete_indices": [],
            "embedded_results": {},
            "final_results": [],
        }

        result = classify_batch(state)
        assert len(result["classification_results"]) == 3
        assert result["incomplete_indices"] == []

    @patch("section2.classifier._call_llm_with_retry")
    @patch("section2.classifier.get_llm")
    def test_batch_with_incompletes(self, mock_get_llm, mock_call):
        """Some sentences classified as Incomplete trigger routing."""
        mock_call.return_value = json.dumps([
            {"sentence": "I went to the store.", "classification": "Simple", "confidence": 0.9, "reasoning": "Complete"},
            {"sentence": "Becuz my mom.", "classification": "Incomplete", "confidence": 0.8, "reasoning": "Fragment"},
            {"sentence": "The big red one.", "classification": "Incomplete", "confidence": 0.75, "reasoning": "No verb"},
        ])
        mock_get_llm.return_value = MagicMock()

        state: PipelineState = {
            "sentences": SAMPLE_WITH_INCOMPLETE,
            "classification_results": [],
            "incomplete_indices": [],
            "embedded_results": {},
            "final_results": [],
        }

        result = classify_batch(state)
        assert len(result["classification_results"]) == 3
        assert 1 in result["incomplete_indices"]
        assert 2 in result["incomplete_indices"]


class TestRouting:
    def test_should_run_embedded_true(self):
        state: PipelineState = {
            "sentences": [],
            "classification_results": [],
            "incomplete_indices": [1, 2],
            "embedded_results": {},
            "final_results": [],
        }
        assert should_run_embedded(state) == "handle_embedded"

    def test_should_run_embedded_false(self):
        state: PipelineState = {
            "sentences": [],
            "classification_results": [],
            "incomplete_indices": [],
            "embedded_results": {},
            "final_results": [],
        }
        assert should_run_embedded(state) == "merge_results"


class TestHandleEmbedded:
    @patch("section2.classifier._call_llm_with_retry")
    @patch("section2.classifier.get_llm")
    def test_finds_embedded_sentence(self, mock_get_llm, mock_call):
        """Embedded Agent finds a recoverable sentence."""
        mock_call.return_value = json.dumps({
            "found": True,
            "embedded_sentence": "my mom said I had to go",
            "classification": "Simple",
            "reasoning": "Complete clause",
            "all_found": [{"sentence": "my mom said I had to go", "classification": "Simple"}],
        })
        mock_get_llm.return_value = MagicMock()

        state: PipelineState = {
            "sentences": SAMPLE_WITH_INCOMPLETE,
            "classification_results": [
                ClassificationResult(sentence="I went to the store.", classification="Simple", confidence=0.9, reasoning="ok"),
                ClassificationResult(sentence="Becuz my mom said I had to go.", classification="Incomplete", confidence=0.8, reasoning="Fragment"),
            ],
            "incomplete_indices": [1],
            "embedded_results": {},
            "final_results": [],
        }

        result = handle_embedded(state)
        assert 1 in result["embedded_results"]
        assert result["embedded_results"][1].found is True
        assert result["embedded_results"][1].classification == "Simple"

    @patch("section2.classifier._call_llm_with_retry")
    @patch("section2.classifier.get_llm")
    def test_no_embedded_sentence(self, mock_get_llm, mock_call):
        """Embedded Agent finds no recoverable sentence."""
        mock_call.return_value = json.dumps({
            "found": False,
            "embedded_sentence": None,
            "classification": None,
            "reasoning": "No finite verb present",
            "all_found": [],
        })
        mock_get_llm.return_value = MagicMock()

        state: PipelineState = {
            "sentences": SAMPLE_WITH_INCOMPLETE,
            "classification_results": [
                ClassificationResult(sentence="I went to the store.", classification="Simple", confidence=0.9, reasoning="ok"),
                ClassificationResult(sentence="The big red one.", classification="Incomplete", confidence=0.75, reasoning="No verb"),
            ],
            "incomplete_indices": [1],
            "embedded_results": {},
            "final_results": [],
        }

        result = handle_embedded(state)
        assert 1 in result["embedded_results"]
        assert result["embedded_results"][1].found is False

    @patch("section2.classifier._call_llm_with_retry")
    @patch("section2.classifier.get_llm")
    def test_multiple_embedded_sentences(self, mock_get_llm, mock_call):
        """Embedded Agent finds multiple embedded sentences, returns highest complexity."""
        mock_call.return_value = json.dumps({
            "found": True,
            "embedded_sentence": "I went to the store and my sister stayed home becuz she was sick",
            "classification": "Compound-Complex",
            "reasoning": "Two independent clauses + dependent clause",
            "all_found": [
                {"sentence": "I went to the store and my sister stayed home becuz she was sick", "classification": "Compound-Complex"},
                {"sentence": "I went to the store", "classification": "Simple"},
                {"sentence": "my sister stayed home becuz she was sick", "classification": "Complex"},
            ],
        })
        mock_get_llm.return_value = MagicMock()

        state: PipelineState = {
            "sentences": ["Since I went to the store and my sister stayed home becuz she was sick."],
            "classification_results": [
                ClassificationResult(
                    sentence="Since I went to the store and my sister stayed home becuz she was sick.",
                    classification="Incomplete",
                    confidence=0.7,
                    reasoning="Starts with subordinator, no main clause"
                ),
            ],
            "incomplete_indices": [0],
            "embedded_results": {},
            "final_results": [],
        }

        result = handle_embedded(state)
        assert result["embedded_results"][0].found is True
        assert result["embedded_results"][0].classification == "Compound-Complex"
        assert len(result["embedded_results"][0].all_found) == 3


class TestMergeResults:
    def test_merge_without_embedded(self):
        state: PipelineState = {
            "sentences": ["Hello world."],
            "classification_results": [
                ClassificationResult(sentence="Hello world.", classification="Simple", confidence=0.9, reasoning="ok"),
            ],
            "incomplete_indices": [],
            "embedded_results": {},
            "final_results": [],
        }

        result = merge_results(state)
        assert len(result["final_results"]) == 1
        assert result["final_results"][0].agent_path == ["classifier"]
        assert result["final_results"][0].final_classification == "Simple"

    def test_merge_with_embedded(self):
        state: PipelineState = {
            "sentences": ["Becuz my mom said no."],
            "classification_results": [
                ClassificationResult(sentence="Becuz my mom said no.", classification="Incomplete", confidence=0.8, reasoning="Fragment"),
            ],
            "incomplete_indices": [0],
            "embedded_results": {
                0: EmbeddedResult(
                    found=True,
                    embedded_sentence="my mom said no",
                    classification="Simple",
                    reasoning="Complete clause",
                    all_found=[{"sentence": "my mom said no", "classification": "Simple"}],
                )
            },
            "final_results": [],
        }

        result = merge_results(state)
        assert len(result["final_results"]) == 1
        fr = result["final_results"][0]
        assert fr.agent_path == ["classifier", "embedded_sentence"]
        assert fr.original_classification == "Incomplete"
        assert fr.embedded_sentence == "my mom said no"
        assert fr.embedded_classification == "Simple"


class TestRetryLogic:
    @patch("section2.classifier._call_llm_with_retry")
    @patch("section2.classifier.get_llm")
    def test_handles_missing_items(self, mock_get_llm, mock_call):
        """Test that missing items in response trigger individual re-send."""
        # First call returns only 2 of 3 sentences
        # Second call (retry for missing) returns the 3rd
        mock_call.side_effect = [
            json.dumps([
                {"sentence": "A.", "classification": "Simple", "confidence": 0.9, "reasoning": "ok"},
                {"sentence": "B.", "classification": "Compound", "confidence": 0.8, "reasoning": "ok"},
            ]),
            json.dumps([
                {"sentence": "C.", "classification": "Complex", "confidence": 0.85, "reasoning": "ok"},
            ]),
        ]
        mock_get_llm.return_value = MagicMock()

        state: PipelineState = {
            "sentences": ["A.", "B.", "C."],
            "classification_results": [],
            "incomplete_indices": [],
            "embedded_results": {},
            "final_results": [],
        }

        result = classify_batch(state)
        assert len(result["classification_results"]) == 3

    def test_retryable_exception_detection(self):
        class FakeRateLimitError(Exception):
            def __init__(self):
                self.status_code = 429

        assert _is_retryable_exception(FakeRateLimitError()) is True
        assert _is_retryable_exception(Exception("boom")) is False

    def test_call_llm_retries_on_rate_limit(self):
        class FakeResponse:
            def __init__(self, content):
                self.content = content

        class FakeRateLimitError(Exception):
            def __init__(self):
                self.status_code = 429

        mock_llm = MagicMock()
        mock_llm.invoke.side_effect = [
            FakeRateLimitError(),
            FakeResponse("[]"),
        ]

        result = _call_llm_with_retry(mock_llm, [])
        assert result == "[]"
        assert mock_llm.invoke.call_count == 2


class TestBuildPipeline:
    def test_pipeline_builds_without_error(self):
        """Verify the LangGraph pipeline compiles successfully."""
        pipeline = build_pipeline()
        assert pipeline is not None

    @patch("section2.classifier._call_llm_with_retry")
    @patch("section2.classifier.get_llm")
    def test_full_pipeline_no_incompletes(self, mock_get_llm, mock_call):
        """End-to-end test with no Incomplete sentences."""
        mock_call.return_value = json.dumps([
            {"sentence": "I went to the store.", "classification": "Simple", "confidence": 0.9, "reasoning": "ok"},
            {"sentence": "I ran and she jumped.", "classification": "Compound", "confidence": 0.85, "reasoning": "ok"},
        ])
        mock_get_llm.return_value = MagicMock()

        pipeline = build_pipeline()
        initial_state: PipelineState = {
            "sentences": ["I went to the store.", "I ran and she jumped."],
            "classification_results": [],
            "incomplete_indices": [],
            "embedded_results": {},
            "final_results": [],
        }

        result = pipeline.invoke(initial_state)
        assert len(result["final_results"]) == 2
        assert all(r.agent_path == ["classifier"] for r in result["final_results"])

    @patch("section2.classifier._call_llm_with_retry")
    @patch("section2.classifier.get_llm")
    def test_full_pipeline_with_incompletes(self, mock_get_llm, mock_call):
        """End-to-end test with Incomplete sentences routed to Embedded Agent."""
        # First call: classification (batch)
        # Second call: embedded analysis
        mock_call.side_effect = [
            json.dumps([
                {"sentence": "I went to the store.", "classification": "Simple", "confidence": 0.9, "reasoning": "ok"},
                {"sentence": "Becuz my mom.", "classification": "Incomplete", "confidence": 0.8, "reasoning": "Fragment"},
            ]),
            json.dumps({
                "found": True,
                "embedded_sentence": "my mom",
                "classification": "Simple",
                "reasoning": "Subject only but treating as minimal",
                "all_found": [{"sentence": "my mom", "classification": "Simple"}],
            }),
        ]
        mock_get_llm.return_value = MagicMock()

        pipeline = build_pipeline()
        initial_state: PipelineState = {
            "sentences": ["I went to the store.", "Becuz my mom."],
            "classification_results": [],
            "incomplete_indices": [],
            "embedded_results": {},
            "final_results": [],
        }

        result = pipeline.invoke(initial_state)
        assert len(result["final_results"]) == 2
        # First should only go through classifier
        assert result["final_results"][0].agent_path == ["classifier"]
        # Second should go through both agents
        assert result["final_results"][1].agent_path == ["classifier", "embedded_sentence"]
        assert result["final_results"][1].final_classification == "Simple"
