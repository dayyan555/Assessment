"""
Unit tests for Section 1.2 — OCR Extraction & Sentence Segmentation.
"""

import numpy as np
import cv2
import pytest
from unittest.mock import patch, MagicMock

from section1.ocr_pipeline import (
    is_metadata_line,
    is_header_region,
    segment_sentences,
    extract_text,
    OCRRegion,
    ExtractionResult,
    _merge_fragments,
)


class TestMetadataDetection:
    def test_name_line(self):
        assert is_metadata_line("Name: Tadeo") is True
        assert is_metadata_line("name: Tadeo Rodriguez") is True

    def test_date_line(self):
        assert is_metadata_line("Date: 3/15/2024") is True
        assert is_metadata_line("March 15") is True

    def test_class_line(self):
        assert is_metadata_line("Class: 3A") is True
        assert is_metadata_line("PS179") is True
        assert is_metadata_line("PS 179") is True

    def test_grade_line(self):
        assert is_metadata_line("3rd grade") is True

    def test_normal_text_not_metadata(self):
        assert is_metadata_line("I went to the store") is False
        assert is_metadata_line("My friend and I played") is False
        assert is_metadata_line("The dog ran fast") is False

    def test_empty_line(self):
        assert is_metadata_line("") is True
        assert is_metadata_line("   ") is True


class TestHeaderRegionDetection:
    def test_top_region_is_header(self):
        # bbox at top 5% of 1000-pixel tall image
        bbox = [[10, 30], [200, 30], [200, 50], [10, 50]]
        assert is_header_region(bbox, 1000, threshold=0.12) is True

    def test_middle_region_not_header(self):
        # bbox at middle of image
        bbox = [[10, 400], [200, 400], [200, 420], [10, 420]]
        assert is_header_region(bbox, 1000, threshold=0.12) is False

    def test_bottom_region_not_header(self):
        bbox = [[10, 900], [200, 900], [200, 920], [10, 920]]
        assert is_header_region(bbox, 1000, threshold=0.12) is False

    def test_boundary_case(self):
        # Exactly at threshold
        bbox = [[10, 120], [200, 120], [200, 140], [10, 140]]
        assert is_header_region(bbox, 1000, threshold=0.12) is False


class TestSentenceSegmentation:
    def test_simple_period_split(self):
        text = "I went to the store. She stayed home."
        result = segment_sentences(text)
        assert len(result) == 2
        assert "I went to the store." in result[0]
        assert "She stayed home." in result[1]

    def test_question_mark_split(self):
        text = "Did you go? Yes I did."
        result = segment_sentences(text)
        assert len(result) == 2

    def test_exclamation_split(self):
        text = "That was fun! I want to go again."
        result = segment_sentences(text)
        assert len(result) == 2

    def test_single_sentence(self):
        text = "I went to the store."
        result = segment_sentences(text)
        assert len(result) == 1
        assert result[0] == "I went to the store."

    def test_empty_text(self):
        assert segment_sentences("") == []
        assert segment_sentences("   ") == []

    def test_no_punctuation(self):
        text = "I went to the store and then I came home"
        result = segment_sentences(text)
        assert len(result) >= 1

    def test_multiple_spaces_normalized(self):
        text = "I went   to   the store.  She stayed   home."
        result = segment_sentences(text)
        assert len(result) == 2
        # Should not have multiple consecutive spaces
        for sent in result:
            assert "  " not in sent

    def test_ocr_artifacts(self):
        """Test handling of text without proper capitalization after periods."""
        text = "i went to the store. she stayed home."
        result = segment_sentences(text)
        # May not split on lowercase after period, which is correct behavior
        assert len(result) >= 1


class TestMergeFragments:
    def test_merges_short_fragments(self):
        sentences = ["I went to the store.", "and", "She stayed home."]
        result = _merge_fragments(sentences)
        assert len(result) == 2

    def test_preserves_normal_sentences(self):
        sentences = ["I went to the store.", "She stayed home yesterday."]
        result = _merge_fragments(sentences)
        assert len(result) == 2

    def test_empty_list(self):
        assert _merge_fragments([]) == []

    def test_single_sentence(self):
        result = _merge_fragments(["Hello world."])
        assert len(result) == 1


class TestExtractText:
    @patch("section1.ocr_pipeline.create_reader")
    @patch("section1.ocr_pipeline.preprocess_image")
    def test_basic_extraction(self, mock_preprocess, mock_reader_factory):
        """Test basic text extraction with mocked EasyOCR."""
        # Create a dummy image
        image = np.ones((500, 400, 3), dtype=np.uint8) * 255

        # Mock preprocessing to return the image as-is (grayscale)
        mock_preprocess.return_value = np.ones((500, 400), dtype=np.uint8) * 255

        # Mock EasyOCR reader
        mock_reader = MagicMock()
        mock_reader.readtext.return_value = [
            ([[50, 200], [300, 200], [300, 220], [50, 220]], "I went to the store.", 0.95),
            ([[50, 250], [350, 250], [350, 270], [50, 270]], "My friend came too.", 0.88),
        ]
        mock_reader_factory.return_value = mock_reader

        result = extract_text(image, reader=mock_reader)

        assert isinstance(result, ExtractionResult)
        assert len(result.sentences) >= 1
        assert result.raw_text != ""
        assert len(result.low_confidence_regions) == 0

    @patch("section1.ocr_pipeline.create_reader")
    @patch("section1.ocr_pipeline.preprocess_image")
    def test_low_confidence_flagging(self, mock_preprocess, mock_reader_factory):
        """Test that low-confidence regions are flagged."""
        image = np.ones((500, 400, 3), dtype=np.uint8) * 255
        mock_preprocess.return_value = np.ones((500, 400), dtype=np.uint8) * 255

        mock_reader = MagicMock()
        mock_reader.readtext.return_value = [
            ([[50, 200], [300, 200], [300, 220], [50, 220]], "Clear text here.", 0.92),
            ([[50, 250], [350, 250], [350, 270], [50, 270]], "Unclear txt", 0.25),
        ]
        mock_reader_factory.return_value = mock_reader

        result = extract_text(image, reader=mock_reader, confidence_threshold=0.4)

        assert len(result.low_confidence_regions) == 1
        assert result.low_confidence_regions[0]["confidence"] == 0.25
        assert result.low_confidence_regions[0]["low_confidence"] is True

    @patch("section1.ocr_pipeline.create_reader")
    @patch("section1.ocr_pipeline.preprocess_image")
    def test_metadata_exclusion(self, mock_preprocess, mock_reader_factory):
        """Test that header/metadata lines are excluded from main text."""
        image = np.ones((1000, 800, 3), dtype=np.uint8) * 255
        mock_preprocess.return_value = np.ones((1000, 800), dtype=np.uint8) * 255

        mock_reader = MagicMock()
        mock_reader.readtext.return_value = [
            # Header region (top 12% of 1000px = within 120px)
            ([[50, 30], [300, 30], [300, 50], [50, 50]], "Name: Tadeo", 0.90),
            ([[50, 60], [300, 60], [300, 80], [50, 80]], "Date: 3/15/2024", 0.88),
            # Body text (below header)
            ([[50, 300], [400, 300], [400, 320], [50, 320]], "I went to the park.", 0.95),
        ]
        mock_reader_factory.return_value = mock_reader

        result = extract_text(image, reader=mock_reader)

        assert "Name: Tadeo" in result.metadata_lines
        assert "Date: 3/15/2024" in result.metadata_lines
        assert "park" in result.raw_text
        assert "Tadeo" not in result.raw_text

    @patch("section1.ocr_pipeline.create_reader")
    @patch("section1.ocr_pipeline.preprocess_image")
    def test_skewed_image_handling(self, mock_preprocess, mock_reader_factory):
        """Test that skewed images still produce valid results."""
        # Create a slightly rotated image
        img = np.ones((400, 500, 3), dtype=np.uint8) * 255
        center = (250, 200)
        rotation_matrix = cv2.getRotationMatrix2D(center, 7, 1.0)
        skewed = cv2.warpAffine(img, rotation_matrix, (500, 400))

        mock_preprocess.return_value = np.ones((400, 500), dtype=np.uint8) * 255

        mock_reader = MagicMock()
        mock_reader.readtext.return_value = [
            ([[50, 200], [300, 200], [300, 220], [50, 220]], "Skewed text here.", 0.75),
        ]
        mock_reader_factory.return_value = mock_reader

        result = extract_text(skewed, reader=mock_reader)
        assert len(result.sentences) >= 1

    @patch("section1.ocr_pipeline.create_reader")
    @patch("section1.ocr_pipeline.preprocess_image")
    def test_low_contrast_image(self, mock_preprocess, mock_reader_factory):
        """Test handling of low-contrast (faded pencil) images."""
        # Create low-contrast image
        img = np.random.randint(180, 220, (300, 400, 3), dtype=np.uint8)
        mock_preprocess.return_value = np.ones((300, 400), dtype=np.uint8) * 255

        mock_reader = MagicMock()
        mock_reader.readtext.return_value = [
            ([[50, 150], [300, 150], [300, 170], [50, 170]], "Faded text.", 0.55),
        ]
        mock_reader_factory.return_value = mock_reader

        result = extract_text(img, reader=mock_reader)
        assert len(result.sentences) >= 1
        # Low contrast but above threshold
        assert len(result.low_confidence_regions) == 0

    @patch("section1.ocr_pipeline.create_reader")
    @patch("section1.ocr_pipeline.preprocess_image")
    def test_empty_image(self, mock_preprocess, mock_reader_factory):
        """Test handling of blank image with no text detected."""
        image = np.ones((300, 400, 3), dtype=np.uint8) * 255
        mock_preprocess.return_value = np.ones((300, 400), dtype=np.uint8) * 255

        mock_reader = MagicMock()
        mock_reader.readtext.return_value = []
        mock_reader_factory.return_value = mock_reader

        result = extract_text(image, reader=mock_reader)
        assert result.sentences == []
        assert result.raw_text == ""
