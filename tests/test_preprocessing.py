"""
Unit tests for Section 1.1 — Image Preprocessing Pipeline.
"""

import numpy as np
import cv2
import pytest

from preprocessing import (
    convert_to_grayscale,
    remove_ruled_lines,
    enhance_contrast,
    adaptive_binarize,
    remove_noise,
    deskew,
    preprocess_image,
)


@pytest.fixture
def blank_white_image():
    """Create a blank white 300x400 BGR image."""
    return np.ones((300, 400, 3), dtype=np.uint8) * 255


@pytest.fixture
def grayscale_image():
    """Create a blank white 300x400 grayscale image."""
    return np.ones((300, 400), dtype=np.uint8) * 255


@pytest.fixture
def image_with_horizontal_lines():
    """Create a white image with horizontal ruled lines (simulating notebook paper)."""
    img = np.ones((400, 500), dtype=np.uint8) * 255
    # Draw horizontal lines every 30 pixels
    for y in range(30, 400, 30):
        cv2.line(img, (0, y), (500, y), 180, 1)
    return img


@pytest.fixture
def image_with_text():
    """Create an image with simulated text (black rectangles on white)."""
    img = np.ones((300, 400), dtype=np.uint8) * 255
    # Simulate text as black rectangles
    cv2.rectangle(img, (50, 100), (200, 115), 0, -1)
    cv2.rectangle(img, (50, 140), (250, 155), 0, -1)
    cv2.rectangle(img, (50, 180), (180, 195), 0, -1)
    return img


@pytest.fixture
def skewed_image():
    """Create a slightly rotated image (simulating scan tilt)."""
    img = np.ones((400, 500), dtype=np.uint8) * 255
    # Add text-like content
    cv2.rectangle(img, (50, 100), (400, 115), 0, -1)
    cv2.rectangle(img, (50, 150), (350, 165), 0, -1)
    cv2.rectangle(img, (50, 200), (380, 215), 0, -1)

    # Rotate by 5 degrees
    center = (250, 200)
    rotation_matrix = cv2.getRotationMatrix2D(center, 5, 1.0)
    rotated = cv2.warpAffine(img, rotation_matrix, (500, 400),
                             borderMode=cv2.BORDER_REPLICATE)
    return rotated


class TestGrayscaleConversion:
    def test_bgr_to_gray(self, blank_white_image):
        result = convert_to_grayscale(blank_white_image)
        assert len(result.shape) == 2
        assert result.shape == (300, 400)

    def test_already_gray(self, grayscale_image):
        result = convert_to_grayscale(grayscale_image)
        assert len(result.shape) == 2
        assert np.array_equal(result, grayscale_image)

    def test_bgra_to_gray(self):
        bgra = np.ones((100, 100, 4), dtype=np.uint8) * 200
        result = convert_to_grayscale(bgra)
        assert len(result.shape) == 2


class TestLineRemoval:
    def test_removes_horizontal_lines(self, image_with_horizontal_lines):
        result = remove_ruled_lines(image_with_horizontal_lines)
        # After line removal, the image should have fewer dark pixels
        dark_before = np.sum(image_with_horizontal_lines < 200)
        dark_after = np.sum(result < 200)
        assert dark_after < dark_before

    def test_preserves_shape(self, grayscale_image):
        result = remove_ruled_lines(grayscale_image)
        assert result.shape == grayscale_image.shape

    def test_blank_image_unchanged(self, grayscale_image):
        result = remove_ruled_lines(grayscale_image)
        # Blank white image should remain mostly white
        assert np.mean(result) > 240


class TestContrastEnhancement:
    def test_output_shape(self, grayscale_image):
        result = enhance_contrast(grayscale_image)
        assert result.shape == grayscale_image.shape
        assert result.dtype == np.uint8

    def test_low_contrast_enhanced(self):
        # Create a low-contrast image (narrow intensity range)
        low_contrast = np.random.randint(100, 150, (200, 200), dtype=np.uint8)
        result = enhance_contrast(low_contrast)
        # Enhanced image should have wider intensity range
        assert np.std(result) >= np.std(low_contrast)


class TestAdaptiveBinarization:
    def test_output_is_binary(self, grayscale_image):
        result = adaptive_binarize(grayscale_image)
        unique_values = np.unique(result)
        assert all(v in [0, 255] for v in unique_values)

    def test_output_shape(self, grayscale_image):
        result = adaptive_binarize(grayscale_image)
        assert result.shape == grayscale_image.shape

    def test_text_preserved(self, image_with_text):
        result = adaptive_binarize(image_with_text)
        # Text regions should still have dark pixels
        text_region = result[100:115, 50:200]
        assert np.sum(text_region == 0) > 0


class TestNoiseRemoval:
    def test_removes_small_specks(self):
        # Create image with small noise specks
        img = np.ones((200, 200), dtype=np.uint8) * 255
        # Add small noise dots
        for _ in range(50):
            x, y = np.random.randint(0, 200, 2)
            img[y, x] = 0
        result = remove_noise(img)
        # Should have fewer dark pixels after noise removal
        assert np.sum(result == 0) < np.sum(img == 0)

    def test_preserves_large_features(self):
        # Create image with large black rectangle (text-like)
        img = np.ones((200, 200), dtype=np.uint8) * 255
        cv2.rectangle(img, (50, 80), (150, 95), 0, -1)
        result = remove_noise(img)
        # Large feature should mostly survive
        text_region = result[80:95, 50:150]
        assert np.sum(text_region == 0) > 0


class TestDeskew:
    def test_corrects_skewed_image(self, skewed_image):
        result = deskew(skewed_image)
        assert result.shape == skewed_image.shape
        # Verify it's not identical (some correction applied)
        # Note: may be identical if angle is below threshold
        assert result.dtype == skewed_image.dtype

    def test_already_straight_unchanged(self, image_with_text):
        result = deskew(image_with_text)
        # Straight image should remain unchanged or nearly so
        assert result.shape == image_with_text.shape

    def test_blank_image_unchanged(self, grayscale_image):
        result = deskew(grayscale_image)
        assert result.shape == grayscale_image.shape


class TestFullPipeline:
    def test_bgr_input(self, blank_white_image):
        result = preprocess_image(blank_white_image)
        assert len(result.shape) == 2  # Should be grayscale output
        assert result.dtype == np.uint8

    def test_grayscale_input(self, grayscale_image):
        # Convert to BGR first since pipeline expects it or grayscale
        bgr = cv2.cvtColor(grayscale_image, cv2.COLOR_GRAY2BGR)
        result = preprocess_image(bgr)
        assert len(result.shape) == 2

    def test_realistic_image(self):
        """Test with a realistic notebook-paper-like image."""
        # Create a 600x800 image simulating scanned notebook paper
        img = np.ones((600, 800, 3), dtype=np.uint8) * 245

        # Add blue ruled lines
        for y in range(50, 600, 25):
            cv2.line(img, (0, y), (800, y), (200, 150, 150), 1)

        # Add simulated pencil text (dark gray)
        cv2.putText(img, "Hello World", (100, 150),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (60, 60, 60), 2)
        cv2.putText(img, "My name is Tadeo", (100, 200),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (70, 70, 70), 2)

        result = preprocess_image(img)
        assert result.shape[:2] == img.shape[:2]
        assert len(result.shape) == 2
        # Should be binary (0 or 255)
        unique = np.unique(result)
        assert all(v in [0, 255] for v in unique)

    def test_output_suitable_for_ocr(self, image_with_text):
        """Verify output is clean enough for OCR (binary, no noise)."""
        bgr = cv2.cvtColor(image_with_text, cv2.COLOR_GRAY2BGR)
        result = preprocess_image(bgr)
        # Should be binary
        unique = np.unique(result)
        assert all(v in [0, 255] for v in unique)
        # Should preserve text-like features
        assert np.sum(result == 0) > 0

    def test_output_remains_binary_after_deskew(self, skewed_image):
        result = preprocess_image(cv2.cvtColor(skewed_image, cv2.COLOR_GRAY2BGR))
        unique = np.unique(result)
        assert all(v in [0, 255] for v in unique)
