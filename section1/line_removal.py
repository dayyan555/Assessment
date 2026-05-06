"""
Line Removal Preprocessing for Ruled Paper
Removes only horizontal lines while preserving handwriting.
"""

import cv2
import numpy as np


def remove_horizontal_lines(image: np.ndarray, line_threshold: int = 50) -> np.ndarray:
    """
    Remove horizontal lines from ruled paper while preserving handwriting.

    Args:
        image: Input grayscale image
        line_threshold: Minimum line length to be considered a ruling (pixels)

    Returns:
        Image with horizontal lines removed
    """
    # Work on a copy
    result = image.copy()

    # Binarize image
    _, binary = cv2.threshold(result, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Invert (assuming lines are dark on light background)
    binary_inv = cv2.bitwise_not(binary)

    # Create horizontal kernel (1 pixel tall, line_threshold wide)
    horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (line_threshold, 1))

    # Detect horizontal lines using morphological operations
    detected_lines = cv2.morphologyEx(binary_inv, cv2.MORPH_OPEN, horizontal_kernel, iterations=2)

    # Remove detected lines from original image
    # Find line pixels
    line_pixels = detected_lines > 0

    # Set line pixels to white in result
    result[line_pixels] = 255

    return result


def remove_lines_adaptive(image: np.ndarray) -> np.ndarray:
    """
    Adaptive line removal that detects ruling pattern automatically.

    Args:
        image: Input grayscale image

    Returns:
        Image with horizontal lines removed
    """
    h, w = image.shape[:2]

    # Convert to grayscale if needed
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    # Binarize
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    binary_inv = cv2.bitwise_not(binary)

    # Detect horizontal lines with multiple kernel sizes
    # Try different line lengths to catch different ruling styles
    line_lengths = [w // 4, w // 3, w // 2]  # Different minimum line lengths

    all_lines = np.zeros_like(binary_inv)

    for length in line_lengths:
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (length, 1))
        lines = cv2.morphologyEx(binary_inv, cv2.MORPH_OPEN, kernel, iterations=1)
        all_lines = cv2.bitwise_or(all_lines, lines)

    # Remove detected lines
    result = gray.copy()
    line_pixels = all_lines > 0
    result[line_pixels] = 255

    return result


def selective_preprocess(image: np.ndarray, remove_lines: bool = True) -> np.ndarray:
    """
    Selective preprocessing: only remove lines, keep text raw.

    Args:
        image: Input image (BGR or grayscale)
        remove_lines: Whether to remove horizontal ruled lines

    Returns:
        Preprocessed image
    """
    # Convert to grayscale
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    if not remove_lines:
        return gray

    # Remove horizontal lines
    result = remove_lines_adaptive(gray)

    return result


def process_with_line_removal(image: np.ndarray, aggressive: bool = False) -> np.ndarray:
    """
    Process image with optional aggressive line removal.

    Args:
        image: Input image
        aggressive: If True, use more aggressive line removal

    Returns:
        Processed image
    """
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    if aggressive:
        # More aggressive: remove thinner lines too
        result = gray.copy()
        _, binary = cv2.threshold(result, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        binary_inv = cv2.bitwise_not(binary)

        # Multiple passes with different kernel sizes
        h, w = gray.shape
        for line_width in [1, 2, 3]:
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (w // 3, line_width))
            lines = cv2.morphologyEx(binary_inv, cv2.MORPH_OPEN, kernel)
            result[lines > 0] = 255

        return result
    else:
        # Gentle: only obvious ruling lines
        return remove_lines_adaptive(gray)
