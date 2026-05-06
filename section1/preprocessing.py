"""
Section 1.1 — Image Preprocessing Pipeline

Preprocessing steps applied (5 of 6 required):
1. Grayscale Conversion
2. Line Removal (morphological horizontal kernel + inpainting)
3. Contrast Enhancement (CLAHE)
4. Adaptive Binarization (Gaussian adaptive thresholding)
5. Noise Removal (morphological opening + median blur)
6. Deskewing (minAreaRect angle detection)

Step considered but excluded: Stroke normalization — risky for child's irregular
handwriting where normalizing stroke width could merge closely-spaced letters.
"""

import cv2
import numpy as np
from pathlib import Path
from typing import List, Optional


def _verbose_enabled() -> bool:
    import os

    return os.environ.get("PREPROCESS_VERBOSE", "1").strip().lower() in {"1", "true", "yes", "on"}


def _log(message: str) -> None:
    if _verbose_enabled():
        print(message)


def convert_to_grayscale(image: np.ndarray) -> np.ndarray:
    """Convert BGR image to grayscale."""
    if len(image.shape) == 2:
        return image
    if image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def remove_ruled_lines(gray: np.ndarray) -> np.ndarray:
    """
    Remove horizontal ruled lines from notebook paper using morphological
    operations and inpainting. Preserves text strokes that cross the lines.
    """
    horizontal_kernel_length = max(gray.shape[1] // 30, 20)
    horizontal_kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT, (horizontal_kernel_length, 1)
    )

    inverted = cv2.bitwise_not(gray)
    lines_mask = cv2.morphologyEx(inverted, cv2.MORPH_OPEN, horizontal_kernel)

    _, lines_binary = cv2.threshold(lines_mask, 50, 255, cv2.THRESH_BINARY)

    dilate_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 3))
    lines_dilated = cv2.dilate(lines_binary, dilate_kernel, iterations=1)

    result = cv2.inpaint(gray, lines_dilated, inpaintRadius=2, flags=cv2.INPAINT_TELEA)
    return result


def enhance_contrast(gray: np.ndarray, gentle=True) -> np.ndarray:
    """
    Apply CLAHE to compensate for faint pencil strokes and uneven lighting.

    For pencil handwriting, use gentle enhancement to avoid amplifying noise.
    """
    if gentle:
        # Gentle CLAHE for pencil - lower clipLimit preserves faint strokes
        clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8))
    else:
        # Standard CLAHE
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(gray)


def adaptive_binarize(gray: np.ndarray, method='sauvola') -> np.ndarray:
    """
    Apply adaptive thresholding optimized for faint pencil handwriting.

    Research shows Sauvola/Niblack methods work best for pencil on lined paper.
    Block size of 11 recommended for 300 DPI scans (covers 2-3 character widths).
    """
    if method == 'sauvola':
        # Sauvola's method - best for faint pencil strokes
        # Uses local mean and standard deviation
        window_size = 11  # Research-recommended for 300 DPI
        k = 0.2  # Sauvola parameter (0.2-0.5 for pencil)
        R = 128  # Dynamic range of standard deviation

        # Compute local mean and std using integral images for efficiency
        mean = cv2.boxFilter(gray, cv2.CV_32F, (window_size, window_size))
        mean_sq = cv2.boxFilter(gray.astype(np.float32)**2, cv2.CV_32F, (window_size, window_size))
        std = np.sqrt(mean_sq - mean**2)

        # Sauvola threshold
        threshold = mean * (1 + k * ((std / R) - 1))
        binary = np.where(gray > threshold, 255, 0).astype(np.uint8)
    else:
        # Fallback: Gentle Gaussian adaptive thresholding
        # Less aggressive than default (larger block, lower C)
        binary = cv2.adaptiveThreshold(
            gray,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            blockSize=11,  # Research-recommended
            C=2,  # Lower C = gentler (was 10, too aggressive for pencil)
        )
    return binary


def remove_noise(binary: np.ndarray, gentle=True) -> np.ndarray:
    """
    Remove noise while preserving faint pencil strokes.

    Gentle mode uses smaller kernel to avoid destroying thin strokes.
    """
    if gentle:
        # Very gentle noise removal for pencil
        # Small kernel (1x1) only removes isolated pixels
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (1, 1))
        opened = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=1)
        # Skip median blur - can destroy faint strokes
        denoised = opened
    else:
        # Standard noise removal
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
        opened = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
        denoised = cv2.medianBlur(opened, 3)
    return denoised


def deskew(image: np.ndarray) -> np.ndarray:
    """Detect text angle using minAreaRect on contours and rotate with warpAffine."""
    if len(image.shape) == 2:
        work_img = image.copy()
    else:
        work_img = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    inverted = cv2.bitwise_not(work_img)
    coords = np.column_stack(np.where(inverted > 0))

    if len(coords) < 10:
        return image

    angle = cv2.minAreaRect(coords)[-1]
    if angle < -45:
        angle = -(90 + angle)
    else:
        angle = -angle

    if abs(angle) < 0.5 or abs(angle) > 15:
        return image

    (h, w) = image.shape[:2]
    center = (w // 2, h // 2)
    rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(
        image,
        rotation_matrix,
        (w, h),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return rotated


def ensure_binary(image: np.ndarray) -> np.ndarray:
    """Force the image back to a clean binary mask after geometric transforms."""
    if len(image.shape) != 2:
        image = convert_to_grayscale(image)
    _, binary = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return binary


def preprocess_image(image: np.ndarray, for_handwriting=True) -> np.ndarray:
    """
    Preprocess image for OCR.

    for_handwriting=True uses gentle processing optimized for pencil on lined paper.
    Research shows aggressive preprocessing destroys faint pencil strokes.
    """
    _log(f"[preprocess] input shape={image.shape}, for_handwriting={for_handwriting}")
    gray = convert_to_grayscale(image)
    _log(f"[preprocess] grayscale shape={gray.shape}")

    # Remove ruled lines (essential for lined notebook paper)
    no_lines = remove_ruled_lines(gray)
    _log("[preprocess] ruled lines removed")

    # Gentle contrast enhancement for pencil
    enhanced = enhance_contrast(no_lines, gentle=for_handwriting)
    _log("[preprocess] contrast enhanced")

    # Adaptive thresholding (Sauvola for pencil)
    binary = adaptive_binarize(enhanced, method='sauvola' if for_handwriting else 'gaussian')
    _log(f"[preprocess] binarized unique_values={sorted(int(v) for v in np.unique(binary).tolist())[:10]}")

    # Gentle noise removal
    denoised = remove_noise(binary, gentle=for_handwriting)
    _log("[preprocess] noise removed")

    # Deskew
    deskewed = deskew(denoised)
    _log("[preprocess] deskew applied")

    # Final binary cleanup
    final = ensure_binary(deskewed)
    _log(f"[preprocess] final binary unique_values={sorted(int(v) for v in np.unique(final).tolist())[:10]}")
    return final


def preprocess_from_path(image_path: str) -> np.ndarray:
    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Could not load image: {image_path}")
    return preprocess_image(image)


def pdf_to_images(pdf_path: str) -> List[np.ndarray]:
    try:
        from pdf2image import convert_from_path

        pil_images = convert_from_path(pdf_path, dpi=300)
        images = []
        for pil_img in pil_images:
            img_array = np.array(pil_img)
            if len(img_array.shape) == 3 and img_array.shape[2] == 3:
                img_array = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
            images.append(img_array)
        return images
    except ImportError:
        raise ImportError(
            "pdf2image is required for PDF processing. "
            "Install with: pip install pdf2image"
        )


def preprocess_pdf(pdf_path: str, output_dir: Optional[str] = None) -> List[np.ndarray]:
    images = pdf_to_images(pdf_path)
    preprocessed = []
    for i, img in enumerate(images):
        processed = preprocess_image(img)
        preprocessed.append(processed)
        if output_dir:
            out_path = Path(output_dir) / f"page_{i + 1}_preprocessed.png"
            Path(output_dir).mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out_path), processed)
    return preprocessed
