"""
Section 1.2 — OCR Extraction & Sentence Segmentation
"""

import re
import numpy as np
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field
from pathlib import Path

from section1.preprocessing import preprocess_image, pdf_to_images

LOW_CONFIDENCE_THRESHOLD = 0.4

METADATA_PATTERNS = [
    re.compile(r"^\s*name\s*[:;]", re.IGNORECASE),
    re.compile(r"^\s*date\s*[:;]", re.IGNORECASE),
    re.compile(r"^\s*class\s*[:;]", re.IGNORECASE),
    re.compile(r"\b(PS\s*\d+|P\.?S\.?\s*\d+)\b", re.IGNORECASE),
    re.compile(r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b"),
    re.compile(r"\b(january|february|march|april|may|june|july|august|september|october|november|december)\s+\d{1,2}", re.IGNORECASE),
    re.compile(r"^\s*\d{1,2}(st|nd|rd|th)?\s+grade", re.IGNORECASE),
    re.compile(r"^\s*(title|subject|topic)\s*[:;]", re.IGNORECASE),
]


@dataclass
class OCRRegion:
    text: str
    confidence: float
    bbox: List[List[int]]
    low_confidence: bool = False
    center_y: float = 0.0
    center_x: float = 0.0


@dataclass
class ExtractionResult:
    sentences: List[str] = field(default_factory=list)
    low_confidence_regions: List[Dict[str, Any]] = field(default_factory=list)
    raw_ocr_text: str = ""
    reconstructed_text: str = ""
    raw_text: str = ""
    metadata_lines: List[str] = field(default_factory=list)
    page_number: int = 1


def create_reader(gpu: bool = False):
    # Lazy import to avoid importing heavy OCR/torch stack during test collection.
    import easyocr

    return easyocr.Reader(["en"], gpu=gpu)


def is_metadata_line(text: str) -> bool:
    text_stripped = text.strip()
    if not text_stripped:
        return True
    for pattern in METADATA_PATTERNS:
        if pattern.search(text_stripped):
            return True
    if len(text_stripped) <= 18 and not re.search(r"[.!?]", text_stripped):
        lowered = text_stripped.lower()
        if lowered in {"name", "date", "title", "class", "subject", "topic"}:
            return True
    return False


def is_header_region(bbox: List[List[int]], image_height: int, threshold: float = 0.12) -> bool:
    min_y = min(point[1] for point in bbox)
    return min_y < image_height * threshold


def _bbox_centroid(bbox: List[List[int]]) -> tuple[float, float]:
    xs = [point[0] for point in bbox]
    ys = [point[1] for point in bbox]
    return sum(ys) / len(ys), sum(xs) / len(xs)


def _group_lines(regions: List[OCRRegion]) -> List[List[OCRRegion]]:
    if not regions:
        return []
    sorted_regions = sorted(regions, key=lambda r: (r.center_y, r.center_x))
    heights = []
    for region in sorted_regions:
        ys = [p[1] for p in region.bbox]
        heights.append(max(ys) - min(ys))
    median_height = sorted(heights)[len(heights) // 2] if heights else 20
    line_threshold = max(12.0, float(median_height) * 0.8)

    lines: List[List[OCRRegion]] = []
    for region in sorted_regions:
        if not lines:
            lines.append([region])
            continue
        last_line = lines[-1]
        if abs(region.center_y - last_line[-1].center_y) <= line_threshold:
            last_line.append(region)
            last_line.sort(key=lambda r: r.center_x)
        else:
            lines.append([region])
    return lines


def segment_sentences(text: str) -> List[str]:
    if not text.strip():
        return []
    text = re.sub(r"\s+", " ", text.strip())
    sentence_pattern = re.compile(r"(?<=[.!?])\s+(?=[A-Z])|(?<=[.!?])$|\n+")
    sentences = sentence_pattern.split(text)
    sentences = [s.strip() for s in sentences if s and s.strip()]
    if len(sentences) <= 1 and len(text) > 100:
        sentences = _spacy_sentence_split(text)
    return _merge_fragments(sentences)


def _line_gap_to_text(lines: List[List[OCRRegion]]) -> str:
    text_lines = []
    for line in lines:
        line_text = " ".join(region.text.strip() for region in line if region.text.strip())
        if line_text:
            text_lines.append(line_text)
    return "\n".join(text_lines)


def _raw_ocr_text(regions: List[OCRRegion]) -> str:
    return "\n".join(region.text.strip() for region in regions if region.text.strip())


def _spacy_sentence_split(text: str) -> List[str]:
    try:
        import spacy
        nlp = spacy.blank("en")
        nlp.add_pipe("sentencizer")
        doc = nlp(text)
        return [sent.text.strip() for sent in doc.sents if sent.text.strip()]
    except ImportError:
        parts = re.split(r"[.!?]+", text)
        return [p.strip() for p in parts if p.strip()]


def _merge_fragments(sentences: List[str], min_length: int = 10) -> List[str]:
    if not sentences:
        return []
    merged = [sentences[0]]
    for sent in sentences[1:]:
        if len(sent) < min_length and not sent[-1:] in ".!?":
            merged[-1] = merged[-1] + " " + sent
        else:
            merged.append(sent)
    return merged


def extract_text(
    image: np.ndarray,
    reader: Optional[Any] = None,
    confidence_threshold: float = LOW_CONFIDENCE_THRESHOLD,
    page_number: int = 1,
    preprocess: bool = True,
) -> ExtractionResult:
    if reader is None:
        reader = create_reader()
    image_height = image.shape[0]
    processed = preprocess_image(image) if preprocess else image
    results = reader.readtext(processed)
    regions: List[OCRRegion] = []
    metadata_lines: List[str] = []
    low_confidence_regions: List[Dict[str, Any]] = []
    for bbox, text, confidence in results:
        center_y, center_x = _bbox_centroid([[int(p[0]), int(p[1])] for p in bbox])
        region = OCRRegion(
            text=text,
            confidence=confidence,
            bbox=[[int(p[0]), int(p[1])] for p in bbox],
            low_confidence=confidence < confidence_threshold,
            center_y=center_y,
            center_x=center_x,
        )
        regions.append(region)

    kept_regions: List[OCRRegion] = []
    for region in sorted(regions, key=lambda r: (r.center_y, r.center_x)):
        if is_header_region(region.bbox, image_height) and is_metadata_line(region.text):
            metadata_lines.append(region.text)
            continue
        if is_metadata_line(region.text):
            metadata_lines.append(region.text)
            continue
        if region.low_confidence:
            low_confidence_regions.append({
                "text": region.text,
                "confidence": round(region.confidence, 3),
                "bbox": region.bbox,
                "low_confidence": True,
            })
        kept_regions.append(region)

    grouped_lines = _group_lines(kept_regions)
    reconstructed_text = _line_gap_to_text(grouped_lines)
    raw_ocr_text = _raw_ocr_text(kept_regions)
    sentences = segment_sentences(reconstructed_text)
    return ExtractionResult(
        sentences=sentences,
        low_confidence_regions=low_confidence_regions,
        raw_ocr_text=raw_ocr_text,
        reconstructed_text=reconstructed_text,
        raw_text=reconstructed_text,
        metadata_lines=metadata_lines,
        page_number=page_number,
    )


def extract_from_pdf(
    pdf_path: str,
    gpu: bool = False,
    confidence_threshold: float = LOW_CONFIDENCE_THRESHOLD,
) -> List[ExtractionResult]:
    images = pdf_to_images(pdf_path)
    reader = create_reader(gpu=gpu)
    results = []
    for i, image in enumerate(images):
        results.append(
            extract_text(
                image,
                reader=reader,
                confidence_threshold=confidence_threshold,
                page_number=i + 1,
            )
        )
    return results


def extract_from_image(
    image_path: str,
    gpu: bool = False,
    confidence_threshold: float = LOW_CONFIDENCE_THRESHOLD,
) -> ExtractionResult:
    import cv2

    image = cv2.imread(image_path)
    if image is None:
        raise FileNotFoundError(f"Could not load image: {image_path}")
    reader = create_reader(gpu=gpu)
    return extract_text(image, reader=reader, confidence_threshold=confidence_threshold)


def results_to_dict(result: ExtractionResult) -> Dict[str, Any]:
    return {
        "page_number": result.page_number,
        "sentences": result.sentences,
        "raw_text": result.raw_text,
        "raw_ocr_text": result.raw_ocr_text,
        "reconstructed_text": result.reconstructed_text,
        "low_confidence_regions": result.low_confidence_regions,
        "metadata_lines": result.metadata_lines,
        "sentence_count": len(result.sentences),
        "low_confidence_count": len(result.low_confidence_regions),
    }
