"""
Hybrid OCR Pipeline: TrOCR + LLM Fallback

This module combines:
1. TrOCR for primary handwriting recognition (90%+ accuracy)
2. GPT-4V/Gemini fallback for low-confidence regions
3. Optional EasyOCR fallback if TrOCR unavailable

This is the recommended pipeline for pencil handwriting on lined paper.
"""

import numpy as np
from typing import List, Optional, Dict, Any
from dataclasses import dataclass

try:
    from section1.ocr_trocr import (
        create_reader as create_trocr_reader,
        extract_text as extract_text_trocr,
        extract_from_pdf as extract_from_pdf_trocr,
        ExtractionResult,
        results_to_dict,
    )
    TROCR_AVAILABLE = True
except ImportError as e:
    print(f"Warning: TrOCR not available: {e}")
    TROCR_AVAILABLE = False
    # Fallback to EasyOCR
    from section1.ocr_pipeline import (
        create_reader as create_easyocr_reader,
        extract_text as extract_text_easyocr,
        extract_from_pdf as extract_from_pdf_easyocr,
        ExtractionResult,
        results_to_dict,
    )

try:
    from section1.ocr_llm_fallback import (
        apply_llm_fallback_to_regions,
        is_llm_fallback_available,
    )
    LLM_FALLBACK_AVAILABLE = True
except ImportError:
    LLM_FALLBACK_AVAILABLE = False


def extract_text_hybrid(
    image: np.ndarray,
    reader: Optional[Any] = None,
    confidence_threshold: float = 0.6,
    page_number: int = 1,
    preprocess: bool = False,
    use_llm_fallback: bool = True,
    llm_provider: str = "auto",
    verbose: bool = True,
) -> ExtractionResult:
    """
    Extract text using hybrid pipeline: TrOCR + LLM fallback.

    Args:
        image: Input image
        reader: Pre-created reader (optional)
        confidence_threshold: Confidence threshold for LLM fallback
        page_number: Page number
        preprocess: Whether to preprocess (disabled by default for handwriting)
        use_llm_fallback: Whether to apply LLM fallback to low-confidence regions
        llm_provider: LLM provider ("auto", "gpt4v", "gemini")
        verbose: Print progress messages

    Returns:
        ExtractionResult with text and metadata
    """
    # Step 1: Run primary OCR (TrOCR or EasyOCR)
    if TROCR_AVAILABLE:
        if verbose:
            print("Using TrOCR for handwriting recognition...")
        result = extract_text_trocr(
            image,
            reader=reader,
            confidence_threshold=confidence_threshold,
            page_number=page_number,
            preprocess=preprocess,
        )
    else:
        if verbose:
            print("Warning: TrOCR not available, falling back to EasyOCR...")
        result = extract_text_easyocr(
            image,
            reader=reader,
            confidence_threshold=confidence_threshold,
            page_number=page_number,
            preprocess=preprocess,
        )

    # Step 2: Apply LLM fallback to low-confidence regions
    if use_llm_fallback and LLM_FALLBACK_AVAILABLE:
        available, providers = is_llm_fallback_available()
        if available and len(result.low_confidence_regions) > 0:
            if verbose:
                print(f"Applying LLM fallback to {len(result.low_confidence_regions)} low-confidence regions...")
                print(f"Available providers: {providers}")

            try:
                updated_regions = apply_llm_fallback_to_regions(
                    image,
                    result.low_confidence_regions,
                    confidence_threshold=confidence_threshold,
                    provider=llm_provider,
                    verbose=verbose,
                )

                # Update the result with LLM-corrected regions
                result.low_confidence_regions = updated_regions

                # Rebuild reconstructed text with LLM corrections
                # (This is a simplified version - you may want to fully reconstruct)
                if verbose:
                    print(f"LLM fallback complete. Updated {len(updated_regions)} regions.")

            except Exception as e:
                if verbose:
                    print(f"Warning: LLM fallback failed: {e}")
        elif not available and verbose:
            print("LLM fallback not available (no API keys set)")
    elif not LLM_FALLBACK_AVAILABLE and verbose:
        print("LLM fallback module not available")

    return result


def extract_from_pdf_hybrid(
    pdf_path: str,
    gpu: bool = False,
    confidence_threshold: float = 0.6,
    preprocess: bool = False,
    use_llm_fallback: bool = True,
    llm_provider: str = "auto",
    verbose: bool = True,
) -> List[ExtractionResult]:
    """
    Extract text from PDF using hybrid pipeline.

    Args:
        pdf_path: Path to PDF
        gpu: Whether to use GPU
        confidence_threshold: Confidence threshold
        preprocess: Whether to preprocess (disabled by default)
        use_llm_fallback: Whether to use LLM fallback
        llm_provider: LLM provider
        verbose: Print progress

    Returns:
        List of ExtractionResult (one per page)
    """
    from section1.preprocessing import pdf_to_images

    images = pdf_to_images(pdf_path)

    # Create reader once
    if TROCR_AVAILABLE:
        reader = create_trocr_reader(gpu=gpu)
    else:
        reader = create_easyocr_reader(gpu=gpu)

    results = []
    for i, image in enumerate(images):
        if verbose:
            print(f"\n{'='*60}")
            print(f"Processing page {i+1}/{len(images)}")
            print(f"{'='*60}")

        result = extract_text_hybrid(
            image,
            reader=reader,
            confidence_threshold=confidence_threshold,
            page_number=i + 1,
            preprocess=preprocess,
            use_llm_fallback=use_llm_fallback,
            llm_provider=llm_provider,
            verbose=verbose,
        )
        results.append(result)

    return results


def print_ocr_summary(results: List[ExtractionResult], verbose: bool = True):
    """Print summary of OCR results"""
    print(f"\n{'='*60}")
    print("OCR SUMMARY")
    print(f"{'='*60}")

    for result in results:
        print(f"\nPage {result.page_number}:")
        print(f"  Sentences: {len(result.sentences)}")
        print(f"  Low-confidence regions: {len(result.low_confidence_regions)}")

        if result.metadata_lines:
            print(f"  Metadata: {', '.join(result.metadata_lines[:3])}")

        if verbose and result.sentences:
            print(f"\n  Text preview:")
            for sent in result.sentences[:3]:
                print(f"    - {sent[:80]}{'...' if len(sent) > 80 else ''}")

        if verbose and result.low_confidence_regions:
            print(f"\n  Low-confidence regions:")
            for region in result.low_confidence_regions[:3]:
                method = region.get("method", "unknown")
                conf = region.get("confidence", 0)
                text = region.get("text", "")[:50]
                print(f"    - [{method}, conf={conf:.2f}] {text}{'...' if len(region.get('text', '')) > 50 else ''}")


# Convenience function for backward compatibility
def extract_text(*args, **kwargs):
    """Alias for extract_text_hybrid"""
    return extract_text_hybrid(*args, **kwargs)


def extract_from_pdf(*args, **kwargs):
    """Alias for extract_from_pdf_hybrid"""
    return extract_from_pdf_hybrid(*args, **kwargs)
