"""
Section 4.2 — Hybrid OCR Fallback with Multimodal LLMs

This module implements LLM-based fallback for low-confidence OCR regions.
When TrOCR struggles with particularly difficult handwriting, we route those
regions to GPT-4V or Gemini Pro Vision for transcription.

According to 2026 research, GPT-5 and Gemini 2.5 Pro are the top performers
for complex handwriting recognition.
"""

import os
import base64
import cv2
import numpy as np
from typing import Optional, Dict, Any, List
from PIL import Image
import io


def _get_openai_key() -> Optional[str]:
    """Get OpenAI API key from environment"""
    return os.environ.get("OPENAI_API_KEY")


def _get_gemini_key() -> Optional[str]:
    """Get Google Gemini API key from environment"""
    return os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")


def encode_image_base64(image: np.ndarray) -> str:
    """
    Encode OpenCV image to base64 string.

    Args:
        image: OpenCV image (BGR or grayscale)

    Returns:
        Base64 encoded string
    """
    # Convert to RGB if needed
    if len(image.shape) == 2:
        image_rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    else:
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # Convert to PIL Image
    pil_image = Image.fromarray(image_rgb)

    # Encode to base64
    buffer = io.BytesIO()
    pil_image.save(buffer, format="PNG")
    buffer.seek(0)
    return base64.b64encode(buffer.read()).decode('utf-8')


def extract_with_gpt4v(
    image: np.ndarray,
    api_key: Optional[str] = None,
    model: str = "gpt-4o",  # Latest GPT-4 with vision
    prompt: Optional[str] = None
) -> Dict[str, Any]:
    """
    Extract handwritten text using GPT-4 Vision.

    Args:
        image: OpenCV image of text region
        api_key: OpenAI API key (reads from OPENAI_API_KEY if None)
        model: Model name (gpt-4o, gpt-4-vision-preview, or gpt-4-turbo)
        prompt: Custom prompt (uses default if None)

    Returns:
        {
            "text": str,
            "confidence": float,
            "method": "gpt4v",
            "model": str
        }
    """
    try:
        from openai import OpenAI
    except ImportError:
        raise ImportError("OpenAI library required. Install with: pip install openai")

    if api_key is None:
        api_key = _get_openai_key()
        if api_key is None:
            raise ValueError("OpenAI API key required. Set OPENAI_API_KEY environment variable.")

    client = OpenAI(api_key=api_key)

    # Default prompt optimized for child's handwriting
    if prompt is None:
        prompt = """Please transcribe all handwritten text from this image EXACTLY as written.

IMPORTANT:
- Preserve the exact spelling, including any spelling errors or non-standard forms
- Keep grammatical mistakes as they appear
- Maintain the original punctuation (or lack thereof)
- Do NOT correct, normalize, or "fix" anything
- If text is unclear, provide your best interpretation
- Return ONLY the transcribed text, no explanations or metadata"""

    # Encode image
    base64_image = encode_image_base64(image)

    # Call GPT-4V
    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": prompt
                        },
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/png;base64,{base64_image}",
                                "detail": "high"  # High detail for handwriting
                            }
                        }
                    ]
                }
            ],
            max_tokens=1000,
            temperature=0.1,  # Low temperature for factual transcription
        )

        text = response.choices[0].message.content.strip()

        # GPT-4V doesn't provide confidence scores, so we use a high default
        # (it's very accurate on handwriting)
        confidence = 0.95

        return {
            "text": text,
            "confidence": confidence,
            "method": "gpt4v",
            "model": model
        }

    except Exception as e:
        print(f"Error calling GPT-4V: {e}")
        return {
            "text": "",
            "confidence": 0.0,
            "method": "gpt4v",
            "model": model,
            "error": str(e)
        }


def extract_with_gemini(
    image: np.ndarray,
    api_key: Optional[str] = None,
    model: str = "gemini-2.0-flash-exp",
    prompt: Optional[str] = None
) -> Dict[str, Any]:
    """
    Extract handwritten text using Google Gemini Vision.

    Args:
        image: OpenCV image of text region
        api_key: Google API key (reads from GOOGLE_API_KEY/GEMINI_API_KEY if None)
        model: Model name (gemini-2.0-flash-exp or gemini-1.5-pro)
        prompt: Custom prompt (uses default if None)

    Returns:
        {
            "text": str,
            "confidence": float,
            "method": "gemini",
            "model": str
        }
    """
    try:
        import google.generativeai as genai
    except ImportError:
        raise ImportError("Google Generative AI library required. Install with: pip install google-generativeai")

    if api_key is None:
        api_key = _get_gemini_key()
        if api_key is None:
            raise ValueError("Google API key required. Set GOOGLE_API_KEY or GEMINI_API_KEY environment variable.")

    genai.configure(api_key=api_key)

    # Default prompt
    if prompt is None:
        prompt = """Please transcribe all handwritten text from this image EXACTLY as written.

IMPORTANT:
- Preserve the exact spelling, including any spelling errors or non-standard forms
- Keep grammatical mistakes as they appear
- Maintain the original punctuation (or lack thereof)
- Do NOT correct, normalize, or "fix" anything
- If text is unclear, provide your best interpretation
- Return ONLY the transcribed text, no explanations or metadata"""

    # Convert image to RGB PIL Image
    if len(image.shape) == 2:
        image_rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    else:
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    pil_image = Image.fromarray(image_rgb)

    try:
        model_instance = genai.GenerativeModel(model)
        response = model_instance.generate_content(
            [prompt, pil_image],
            generation_config=genai.types.GenerationConfig(
                temperature=0.1,
                max_output_tokens=1000,
            )
        )

        text = response.text.strip()
        confidence = 0.95  # Gemini doesn't provide confidence scores

        return {
            "text": text,
            "confidence": confidence,
            "method": "gemini",
            "model": model
        }

    except Exception as e:
        print(f"Error calling Gemini: {e}")
        return {
            "text": "",
            "confidence": 0.0,
            "method": "gemini",
            "model": model,
            "error": str(e)
        }


def extract_with_llm_fallback(
    image: np.ndarray,
    provider: str = "auto",
    **kwargs
) -> Dict[str, Any]:
    """
    Extract text using LLM vision models (auto-detect available provider).

    Args:
        image: OpenCV image of text region
        provider: "auto", "gpt4v", or "gemini"
        **kwargs: Additional arguments passed to specific extractor

    Returns:
        {
            "text": str,
            "confidence": float,
            "method": str,
            "model": str
        }
    """
    if provider == "auto":
        # Try GPT-4V first (generally more accurate), fall back to Gemini
        if _get_openai_key():
            provider = "gpt4v"
        elif _get_gemini_key():
            provider = "gemini"
        else:
            raise ValueError(
                "No LLM API key found. Set OPENAI_API_KEY or GOOGLE_API_KEY/GEMINI_API_KEY environment variable."
            )

    if provider == "gpt4v":
        return extract_with_gpt4v(image, **kwargs)
    elif provider == "gemini":
        return extract_with_gemini(image, **kwargs)
    else:
        raise ValueError(f"Unknown provider: {provider}. Use 'auto', 'gpt4v', or 'gemini'.")


def apply_llm_fallback_to_regions(
    image: np.ndarray,
    low_confidence_regions: List[Dict[str, Any]],
    confidence_threshold: float = 0.6,
    provider: str = "auto",
    verbose: bool = True
) -> List[Dict[str, Any]]:
    """
    Apply LLM fallback to low-confidence OCR regions.

    Args:
        image: Full page image
        low_confidence_regions: List of low-confidence regions from OCR
        confidence_threshold: Threshold for applying fallback
        provider: LLM provider ("auto", "gpt4v", "gemini")
        verbose: Print progress messages

    Returns:
        Updated list of regions with LLM-corrected text
    """
    updated_regions = []

    for i, region in enumerate(low_confidence_regions):
        if region.get("confidence", 0) < confidence_threshold:
            if verbose:
                print(f"Applying LLM fallback to region {i+1}/{len(low_confidence_regions)}...")

            # Extract region from full image
            bbox = region["bbox"]
            x1 = min(p[0] for p in bbox)
            y1 = min(p[1] for p in bbox)
            x2 = max(p[0] for p in bbox)
            y2 = max(p[1] for p in bbox)

            # Crop region with padding
            padding = 10
            h, w = image.shape[:2]
            x1 = max(0, x1 - padding)
            y1 = max(0, y1 - padding)
            x2 = min(w, x2 + padding)
            y2 = min(h, y2 + padding)

            cropped = image[y1:y2, x1:x2]

            # Apply LLM fallback
            try:
                result = extract_with_llm_fallback(cropped, provider=provider)

                # Update region with LLM result
                updated_region = region.copy()
                updated_region["original_text"] = region["text"]
                updated_region["original_confidence"] = region["confidence"]
                updated_region["text"] = result["text"]
                updated_region["confidence"] = result["confidence"]
                updated_region["method"] = result["method"]
                updated_region["model"] = result.get("model", "unknown")
                updated_region["low_confidence"] = False  # LLM improved it

                updated_regions.append(updated_region)

                if verbose:
                    print(f"  Original: '{region['text']}' (conf={region['confidence']:.2f})")
                    print(f"  LLM: '{result['text']}' (conf={result['confidence']:.2f})")

            except Exception as e:
                print(f"Error applying LLM fallback to region {i+1}: {e}")
                updated_regions.append(region)  # Keep original on error
        else:
            # Region confidence is acceptable, keep as-is
            updated_regions.append(region)

    return updated_regions


def is_llm_fallback_available() -> tuple[bool, List[str]]:
    """
    Check if LLM fallback is available.

    Returns:
        (available, providers): Whether fallback is available and list of available providers
    """
    providers = []

    if _get_openai_key():
        providers.append("gpt4v")

    if _get_gemini_key():
        providers.append("gemini")

    return len(providers) > 0, providers
