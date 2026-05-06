"""Compatibility wrapper for Section 1 OCR pipeline."""

from section1.ocr_pipeline import *  # noqa: F401,F403
from section1 import ocr_pipeline as _impl


if __name__ == "__main__":
    import sys
    import json

    if len(sys.argv) < 2:
        print("Usage: python ocr_pipeline.py <image_or_pdf_path>")
        sys.exit(1)

    input_path = sys.argv[1]

    if input_path.lower().endswith(".pdf"):
        results = _impl.extract_from_pdf(input_path)
        output = [_impl.results_to_dict(r) for r in results]
    else:
        result = _impl.extract_from_image(input_path)
        output = [_impl.results_to_dict(result)]

    print(json.dumps(output, indent=2))
