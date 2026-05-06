"""Compatibility wrapper for Section 1 preprocessing."""

from section1.preprocessing import *  # noqa: F401,F403
from section1 import preprocessing as _impl


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python preprocessing.py <image_or_pdf_path> [output_dir]")
        sys.exit(1)

    input_path = sys.argv[1]
    output_dir = sys.argv[2] if len(sys.argv) > 2 else "preprocessed_output"

    if input_path.lower().endswith(".pdf"):
        results = _impl.preprocess_pdf(input_path, output_dir)
        print(f"Processed {len(results)} PDF pages")
    else:
        result = _impl.preprocess_from_path(input_path)
        print(f"Preprocessed image shape: {result.shape}")
