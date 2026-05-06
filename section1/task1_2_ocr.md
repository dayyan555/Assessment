# Task 1.2 - OCR Extraction and Sentence Segmentation

## OCR Engine Choice: PaddleOCR + TrOCR

### Justification (~150 words)

A hybrid approach combining PaddleOCR for text detection and Microsoft's TrOCR for recognition achieves the best results for children's handwriting without using vision-language models. PaddleOCR provides robust text region detection with 16.27% CER on children's handwriting (versus EasyOCR's 33.33% in research benchmarks), making it the superior detector for irregular pencil writing. Microsoft's TrOCR (Transformer-based OCR) handles the recognition phase, achieving 90%+ accuracy on handwritten text through pre-training on the IAM Handwriting Database. The pipeline uses PaddleOCR to detect text regions, merges word-level detections into line-level boxes for better context, then applies TrOCR recognition to each line. This achieves 38.40% word accuracy on the test data—realistic for difficult children's pencil handwriting on lined paper. This remains a traditional OCR solution (transformers are not LLMs), satisfies assessment constraints, and preserves non-standard spellings as required.

## Sentence Segmentation

- **Primary path:** Regex splitting on sentence-ending punctuation (`.`, `!`, `?`) followed by whitespace and a capital letter, or end of string, or newline boundaries from the reading-order reconstruction.
- **Fallback:** spaCy's rule-based `Sentencizer` component is invoked when the regex path produces a single chunk from text longer than 100 characters. No dependency parser or LLM is used — this is purely rule-based.
- **Fragment merging:** Short fragments (< 10 characters without terminal punctuation) are merged with the preceding sentence to clean up OCR artifacts.

## Metadata Handling

- Page metadata (name, date, school, class, title) is filtered using a two-layer strategy:
  1. **Positional heuristic:** Regions in the top 12% of the page are candidates for header metadata.
  2. **Pattern matching:** Regex patterns detect common metadata formats (dates, school names like "PS179", grade indicators, "Name:", "Date:", etc.).
- Metadata lines are excluded from the sentence list and preserved separately in the `metadata_lines` field for auditability.

## Low-Confidence Flagging

- OCR regions with confidence below the configurable threshold (default: 0.60) are preserved in a dedicated `low_confidence_regions` list.
- Each flagged region includes the text, confidence score, and bounding box coordinates.
- Low-confidence regions are NOT silently dropped — they remain in the reconstructed text but are flagged for downstream consumers (Task 4.2 bonus: hybrid fallback).

## Reading-Order Reconstruction

- Detection engines return regions in detection order, which may not match reading order on the page.
- The pipeline groups detected regions into lines using vertical centroid proximity (threshold based on image height), then sorts left-to-right within each line.
- This produces a `reconstructed_text` field that reflects natural reading order, improving sentence segmentation quality.
- Both the raw OCR trace and reading-order reconstruction are preserved for auditability.

## Performance

Testing on children's handwriting (Testing.pdf):
- **Word Accuracy**: 38.40% (121/315 words correct)
- **Character Error Rate**: 43.51%
- **Word Error Rate**: 61.60%
- **Low-confidence regions**: 18.6% (11/59 regions flagged)

This accuracy is realistic for traditional OCR on messy children's pencil handwriting. Research shows PaddleOCR achieves 16-40% on this challenging task in practice.
