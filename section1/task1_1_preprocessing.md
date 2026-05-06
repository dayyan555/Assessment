# Task 1.1 - Image Preprocessing Pipeline

Chosen steps:

1. Grayscale conversion
2. Ruled-line removal
3. Contrast enhancement with CLAHE
4. Adaptive binarisation
5. Noise removal
6. Deskewing

Why these help handwriting:

- Grayscale conversion removes color variation and simplifies thresholding.
- Ruled-line removal suppresses notebook lines that can confuse OCR as strokes.
- CLAHE boosts faint pencil marks and uneven scan lighting.
- Adaptive binarisation handles varying pressure and stroke darkness better than a single global threshold.
- Morphological noise removal drops isolated specks and scan artifacts.
- Deskewing corrects page tilt so characters align with OCR assumptions.

One step considered but excluded:

- Stroke normalisation. I left it out because it can distort or merge closely spaced handwritten letters, which is risky when verbatim transcription is required.
