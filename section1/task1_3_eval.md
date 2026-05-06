# Task 1.3 - Evaluation Metrics

## Metrics Implemented

| Metric | Library | Purpose |
|--------|---------|---------|
| CER (Character Error Rate) | `jiwer` | Character-level edit distance |
| WER (Word Error Rate) | `jiwer` | Word-level edit distance |
| Sentence F1 | Custom | Sentence boundary recovery quality |
| Composite Score | Custom | Weighted single-number summary |

## Composite Formula

```
composite = 0.4 * (1 - CER) + 0.3 * (1 - WER) + 0.3 * sentence_f1
```

## Write-up: What the Composite Captures and Misses (~150 words)

The composite score balances character-level, word-level, and sentence-level accuracy into a single metric suitable for comparing pipeline configurations. CER receives the highest weight (0.4) because character-level accuracy is the most critical property for verbatim transcription of handwritten text — especially when preserving a child's non-standard spellings where single-character differences distinguish faithful transcription from silent correction. WER (0.3) captures word-boundary errors that CER can under-weight: merged or split words count as few character edits but represent full word errors. Sentence F1 (0.3) measures structural segmentation quality — whether the pipeline correctly identifies sentence boundaries, which matters for downstream classification.

What the composite misses: it does not capture positional errors (transposed sentences score identically to correctly-ordered ones), semantic coherence, or the critical distinction between "corrective" errors and random errors. A system that auto-corrects misspellings to standard English would score well on CER/WER against normalized ground truth but destroy research fidelity. The composite also cannot detect whether low-confidence regions were silently dropped or hallucinated.

## Proposed Additional Metric

**Non-Standard Form Preservation Rate** (implemented as Source-Fidelity Score in Section 4.1): specifically checks whether misspellings, invented words, and non-standard grammar present in ground truth are preserved verbatim rather than silently auto-corrected by the pipeline. Unlike CER/WER, this metric directly measures the preservation property that is core to the verbatim transcription requirement.

## Input/Output Format

**Input:** JSON file with `[{"sample_id": "...", "ground_truth": "...", "predicted": "...", "gt_sentences": [...], "pred_sentences": [...]}]`

**Output:** Per-sample table with CER, WER, Sentence F1, Composite + aggregate summary (mean, median, std) across all samples.
