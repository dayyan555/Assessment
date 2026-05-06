# Task 4.2 - Hybrid OCR Fallback Strategy

## Overview

A hybrid OCR approach uses a traditional OCR engine (EasyOCR) as the primary extractor and a vision-capable LLM as a fallback for low-confidence regions. This combines the speed and source fidelity of traditional OCR with the contextual understanding of LLMs — but requires careful guardrails to prevent the LLM from over-correcting non-standard forms that the research pipeline must preserve.

## Confidence Threshold Definition

### Per-Region Confidence Zones from EasyOCR

EasyOCR returns a confidence score (0.0–1.0) per detected text region. We define three operational zones:

| Zone | Confidence Range | Action | Rationale |
|------|-----------------|--------|-----------|
| **High** | ≥ 0.70 | Accept EasyOCR output directly | EasyOCR is reliable above this threshold; LLM adds cost without benefit |
| **Medium** | 0.40 – 0.69 | Keep EasyOCR output, mark as uncertain | OCR is likely mostly correct; the risk of LLM over-correction outweighs the benefit |
| **Low** | < 0.40 | Trigger LLM fallback | Below this threshold, EasyOCR's character predictions become unreliable (empirically CER > 0.30) |

### Why 0.40 as the LLM Trigger Threshold?

- Below 0.40, EasyOCR's character predictions have high entropy — the model is guessing rather than reading.
- Above 0.40, EasyOCR is usually correct on the majority of characters, and LLM intervention risks introducing normalization errors that are worse than the OCR's original mistakes.
- The threshold should be tuned per deployment using a held-out calibration set: plot CER vs. confidence and find the elbow where CER rises sharply.

### Secondary Signal: Intra-Region Consistency

For regions in the Medium zone, a secondary check improves decisions:
- If the region contains tokens that are all dictionary words AND confidence is 0.50-0.69, accept without LLM (the OCR is likely correct).
- If the region contains multiple non-dictionary tokens AND confidence is 0.40-0.49, consider LLM fallback (the OCR may be garbling handwriting).

## Merge Strategy for Traditional + LLM Outputs

### Step 1: Region-Level Triage
```
For each detected region in the image:
    1. Get EasyOCR prediction + confidence
    2. If confidence >= 0.70:  ACCEPT (fast path, no LLM call)
    3. If confidence < 0.40:   send cropped region image to LLM
    4. If 0.40 <= confidence < 0.70:  use EasyOCR output, flag as uncertain
```

### Step 2: LLM Fallback Call

Send the LLM:
- The **cropped image** of the low-confidence region (not the full page)
- **Surrounding context:** accepted text from the 1-2 regions immediately above and below (provides reading flow context)
- **Explicit fidelity instruction:** "Transcribe EXACTLY what is written in this image region. Do NOT correct spelling, grammar, or punctuation. This is a child's handwriting — non-standard spellings like 'becuz', 'frend', 'sed' are intentional and must be preserved verbatim."

### Step 3: Merge Decision Logic

```python
def merge_decision(easyocr_text, llm_text, confidence):
    if confidence >= 0.70:
        return easyocr_text  # High confidence: trust OCR

    if confidence < 0.40 and llm_text is not None:
        if is_likely_normalization(easyocr_text, llm_text):
            return easyocr_text  # LLM normalized; keep OCR's raw output
        elif divergence_ratio(easyocr_text, llm_text) > 0.30:
            return easyocr_text  # Too much change; likely hallucination
        else:
            return llm_text  # LLM resolved genuine ambiguity

    return easyocr_text  # Medium confidence: default to OCR
```

### Step 4: Conflict Resolution

When EasyOCR and LLM disagree on a low-confidence region:

1. **Character-level alignment:** Align both outputs character-by-character using edit distance.
2. **Identify divergence points:** Isolate where they differ.
3. **Apply normalization detection:** For each divergence point, check if the LLM's version is a dictionary word and the OCR's is not. If so, check if the OCR version is plausibly a non-standard form (edit distance ≤ 2 from a standard word).
4. **Decision:** If the divergence looks like normalization → keep EasyOCR. If it looks like genuine error correction (e.g., OCR output is "rjnning" but LLM reads "running") → keep LLM.

## Guardrails Against LLM Over-Correction

### Guardrail 1: Explicit Fidelity Instruction (Prompt-Level)

The LLM system prompt includes:
```
You are transcribing a child's handwriting. The child uses phonetic spelling,
invented words, and non-standard grammar. These are NOT errors to correct.
Transcribe EXACTLY what you see, character by character. Examples of forms
you MUST preserve: "becuz", "frend", "wantd", "sed", "wen", "playd".
Do NOT substitute standard spellings.
```

### Guardrail 2: Normalization Detection (Post-Processing)

```python
def is_likely_normalization(ocr_text, llm_text):
    """Detect if the LLM likely normalized non-standard forms."""
    ocr_words = ocr_text.lower().split()
    llm_words = llm_text.lower().split()
    for ocr_word, llm_word in zip(ocr_words, llm_words):
        if ocr_word != llm_word:
            if (is_dictionary_word(llm_word)
                and not is_dictionary_word(ocr_word)
                and edit_distance(ocr_word, llm_word) <= 3):
                return True  # LLM probably normalized
    return False
```

### Guardrail 3: Divergence Gate (Hallucination Detection)

Before accepting LLM output:
- Compute edit distance between EasyOCR and LLM outputs
- If edit distance > 30% of text length → reject LLM output (too many changes suggest hallucination or over-correction)
- If LLM output contains words with no visual basis in the cropped image region → reject (hallucination)

### Guardrail 4: Historical Accuracy Monitoring

- Maintain a labeled set of low-confidence regions with known ground truth
- Periodically measure the LLM's actual fidelity preservation rate on these regions
- If the LLM's normalization rate exceeds 10% on known non-standard forms → increase guardrail strictness (lower the divergence threshold) or revise the prompt

## Evaluation Methodology

### A/B Evaluation Framework

Compare three configurations on the same test data:

| Config | Description | Expected CER | Expected SFS | Expected Latency |
|--------|-------------|-------------|-------------|-----------------|
| **A: EasyOCR only** | Baseline — no LLM fallback | Moderate (low-conf regions have high error) | High (no normalization risk) | Fast |
| **B: Hybrid (strict guardrails)** | LLM fallback with all 4 guardrails active | Lower than A (LLM resolves ambiguous regions) | Near A (guardrails prevent normalization) | Moderate |
| **C: Hybrid (relaxed guardrails)** | LLM fallback with only prompt guardrail | Lowest (LLM resolves more aggressively) | Lowest (normalization leaks through) | Moderate |

### Metrics to Collect

| Metric | Purpose |
|--------|---------|
| CER / WER | Standard accuracy against faithful ground truth |
| Source-Fidelity Score (SFS) | Non-standard form preservation |
| Fallback Trigger Rate | What % of regions trigger LLM (measures threshold calibration) |
| Fallback Improvement Rate | Of LLM-processed regions, what % had lower CER after LLM |
| Over-Correction Rate | Of LLM responses, what % normalized non-standard forms |
| Latency | End-to-end processing time per page |
| Cost | API calls to LLM per page |

### Decision Criteria

**Choose Config B if:** `SFS_B >= 0.90 AND CER_B < CER_A`

**Otherwise:** Stick with Config A and accept higher CER on low-confidence regions in exchange for guaranteed fidelity.

The hybrid approach is only worthwhile if it improves recognition accuracy on genuinely ambiguous regions WITHOUT sacrificing the non-standard form preservation that makes the transcription research-valuable. If the guardrails cannot reliably prevent normalization, the simpler EasyOCR-only pipeline is the safer choice.
