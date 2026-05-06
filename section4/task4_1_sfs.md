# Task 4.1 - Source-Fidelity Score

## Formal Definition

Let `NS(gt)` be the set of non-standard forms present in the ground truth text, identified via a curated dictionary of known child-handwriting variants. Let `preserved(pred, gt)` be the count of forms in `NS(gt)` that appear verbatim (exact token match, case-insensitive) in the predicted text.

```
SFS(gt, pred) = preserved(pred, gt) / |NS(gt)|
```

- SFS = 1.0 means perfect fidelity — every non-standard form was preserved exactly.
- SFS = 0.0 means complete normalization — every non-standard form was "corrected" to standard English.
- When `|NS(gt)| = 0` (no non-standard forms in ground truth), SFS defaults to 1.0.

## Implementation

The function is implemented in `section4/bonus.py` as `compute_sfs(ground_truth, predicted)`. It:

1. Scans the ground truth for tokens matching the `KNOWN_NON_STANDARD_FORMS` dictionary (50+ entries covering common child spelling variants).
2. For each identified non-standard form, checks the predicted text and labels it as one of:
   - **preserved**: the non-standard form appears verbatim in the prediction
   - **normalized**: the standard English equivalent appears instead (the system "corrected" it)
   - **missing**: neither the non-standard form nor its standard equivalent appears (deleted or replaced with something else)
3. Returns an `SFSResult` dataclass with the score, counts, and per-form breakdown.

## Worked Example 1: SFS and CER Diverge (Normalization Detected by SFS Only)

| | Ground Truth | Prediction | CER | SFS |
|---|---|---|---|---|
| Faithful OCR | "My frend sed he wantd to go to the stor" | "My frend sed he wantd to go to the stor" | 0.0000 | 1.0 |
| Corrective OCR | "My frend sed he wantd to go to the stor" | "My friend said he wanted to go to the store" | 0.1750 | 0.0 |

**Analysis:** Both metrics agree the faithful system is better. CER penalizes the corrective system's character-level changes. SFS penalizes it for normalizing all 5 non-standard forms. The metrics align here, but now consider what happens when the ground truth itself has been normalized by annotators...

## Worked Example 2: CER Rewards Correction, SFS Would Catch It

| | Ground Truth (annotator-normalized) | Prediction | CER |
|---|---|---|---|
| Faithful OCR | "My friend said he wanted to go to the store" | "My frend sed he wantd to go to the stor" | 0.1750 |
| Corrective OCR | "My friend said he wanted to go to the store" | "My friend said he wanted to go to the store" | 0.0000 |

**Analysis:** CER **rewards** the corrective system (CER=0) and **penalizes** the faithful system (CER=0.175). This is exactly backwards for research purposes — the faithful system preserved the child's actual writing. SFS computed against the **raw** (non-normalized) ground truth would correctly identify this: SFS=1.0 for the faithful system, SFS=0.0 for the corrective system. This demonstrates why SFS must be computed against fidelity-locked ground truth, not annotator-normalized text, and why CER alone is insufficient.

## Why SFS Differs From CER

- CER treats all edits uniformly: a substitution from "frend" → "friend" costs the same as "frend" → "frxnd". It cannot distinguish between harmful normalization (intentional correction of the child's form) and random OCR noise.
- SFS specifically detects the normalization failure mode: it asks "did the pipeline preserve the source form?" rather than "how many characters changed?"
- In deployment, SFS should be used as a CI/CD gate alongside CER/WER: a model update ships only if CER/WER are stable AND SFS ≥ 0.90.

## Edge Cases

### Edge Case 1: Ambiguous Non-Standard Forms
The word "maid" could be either:
- A valid English word (as in "the maid cleaned the room")
- A non-standard spelling of "made" (as in "she maid a cake")

The current dictionary-based approach flags "maid" unconditionally, which may produce false positives. **Mitigation:** Use context-aware disambiguation — maintain (form, context_pattern) pairs rather than isolated tokens. For example, `("maid", "maid a|maid the")` would only flag "maid" when followed by an article or other patterns suggesting it replaces "made."

### Edge Case 2: Novel Non-Standard Forms Not in Dictionary
A child invents "beautifulest" or "gooder" — creative forms not in the curated dictionary. SFS misses these entirely. **Mitigation:** Add an edit-distance heuristic: for any word not in a standard dictionary, check if it's within Levenshtein distance 1-2 of a dictionary word. If so, flag it as a potential non-standard form.

### Edge Case 3: Partial Preservation
Ground truth contains "becuz" but prediction contains "becuse" — a different misspelling, neither the original nor the standard form. Currently counted as "missing" (conservative). **Mitigation:** Add a "partially preserved" category for predictions within edit distance ≤ 2 of the original non-standard form, distinguishing "close but not exact" from "completely different."
