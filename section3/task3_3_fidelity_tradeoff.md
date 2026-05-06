# Task 3.3 - Fidelity vs. Correction Trade-off

CER and WER are necessary, but insufficient, for a verbatim-transcription pipeline. Both metrics compute edit distance and treat substitutions, insertions, and deletions as generic errors. That means they cannot distinguish two very different failure types: random OCR mistakes versus systematic normalization of non-standard forms. In this assessment’s context, that distinction is critical, because silent correction can destroy the research signal while still looking “accurate.”

Consider a child writing `becuz`, `frend`, or `sed`. If the OCR output preserves those forms exactly, fidelity is high even if the text is non-standard English. But many OCR stacks are biased toward dictionary words and may normalize these to `because`, `friend`, or `said`. If the reference annotations were also normalized by annotators, CER/WER may improve, creating a misleading impression that quality improved. In reality, source fidelity has degraded.

To mitigate this, the pipeline should preserve raw OCR text and avoid any spell-correction layer. Preprocessing should focus on visual improvements only: line removal, contrast enhancement, binarization, and deskewing. Low-confidence detections should be flagged explicitly, not silently dropped or rewritten. For quality audits, ground truth must be fidelity-locked: annotators should transcribe exactly what is written, including non-standard forms.

An additional safeguard is dual-output storage: keep both the primary parsed output and a raw per-region OCR trace. This makes post-hoc audits possible when downstream analysts suspect normalization behavior.

A direct metric is needed for CI/CD: Source-Fidelity Score (SFS). Define a tracked set of non-standard forms present in ground truth, then measure the fraction preserved verbatim in model output:

`SFS = preserved_non_standard_forms / total_non_standard_forms`

Unlike CER/WER, SFS specifically detects silent normalization. In deployment, SFS should be a hard gate alongside CER/WER: a model update can only ship if CER/WER are stable and SFS remains above threshold (for example `>= 0.90`). This prevents “quality improvements” that merely standardize text and compromise the task’s core requirement: faithful transcription of what the child actually wrote.
