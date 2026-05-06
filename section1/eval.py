"""
Section 1.3 — Evaluation Metrics
"""

import json
import sys
from typing import List, Dict, Any, Tuple
from dataclasses import dataclass

import jiwer
import os


@dataclass
class SampleMetrics:
    sample_id: str
    cer: float
    wer: float
    sentence_f1: float
    sentence_precision: float
    sentence_recall: float
    composite: float


@dataclass
class AggregateMetrics:
    mean_cer: float
    mean_wer: float
    mean_sentence_f1: float
    mean_composite: float
    median_cer: float
    median_wer: float
    median_sentence_f1: float
    median_composite: float
    std_cer: float
    std_wer: float
    std_sentence_f1: float
    std_composite: float
    num_samples: int


def compute_cer(ground_truth: str, predicted: str) -> float:
    if not ground_truth:
        return 0.0 if not predicted else 1.0
    return jiwer.cer(ground_truth, predicted)


def _verbose_enabled() -> bool:
    return os.environ.get("EVAL_VERBOSE", "1").strip().lower() in {"1", "true", "yes", "on"}


def _log(message: str) -> None:
    if _verbose_enabled():
        print(message)


def compute_wer(ground_truth: str, predicted: str) -> float:
    if not ground_truth:
        return 0.0 if not predicted else 1.0
    return jiwer.wer(ground_truth, predicted)


def _tokenize(text: str) -> set:
    return set(text.lower().split())


def _token_overlap(tokens_a: set, tokens_b: set) -> float:
    if not tokens_a and not tokens_b:
        return 1.0
    if not tokens_a or not tokens_b:
        return 0.0
    intersection = len(tokens_a & tokens_b)
    union = len(tokens_a | tokens_b)
    return intersection / union if union > 0 else 0.0


def compute_sentence_f1(
    ground_truth_sentences: List[str],
    predicted_sentences: List[str],
    match_threshold: float = 0.5,
) -> Tuple[float, float, float]:
    if not ground_truth_sentences and not predicted_sentences:
        return 1.0, 1.0, 1.0
    if not ground_truth_sentences:
        return 0.0, 0.0, 1.0
    if not predicted_sentences:
        return 0.0, 1.0, 0.0
    gt_tokens = [_tokenize(s) for s in ground_truth_sentences]
    pred_tokens = [_tokenize(s) for s in predicted_sentences]
    pred_matched = [False] * len(predicted_sentences)
    gt_matches = 0
    for gt_tok in gt_tokens:
        best_overlap = 0.0
        best_idx = -1
        for j, pred_tok in enumerate(pred_tokens):
            if pred_matched[j]:
                continue
            overlap = _token_overlap(gt_tok, pred_tok)
            if overlap > best_overlap:
                best_overlap = overlap
                best_idx = j
        if best_overlap >= match_threshold and best_idx >= 0:
            gt_matches += 1
            pred_matched[best_idx] = True
    recall = gt_matches / len(ground_truth_sentences)
    precision = sum(pred_matched) / len(predicted_sentences)
    f1 = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
    return f1, precision, recall


def compute_composite(cer: float, wer: float, sentence_f1: float) -> float:
    cer_clamped = min(max(cer, 0.0), 1.0)
    wer_clamped = min(max(wer, 0.0), 1.0)
    return 0.4 * (1 - cer_clamped) + 0.3 * (1 - wer_clamped) + 0.3 * sentence_f1


def evaluate_sample(
    ground_truth: str,
    predicted: str,
    gt_sentences: List[str],
    pred_sentences: List[str],
    sample_id: str = "",
) -> SampleMetrics:
    _log(f"[eval] sample={sample_id} starting")
    cer = compute_cer(ground_truth, predicted)
    wer = compute_wer(ground_truth, predicted)
    f1, precision, recall = compute_sentence_f1(gt_sentences, pred_sentences)
    composite = compute_composite(cer, wer, f1)
    _log(
        f"[eval] sample={sample_id} cer={cer:.4f} wer={wer:.4f} "
        f"sent_f1={f1:.4f} precision={precision:.4f} recall={recall:.4f} composite={composite:.4f}"
    )
    return SampleMetrics(
        sample_id=sample_id,
        cer=round(cer, 4),
        wer=round(wer, 4),
        sentence_f1=round(f1, 4),
        sentence_precision=round(precision, 4),
        sentence_recall=round(recall, 4),
        composite=round(composite, 4),
    )


def evaluate_batch(samples: List[Dict[str, Any]]) -> Tuple[List[SampleMetrics], AggregateMetrics]:
    import numpy as np
    per_sample = []
    _log(f"[eval] batch size={len(samples)}")
    for sample in samples:
        gt = sample["ground_truth"]
        pred = sample["predicted"]
        gt_sents = sample.get("gt_sentences") or _simple_split(gt)
        pred_sents = sample.get("pred_sentences") or _simple_split(pred)
        metrics = evaluate_sample(gt, pred, gt_sents, pred_sents, sample.get("sample_id", f"sample_{len(per_sample)}"))
        per_sample.append(metrics)
    cers = [m.cer for m in per_sample]
    wers = [m.wer for m in per_sample]
    f1s = [m.sentence_f1 for m in per_sample]
    composites = [m.composite for m in per_sample]
    aggregate = AggregateMetrics(
        mean_cer=round(float(np.mean(cers)), 4),
        mean_wer=round(float(np.mean(wers)), 4),
        mean_sentence_f1=round(float(np.mean(f1s)), 4),
        mean_composite=round(float(np.mean(composites)), 4),
        median_cer=round(float(np.median(cers)), 4),
        median_wer=round(float(np.median(wers)), 4),
        median_sentence_f1=round(float(np.median(f1s)), 4),
        median_composite=round(float(np.median(composites)), 4),
        std_cer=round(float(np.std(cers)), 4),
        std_wer=round(float(np.std(wers)), 4),
        std_sentence_f1=round(float(np.std(f1s)), 4),
        std_composite=round(float(np.std(composites)), 4),
        num_samples=len(per_sample),
    )
    _log(
        f"[eval] aggregate mean_cer={aggregate.mean_cer:.4f} "
        f"mean_wer={aggregate.mean_wer:.4f} mean_sent_f1={aggregate.mean_sentence_f1:.4f} "
        f"mean_composite={aggregate.mean_composite:.4f}"
    )
    return per_sample, aggregate


def _simple_split(text: str) -> List[str]:
    import re
    sentences = re.split(r"(?<=[.!?])\s+", text)
    return [s.strip() for s in sentences if s.strip()]


def format_results(per_sample: List[SampleMetrics], aggregate: AggregateMetrics) -> str:
    lines = []
    lines.append("=" * 80)
    lines.append("OCR EVALUATION RESULTS")
    lines.append("=" * 80)
    lines.append("")
    header = f"{'Sample ID':<15} {'CER':>8} {'WER':>8} {'Sent F1':>8} {'Composite':>10}"
    lines.append(header)
    lines.append("-" * len(header))
    for m in per_sample:
        lines.append(f"{m.sample_id:<15} {m.cer:>8.4f} {m.wer:>8.4f} {m.sentence_f1:>8.4f} {m.composite:>10.4f}")
    lines.append("")
    lines.append("-" * 80)
    lines.append("AGGREGATE SUMMARY")
    lines.append("-" * 80)
    lines.append(f"  Samples:         {aggregate.num_samples}")
    lines.append(f"  Mean CER:        {aggregate.mean_cer:.4f} (std: {aggregate.std_cer:.4f})")
    lines.append(f"  Mean WER:        {aggregate.mean_wer:.4f} (std: {aggregate.std_wer:.4f})")
    lines.append(f"  Mean Sent F1:    {aggregate.mean_sentence_f1:.4f} (std: {aggregate.std_sentence_f1:.4f})")
    lines.append(f"  Mean Composite:  {aggregate.mean_composite:.4f} (std: {aggregate.std_composite:.4f})")
    lines.append(f"  Median CER:      {aggregate.median_cer:.4f}")
    lines.append(f"  Median WER:      {aggregate.median_wer:.4f}")
    lines.append(f"  Median Sent F1:  {aggregate.median_sentence_f1:.4f}")
    lines.append(f"  Median Composite:{aggregate.median_composite:.4f}")
    lines.append("=" * 80)
    return "\n".join(lines)


def main() -> int:
    if len(sys.argv) < 2:
        print("Usage: python eval.py <eval_data.json>")
        print()
        print("Input JSON format:")
        print('[{"sample_id": "...", "ground_truth": "...", "predicted": "...", ')
        print('  "gt_sentences": [...], "pred_sentences": [...]}]')
        return 1

    input_path = sys.argv[1]
    with open(input_path, "r") as f:
        samples = json.load(f)

    per_sample, aggregate = evaluate_batch(samples)
    print(format_results(per_sample, aggregate))

    output = {
        "per_sample": [
            {
                "sample_id": m.sample_id,
                "cer": m.cer,
                "wer": m.wer,
                "sentence_f1": m.sentence_f1,
                "sentence_precision": m.sentence_precision,
                "sentence_recall": m.sentence_recall,
                "composite": m.composite,
            }
            for m in per_sample
        ],
        "aggregate": {
            "mean_cer": aggregate.mean_cer,
            "mean_wer": aggregate.mean_wer,
            "mean_sentence_f1": aggregate.mean_sentence_f1,
            "mean_composite": aggregate.mean_composite,
            "median_cer": aggregate.median_cer,
            "median_wer": aggregate.median_wer,
            "median_sentence_f1": aggregate.median_sentence_f1,
            "median_composite": aggregate.median_composite,
            "num_samples": aggregate.num_samples,
        },
    }

    output_path = input_path.replace(".json", "_results.json")
    with open(output_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nJSON results saved to: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
