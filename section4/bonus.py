"""Section 4.1 — Source-Fidelity Score (SFS)."""

import re
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass

import jiwer


@dataclass
class NonStandardForm:
    original: str
    position: int
    standard_form: Optional[str] = None
    category: str = "spelling"


@dataclass
class SFSResult:
    sfs: float
    total_non_standard: int
    preserved: int
    normalized: int
    missing: int
    details: List[Dict]


KNOWN_NON_STANDARD_FORMS = {
    "becuz": "because",
    "becuse": "because",
    "becaus": "because",
    "wen": "when",
    "whn": "when",
    "sed": "said",
    "frend": "friend",
    "frends": "friends",
    "freind": "friend",
    "wantd": "wanted",
    "playd": "played",
    "goin": "going",
    "gonna": "going to",
    "wanna": "want to",
    "cuz": "because",
    "cus": "because",
    "thru": "through",
    "tho": "though",
    "altho": "although",
    "nite": "night",
    "rite": "right",
    "lite": "light",
    "skool": "school",
    "scool": "school",
    "shcool": "school",
    "erly": "early",
    "litle": "little",
    "littel": "little",
    "realy": "really",
    "relly": "really",
    "probly": "probably",
    "prolly": "probably",
    "hav": "have",
    "giv": "give",
    "luv": "love",
    "cum": "come",
    "sum": "some",
    "wuz": "was",
    "iz": "is",
    "eatd": "ate",
    "eated": "ate",
    "goed": "went",
    "runned": "ran",
    "maked": "made",
    "maid": "made",
    "brot": "brought",
    "brang": "brought",
    "stor": "store",
    "basball": "baseball",
    "yestarday": "yesterday",
    "tommorow": "tomorrow",
    "tomorow": "tomorrow",
}


def identify_non_standard_forms(text: str, known_forms: Optional[Dict[str, str]] = None) -> List[NonStandardForm]:
    if known_forms is None:
        known_forms = KNOWN_NON_STANDARD_FORMS
    words = re.finditer(r"\b\w+\b", text.lower())
    found_forms = []
    for match in words:
        word = match.group()
        if word in known_forms:
            found_forms.append(NonStandardForm(
                original=match.group(),
                position=match.start(),
                standard_form=known_forms[word],
                category="spelling",
            ))
    return found_forms


def check_preservation(ground_truth: str, predicted: str, non_standard_forms: List[NonStandardForm]) -> SFSResult:
    if not non_standard_forms:
        return SFSResult(sfs=1.0, total_non_standard=0, preserved=0, normalized=0, missing=0, details=[])
    predicted_lower = predicted.lower()
    predicted_words = set(re.findall(r"\b\w+\b", predicted_lower))
    preserved = normalized = missing = 0
    details = []
    for form in non_standard_forms:
        original_lower = form.original.lower()
        if original_lower in predicted_words:
            preserved += 1
            details.append({"form": form.original, "standard": form.standard_form, "status": "preserved"})
        elif form.standard_form and form.standard_form.lower() in predicted_words:
            normalized += 1
            details.append({"form": form.original, "standard": form.standard_form, "status": "normalized", "note": f"Corrected to '{form.standard_form}'"})
        else:
            missing += 1
            details.append({"form": form.original, "standard": form.standard_form, "status": "missing"})
    total = len(non_standard_forms)
    sfs = preserved / total if total > 0 else 1.0
    return SFSResult(sfs=round(sfs, 4), total_non_standard=total, preserved=preserved, normalized=normalized, missing=missing, details=details)


def compute_sfs(ground_truth: str, predicted: str, known_forms: Optional[Dict[str, str]] = None) -> SFSResult:
    non_standard = identify_non_standard_forms(ground_truth, known_forms)
    return check_preservation(ground_truth, predicted, non_standard)


def compute_sfs_batch(samples: List[Dict[str, str]], known_forms: Optional[Dict[str, str]] = None) -> Tuple[List[SFSResult], float]:
    results = []
    for sample in samples:
        result = compute_sfs(sample["ground_truth"], sample["predicted"], known_forms)
        results.append(result)
    total_forms = sum(r.total_non_standard for r in results)
    total_preserved = sum(r.preserved for r in results)
    aggregate_sfs = total_preserved / total_forms if total_forms > 0 else 1.0
    return results, round(aggregate_sfs, 4)


def example_sfs_cer_divergence():
    print("=" * 70)
    print("WORKED EXAMPLES: SFS vs CER Divergence")
    print("=" * 70)
    print("\n--- Example 1: Silent Normalization ---")
    gt1 = "My frend sed he wantd to go to the stor yestarday"
    pred1_faithful = "My frend sed he wantd to go to the stor yestarday"
    pred1_corrective = "My friend said he wanted to go to the store yesterday"
    cer_faithful = jiwer.cer(gt1, pred1_faithful)
    cer_corrective = jiwer.cer(gt1, pred1_corrective)
    sfs_faithful = compute_sfs(gt1, pred1_faithful)
    sfs_corrective = compute_sfs(gt1, pred1_corrective)
    print(f"Ground truth: '{gt1}'")
    print(f"\nFaithful OCR: '{pred1_faithful}'")
    print(f"  CER = {cer_faithful:.4f}, SFS = {sfs_faithful.sfs:.4f}")
    print(f"\nCorrective OCR: '{pred1_corrective}'")
    print(f"  CER = {cer_corrective:.4f}, SFS = {sfs_corrective.sfs:.4f}")
    print(f"\n  → Faithful system: CER={cer_faithful:.4f} (perfect), SFS={sfs_faithful.sfs:.4f} (perfect)")
    print(f"  → Corrective system: CER={cer_corrective:.4f} (worse), SFS={sfs_corrective.sfs:.4f} (zero fidelity)")
    print(f"  → Both metrics agree here: faithful is better.")
    print("\n\n--- Example 2: Normalized Ground Truth (common annotation error) ---")
    gt2_normalized = "My friend said he wanted to go to the store yesterday"
    pred2_faithful = "My frend sed he wantd to go to the stor yestarday"
    pred2_corrective = "My friend said he wanted to go to the store yesterday"
    cer_faithful2 = jiwer.cer(gt2_normalized, pred2_faithful)
    cer_corrective2 = jiwer.cer(gt2_normalized, pred2_corrective)
    print(f"Ground truth (normalized by annotator): '{gt2_normalized}'")
    print(f"\nFaithful OCR (preserves child's writing): '{pred2_faithful}'")
    print(f"  CER = {cer_faithful2:.4f}")
    print(f"\nCorrective OCR (also normalizes): '{pred2_corrective}'")
    print(f"  CER = {cer_corrective2:.4f}")
    print(f"\n  → CER REWARDS the corrective system ({cer_corrective2:.4f} vs {cer_faithful2:.4f})")
    print(f"  → But the faithful system is actually better for research!")
    print(f"  → This is exactly why ground truth integrity matters, and why")
    print(f"    SFS should be computed against RAW (non-normalized) ground truth.")
    print("\n\n--- Edge Cases ---")
    print("\nEdge Case 1: Ambiguous non-standard form")
    print("  'maid' could be non-standard 'made' OR the standard word 'maid'")
    print("  SFS must use context: 'she maid a cake' → non-standard 'made'")
    print("  Current implementation: flags based on dictionary, may have false positives")
    print("  Mitigation: Use context window or maintain form+context pairs")
    print("\nEdge Case 2: Novel non-standard forms not in dictionary")
    print("  Child invents 'beautifulest' or 'gooder'")
    print("  Not in KNOWN_NON_STANDARD_FORMS → SFS misses these")
    print("  Mitigation: Use edit-distance heuristic for words near dictionary")
    print("  entries but not exact matches (Levenshtein distance 1-2)")
    print("\nEdge Case 3: Partial preservation")
    print("  Ground truth: 'becuz' → Predicted: 'becuse'")
    print("  Neither preserved (not exact) nor normalized (not 'because')")
    print("  Current: counted as 'missing' (conservative)")
    print("  Could add: 'partially preserved' status for edit distance ≤ 2")


if __name__ == "__main__":
    example_sfs_cer_divergence()
    print("\n\n" + "=" * 70)
    print("BATCH SFS COMPUTATION DEMO")
    print("=" * 70)
    samples = [
        {"ground_truth": "I wantd to go becuz my frend was ther.", "predicted": "I wanted to go because my friend was there."},
        {"ground_truth": "My mom sed I cud go to the stor.", "predicted": "My mom sed I cud go to the stor."},
        {"ground_truth": "We playd basball yestarday and it was fun.", "predicted": "We played baseball yesterday and it was fun."},
    ]
    results, aggregate = compute_sfs_batch(samples)
    for i, (sample, result) in enumerate(zip(samples, results)):
        print(f"\nSample {i+1}:")
        print(f"  GT:   {sample['ground_truth']}")
        print(f"  Pred: {sample['predicted']}")
        print(f"  SFS:  {result.sfs:.4f} ({result.preserved}/{result.total_non_standard} preserved)")
        if result.details:
            for d in result.details:
                print(f"    - '{d['form']}' → {d['status']}")
    print(f"\nAggregate SFS: {aggregate:.4f}")
