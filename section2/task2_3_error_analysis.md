# Task 2.3 - Error Analysis

## Q1. Which category pair shows the most confusion, and why?

The highest confusion is between **Simple** and **Compound**, driven by the ambiguous use of coordinating conjunctions — particularly "and" — in children's writing.

Consider: *"I went to the store and got candy and came home."* This can be read as one clause with a compound predicate (Simple: single subject "I" with three verbs sharing it) or as multiple clause-like segments (Compound: "I went to the store" + "[I] got candy" + "[I] came home" with implied subjects). Children frequently omit explicit subjects after conjunctions, making it structurally ambiguous whether the second clause has an implied or shared subject. The classifier defaults to Simple per the ambiguity rule, but ground-truth annotators may interpret these differently.

A secondary confusion exists between **Simple** and **Complex** when subordinating conjunctions are used colloquially. A child writing *"I like it because it's fun"* uses "because" as a causal connector, but whether it introduces a genuine subordinate clause or functions more like "and so" depends on interpretation. OCR noise can further obscure clause boundary signals — a missed comma or period between clauses can turn what should be Compound into an apparent run-on Simple sentence.

The Compound ↔ Compound-Complex boundary also shows some confusion when children embed subordinate clauses within compound structures, but this is less frequent because Compound-Complex sentences are rarer in the corpus.

## Q2. The Incomplete → Simple misclassification (7/17 rate) — what prompt/routing change would reduce this?

The 7/17 Incomplete→Simple misclassification rate indicates the classifier is over-generating complete sentence readings from fragments. Two specific fragment types cause this:

1. **Participial phrases:** *"Runing to the park with my frends after school."* These look sentence-like (many words, feels complete) but lack a finite verb — "Runing" is a participle, not a conjugated verb.

2. **Orphaned dependent clauses:** *"Becuz it was really fun."* Starts with a subordinating conjunction and has no main clause, but contains a subject+verb that the classifier reads as Simple.

**Proposed prompt change:** Add an explicit finite-verb check step before the classifier assigns Simple:

```
BEFORE classifying as Simple, verify ALL THREE conditions:
1. There is an explicit SUBJECT (noun/pronoun, not just implied)
2. There is a FINITE verb (conjugated: "runs", "went", "is") — NOT a
   participle ("running", "going") or infinitive ("to run")
3. If the sentence begins with a subordinating conjunction (because, when,
   although, if, since, while, after, before, until) and has NO independent
   main clause following it, classify as Incomplete regardless of internal
   structure.
```

**Trade-off:** This raises Incomplete recall (fewer missed fragments) but may increase false Incomplete classifications for borderline non-standard sentences, increasing Embedded Agent invocation volume. The Embedded Agent acts as a safety net — it will recover complete clauses from over-flagged sentences — so the trade-off favors higher recall.

**Expected impact:** Estimated reduction from 7/17 to ~3/17 Incomplete→Simple errors, at the cost of ~2 additional false Incomplete flags per batch that the Embedded Agent would handle.

## Q3. What additional column would you add to track embedded sentence outcomes?

Add an **"Embedded Recovery Status"** column with four possible values:

| Value | Meaning |
|-------|---------|
| `N/A` | Not classified as Incomplete — Embedded Agent never invoked |
| `RECOVERED_UPGRADED` | Embedded sentence found; classified at complexity ≥ Simple (the most useful outcome) |
| `RECOVERED_SIMPLE` | Embedded sentence found; classified as Simple |
| `NO_RECOVERY` | No embedded sentence found; sentence remains Incomplete in final output |

This column enables several analyses that the current confusion matrix cannot support:

- **Embedded Agent hit rate:** What percentage of Incompletes yield recoverable clauses? A low rate suggests the Classifier is sending too many "bare fragments" (noun phrases, single words) that have no recoverable structure.
- **Recovery distribution:** Among recovered sentences, what is the classification breakdown? If most recover as Simple, the Embedded Agent's complexity ranking feature is underutilized.
- **False-positive cost:** Sentences classified Incomplete that recover to the same classification they would have received from the Classifier alone represent wasted API calls.
- **Pipeline efficiency:** The ratio of `RECOVERED_UPGRADED` to total Incomplete flags measures whether the two-agent routing architecture is providing value beyond what a single classifier could achieve.

Additionally, include a **"Final Effective Classification"** column showing: the embedded sentence's classification if recovered, or "Incomplete" if not. This makes the confusion matrix directly comparable to ground truth without manual post-processing.

## Q4. Production-ready thresholds for Incomplete precision/recall

For a production deployment processing children's handwriting, the cost asymmetry between false positives and false negatives differs from typical classification problems:

**Recommended thresholds:**

| Metric | Threshold | Rationale |
|--------|-----------|-----------|
| Incomplete Precision | ≥ 0.85 | High precision needed because false positives (complete sentences flagged as Incomplete) waste Embedded Agent API calls and introduce risk of hallucinated "embedded" extractions |
| Incomplete Recall | ≥ 0.70 | Moderate recall acceptable because missed fragments (classified as Simple) still receive a classification — just potentially inaccurate — and don't corrupt downstream processing |

**Why precision matters more:**
- False positives (precision failures) trigger the Embedded Agent unnecessarily, adding latency and cost per sentence
- The Embedded Agent may hallucinate an "embedded sentence" from a perfectly complete sentence, introducing errors that wouldn't exist without the routing
- Each false positive is an observable cost (extra API call)

**Why moderate recall is acceptable:**
- False negatives (recall failures) classify a fragment as complete, which is a silent error but doesn't trigger additional processing
- Fragments misclassified as Simple tend to be borderline cases (orphaned dependent clauses that arguably function as sentences in context)
- Downstream consumers can tolerate some misclassified fragments better than they can tolerate hallucinated embedded extractions

**Monitoring approach:**
- Track the ratio of Embedded Agent `found: true` vs `found: false` responses. If precision is high, most Incomplete-flagged sentences should yield recoverable embedded clauses. A low recovery rate (< 50%) suggests over-flagging.
- Track sentences manually corrected from other categories to Incomplete in human review. A high correction rate suggests under-flagging (recall issue).
- Set alert thresholds: if precision drops below 0.80 or recall drops below 0.65, trigger prompt review.
