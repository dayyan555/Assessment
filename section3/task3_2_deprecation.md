# Task 3.2 - Classification Model Deprecation Plan

## Scenario

Migrating the classification LLM from the current model to a newer version (e.g., upgrading the model behind the OpenRouter endpoint, or switching from one provider to another).

## Step-by-Step Migration

### Step 1: Benchmark on Fixed Evaluation Set

- Run all candidate replacement models against the same fixed labeled test set (200+ sentences across all 5 categories, including edge cases from Section 2.1).
- Compare: accuracy per category, overall accuracy, confusion matrix, latency (p50/p95/p99), cost per classification, and Incomplete routing accuracy.
- Verify the Incomplete routing path still works: sentences classified as Incomplete must trigger the Embedded Agent, and the `agent_path` field must reflect the two-agent pipeline.
- **Gate criteria:** Replacement must match or exceed current accuracy on every category. Latency must stay within 2x of current p95. Cost must be within acceptable budget.

### Step 2: Shadow Mode (1-2 weeks)

- Deploy the new model alongside the current model in production.
- Both models process every request, but only the current model's output is served to users.
- Log all disagreements between models with full context (sentence text, both classifications, both confidence scores, both reasoning strings).
- Human reviewers classify a sample of disagreements (50-100) to determine which model was correct.
- Compute a "disagreement matrix" showing which category transitions the new model introduces.
- **Gate criteria:** Either disagreement rate < 5% overall, OR human review confirms the new model is correct in > 80% of disagreement cases. No regression on Incomplete detection (recall must not drop).

### Step 3: Canary Rollout (1-2 weeks)

| Stage | Traffic % | Monitor Duration | Rollback Trigger |
|-------|-----------|-----------------|------------------|
| 1 | 5% | 48 hours | Any metric degrades > 10% from baseline |
| 2 | 25% | 48 hours | Any metric degrades > 7% from baseline |
| 3 | 50% | 72 hours | Any metric degrades > 5% from baseline |

At each stage, compare the new model's cohort against the old model's cohort on:
- Classification accuracy (if labels are available from human review)
- Latency p50, p95, p99
- Error rate (API failures, parse failures, missing items)
- Label distribution (detect if the new model systematically shifts categories)
- Embedded Agent invocation rate (detect if Incomplete detection changed)

**Rollback:** At any stage, if a trigger fires, immediately route 100% traffic back to the old model. Investigate the regression before retrying.

### Step 4: Full Cutover

- Route 100% of traffic to the new model.
- Keep the old model deployed but idle for 7 days as an instant rollback target.
- After 7 days with no regressions, decommission the old model deployment.
- Update documentation, monitoring baselines, and the benchmark evaluation set to reflect the new model.

## Agent Migration Order

1. **Classifier Agent first** — Higher volume (processes every sentence), more test coverage available, easier to validate, and its behavior directly determines Embedded Agent invocation.
2. **Embedded Sentence Agent second** — Lower volume (only processes Incompletes), depends on Classifier behavior, so migrating it after the Classifier is stable reduces coupled failure risk.

Each agent is migrated through the full Step 1-4 cycle independently. The Embedded Agent migration only begins after the Classifier migration reaches Step 4 and has been stable for at least one week.

## Minimum Test Suite Before Any Production Traffic

The following tests must all pass before shadow mode begins:

- [ ] **Category correctness:** All 5 sentence types correctly classified with 10+ examples each (50+ test cases)
- [ ] **Edge cases:** The 5 tricky examples from Section 2.1 all classified correctly
- [ ] **Incomplete routing path:** Sentences classified as Incomplete trigger the Embedded Agent (verify `agent_path` contains both agents)
- [ ] **Embedded recovery:** Embedded Agent correctly extracts embedded sentences from known recoverable fragments
- [ ] **Embedded no-recovery:** Embedded Agent correctly returns `found: false` for noun-phrase fragments
- [ ] **Batch processing:** A batch of 20 sentences returns exactly 20 results in correct order
- [ ] **Missing item recovery:** When the LLM omits items from a batch, the pipeline retries individually and fills all gaps
- [ ] **Retry behavior:** Mocked 429 responses trigger exponential backoff and eventual success
- [ ] **Regression on confusion matrix:** New model's confusion matrix must be no worse than current model on any cell
- [ ] **Latency:** Batch of 10 sentences completes in < 30s
- [ ] **Error handling:** Graceful degradation on malformed input (empty strings, very long strings, non-text input)
- [ ] **Output format:** All results conform to the Pydantic schema (FinalResult) with correct field types
