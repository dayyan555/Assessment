# Task 2.2 - Agentic Pipeline Implementation

## Framework Choice: LangGraph

**Why LangGraph over alternatives?**

The classification workflow is fundamentally a **state machine with hard routing constraints**. The assessment explicitly requires that routing be **enforced in code, not left to the LLM**. This ruled out purely prompt-based agent frameworks.

LangGraph provides:
1. **Explicit node/edge orchestration** - The routing decision (`should_run_embedded`) is a Python function that inspects the state and returns a literal edge name. The LLM never sees or decides the routing.
2. **Typed state management** - `PipelineState` (TypedDict) ensures all nodes receive and return the correct structure.
3. **Conditional edges** - `add_conditional_edges()` maps the routing function output to the next node deterministically.
4. **Inspectability** - The graph structure is explicit in code, making it easy to verify routing logic in tests.

**Alternative considered**: Pure LangChain Agents. **Rejected** because routing would be prompt-based (the agent decides whether to call tools), violating the "code-enforced" requirement.

## How Routing is Enforced

Routing is **enforced in code** via the `should_run_embedded()` function, **not via prompts**.

### Code-Based Routing Logic

```python
def should_run_embedded(state: PipelineState) -> str:
    """
    Routing decision function - returns next node name.
    This is PYTHON CODE, not an LLM call.
    """
    if state.get("incomplete_indices"):
        return "handle_embedded"  # Route to Embedded Sentence Agent
    else:
        return "merge_results"    # Skip to merge
```

### Graph Structure

```python
graph = StateGraph(PipelineState)

# Add nodes
graph.add_node("classify_batch", classify_batch)
graph.add_node("handle_embedded", handle_embedded)
graph.add_node("merge_results", merge_results)

# CRITICAL: Conditional edge uses Python function, not LLM
graph.add_conditional_edges(
    "classify_batch",
    should_run_embedded,  # ← This is a Python function
    {
        "handle_embedded": "handle_embedded",
        "merge_results": "merge_results",
    }
)
```

**The LLM has no visibility into or control over this routing**. The Classifier Agent returns a classification label, and the Python code decides what to do with it.

### Routing Path Tracking

Every result includes `agent_path: List[str]` showing which agents were invoked:

```python
# Sentence classified as Simple (no embedded agent needed)
result.agent_path = ["classifier"]

# Sentence classified as Incomplete → embedded agent called
result.agent_path = ["classifier", "embedded_sentence"]
```

This makes the routing auditable in tests and production logs.

## Extending the Pipeline with a Third Agent

### Scenario: Add a "Coordination Agent"

Suppose we need a specialist agent for **compound-complex sentences** that analyzes coordination patterns (e.g., sentences with both "and" + "because").

### Implementation Steps

**1. Define the new agent function**

```python
def handle_coordination(state: PipelineState) -> dict:
    """
    Specialist agent for analyzing coordination in compound-complex sentences.
    Only called when Classifier returns 'Compound-Complex'.
    """
    coordination_results = {}
    for idx in state["compound_complex_indices"]:
        sentence = state["sentences"][idx]
        # Call LLM with coordination-specific prompt
        analysis = _call_coordination_agent(sentence)
        coordination_results[idx] = analysis
    return {"coordination_results": coordination_results}
```

**2. Add conditional routing logic**

```python
def should_run_coordination(state: PipelineState) -> str:
    """
    Route compound-complex sentences to coordination specialist.
    """
    if state.get("compound_complex_indices"):
        return "handle_coordination"
    elif state.get("incomplete_indices"):
        return "handle_embedded"
    else:
        return "merge_results"
```

**3. Update the graph**

```python
graph.add_node("handle_coordination", handle_coordination)

# Replace old conditional edge with new routing function
graph.add_conditional_edges(
    "classify_batch",
    should_run_coordination,  # Now checks for 3 possible routes
    {
        "handle_coordination": "handle_coordination",
        "handle_embedded": "handle_embedded",
        "merge_results": "merge_results",
    }
)

# Coordination agent routes to embedded or merge
graph.add_conditional_edges(
    "handle_coordination",
    should_run_embedded,
    {
        "handle_embedded": "handle_embedded",
        "merge_results": "merge_results",
    }
)
```

**4. Update state tracking**

```python
# In classify_batch, track compound-complex indices
compound_complex_indices = [
    i for i, r in enumerate(results)
    if r.classification == "Compound-Complex"
]
return {
    "classification_results": results,
    "incomplete_indices": incomplete_indices,
    "compound_complex_indices": compound_complex_indices,  # New
}

# In merge_results, append to agent_path
if idx in state.get("coordination_results", {}):
    agent_path.append("coordination")
```

### Key Design Principle

**Maintain one source of truth for escalation criteria in code**. Each specialist agent has:
1. A **detection function** in the Classifier Agent output
2. A **routing decision** in the conditional edge function (Python code)
3. An **agent_path entry** for auditability

The LLM provides classifications; Python code makes routing decisions; `agent_path` tracks what happened. This separation ensures routing is deterministic, testable, and inspectable.

## Implementation Notes

- **File**: `section2/classifier.py`
- **Framework**: LangGraph `StateGraph`
- **LLM Backend**: OpenRouter (OpenAI-compatible API)
- **Routing**: Code-based via `should_run_embedded()` function
- **State**: Typed with `PipelineState` (TypedDict)
- **Batching**: Classifier processes multiple sentences per API call
- **Retry**: Exponential backoff with `tenacity` on HTTP 429
- **Missing items**: Automatically retried individually
- **Thread safety**: Functional approach with immutable state updates
