"""
Section 2.2 — Agentic Classification Pipeline

Framework: LangGraph (StateGraph with typed state and conditional edges)
LLM Backend: OpenRouter (OpenAI-compatible API gateway)

OpenRouter is used instead of a direct Gemini API integration because it provides
free-tier access for development/testing and exposes an OpenAI-compatible endpoint
that works with LangChain's ChatOpenAI class. The pipeline architecture is fully
model-agnostic — switching to any other provider (including direct Gemini via
langchain-google-genai) requires changing only the get_llm() function.

Architecture:
    Input sentences → [Classifier Agent batch] → [Code-based route]
        → (if Incomplete) → [Embedded Sentence Agent per-sentence] → Merge
        → (if not Incomplete) → Merge → Final output

Key features:
- Batch processing: multiple sentences per LLM call to reduce round-trips
- Code-based routing: Python if-statement checks classification, NOT the LLM
- Retry with exponential backoff (tenacity) on rate-limit (429) errors
- Model fallback chain: tries configured model, then falls back to free tier
- Missing sentence detection: aligns responses to inputs, retries missing items
- agent_path tracking: records ["classifier"] or ["classifier", "embedded_sentence"]
"""

import os
import json
from typing import List, Optional, Literal, TypedDict
from pathlib import Path

from pydantic import BaseModel, Field
from tenacity import retry, wait_exponential, stop_after_attempt, retry_if_exception
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
from langgraph.graph import StateGraph, END


class ClassificationResult(BaseModel):
    sentence: str
    classification: Literal["Simple", "Compound", "Complex", "Compound-Complex", "Incomplete"]
    confidence: float = Field(ge=0.0, le=1.0)
    reasoning: str


class EmbeddedResult(BaseModel):
    found: bool
    embedded_sentence: Optional[str] = None
    classification: Optional[str] = None
    reasoning: str = ""
    all_found: Optional[List[dict]] = None


class FinalResult(BaseModel):
    sentence: str
    final_classification: str
    agent_path: List[str]
    confidence: float
    reasoning: str
    original_classification: Optional[str] = None
    embedded_sentence: Optional[str] = None
    embedded_classification: Optional[str] = None


class PipelineState(TypedDict):
    sentences: List[str]
    classification_results: List[ClassificationResult]
    incomplete_indices: List[int]
    embedded_results: dict
    final_results: List[FinalResult]


def _verbose_enabled() -> bool:
    return os.environ.get("PIPELINE_VERBOSE", "1").strip().lower() in {"1", "true", "yes", "on"}


def _log(message: str) -> None:
    if _verbose_enabled():
        print(message)


def load_prompt(prompt_name: str) -> str:
    local_prompt = Path(__file__).resolve().parent / "prompts" / prompt_name
    if local_prompt.exists():
        with open(local_prompt, "r") as f:
            return f.read()

    # Backward-compatible fallback for earlier repo layouts.
    legacy_prompt = Path(__file__).resolve().parent.parent / "prompts" / prompt_name
    with open(legacy_prompt, "r") as f:
        return f.read()


def get_llm(temperature: float = 0.0, model: Optional[str] = None):
    model_name = model or _candidate_models()[0]
    return _get_llm_for_model(model_name, temperature=temperature)


def _candidate_models() -> List[str]:
    """
    Ordered model fallback list.
    - If OPENROUTER_MODEL is provided, try it first.
    - Then try the OpenRouter free model router.
    """
    configured = os.environ.get("OPENROUTER_MODEL", "").strip()
    models = []
    if configured:
        models.append(configured)
    models.extend(["openrouter/free"])
    # Deduplicate while preserving order.
    return list(dict.fromkeys(models))


def _get_llm_for_model(model: str, temperature: float = 0.0):
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise EnvironmentError("OPENROUTER_API_KEY environment variable is required.")
    return ChatOpenAI(
        model=model,
        temperature=temperature,
        api_key=api_key,
        base_url="https://openrouter.ai/api/v1",
        default_headers={
            "HTTP-Referer": os.environ.get("OPENROUTER_HTTP_REFERER", "http://localhost"),
            "X-Title": os.environ.get("OPENROUTER_APP_NAME", "genai-engineer-assessment"),
        },
    )


def _is_retryable_exception(exc: Exception) -> bool:
    status_code = getattr(exc, "status_code", None)
    if status_code == 429:
        return True
    response = getattr(exc, "response", None)
    if getattr(response, "status_code", None) == 429:
        return True
    return "429" in str(exc)


def _is_model_access_error(exc: Exception) -> bool:
    """
    Errors that indicate model/project access problems where trying
    a fallback model is appropriate.
    """
    msg = str(exc).upper()
    signals = [
        "PERMISSION_DENIED",
        "403",
        "NOT_FOUND",
        "DOES NOT EXIST",
        "PROJECT HAS BEEN DENIED ACCESS",
        "OPENROUTER",
    ]
    return any(signal in msg for signal in signals)


@retry(
    wait=wait_exponential(multiplier=1, min=1, max=60),
    stop=stop_after_attempt(5),
    retry=retry_if_exception(_is_retryable_exception),
)
def _call_llm_with_retry(llm, messages) -> str:
    response = llm.invoke(messages)
    return response.content


def _call_with_model_fallback(messages, temperature: float = 0.0) -> str:
    """
    Try request with fallback model chain for access/model-availability errors.
    """
    failures = []
    for model in _candidate_models():
        llm = get_llm(model=model, temperature=temperature)
        try:
            return _call_llm_with_retry(llm, messages)
        except Exception as exc:
            failures.append(f"{model}: {exc}")
            if _is_model_access_error(exc):
                continue
            raise

    raise RuntimeError(
        "All candidate OpenRouter models failed. "
        f"Tried: {', '.join(_candidate_models())}. "
        f"Last errors: {' | '.join(failures)}"
    )


def classify_batch(state: PipelineState) -> dict:
    sentences = state["sentences"]
    if not sentences:
        return {"classification_results": [], "incomplete_indices": []}
    _log(f"[classifier] batch size={len(sentences)}")
    system_prompt = load_prompt("classifier_agent.md")
    numbered = "\n".join(f"{i+1}. {s}" for i, s in enumerate(sentences))
    messages = [SystemMessage(content=system_prompt), HumanMessage(content=f"Classify each of the following sentences:\n\n{numbered}")]
    response_text = _call_with_model_fallback(messages)
    parsed_results = _parse_classification_response(response_text, sentences)
    _log(f"[classifier] parsed {len(parsed_results)} response items")
    results = _align_and_fill_missing_classifications(parsed_results, sentences, system_prompt)
    incomplete_indices = [i for i, r in enumerate(results) if r.classification == "Incomplete"]
    _log(f"[classifier] incompletes routed to embedded agent: {incomplete_indices}")
    return {"classification_results": results, "incomplete_indices": incomplete_indices}


def _parse_classification_response(response_text: str, sentences: List[str]) -> List[ClassificationResult]:
    try:
        json_start = response_text.find("[")
        json_end = response_text.rfind("]") + 1
        if json_start >= 0 and json_end > json_start:
            parsed = json.loads(response_text[json_start:json_end])
        else:
            parsed = json.loads(response_text)
    except json.JSONDecodeError:
        cleaned = response_text.strip()
        if cleaned.startswith("```json"):
            cleaned = cleaned[7:]
        if cleaned.startswith("```"):
            cleaned = cleaned[3:]
        if cleaned.endswith("```"):
            cleaned = cleaned[:-3]
        try:
            parsed = json.loads(cleaned.strip())
        except json.JSONDecodeError:
            return []
    results = []
    for i, item in enumerate(parsed):
        if isinstance(item, dict):
            sentence = item.get("sentence", sentences[i] if i < len(sentences) else "")
            results.append(ClassificationResult(
                sentence=sentence,
                classification=item.get("classification", "Incomplete"),
                confidence=float(item.get("confidence", 0.5)),
                reasoning=item.get("reasoning", ""),
            ))
    return results


def _align_and_fill_missing_classifications(parsed_results: List[ClassificationResult], sentences: List[str], system_prompt: str) -> List[ClassificationResult]:
    aligned: List[Optional[ClassificationResult]] = [None] * len(sentences)
    fallback_results: List[ClassificationResult] = []
    used_indices = set()
    for result in parsed_results:
        match_idx = None
        if result.sentence:
            for i, sentence in enumerate(sentences):
                if i not in used_indices and sentence == result.sentence:
                    match_idx = i
                    break
        if match_idx is not None:
            aligned[match_idx] = result
            used_indices.add(match_idx)
            _log(f"[classifier] aligned '{result.sentence}' -> {result.classification}")
        else:
            fallback_results.append(result)
    for result in fallback_results:
        try:
            idx = next(i for i, item in enumerate(aligned) if item is None)
        except StopIteration:
            break
        _log(f"[classifier] fallback-aligning unclaimed result to index {idx}: {result.classification}")
        aligned[idx] = result
        used_indices.add(idx)
    for idx, existing in enumerate(aligned):
        if existing is not None:
            continue
        sentence = sentences[idx]
        _log(f"[classifier] missing item repair for index {idx}: '{sentence}'")
        messages = [SystemMessage(content=system_prompt), HumanMessage(content=f"Classify this sentence:\n\n1. {sentence}")]
        try:
            response_text = _call_with_model_fallback(messages)
            parsed_retry = _parse_classification_response(response_text, [sentence])
            if parsed_retry:
                aligned[idx] = parsed_retry[0]
                _log(f"[classifier] repaired index {idx} -> {parsed_retry[0].classification}")
            else:
                aligned[idx] = ClassificationResult(sentence=sentence, classification="Incomplete", confidence=0.0, reasoning="Classification returned no parseable result after retry")
                _log(f"[classifier] repair failed to parse; defaulting index {idx} to Incomplete")
        except Exception:
            aligned[idx] = ClassificationResult(sentence=sentence, classification="Incomplete", confidence=0.0, reasoning="Classification failed after retries")
            _log(f"[classifier] repair exception; defaulting index {idx} to Incomplete")
    return [result if result is not None else ClassificationResult(sentence=sentences[i], classification="Incomplete", confidence=0.0, reasoning="Classification missing after alignment repair") for i, result in enumerate(aligned)]


def route_incompletes(state: PipelineState) -> dict:
    return {"incomplete_indices": state.get("incomplete_indices", [])}


def should_run_embedded(state: PipelineState) -> str:
    return "handle_embedded" if state.get("incomplete_indices") else "merge_results"


def handle_embedded(state: PipelineState) -> dict:
    incomplete_indices = state["incomplete_indices"]
    classification_results = state["classification_results"]
    system_prompt = load_prompt("embedded_agent.md")
    embedded_results = {}
    _log(f"[embedded] received {len(incomplete_indices)} incomplete sentence(s): {incomplete_indices}")
    for idx in incomplete_indices:
        if idx >= len(classification_results):
            continue
        sentence = classification_results[idx].sentence
        _log(f"[embedded] analyzing index {idx}: '{sentence}'")
        messages = [SystemMessage(content=system_prompt), HumanMessage(content=f"Analyze this Incomplete sentence fragment for embedded sentences:\n\n\"{sentence}\"")]
        try:
            response_text = _call_with_model_fallback(messages)
            embedded_results[idx] = _parse_embedded_response(response_text)
            er = embedded_results[idx]
            if er.found:
                _log(f"[embedded] index {idx} -> found={er.found}, class={er.classification}, embedded='{er.embedded_sentence}'")
            else:
                _log(f"[embedded] index {idx} -> found=False")
        except Exception:
            embedded_results[idx] = EmbeddedResult(found=False, reasoning="Embedded analysis failed after retries")
            _log(f"[embedded] index {idx} -> analysis failed; defaulting to no embedded sentence")
    return {"embedded_results": embedded_results}


def _parse_embedded_response(response_text: str) -> EmbeddedResult:
    try:
        json_start = response_text.find("{")
        json_end = response_text.rfind("}") + 1
        if json_start >= 0 and json_end > json_start:
            parsed = json.loads(response_text[json_start:json_end])
        else:
            parsed = json.loads(response_text)
    except json.JSONDecodeError:
        cleaned = response_text.strip()
        if cleaned.startswith("```json"):
            cleaned = cleaned[7:]
        if cleaned.startswith("```"):
            cleaned = cleaned[3:]
        if cleaned.endswith("```"):
            cleaned = cleaned[:-3]
        try:
            parsed = json.loads(cleaned.strip())
        except json.JSONDecodeError:
            return EmbeddedResult(found=False, reasoning="Failed to parse response")
    found = parsed.get("found", False)
    embedded_sentence = parsed.get("embedded_sentence")
    classification = parsed.get("classification")
    all_found = parsed.get("all_found")

    if found and isinstance(all_found, list) and all_found:
        ranking = {
            "Incomplete": 0,
            "Simple": 1,
            "Compound": 2,
            "Complex": 3,
            "Compound-Complex": 4,
        }
        best_sentence = embedded_sentence
        best_class = classification
        best_score = ranking.get(classification, -1)

        for candidate in all_found:
            if not isinstance(candidate, dict):
                continue
            cand_class = candidate.get("classification")
            cand_score = ranking.get(cand_class, -1)
            if cand_score > best_score:
                best_score = cand_score
                best_class = cand_class
                best_sentence = candidate.get("sentence", best_sentence)

        classification = best_class
        embedded_sentence = best_sentence

    return EmbeddedResult(
        found=found,
        embedded_sentence=embedded_sentence,
        classification=classification,
        reasoning=parsed.get("reasoning", ""),
        all_found=all_found,
    )


def merge_results(state: PipelineState) -> dict:
    classification_results = state["classification_results"]
    embedded_results = state.get("embedded_results", {})
    final_results = []
    _log("[merge] composing final results")
    for i, cr in enumerate(classification_results):
        if i in embedded_results:
            er = embedded_results[i]
            recovered_label = er.classification if er.found and er.classification else "Incomplete"
            _log(f"[merge] index {i}: original={cr.classification} final={recovered_label} path=classifier+embedded")
            final_results.append(FinalResult(
                sentence=cr.sentence,
                final_classification=recovered_label,
                agent_path=["classifier", "embedded_sentence"],
                confidence=cr.confidence,
                reasoning=er.reasoning if er.found else cr.reasoning,
                original_classification="Incomplete",
                embedded_sentence=er.embedded_sentence if er.found else None,
                embedded_classification=er.classification if er.found else None,
            ))
        else:
            _log(f"[merge] index {i}: original={cr.classification} final={cr.classification} path=classifier")
            final_results.append(FinalResult(
                sentence=cr.sentence,
                final_classification=cr.classification,
                agent_path=["classifier"],
                confidence=cr.confidence,
                reasoning=cr.reasoning,
            ))
    return {"final_results": final_results}


def build_pipeline() -> StateGraph:
    workflow = StateGraph(PipelineState)
    workflow.add_node("classify_batch", classify_batch)
    workflow.add_node("route_incompletes", route_incompletes)
    workflow.add_node("handle_embedded", handle_embedded)
    workflow.add_node("merge_results", merge_results)
    workflow.set_entry_point("classify_batch")
    workflow.add_edge("classify_batch", "route_incompletes")
    workflow.add_conditional_edges("route_incompletes", should_run_embedded, {"handle_embedded": "handle_embedded", "merge_results": "merge_results"})
    workflow.add_edge("handle_embedded", "merge_results")
    workflow.add_edge("merge_results", END)
    return workflow.compile()


def classify_sentences(sentences: List[str]) -> List[FinalResult]:
    _log(f"[pipeline] starting classification for {len(sentences)} sentence(s)")
    pipeline = build_pipeline()
    initial_state: PipelineState = {
        "sentences": sentences,
        "classification_results": [],
        "incomplete_indices": [],
        "embedded_results": {},
        "final_results": [],
    }
    result = pipeline.invoke(initial_state)
    _log(f"[pipeline] finished with {len(result['final_results'])} final result(s)")
    return result["final_results"]


def classify_sentences_json(sentences: List[str]) -> str:
    results = classify_sentences(sentences)
    output = [
        {
            "sentence": r.sentence,
            "final_classification": r.final_classification,
            "agent_path": r.agent_path,
            "confidence": r.confidence,
            "reasoning": r.reasoning,
            "original_classification": r.original_classification,
            "embedded_sentence": r.embedded_sentence,
            "embedded_classification": r.embedded_classification,
        }
        for r in results
    ]
    return json.dumps(output, indent=2)


if __name__ == "__main__":
    import sys
    example_sentences = [
        "My frend and me went to the stor yestarday.",
        "I wantd to go outside but my mom sed no.",
        "Wen I got home I playd with my dog.",
        "I like pizza and my sister likes tacos altho she use to like pizza.",
        "Becuz my mom said I had to come home.",
        "The big yellow one on the shelf.",
        "I ran fast and she ran faster.",
    ]
    if len(sys.argv) > 1:
        with open(sys.argv[1], "r") as f:
            input_sentences = [line.strip() for line in f if line.strip()]
    else:
        input_sentences = example_sentences
    print("Classifying sentences...")
    print("=" * 60)
    try:
        print(classify_sentences_json(input_sentences))
    except EnvironmentError as e:
        print(f"Error: {e}")
        print("\nTo run this pipeline, set your OPENROUTER_API_KEY environment variable:")
        print("  export OPENROUTER_API_KEY='your-api-key-here'")
