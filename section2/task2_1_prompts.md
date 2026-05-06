# Task 2.1 - Prompts

## LLM Backend Choice: OpenRouter

The pipeline uses **OpenRouter** as the LLM provider instead of the Google Gemini API directly. OpenRouter is a unified API gateway that routes requests to multiple model providers (including Google Gemini) through a single OpenAI-compatible endpoint. This choice was made for three reasons:

1. **Free-tier access:** OpenRouter provides a free model routing tier, enabling cost-free development and testing without requiring a paid Google Cloud project or Gemini API key.
2. **API compatibility:** OpenRouter exposes an OpenAI-compatible API (`/v1/chat/completions`), which integrates directly with LangChain's `ChatOpenAI` class. This means the pipeline can switch between models (including Gemini variants) by changing a single environment variable (`OPENROUTER_MODEL`) without any code changes.
3. **Model fallback:** The pipeline implements a model fallback chain — if the primary model is unavailable or rate-limited, it automatically tries alternative models through the same endpoint.

The pipeline architecture (LangGraph StateGraph, Pydantic models, conditional routing, retry logic) is model-agnostic. Switching to direct Gemini integration via `langchain-google-genai` would require changing only the `get_llm()` function.

## Prompt Files

- `prompts/classifier_agent.md` — System prompt for the Classifier Agent
- `prompts/embedded_agent.md` — System prompt for the Embedded Sentence Agent

Both prompts explicitly enforce:

- No spelling or grammar correction
- No re-segmentation of input text
- Verbatim handling of non-standard text (misspellings, phonetic spellings, OCR artifacts)
- JSON output format for structured parsing
- Ambiguity handling rules (default to simpler classification)

## Misclassification-Prone Examples (one per category)

### 1. Simple (tricky: compound predicate looks like Compound)
**Sentence:** "Me and my frends ran to the park and playd basball all day."
**Why tricky:** The "and" between "ran" and "playd" might suggest Compound, but both verbs share the same subject ("Me and my frends"). This is a simple sentence with a compound predicate, not two independent clauses.
**Correct:** Simple

### 2. Compound (tricky: comma splice without conjunction)
**Sentence:** "I got a new dog, he is brown and his name is Max."
**Why tricky:** No coordinating conjunction is present — the child uses a comma splice to join two independent clauses ("I got a new dog" + "he is brown and his name is Max"). This is structurally compound even though the FANBOYS conjunction is missing.
**Correct:** Compound

### 3. Complex (tricky: relative clause buried in noisy text)
**Sentence:** "The cake that my grandma maid was the best one I ever eatd."
**Why tricky:** The relative pronoun "that" introduces a dependent clause ("that my grandma maid") modifying "cake." The non-standard spelling "maid" and "eatd" can distract from the grammatical structure. Children write these relative clauses fluently, making them easy to miss.
**Correct:** Complex

### 4. Compound-Complex (tricky: appears just Complex)
**Sentence:** "I was happy becuz I got a A but my mom was mad becuz I didnt clean my room."
**Why tricky:** There are TWO independent clauses ("I was happy" + "my mom was mad") joined by "but" (compound), and each has a dependent "becuz" clause (complex). Easy to focus only on one half and miss the compound structure.
**Correct:** Compound-Complex

### 5. Incomplete (tricky: looks like a Simple sentence)
**Sentence:** "Runing in the park with all my frends after school."
**Why tricky:** Contains many words and feels complete, but there is no finite verb — "Runing" is a participle, not a conjugated verb. No subject + finite predicate = Incomplete.
**Correct:** Incomplete

## Incomplete Examples Required by Deliverable

### 1. Incomplete WITH recoverable embedded sentence

**Input:** "Becuz my mom said I had to come home erly."

**Explanation:** The fragment is a dependent clause (starts with "becuz"), but it contains a recoverable complete clause: "my mom said I had to come home erly" (subject "my mom" + finite verb "said"). The Embedded Sentence Agent should extract this.

**Expected output:**
```json
{
  "found": true,
  "embedded_sentence": "my mom said I had to come home erly",
  "classification": "Simple",
  "reasoning": "Recoverable complete clause exists after removing orphaned subordinator.",
  "all_found": [
    {"sentence": "my mom said I had to come home erly", "classification": "Simple"}
  ]
}
```

### 2. Incomplete WITHOUT recoverable embedded sentence

**Input:** "The big yellow one on the shelf."

**Explanation:** This is a noun phrase fragment — no verb exists anywhere in it. No embedded sentence can be recovered.

**Expected output:**
```json
{
  "found": false,
  "embedded_sentence": null,
  "classification": null,
  "reasoning": "Noun phrase fragment with no finite verb.",
  "all_found": []
}
```
