"""Grounded policy answers for the support assistant (Part D, unit 4).

The retrieval stage reuses the cross-encoder ranking selected in unit 3. The
out-of-scope decision is deliberately *not* taken from the cross-encoder: its
scores are ranking scores, not calibrated relevance probabilities. The guardrail
therefore uses dense cosine similarity (``1 - distance``) from the cosine-space
Chroma collection, exactly as the brief specifies, and the threshold chosen by
``scripts/partD_rag.py`` is persisted in ``models/rag_threshold.json`` so the API
in Part E cannot silently use a different number.

``answer`` returns a record rather than a bare string: the report, the guardrail
tests and the Part E ``/support/ask`` endpoint all need the refusal flag, the
source ids and the similarity score alongside the text.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import torch

from app.retrieval import TOP_K, cross_encoder_search, dense_search, document_by_id
from app.triage import MODEL_NAME, PromptModel, load_prompt_model, load_template

ROOT = Path(__file__).resolve().parent.parent
RAG_PROMPT_PATH = ROOT / "prompts" / "rag_answer.txt"
THRESHOLD_PATH = ROOT / "models" / "rag_threshold.json"

REFUSAL = "I don't have information about that. Please contact support."
DEFAULT_THRESHOLD = 0.35
CONTEXT_DOCS = 3
MAX_NEW_TOKENS = 120


@lru_cache(maxsize=1)
def load_answer_model() -> PromptModel:
    """Load the same local instruct model used for triage, once per process."""
    return load_prompt_model(MODEL_NAME)


def load_threshold() -> float:
    """Return the persisted chosen threshold, or the documented fallback."""
    if not THRESHOLD_PATH.exists():
        return DEFAULT_THRESHOLD
    payload = json.loads(THRESHOLD_PATH.read_text(encoding="utf-8"))
    value = float(payload["threshold"])
    assert 0.0 <= value <= 1.0, f"threshold out of range: {value}"
    return value


@dataclass
class AnswerResult:
    """One answer plus the evidence needed to trace a failure to its stage."""

    question: str
    answer: str
    refused: bool
    sources: list[str]
    top_similarity: float
    top_doc_id: str
    ranking: list[tuple[str, float]]
    threshold: float
    raw_output: str
    elapsed_s: float

    def as_dict(self) -> dict:
        """CSV-friendly view; the ranking is reduced to source ids on purpose."""
        return {
            "question": self.question,
            "answer": self.answer,
            "refused": int(self.refused),
            "sources": "|".join(self.sources),
            "top_similarity": self.top_similarity,
            "top_doc_id": self.top_doc_id,
            "threshold": self.threshold,
            "raw_output": self.raw_output,
            "elapsed_s": self.elapsed_s,
        }


def build_context(ranking: list[tuple[str, float]], top_k: int = CONTEXT_DOCS) -> str:
    """Numbered policy texts so the model can cite a doc id in its answer."""
    documents = document_by_id()
    return "\n\n".join(
        f"[{doc_id}] {documents[doc_id]}" for doc_id, _ in ranking[:top_k]
    )


def generate_answer(model: PromptModel, template: str, question: str) -> str:
    """Greedy generation under the committed RAG prompt (transformers 5.x style)."""
    messages = [
        {"role": "system", "content": template},
        {"role": "user", "content": "Answer:"},
    ]
    inputs = model.tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    )
    with torch.no_grad():
        output = model.model.generate(
            **inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False
        )
    generated = output[0][inputs["input_ids"].shape[1]:]
    return model.tokenizer.decode(generated, skip_special_tokens=True).strip()


def answer(
    question: str,
    *,
    model: PromptModel | None = None,
    template: str | None = None,
    threshold: float | None = None,
    top_k: int = CONTEXT_DOCS,
) -> AnswerResult:
    """Answer one policy question, or refuse it below the dense-cosine threshold.

    The cross-encoder ranking is computed even when the question is refused so
    that the component-failure table can still report retrieval hit@3 for that
    row. No tokens are generated for a refusal: the exact refusal string is
    returned by code, not by the model.
    """
    chosen_threshold = load_threshold() if threshold is None else float(threshold)
    template = load_template(RAG_PROMPT_PATH) if template is None else template
    started = time.perf_counter()

    ranking = cross_encoder_search(question, top_k=TOP_K)
    dense = dense_search(question, top_k=1)
    top_doc_id, top_similarity = (dense[0] if dense else ("", 0.0))

    if top_similarity < chosen_threshold:
        return AnswerResult(
            question=question,
            answer=REFUSAL,
            refused=True,
            sources=[],
            top_similarity=float(top_similarity),
            top_doc_id=top_doc_id,
            ranking=ranking,
            threshold=chosen_threshold,
            raw_output="",
            elapsed_s=time.perf_counter() - started,
        )

    generated_model = load_answer_model() if model is None else model
    context = build_context(ranking, top_k=top_k)
    filled = template.format(context=context, question=question)
    raw = generate_answer(generated_model, filled, question)
    return AnswerResult(
        question=question,
        answer=raw,
        refused=False,
        sources=[doc_id for doc_id, _ in ranking[:top_k]],
        top_similarity=float(top_similarity),
        top_doc_id=top_doc_id,
        ranking=ranking,
        threshold=chosen_threshold,
        raw_output=raw,
        elapsed_s=time.perf_counter() - started,
    )
