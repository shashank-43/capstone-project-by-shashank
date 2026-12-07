"""Part D, unit 4: grounded answers and the dense-cosine out-of-scope guardrail.

Run from the repository root, after ``scripts/partD_build_index.py``::

    set PYTHONPATH=.
    python scripts/partD_rag.py

The sweep uses exactly the six thresholds in the brief. For each one it counts
golden questions that were *answered* (similarity >= threshold) and out-of-scope
questions that were *refused* (similarity < threshold), then maximises
``(answered + refused) / 24`` with ties going to the lower threshold. The chosen
number is persisted to ``models/rag_threshold.json`` so Part E reads the same
value. Answers for the 16 golden questions are generated once at that threshold
and saved for the judge in unit 6; no answer is regenerated there.

Every number quoted in section 4 of ``reports/partD_support_assistant.md`` is
printed here.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from app.assistant import RAG_PROMPT_PATH, REFUSAL, answer, load_answer_model
from app.retrieval import TOP_K, dense_search, rank_of
from app.triage import load_template

ROOT = Path(__file__).resolve().parent.parent
GOLDEN_PATH = ROOT / "data" / "golden_set.json"
OOS_PATH = ROOT / "data" / "oos_questions.json"
THRESHOLD_PATH = ROOT / "models" / "rag_threshold.json"
EXPERIMENTS = ROOT / "experiments"

THRESHOLDS = [0.25, 0.30, 0.35, 0.40, 0.45, 0.50]


def md(frame: pd.DataFrame, floatfmt: str = "{:.6f}") -> str:
    cols = [str(c) for c in frame.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, row in frame.iterrows():
        cells = []
        for col in frame.columns:
            value = row[col]
            if pd.api.types.is_integer_dtype(frame[col]):
                cells.append(str(int(value)))
            elif pd.api.types.is_float_dtype(frame[col]):
                cells.append(floatfmt.format(float(value)))
            else:
                cells.append(str(value))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def heading(title: str) -> None:
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


def top_dense(query: str) -> tuple[str, float]:
    """Top dense cosine match from the cosine-space Chroma collection."""
    hits = dense_search(query, top_k=1)
    assert hits, "Chroma collection is empty; run scripts/partD_build_index.py first"
    doc_id, similarity = hits[0]
    return doc_id, float(similarity)


def main() -> None:
    golden = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    oos = json.loads(OOS_PATH.read_text(encoding="utf-8"))
    near = [item for item in oos if item["kind"] == "near_domain"]
    far = [item for item in oos if item["kind"] == "far_domain"]

    heading("Setup")
    assert REFUSAL == "I don't have information about that. Please contact support."
    assert len(golden) == 16 and len(oos) == 8, "expected 16 golden and 8 OOS questions"
    assert len(near) >= 3 and len(far) >= 3, "OOS needs >=3 near-domain and >=3 far-domain"
    assert all(item["question"] for item in oos)
    print(f"golden questions: {len(golden)} | OOS: {len(oos)} ({len(near)} near, {len(far)} far)")
    print(f"exact refusal string: {REFUSAL!r}")
    print(f"prompt: {RAG_PROMPT_PATH.relative_to(ROOT)}")
    print(f"retriever for context: cross-encoder, top {TOP_K}; context docs: 3")
    print("threshold guardrail: dense cosine (1 - distance), not cross-encoder score")

    heading("Dense cosine similarity per question")
    golden_dense = [(item["question"], *top_dense(item["question"])) for item in golden]
    oos_dense = [(item["question"], *top_dense(item["question"])) for item in oos]
    similarity_rows = [
        {
            "set": "golden",
            "question": question,
            "top_doc_id": doc_id,
            "top_similarity": similarity,
        }
        for question, doc_id, similarity in golden_dense
    ] + [
        {
            "set": "oos_near" if item["kind"] == "near_domain" else "oos_far",
            "question": question,
            "top_doc_id": doc_id,
            "top_similarity": similarity,
        }
        for (question, doc_id, similarity), item in zip(oos_dense, oos)
    ]
    similarity_df = pd.DataFrame(similarity_rows)
    print(md(similarity_df[["set", "question", "top_doc_id", "top_similarity"]]))

    heading("Threshold sweep (brief's six values)")
    sweep_rows = []
    for threshold in THRESHOLDS:
        answered = sum(1 for _, _, sim in golden_dense if sim >= threshold)
        refused = sum(1 for _, _, sim in oos_dense if sim < threshold)
        sweep_rows.append(
            {
                "threshold": threshold,
                "golden_answered": answered,
                "oos_refused": refused,
                "combined_correct_behaviour": (answered + refused) / (len(golden) + len(oos)),
            }
        )
    sweep = pd.DataFrame(sweep_rows)
    print(md(sweep))
    best = max(
        sweep_rows,
        key=lambda row: (row["combined_correct_behaviour"], -row["threshold"]),
    )
    chosen = float(best["threshold"])
    print(f"\nchosen threshold: {chosen:.2f} (highest combined rate; ties -> lower threshold)")
    print(
        f"golden answered {best['golden_answered']}/16, "
        f"OOS refused {best['oos_refused']}/8, "
        f"combined {best['combined_correct_behaviour']:.6f}"
    )

    EXPERIMENTS.mkdir(exist_ok=True)
    THRESHOLD_PATH.parent.mkdir(exist_ok=True)
    sweep_path = EXPERIMENTS / "partD_threshold_sweep.csv"
    sweep.to_csv(sweep_path, index=False)
    payload = {
        "threshold": chosen,
        "selection_rule": "max((golden_answered + oos_refused)/24); ties -> lower threshold",
        "n_golden_answered": int(best["golden_answered"]),
        "n_oos_refused": int(best["oos_refused"]),
        "combined_rate": float(best["combined_correct_behaviour"]),
        "thresholds_swept": THRESHOLDS,
        "similarity_measure": "dense cosine = 1 - Chroma cosine distance",
    }
    THRESHOLD_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {sweep_path.relative_to(ROOT)} ({sweep_path.stat().st_size:,} bytes)")
    print(f"wrote {THRESHOLD_PATH.relative_to(ROOT)} ({THRESHOLD_PATH.stat().st_size:,} bytes)")

    heading("Generating the 16 golden answers at the chosen threshold")
    print("loading Qwen 2.5 0.5B Instruct on CPU once for all questions")
    model = load_answer_model()
    template = load_template(RAG_PROMPT_PATH)
    golden_rows = []
    for position, item in enumerate(golden, start=1):
        result = answer(
            item["question"], model=model, template=template, threshold=chosen
        )
        expected = item["expected_doc_id"]
        golden_rows.append(
            {
                **result.as_dict(),
                "expected_doc_id": expected,
                "expected_rank": rank_of(result.ranking, expected, top_k=TOP_K),
                "hit_at_3": int(
                    rank_of(result.ranking, expected, top_k=3) is not None
                ),
                "expected_doc_id_is_top1": int(bool(result.ranking) and result.ranking[0][0] == expected),
            }
        )
        print(f"  ... {position}/16 | refused={result.refused} | {result.elapsed_s:.2f}s")
    golden_answers = pd.DataFrame(golden_rows)

    display = golden_answers[
        ["question", "expected_doc_id", "top_similarity", "refused", "hit_at_3", "answer"]
    ].copy()
    display["answer"] = display["answer"].str.slice(0, 150)
    print()
    print(md(display))

    heading("Out-of-scope decisions at the chosen threshold")
    oos_rows = []
    for item in oos:
        result = answer(
            item["question"], model=model, template=template, threshold=chosen
        )
        oos_rows.append(
            {
                **result.as_dict(),
                "kind": item["kind"],
                "why_unanswerable": item["why_unanswerable"],
            }
        )
    oos_df = pd.DataFrame(oos_rows)
    oos_display = oos_df[
        ["kind", "question", "top_similarity", "refused", "answer"]
    ].copy()
    oos_display["answer"] = oos_display["answer"].str.slice(0, 100)
    print(md(oos_display))
    print(
        f"\nrefused {int(oos_df['refused'].sum())}/{len(oos_df)} OOS questions; "
        f"{int((oos_df['answer'] == REFUSAL).sum())} returned the exact refusal string"
    )

    heading("Artefacts")
    answers_path = EXPERIMENTS / "partD_golden_answers.csv"
    oos_path_out = EXPERIMENTS / "partD_oos_decisions.csv"
    similarity_path = EXPERIMENTS / "partD_similarity_scores.csv"
    golden_answers.to_csv(answers_path, index=False)
    oos_df.to_csv(oos_path_out, index=False)
    similarity_df.to_csv(similarity_path, index=False)
    for path in (answers_path, oos_path_out, similarity_path):
        print(f"wrote {path.relative_to(ROOT)} ({path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
