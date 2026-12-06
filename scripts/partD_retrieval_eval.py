"""Part D, unit 3: four retrieval strategies measured on the 16-question golden set.

Run from the repository root (after ``scripts/partD_build_index.py``)::

    set PYTHONPATH=.
    python scripts/partD_retrieval_eval.py

For every golden question and every retriever, records the rank of the expected
``doc_id`` in the top 10 (or ``miss``), then computes Hit Rate at 3 and MRR.
Retrievers: dense cosine, BM25, hybrid reciprocal-rank fusion (k = 60), and the
hybrid top 10 re-ordered by a cross-encoder.

Every number quoted in section 3 of ``reports/partD_support_assistant.md`` is
printed here.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from app.retrieval import (
    TOP_K,
    bm25_search,
    cross_encoder_search,
    dense_search,
    document_by_id,
    hybrid_search,
    rank_of,
)

ROOT = Path(__file__).resolve().parent.parent
GOLDEN_PATH = ROOT / "data" / "golden_set.json"
EXPERIMENTS = ROOT / "experiments"

RETRIEVERS = [
    ("dense", dense_search),
    ("bm25", bm25_search),
    ("hybrid", hybrid_search),
    ("cross_encoder", cross_encoder_search),
]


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


def main() -> None:
    golden = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    print(f"golden questions: {len(golden)} | retrievers: {len(RETRIEVERS)} | top-k: {TOP_K}")

    rows = []
    rankings_by_question: dict[str, dict[str, list[tuple[str, float]]]] = {}
    for item in golden:
        rankings = {
            name: retrieve(item["question"], top_k=TOP_K) for name, retrieve in RETRIEVERS
        }
        rankings_by_question[item["question"]] = rankings
        row = {
            "question": item["question"],
            "expected_doc_id": item["expected_doc_id"],
        }
        for name, _ in RETRIEVERS:
            rank = rank_of(rankings[name], item["expected_doc_id"], top_k=TOP_K)
            row[f"{name}_rank"] = rank
        rows.append(row)

    ranks = pd.DataFrame(rows)

    heading("Rank of the expected document per question (top 10)")
    display = ranks.copy()
    for name, _ in RETRIEVERS:
        display[f"{name}_rank"] = display[f"{name}_rank"].apply(
            lambda rank: "miss" if pd.isna(rank) else str(int(rank))
        )
    print(md(display))

    heading("Hit Rate at 3 and MRR")
    summary_rows = []
    for name, _ in RETRIEVERS:
        values = ranks[f"{name}_rank"].tolist()
        hits_at_3 = sum(1 for rank in values if pd.notna(rank) and rank <= 3)
        found_at_10 = sum(1 for rank in values if pd.notna(rank))
        mrr = sum(1.0 / rank if pd.notna(rank) else 0.0 for rank in values) / len(values)
        summary_rows.append(
            {
                "retriever": name,
                "found_in_top_10": found_at_10,
                "hits_at_3": hits_at_3,
                "HR@3": hits_at_3 / len(values),
                "MRR": mrr,
            }
        )
    summary = pd.DataFrame(summary_rows)
    print(md(summary))

    heading("Failure analysis: questions outside top 3")
    worst = ranks[
        ranks[[f"{name}_rank" for name, _ in RETRIEVERS]].apply(
            lambda row: any(pd.isna(rank) or rank > 3 for rank in row), axis=1
        )
    ]
    print(f"questions with at least one retriever outside top 3: {len(worst)}")
    print(md(worst.assign(expected_text=worst["expected_doc_id"].map(document_by_id()))))

    heading("Top-3 detail for each out-of-top-3 question")
    for item in golden:
        row = worst[worst["question"] == item["question"]]
        if row.empty:
            continue
        print(f"\nQuestion: {item['question']}")
        print(f"Expected: {item['expected_doc_id']} | {document_by_id()[item['expected_doc_id']]}")
        for name, _ in RETRIEVERS:
            top = rankings_by_question[item["question"]][name][:3]
            formatted = " | ".join(f"{doc_id} ({score:.6f})" for doc_id, score in top)
            rank = row.iloc[0][f"{name}_rank"]
            rank_text = "miss" if pd.isna(rank) else str(int(rank))
            print(f"  {name:<13} rank={rank_text:<4} top3: {formatted}")

    heading("Artefacts")
    EXPERIMENTS.mkdir(exist_ok=True)
    path = EXPERIMENTS / "partD_retrieval_ranks.csv"
    ranks.to_csv(path, index=False)
    summary_path = EXPERIMENTS / "partD_retrieval_summary.csv"
    summary.to_csv(summary_path, index=False)
    print(f"wrote {path.relative_to(ROOT)} ({path.stat().st_size:,} bytes)")
    print(f"wrote {summary_path.relative_to(ROOT)} ({summary_path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
