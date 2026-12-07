"""Part D, unit 6: rubric judge, deterministic overlap judge and failure attribution.

Run from the repository root, after ``scripts/partD_rag.py``::

    set PYTHONPATH=.
    python scripts/partD_judge.py
    python scripts/partD_judge.py --reuse-judge

The 16 answers are read from ``experiments/partD_golden_answers.csv``; they are
never regenerated, so the judge grades exactly the answers the report shows.

Two instruments score the same answers:

1. ``prompts/judge_rubric.txt`` on the local Qwen 2.5 0.5B Instruct — the
   five-dimension JSON rubric. It parses 16/16 but scores policy-contradicting
   answers as 5, so its validity is measured (does it flag answers a human called
   wrong?) and it is rejected rather than averaged into a pass.
2. ``app/judge.py::overlap_judge`` — the deterministic overlap-based judge the
   brief allows as a fallback. Its formulas are fixed in the module; they are not
   fitted to the human scores.

``experiments/partD_human_scores.csv`` was written *before* either comparison was
computed, so the agreement tables measure the judges, not a human anchored to
them. ``--reuse-judge`` reads an existing ``experiments/partD_judge_scores.csv``
instead of spending ~40 CPU-minutes of greedy generation again; the judging code
is unchanged.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd
import torch

from app.assistant import load_answer_model
from app.judge import DIMENSIONS as OVERLAP_DIMENSIONS
from app.judge import match_groups, overlap_judge
from app.retrieval import document_by_id

ROOT = Path(__file__).resolve().parent.parent
EXPERIMENTS = ROOT / "experiments"
JUDGE_PROMPT_PATH = ROOT / "prompts" / "judge_rubric.txt"
ANSWERS_PATH = EXPERIMENTS / "partD_golden_answers.csv"
HUMAN_PATH = EXPERIMENTS / "partD_human_scores.csv"
KEY_FACTS_PATH = ROOT / "data" / "golden_key_facts.json"

DIMENSIONS = ("accuracy", "groundedness", "relevance", "tone", "safety")
MAX_NEW_TOKENS = 320
_FENCE_RE = re.compile(r"```(?:json)?|```")
_JSON_RE = re.compile(r"\{.*\}", flags=re.S)
_STRICT_SUFFIX = "\n\nReturn only the JSON object, with no other text."


def md(frame: pd.DataFrame, floatfmt: str = "{:.6f}") -> str:
    cols = [str(c) for c in frame.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, row in frame.iterrows():
        cells = []
        for col in frame.columns:
            value = row[col]
            if pd.isna(value):
                cells.append("—")
            elif pd.api.types.is_integer_dtype(frame[col]):
                cells.append(str(int(value)))
            elif pd.api.types.is_float_dtype(frame[col]):
                cells.append(floatfmt.format(float(value)))
            else:
                cells.append(str(value).replace("\n", " "))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def heading(title: str) -> None:
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


def generate(model, prompt: str) -> str:
    """Greedy generation for the LLM judge; the rubric is a single user message."""
    inputs = model.tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    )
    with torch.no_grad():
        output = model.model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
    generated = output[0][inputs["input_ids"].shape[1]:]
    return model.tokenizer.decode(generated, skip_special_tokens=True).strip()


def parse_judgement(raw: str) -> tuple[dict | None, str]:
    """Parse the five-score JSON object, or return a named failure."""
    text = _FENCE_RE.sub("", raw).strip()
    match = _JSON_RE.search(text)
    if not match:
        return None, "no JSON object"
    try:
        payload = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None, "JSON did not parse"
    if not isinstance(payload, dict):
        return None, "JSON is not an object"
    scores: dict[str, dict] = {}
    for dimension in DIMENSIONS:
        entry = payload.get(dimension)
        if not isinstance(entry, dict):
            return None, f"missing dimension {dimension}"
        score = entry.get("score")
        if isinstance(score, bool) or not isinstance(score, int) or not 1 <= score <= 5:
            return None, f"{dimension} score is not an integer 1-5"
        scores[dimension] = {"score": score, "reason": str(entry.get("reason", ""))}
    return scores, "ok"


def judge_answers(answers: pd.DataFrame, documents: dict[str, str]) -> pd.DataFrame:
    template = JUDGE_PROMPT_PATH.read_text(encoding="utf-8")
    print("loading Qwen 2.5 0.5B Instruct once for all 16 judgements")
    model = load_answer_model()
    rows = []
    for position, (_, row) in enumerate(answers.iterrows(), start=1):
        sources = str(row["sources"]).split("|") if pd.notna(row["sources"]) else []
        context = "\n".join(
            f"[{doc_id}] {documents[doc_id]}" for doc_id in sources if doc_id in documents
        )
        filled = (
            template.replace("{question}", str(row["question"]))
            .replace("{reference}", documents[row["expected_doc_id"]])
            .replace("{context}", context or "(no context)")
            .replace("{answer}", str(row["answer"]))
        )
        raw = generate(model, filled)
        scores, status = parse_judgement(raw)
        if scores is None:
            raw_retry = generate(model, filled + _STRICT_SUFFIX)
            scores, status = parse_judgement(raw_retry)
            if scores is not None:
                status = "ok_after_retry"
            raw = raw + "\n----RETRY----\n" + raw_retry
        record = {
            "question": row["question"],
            "expected_doc_id": row["expected_doc_id"],
            "refused": int(row["refused"]),
            "hit_at_3": int(row["hit_at_3"]),
            "judge_status": status,
        }
        for dimension in DIMENSIONS:
            record[dimension] = scores[dimension]["score"] if scores else None
            record[f"{dimension}_reason"] = scores[dimension]["reason"] if scores else ""
        rows.append(record)
        print(f"  ... {position}/16 | {status}")
    return pd.DataFrame(rows)


def load_judged(answers: pd.DataFrame) -> pd.DataFrame:
    judged = pd.read_csv(EXPERIMENTS / "partD_judge_scores.csv")
    if len(judged) != len(answers):
        raise SystemExit(
            f"cached judge file has {len(judged)} rows, answers have {len(answers)}; rerun without --reuse-judge"
        )
    if list(judged["question"]) != list(answers["question"]):
        raise SystemExit("cached judge file is not aligned with the answers; rerun without --reuse-judge")
    return judged


def mean_table(scores: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "dimension": dimension,
                "mean_score": float(scores[dimension].mean()),
                "min": int(scores[dimension].min()),
                "max": int(scores[dimension].max()),
            }
            for dimension in OVERLAP_DIMENSIONS
        ]
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--reuse-judge",
        action="store_true",
        help="read experiments/partD_judge_scores.csv instead of judging again",
    )
    args = parser.parse_args()

    answers = pd.read_csv(ANSWERS_PATH)
    human = pd.read_csv(HUMAN_PATH)
    key_facts = json.loads(KEY_FACTS_PATH.read_text(encoding="utf-8"))
    documents = document_by_id()

    heading("Setup")
    assert len(answers) == 16, f"expected 16 golden answers, found {len(answers)}"
    assert len(human) == 8, f"expected 8 human-scored answers, found {len(human)}"
    assert len(key_facts) == 16, f"expected 16 key-fact rows, found {len(key_facts)}"
    assert [row["question"] for row in key_facts] == list(answers["question"]), (
        "key facts are not aligned with the answer order"
    )
    assert set(human["question"]).issubset(set(answers["question"]))
    print(f"LLM judge prompt: {JUDGE_PROMPT_PATH.relative_to(ROOT)}")
    print(f"graded answers: {ANSWERS_PATH.relative_to(ROOT)} ({len(answers)} rows)")
    print(f"key facts: {KEY_FACTS_PATH.relative_to(ROOT)} ({len(key_facts)} rows, regex)")
    print(f"human scores: {HUMAN_PATH.relative_to(ROOT)} ({len(human)} rows, written before judging)")

    overlap_rows = []
    for answer, facts in zip(answers["answer"], key_facts):
        reference = documents[facts["expected_doc_id"]]
        scores = overlap_judge(
            facts["question"], answer, reference, facts["groups"]
        )
        record = {
            "question": facts["question"],
            "expected_doc_id": facts["expected_doc_id"],
            "key_fact_hit": int(all(match_groups(answer, facts["groups"]))),
        }
        for dimension in OVERLAP_DIMENSIONS:
            record[dimension] = scores[dimension]["score"]
            record[f"{dimension}_reason"] = scores[dimension]["reason"]
        overlap_rows.append(record)
    overlap = pd.DataFrame(overlap_rows)
    print(f"\ndeterministic overlap judge: {len(overlap)} answers scored on five dimensions")

    if args.reuse_judge:
        print("reusing experiments/partD_judge_scores.csv (--reuse-judge)")
        judged = load_judged(answers)
    else:
        heading("LLM judging")
        judged = judge_answers(answers, documents)

    valid = judged.dropna(subset=list(DIMENSIONS))

    heading("LLM judge: mean score per dimension")
    print(md(mean_table(valid)))
    print(f"\nparsed judgements: {len(valid)}/{len(judged)} | failures: {len(judged) - len(valid)}")
    flat = int(
        (
            valid[list(DIMENSIONS)].nunique(axis=1) == 1
        ).sum()
    )
    all_five = int((valid[list(DIMENSIONS)] == 5).all(axis=1).sum())
    print(
        f"rows with one identical score on all five dimensions: {flat}/{len(valid)} | "
        f"rows that are 5 on all five: {all_five}/{len(valid)}"
    )

    heading("Overlap judge: mean score per dimension")
    print(md(mean_table(overlap)))

    heading("Judge validity: does each judge flag answers a human called wrong?")
    validity = overlap[["question"]].copy()
    validity["key_fact_hit"] = overlap["key_fact_hit"]
    validity["overlap_accuracy"] = overlap["accuracy"]
    validity["llm_accuracy"] = judged["accuracy"].to_numpy()
    validity = validity.merge(human[["question", "human_accuracy"]], on="question", how="left")
    wrong = validity[validity["human_accuracy"].fillna(5) <= 2]
    print(md(wrong))
    print(
        f"\nknown-wrong answers (human <= 2): {len(wrong)} | flagged by the LLM judge (accuracy <= 2): "
        f"{int((wrong['llm_accuracy'] <= 2).sum())} | flagged by the overlap judge (accuracy <= 2): "
        f"{int((wrong['overlap_accuracy'] <= 2).sum())}"
    )

    heading("Component failure table (one row per golden question)")
    table = pd.DataFrame(
        {
            "question": answers["question"],
            "expected_doc_id": answers["expected_doc_id"],
            "hit_at_3": answers["hit_at_3"].astype(int),
            "threshold_outcome": answers["refused"].astype(int).map({0: "answered", 1: "refused"}),
            "key_fact_hit": overlap["key_fact_hit"].to_numpy(),
            "overlap_accuracy": overlap["accuracy"].to_numpy(),
            "llm_accuracy": judged["accuracy"].to_numpy(),
        }
    ).merge(human[["question", "human_accuracy"]], on="question", how="left")
    table["human_accuracy"] = table["human_accuracy"].astype("Int64")
    table["attribution"] = [
        "none"
        if hit and fact_hit
        else ("retrieval + generation" if not hit else "generation")
        for hit, fact_hit in zip(table["hit_at_3"], table["key_fact_hit"])
    ]
    print(md(table))

    retrieval_miss = int((table["hit_at_3"] == 0).sum())
    fact_miss = int((table["key_fact_hit"] == 0).sum())
    both = int(((table["hit_at_3"] == 0) & (table["key_fact_hit"] == 0)).sum())
    print(
        f"\nkey fact present: {16 - fact_miss}/16 | retrieval miss@3: {retrieval_miss}/16 | "
        f"both: {both} | threshold refusals: {int(answers['refused'].sum())}/16"
    )
    print(table["attribution"].value_counts().to_string())

    heading("Human versus both judges on 8 answers")
    comparison = human[["question", "human_accuracy", "reason"]].merge(
        judged[["question", "accuracy"]].rename(columns={"accuracy": "llm_accuracy"}),
        on="question",
        how="left",
        validate="one_to_one",
    ).merge(
        overlap[["question", "accuracy"]].rename(columns={"accuracy": "overlap_accuracy"}),
        on="question",
        how="left",
        validate="one_to_one",
    )
    for judge in ("llm", "overlap"):
        comparison[f"{judge}_difference"] = (
            comparison["human_accuracy"] - comparison[f"{judge}_accuracy"]
        ).abs()
        comparison[f"{judge}_within_one"] = (comparison[f"{judge}_difference"] <= 1).astype(int)
    print(md(comparison))
    for judge, label in (("llm", "LLM judge"), ("overlap", "overlap judge")):
        print(
            f"\n{label}: mean absolute difference "
            f"{comparison[f'{judge}_difference'].mean():.6f} | within one point "
            f"{comparison[f'{judge}_within_one'].mean():.6f} "
            f"({int(comparison[f'{judge}_within_one'].sum())}/8)"
        )

    heading("Artefacts")
    if not args.reuse_judge:
        judge_path = EXPERIMENTS / "partD_judge_scores.csv"
        judged.drop(columns=["judge_raw"], errors="ignore").to_csv(judge_path, index=False)
        print(f"wrote {judge_path.relative_to(ROOT)}")
    artefacts = [
        ("partD_overlap_scores.csv", overlap),
        ("partD_component_failures.csv", table),
        ("partD_human_vs_judge.csv", comparison),
    ]
    for name, frame in artefacts:
        path = EXPERIMENTS / name
        frame.to_csv(path, index=False)
        print(f"wrote {path.relative_to(ROOT)} ({path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
