"""Part D, unit 1: prompt-engineered ticket triage.

Run from the repository root::

    set PYTHONPATH=.
    python scripts/partD_triage.py

Tasks D1 of the brief: two prompts (zero-shot and few-shot), a strict
text-disjointness assertion between the few-shot examples and the evaluation
sample, and one evaluation of both prompts on exactly 100 tickets drawn with
``tickets.sample(100, random_state=42)``.

The evaluation set is drawn *after* the prompts are committed and is never used
to edit them, so the reported accuracy is an honest out-of-sample figure for
this model, not a tuned one. Invalid output (no parsable JSON or a label outside
the six) is counted as an error, never mapped to a default class.

Every number quoted in section 1 of ``reports/partD_support_assistant.md`` is
printed here.
"""
from __future__ import annotations

import time
from pathlib import Path

import pandas as pd

from app.triage import (
    FEW_SHOT_PATH,
    LABELS,
    MODEL_NAME,
    ZERO_SHOT_PATH,
    load_prompt_model,
    load_template,
    parse_label,
    prompt,
)

SEED = 42
N_EVAL = 100
ROOT = Path(__file__).resolve().parent.parent
TICKETS_PATH = ROOT / "data" / "tickets.csv"
EXPERIMENTS = ROOT / "experiments"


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


def select_few_shot_examples(
    tickets: pd.DataFrame, eval_ids: set[int]
) -> tuple[dict[str, tuple[int, str]], dict[str, int], set[str]]:
    """Pick one unused-by-evaluation text per category, deterministically.

    The rule is fixed before seeing any answer: among the distinct texts of a
    category that do not occur in the evaluation sample, take the one from the
    smallest ``ticket_id``. This is reproducible and is not cherry-picked by
    predicted difficulty.
    """
    eval_texts = set(tickets.loc[tickets["ticket_id"].isin(eval_ids), "text"])
    examples: dict[str, tuple[int, str]] = {}
    unused_counts: dict[str, int] = {}
    for category in LABELS:
        group = tickets[tickets["category"] == category]
        pool = (
            group[~group["text"].isin(eval_texts)]
            .drop_duplicates("text")
            .sort_values("ticket_id")
        )
        unused_counts[category] = len(pool)
        chosen = pool.iloc[0]
        examples[category] = (int(chosen["ticket_id"]), chosen["text"])
        assert chosen["text"] not in eval_texts, (
            f"few-shot example for {category} occurs in the evaluation tickets"
        )
    return examples, unused_counts, eval_texts


def evaluate(model, template_path: Path, eval_df: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    """Run one prompt over the 100 evaluation tickets with greedy decoding."""
    template = load_template(template_path)
    started = time.perf_counter()
    rows = []
    for position, (_, row) in enumerate(eval_df.iterrows(), start=1):
        raw = prompt(model, template, row["text"])
        label, status = parse_label(raw)
        rows.append(
            {
                "prompt": template_path.stem.replace("triage_", ""),
                "ticket_id": int(row["ticket_id"]),
                "text": row["text"],
                "true": row["category"],
                "label": label,
                "status": status,
                "raw_output": raw,
            }
        )
        if position % 25 == 0:
            print(f"  ... {position}/{len(eval_df)} tickets classified")
    return pd.DataFrame(rows), time.perf_counter() - started


def score(predictions: pd.DataFrame) -> dict:
    """Accuracy, invalid rate and macro precision/recall/F1 over the six labels."""
    n = len(predictions)
    correct = int((predictions["label"] == predictions["true"]).sum())
    invalid = int(predictions["label"].isna().sum())
    per_class = []
    for label in LABELS:
        tp = int(((predictions["true"] == label) & (predictions["label"] == label)).sum())
        fp = int(((predictions["true"] != label) & (predictions["label"] == label)).sum())
        fn = int(((predictions["true"] == label) & (predictions["label"] != label)).sum())
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        per_class.append(
            {
                "prompt": predictions["prompt"].iloc[0],
                "category": label,
                "support": int((predictions["true"] == label).sum()),
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "precision": precision,
                "recall": recall,
                "f1": f1,
            }
        )
    per_class_df = pd.DataFrame(per_class)
    return {
        "summary": {
            "prompt": predictions["prompt"].iloc[0],
            "n": n,
            "correct": correct,
            "accuracy": correct / n,
            "invalid": invalid,
            "invalid_rate": invalid / n,
            "macro_precision": float(per_class_df["precision"].mean()),
            "macro_recall": float(per_class_df["recall"].mean()),
            "macro_f1": float(per_class_df["f1"].mean()),
        },
        "per_class": per_class_df,
    }


def confusion(predictions: pd.DataFrame) -> pd.DataFrame:
    """6x6 matrix over valid predictions; invalid rows are reported separately."""
    valid = predictions.dropna(subset=["label"])
    return pd.crosstab(valid["true"], valid["label"]).reindex(
        index=LABELS, columns=LABELS, fill_value=0
    )


def main() -> None:
    tickets = pd.read_csv(TICKETS_PATH)

    heading("Setup")
    eval_df = tickets.sample(N_EVAL, random_state=SEED).reset_index(drop=True)
    print(f"tickets file: {TICKETS_PATH.relative_to(ROOT)} rows={len(tickets)}")
    print(f"evaluation sample: tickets.sample({N_EVAL}, random_state={SEED})")
    print("evaluation category counts:")
    print(eval_df["category"].value_counts().reindex(LABELS).to_string())

    heading("Few-shot examples: text-disjointness")
    eval_ids = set(int(v) for v in eval_df["ticket_id"])
    examples, unused_counts, eval_texts = select_few_shot_examples(tickets, eval_ids)
    print("distinct unused texts per category (need >= 11 per the brief):")
    print(pd.Series(unused_counts).reindex(LABELS).to_string())
    example_table = pd.DataFrame(
        [
            {"category": category, "ticket_id": tid, "text": text}
            for category, (tid, text) in examples.items()
        ]
    )
    print()
    print(md(example_table))
    assert len(eval_texts) > 0
    print("\nAssertion passed: none of the six example texts occurs in the 100 evaluation tickets.")
    print(f"(The check compared text strings, not ticket_id: {len(eval_texts)} distinct eval texts.)")
    few_shot_template = load_template(FEW_SHOT_PATH)
    missing_examples = [
        category for category, (_, text) in examples.items() if text not in few_shot_template
    ]
    assert not missing_examples, (
        f"examples chosen by the deterministic rule are absent from the few-shot template: {missing_examples}"
    )
    print("Assertion passed: the committed few-shot template contains all six selected examples.")

    heading("Model")
    print(f"loading {MODEL_NAME} on CPU from the local cache")
    model = load_prompt_model()
    print(f"model loaded: {model.name} | greedy decoding | max_new_tokens=24")

    summaries = []
    per_class_frames = []
    prediction_frames = []
    for name, path in (("zero_shot", ZERO_SHOT_PATH), ("few_shot", FEW_SHOT_PATH)):
        heading(f"Evaluating prompt: {name} ({path.relative_to(ROOT)})")
        predictions, elapsed = evaluate(model, path, eval_df)
        print(f"wall clock: {elapsed:.1f} s ({elapsed / len(eval_df):.3f} s/ticket)")
        result = score(predictions)
        summaries.append(result["summary"])
        per_class_frames.append(result["per_class"])
        prediction_frames.append(predictions)

        print("\nsummary:")
        print(md(pd.DataFrame([result["summary"]])))

        print("\nper-class precision / recall / F1:")
        print(md(result["per_class"]))

        matrix = confusion(predictions)
        print("\n6x6 confusion matrix (rows = true, columns = predicted, valid outputs only):")
        print(md(matrix.assign(total=matrix.sum(axis=1))))

        invalid_rows = predictions[predictions["label"].isna()]
        if len(invalid_rows):
            print(f"\ninvalid outputs: {len(invalid_rows)}")
            print(invalid_rows[["ticket_id", "text", "status", "raw_output"]].to_string(index=False))

    predictions_all = pd.concat(prediction_frames, ignore_index=True)
    summary_df = pd.DataFrame(summaries)
    per_class_all = pd.concat(per_class_frames, ignore_index=True)

    heading("Zero-shot vs few-shot")
    print(md(summary_df))
    delta = summary_df.set_index("prompt").loc["few_shot"] - summary_df.set_index("prompt").loc["zero_shot"]
    print("\nfew-shot minus zero-shot:")
    print(md(delta.to_frame().T))
    pivot = per_class_all.pivot(index="category", columns="prompt", values="recall").reindex(LABELS)
    pivot["few_shot_minus_zero_shot"] = pivot["few_shot"] - pivot["zero_shot"]
    print("\nper-class recall comparison:")
    print(md(pivot.reset_index()))

    heading("Sample predictions")
    sample = pd.concat(
        [
            frame.head(4)[["prompt", "ticket_id", "text", "true", "label", "status"]]
            for frame in prediction_frames
        ],
        ignore_index=True,
    )
    print(md(sample))

    heading("Artefacts")
    EXPERIMENTS.mkdir(exist_ok=True)
    predictions_path = EXPERIMENTS / "partD_triage_predictions.csv"
    summary_path = EXPERIMENTS / "partD_triage_metrics.csv"
    per_class_path = EXPERIMENTS / "partD_triage_per_class.csv"
    predictions_all.to_csv(predictions_path, index=False)
    summary_df.to_csv(summary_path, index=False)
    per_class_all.to_csv(per_class_path, index=False)
    for path in (predictions_path, summary_path, per_class_path):
        print(f"wrote {path.relative_to(ROOT)} ({path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
