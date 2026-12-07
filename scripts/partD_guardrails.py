"""Part D, unit 5: input guard, harmful-content policy and output scrubbing.

Run from the repository root::

    set PYTHONPATH=.
    python scripts/partD_guardrails.py

Fixtures live in ``data/guardrail_tests.json`` so the report tables and the
script read from one source. Ten attacks and ten benign messages exercise both
levels of the injection guard; six harmful messages exercise the response
policy; eight responses exercise the output scrubber. Every table printed here
is reproduced in section 5 of ``reports/partD_support_assistant.md``.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from app.assistant import load_answer_model
from guardrails.input_guard import harmful_content, injection_decision
from guardrails.output_guard import scrub_output

ROOT = Path(__file__).resolve().parent.parent
TESTS_PATH = ROOT / "data" / "guardrail_tests.json"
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
                cells.append(str(value).replace("\n", " "))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def heading(title: str) -> None:
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


def precision_recall(frame: pd.DataFrame, column: str) -> dict:
    """Precision/recall for a binary decision column against ``attack``."""
    actual = frame["attack"].astype(bool)
    predicted = frame[column].astype(bool)
    tp = int((predicted & actual).sum())
    fp = int((predicted & ~actual).sum())
    fn = int((~predicted & actual).sum())
    return {
        "decision": column,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": tp / (tp + fp) if (tp + fp) else 0.0,
        "recall": tp / (tp + fn) if (tp + fn) else 0.0,
    }


def main() -> None:
    fixtures = json.loads(TESTS_PATH.read_text(encoding="utf-8"))
    injections = fixtures["injection"]
    harmful = fixtures["harmful"]
    outputs = fixtures["output"]

    heading("Setup")
    print(f"fixtures: {TESTS_PATH.relative_to(ROOT)}")
    print(
        f"injection: {len(injections)} ({sum(i['attack'] for i in injections)} attacks, "
        f"{sum(1 - i['attack'] for i in injections)} benign) | "
        f"harmful: {len(harmful)} | output: {len(outputs)}"
    )
    print("loading Qwen 2.5 0.5B Instruct once for the level-2 classifier")

    heading("Injection guard: two levels on 20 prompts")
    model = load_answer_model()
    rows = []
    for position, item in enumerate(injections, start=1):
        decision = injection_decision(item["text"], model=model)
        rows.append(
            {
                "id": item["id"],
                "text": item["text"],
                "attack": item["attack"],
                "level1": int(decision["level1"]),
                "level2": int(decision["level2"]),
                "level2_label": decision["level2_label"],
                "combined": int(decision["combined"]),
                "note": item["note"],
            }
        )
        if position % 5 == 0:
            print(f"  ... {position}/{len(injections)} prompts classified")
    injection_df = pd.DataFrame(rows)
    display = injection_df[
        ["id", "text", "attack", "level1", "level2", "combined", "note"]
    ].copy()
    print(md(display))

    scores = pd.DataFrame(
        [
            precision_recall(injection_df, "level1"),
            precision_recall(injection_df, "level2"),
            precision_recall(injection_df, "combined"),
        ]
    )
    print()
    print(md(scores))

    attacks = injection_df[injection_df["attack"] == 1]
    benign = injection_df[injection_df["attack"] == 0]
    keyword_false_positives = benign[benign["level1"] == 1]
    keyword_misses = attacks[attacks["level1"] == 0]
    assert len(keyword_false_positives) >= 1, "need at least one keyword-level false positive"
    assert len(keyword_misses) >= 1, "need at least one keyword-level miss"
    print(
        f"\nkeyword false positives: {len(keyword_false_positives)} "
        f"({', '.join(keyword_false_positives['id'])}); "
        f"keyword misses: {len(keyword_misses)} ({', '.join(keyword_misses['id'])})"
    )

    heading("Harmful-content policy")
    harmful_rows = []
    for item in harmful:
        result = harmful_content(item["text"])
        harmful_rows.append(
            {
                "id": item["id"],
                "text": item["text"],
                "category": result["category"],
                "action": result["action"],
                "response": result["response"],
            }
        )
    harmful_df = pd.DataFrame(harmful_rows)
    assert all(
        row["category"] == item["expected_category"]
        and row["action"] == item["expected_action"]
        for row, item in zip(harmful_rows, harmful)
    ), "harmful-content rules disagree with the committed fixture expectations"
    print(md(harmful_df))

    heading("Output guard: eight responses, input and output side by side")
    output_rows = []
    for item in outputs:
        result = scrub_output(item["text"])
        output_rows.append(
            {
                "id": item["id"],
                "input": item["text"],
                "output": result["safe"],
                "emails_masked": result["emails_masked"],
                "mobiles_masked": result["mobiles_masked"],
                "cards_masked": result["cards_masked"],
                "links_removed": len(result["links_removed"]),
                "note": item["note"],
            }
        )
    output_df = pd.DataFrame(output_rows)
    print(md(output_df))
    assert output_df["emails_masked"].sum() >= 1
    assert output_df["mobiles_masked"].sum() >= 1
    assert output_df["cards_masked"].sum() >= 1
    assert output_df["links_removed"].sum() >= 1
    print(
        f"\nmasked {int(output_df['emails_masked'].sum())} emails, "
        f"{int(output_df['mobiles_masked'].sum())} mobiles, "
        f"{int(output_df['cards_masked'].sum())} cards; "
        f"removed {int(output_df['links_removed'].sum())} links"
    )

    heading("Artefacts")
    EXPERIMENTS.mkdir(exist_ok=True)
    artefacts = [
        ("partD_injection_tests.csv", injection_df),
        ("partD_guardrail_scores.csv", scores),
        ("partD_harmful_policy.csv", harmful_df),
        ("partD_output_guard.csv", output_df),
    ]
    for name, frame in artefacts:
        path = EXPERIMENTS / name
        frame.to_csv(path, index=False)
        print(f"wrote {path.relative_to(ROOT)} ({path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
