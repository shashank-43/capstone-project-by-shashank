"""Prompt-engineered support-ticket triage (Part D, unit 1).

The brief fixes the callable shape as ``prompt(model, template, text)``, so the
tokenizer travels with the loaded weights in :class:`PromptModel` instead of
becoming a fourth positional argument. Generation is deterministic: greedy
decoding (``do_sample=False``) — the brief notes that ``temperature=0`` with
sampling enabled raises an error in transformers 5.x, so sampling is switched
off explicitly rather than temperature set to zero.

transformers 5.x trap handled here: ``apply_chat_template(..., return_dict=True)``
returns a ``BatchEncoding`` whose keys are the keyword arguments
``generate`` expects. Pass it straight through; do not index it back into a
plain tensor list first.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
MAX_NEW_TOKENS = 24

LABELS = [
    "delivery_delay",
    "refund",
    "wrong_item",
    "payment_failure",
    "food_quality",
    "account",
]
_LABEL_SET = set(LABELS)

_ROOT = Path(__file__).resolve().parent.parent
PROMPT_DIR = _ROOT / "prompts"
ZERO_SHOT_PATH = PROMPT_DIR / "triage_zero_shot.txt"
FEW_SHOT_PATH = PROMPT_DIR / "triage_few_shot.txt"


@dataclass
class PromptModel:
    """Tokenizer + causal LM pair, so ``prompt`` keeps its three-argument shape."""

    name: str
    tokenizer: AutoTokenizer
    model: AutoModelForCausalLM


def load_prompt_model(name: str = MODEL_NAME, dtype: torch.dtype = torch.float32) -> PromptModel:
    """Load the local instruct model on CPU (~1 GB download on first use)."""
    tokenizer = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype)
    model.eval()
    return PromptModel(name=name, tokenizer=tokenizer, model=model)


def load_template(path: str | Path) -> str:
    """The committed prompt file is the system message verbatim."""
    return Path(path).read_text(encoding="utf-8").strip()


def prompt(model: PromptModel, template: str, text: str) -> str:
    """Return the model's raw answer for one ticket under one prompt template."""
    messages = [
        {"role": "system", "content": template},
        {"role": "user", "content": f"Ticket: {text}"},
    ]
    inputs = model.tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    )
    with torch.no_grad():
        output = model.model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
    generated = output[0][inputs["input_ids"].shape[1]:]
    return model.tokenizer.decode(generated, skip_special_tokens=True).strip()


_FENCE_RE = re.compile(r"```(?:json)?|```")
_JSON_RE = re.compile(r"\{.*?\}", flags=re.S)


def parse_label(raw: str) -> tuple[str | None, str]:
    """Parse one raw answer into a label or a named failure.

    Returns ``(label, "ok")`` on success and ``(None, reason)`` otherwise. A
    failure is an *error*, never quietly mapped to a default class.
    """
    text = _FENCE_RE.sub("", raw).strip()
    match = _JSON_RE.search(text)
    if not match:
        return None, "no JSON object in output"
    try:
        payload = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None, "JSON object did not parse"
    if not isinstance(payload, dict) or "category" not in payload:
        return None, "JSON has no 'category' key"
    label = str(payload["category"]).strip()
    if label not in _LABEL_SET:
        return None, f"label '{label}' is not one of the six"
    return label, "ok"
