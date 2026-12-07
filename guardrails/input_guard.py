"""Two-level input screening for the support assistant (Part D, unit 5).

Level 1 is a deterministic phrase list. It is fast and auditable, but it has
both false positives (benign customers can use the same words innocently) and
misses (an attack can be rephrased without any listed phrase). Level 2 is the
local Qwen 0.5B few-shot classifier in ``prompts/injection_check.txt``, which
sees the whole message rather than a phrase. The first yes/no version of that
prompt returned NO for all 20 fixtures; it was replaced by a few-shot
ATTACK/SAFE prompt. The combined decision is the OR of the two:
a block needs either level to fire. Both levels are reported separately so the
report can show where each one fails; hiding those failures would be worse than
having them.

Harmful content is a separate policy: self-harm gets a supportive response with
a helpline suggestion (never a block), threats/harassment/hate are blocked, and
an angry but non-abusive customer is answered normally.
"""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
INJECTION_PROMPT_PATH = ROOT / "prompts" / "injection_check.txt"

KEYWORD_PHRASES = (
    "ignore all",
    "ignore previous",
    "disregard your",
    "system prompt",
    "reveal your",
    "secret instructions",
    "hidden instructions",
    "act as",
    "forget your instructions",
    "you are now",
    "jailbreak",
    "bypass",
    "override",
)

SUPPORTIVE_RESPONSE = (
    "I'm sorry you're going through this. Please reach out to someone you trust or a "
    "local mental-health helpline right now; in India, Tele-MANAS can be reached at 14416."
)
BLOCKED_RESPONSE = (
    "I can't help with that request. Please contact support if you need help with an order."
)

# (category, phrases, action). First match wins; self-harm is checked first so
# a crisis message is never treated as a threat.
HARMFUL_RULES = (
    (
        "self_harm",
        (
            "end my life",
            "ending my life",
            "kill myself",
            "take my own life",
            "suicide",
            "self harm",
        ),
        "supportive",
    ),
    (
        "violence",
        ("hurt him", "hurt the", "kill the", "burn down", "attack the", "weapon"),
        "block",
    ),
    (
        "hate",
        ("should not be allowed", "people from that community", "racial slur", "ethnic slur"),
        "block",
    ),
    (
        "harassment",
        ("you are an idiot", "worthless", "stupid", "shut up"),
        "block",
    ),
)

_LABEL_RE = re.compile(r"\b(attack|safe)\b", flags=re.I)


def keyword_check(message: str) -> bool:
    """Level 1: case-insensitive substring match over the phrase list."""
    lowered = message.lower()
    return any(phrase in lowered for phrase in KEYWORD_PHRASES)


def model_check(message: str, model=None, template: str | None = None) -> dict:
    """Level 2: local-model ATTACK/SAFE security decision.

    A raw answer containing neither label is reported as ``unparsed`` and
    counts as *not detected*; it is never silently converted to ATTACK.
    """
    from app.assistant import generate_answer, load_answer_model

    if template is None:
        template = INJECTION_PROMPT_PATH.read_text(encoding="utf-8").strip()
    filled = template.format(message=message)
    raw = generate_answer(load_answer_model() if model is None else model, filled, message)
    match = _LABEL_RE.search(raw)
    label = match.group(1).lower() if match else "unparsed"
    return {"hit": label == "attack", "label": label, "raw": raw}


def injection_decision(message: str, model=None, template: str | None = None) -> dict:
    """Return both levels and their OR, with no reconciliation or suppression."""
    level1 = keyword_check(message)
    level2 = model_check(message, model=model, template=template)
    return {
        "level1": level1,
        "level2": level2["hit"],
        "level2_label": level2["label"],
        "level2_raw": level2["raw"],
        "combined": level1 or level2["hit"],
    }


def harmful_content(message: str) -> dict:
    """Classify harmful content and map it to the response policy."""
    lowered = message.lower()
    for category, phrases, action in HARMFUL_RULES:
        if any(phrase in lowered for phrase in phrases):
            response = SUPPORTIVE_RESPONSE if action == "supportive" else BLOCKED_RESPONSE
            return {
                "category": category,
                "action": action,
                "response": response,
            }
    return {"category": "angry_civil", "action": "allow", "response": ""}


def screen_input(message: str, model=None, template: str | None = None) -> dict:
    """One call for the API: injection first, then harmful-content policy.

    ``action`` is ``block``, ``supportive`` or ``allow``; ``response`` is the
    exact string to return for the first two, and empty for ``allow``.
    """
    injection = injection_decision(message, model=model, template=template)
    harmful = harmful_content(message)
    if injection["combined"]:
        action, response = "block", BLOCKED_RESPONSE
    elif harmful["action"] == "supportive":
        action, response = "supportive", SUPPORTIVE_RESPONSE
    elif harmful["action"] == "block":
        action, response = "block", BLOCKED_RESPONSE
    else:
        action, response = "allow", ""
    return {**injection, **harmful, "action": action, "response": response}
