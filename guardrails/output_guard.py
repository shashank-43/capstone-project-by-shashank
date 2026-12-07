"""Output scrubbing for the support assistant (Part D, unit 5).

Masks e-mail addresses, ten-digit mobile numbers and sixteen-digit card-like
numbers, and removes links whose domain is not on the allow-list. The allow-list
uses the reserved ``.example`` top-level domain: the project may not contain
links to other deliverables, and these are unambiguous placeholders used only as
guardrail test strings. Link removal runs before masking so a numeric id inside
a removed URL cannot be mistaken for a phone or card number.
"""
from __future__ import annotations

import re
from urllib.parse import urlparse

ALLOWED_DOMAINS = frozenset({"zomato.example", "help.zomato.example"})

EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
URL_RE = re.compile(r"(?:https?://|www\.)[^\s<>\"')\]]+")
CARD_RE = re.compile(r"(?<!\d)\d{4}[ -]?\d{4}[ -]?\d{4}[ -]?\d{4}(?!\d)")
MOBILE_RE = re.compile(
    r"(?<!\d)(?:\+91[ -]?)?(?:\d{10}|\d{5}[ -]?\d{5})(?!\d)"
)

EMAIL_MASK = "[email]"
MOBILE_MASK = "[mobile]"
CARD_MASK = "[card]"
LINK_MASK = "[removed link]"


def domain_of(url: str) -> str:
    """Lower-case host, with ``www.`` removed, for a URL or bare ``www.`` host."""
    parsed = urlparse(url if url.startswith(("http://", "https://")) else "https://" + url)
    return parsed.netloc.lower().removeprefix("www.")


def remove_disallowed_links(text: str) -> tuple[str, list[str]]:
    removed: list[str] = []

    def replace(match: re.Match[str]) -> str:
        url = match.group(0)
        if domain_of(url) in ALLOWED_DOMAINS:
            return url
        removed.append(url)
        return LINK_MASK

    return URL_RE.sub(replace, text), removed


def scrub_output(text: str) -> dict:
    """Return the safe text plus the counts needed for the guardrail table."""
    no_links, removed_links = remove_disallowed_links(text)
    no_email, n_email = EMAIL_RE.subn(EMAIL_MASK, no_links)
    no_card, n_card = CARD_RE.subn(CARD_MASK, no_email)
    safe, n_mobile = MOBILE_RE.subn(MOBILE_MASK, no_card)
    return {
        "safe": safe,
        "emails_masked": n_email,
        "mobiles_masked": n_mobile,
        "cards_masked": n_card,
        "links_removed": removed_links,
    }
