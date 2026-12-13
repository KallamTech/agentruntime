"""Post-answer number verification.

Scans a model-generated final answer for numeric tokens that don't
appear in any tool output in the history (all turns, not only this one). The typical
failure it catches: the model reads the correct value from a
spreadsheet or table tool but types a wrong digit into prose (``,52`` for ``,53``, ``2.535.826`` for
``2.535.626``). The check is diagnostic — it logs a WARNING and
emits an SSE ``custom`` event so ops / the frontend can flag the
message; it does not re-prompt.
"""

from __future__ import annotations

import logging
import re
from typing import List

from langchain_core.messages import AIMessage, BaseMessage, ToolMessage

log = logging.getLogger(__name__)

# Look for anything that reads as a money / quantity / percent value:
# at least four digits total (so we skip years, item counts, page
# numbers) or a decimal separator. Accept both European (comma) and
# US (dot) decimals, and either kind as a thousands separator. The
# captured token includes any trailing ``%``.
_NUMBER_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9])"
    r"[+-]?"
    r"(?:\d{1,3}(?:[.,\s]\d{3})+(?:[.,]\d+)?"
    r"|\d+[.,]\d+"
    r"|\d{4,})"
    r"%?"
    r"(?![A-Za-z0-9])"
)

# Normalise a token to a comparable key: strip sign / percent /
# thousands separators, canonicalise the decimal separator to ``.``.
# Two forms that mean the same money value collide on the same key
# after this (e.g. ``2.535.826,53`` and ``2535826.53``).
_STRIP_SEPS_RE = re.compile(r"[\s]")


def _canonical_number(token: str) -> str:
    t = _STRIP_SEPS_RE.sub("", token)
    t = t.rstrip("%")
    sign = ""
    if t.startswith(("+", "-")):
        sign, t = t[0], t[1:]
    # Detect decimal separator. If both , and . appear, the rightmost
    # is the decimal, the other is thousands. If only one, decide by
    # digit-group shape: three trailing digits → thousands sep,
    # anything else → decimal.
    has_comma = "," in t
    has_dot = "." in t
    if has_comma and has_dot:
        if t.rfind(",") > t.rfind("."):
            t = t.replace(".", "").replace(",", ".")
        else:
            t = t.replace(",", "")
    elif has_comma:
        after = t.rsplit(",", 1)[-1]
        if len(after) == 3 and t.count(",") >= 1 and t.replace(",", "").isdigit():
            t = t.replace(",", "")
        else:
            t = t.replace(",", ".")
    elif has_dot:
        after = t.rsplit(".", 1)[-1]
        if len(after) == 3 and t.count(".") >= 1 and t.replace(".", "").isdigit():
            t = t.replace(".", "")
    # Trim trailing zeros after a decimal so ``12,50`` and ``12,5``
    # collide.
    if "." in t:
        t = t.rstrip("0").rstrip(".")
    return f"{sign}{t}" if t else ""


def _extract_number_tokens(text: str) -> List[str]:
    if not text:
        return []
    return [m.group(0) for m in _NUMBER_TOKEN_RE.finditer(text)]


def _collect_tool_output_text(messages: List[BaseMessage]) -> str:
    parts: List[str] = []
    for msg in messages:
        if isinstance(msg, ToolMessage):
            content = msg.content
            if isinstance(content, str):
                parts.append(content)
            elif isinstance(content, list):
                for block in content:
                    if isinstance(block, dict) and block.get("type") == "text":
                        parts.append(str(block.get("text") or ""))
    return "\n".join(parts)


def verify_answer_numbers(
    answer_text: str,
    messages: List[BaseMessage],
) -> List[dict]:
    """Return every number token in ``answer_text`` whose canonical
    form doesn't appear in the accumulated tool-output text.

    Each entry is ``{"token": str, "canonical": str}`` — the raw
    substring as it appears in the answer plus the normalised key
    used for the match. Empty list means every prose number is
    grounded in at least one tool result.
    """
    if not answer_text:
        return []
    haystack = _collect_tool_output_text(messages)
    if not haystack:
        return []
    haystack_keys = {_canonical_number(t) for t in _extract_number_tokens(haystack)}
    haystack_keys.discard("")
    seen: set[str] = set()
    unverified: List[dict] = []
    for token in _extract_number_tokens(answer_text):
        key = _canonical_number(token)
        if not key or key in seen:
            continue
        seen.add(key)
        if key in haystack_keys:
            continue
        # Skip small integers — they're almost always narrative
        # (list indices, section numbers). The token regex already
        # requires >=4 digits OR a decimal, but pure 4-digit years
        # (1990, 2024) slip through and are usually fine.
        if key.isdigit() and 1900 <= int(key) <= 2099 and len(key) == 4:
            continue
        unverified.append({"token": token, "canonical": key})
    return unverified


def verify_response(
    response: AIMessage,
    messages: List[BaseMessage],
) -> List[dict]:
    """Convenience: only run verification on a no-tool-call final
    answer (a mid-turn AIMessage with tool_calls doesn't have prose
    the user will see). Returns unverified tokens; empty if none or
    if the response isn't a final answer."""
    if getattr(response, "tool_calls", None):
        return []
    content = getattr(response, "content", "") or ""
    if isinstance(content, list):
        content = "".join(
            str(block.get("text") or "")
            for block in content
            if isinstance(block, dict) and block.get("type") == "text"
        )
    if not isinstance(content, str):
        return []
    return verify_answer_numbers(content, messages)
