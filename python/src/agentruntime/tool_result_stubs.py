"""Trim large tool results the agent has already worked through.

A 60k-character spreadsheet dump or ten full pages of search hits are needed
for the turn or two in which the agent reads them. After that they ride along
in every later model call of the run. This module swaps such a result for a
short reference — what it was, what it covered, and the call that brings it
back.

View-time only: the replacement is made on the list handed to the model
(``agent._invoke_model``). ``state["messages"]`` keeps the full text, so the
checkpoint, the number verifier, the debug bundle and compaction behave exactly
as before.

Prompt-cache cost: rewriting a message in the middle of the history makes the
provider re-read everything after it once. The rule is therefore deterministic
and one-way — a result is trimmed on the first call after the agent has taken
``_MIN_LATER_AI_TURNS`` turns past it, to the same bytes every time — so each
large result costs one cache miss over a short tail, never a second.
"""

from __future__ import annotations

import logging
from typing import Any, Sequence

from langchain_core.messages import AIMessage, BaseMessage, ToolMessage

from agentruntime.citations import CitationFormat

log = logging.getLogger(__name__)

# Ordinary results are far below this; the offenders are 40k-60k characters.
_MIN_CHARS = 12_000
# The agent sees a result in the turn right after it and usually mines it for
# one more (follow-up query, calc). Past that it works from what it extracted.
_MIN_LATER_AI_TURNS = 2
_PREVIEW_CHARS = 400
_MAX_LISTED_HEADERS = 30


def _tool_call_args(messages: Sequence[BaseMessage], tool_call_id: str | None) -> dict[str, Any]:
    for message in messages:
        if isinstance(message, AIMessage):
            for call in message.tool_calls or []:
                if call.get("id") == tool_call_id:
                    return dict(call.get("args") or {})
    return {}


def trimmed_indexes(
    messages: Sequence[BaseMessage], trimmable: frozenset[str], fmt: CitationFormat
) -> list[int]:
    """Indexes of the tool results that are trimmed in the model's view.

    A result that brings back pages an earlier trimmed result held is never
    trimmed: the agent needed them again, and trimming the re-read too sends it
    round the same loop until the turn runs out of steps.
    """
    later_ai_turns = 0
    candidates: list[int] = []
    for index in range(len(messages) - 1, -1, -1):
        message = messages[index]
        if isinstance(message, AIMessage):
            later_ai_turns += 1
        elif (
            isinstance(message, ToolMessage)
            and later_ai_turns >= _MIN_LATER_AI_TURNS
            and message.name in trimmable
            and isinstance(message.content, str)
            and len(message.content) >= _MIN_CHARS
        ):
            candidates.append(index)
    # Oldest first: an earlier result is always eligible before a later one,
    # so each decision is final the first time it is made (cache-safe).
    out: list[int] = []
    trimmed_headers: set[str] = set()
    for index in reversed(candidates):
        headers = set(fmt.header_with_content.findall(messages[index].content))
        if headers & trimmed_headers:
            continue
        out.append(index)
        trimmed_headers |= headers
    return out


def headers_in(content: str, fmt: CitationFormat) -> list[str]:
    """Document/page headers of a search / page result, in order."""
    seen: dict[str, None] = {}
    for header in fmt.header.findall(content):
        seen.setdefault(header, None)
    return list(seen)


def _reference(message: ToolMessage, args: dict[str, Any], fmt: CitationFormat) -> str:
    content = message.content
    call = f"{message.name}({', '.join(f'{k}={v!r}' for k, v in args.items())})"
    lines = [
        f"[{message.name} result trimmed to save context: {len(content):,} characters, shown in full "
        "earlier in this run and already used. Work from what you took from it.]"
    ]
    headers = headers_in(content, fmt)
    if headers:
        listed = ", ".join(headers[:_MAX_LISTED_HEADERS])
        more = (
            f" and {len(headers) - _MAX_LISTED_HEADERS} more"
            if len(headers) > _MAX_LISTED_HEADERS
            else ""
        )
        lines.append(f"It covered: {listed}{more}.")
    lines.append(f"It began: {' '.join(content[:_PREVIEW_CHARS].split())}…")
    lines.append(f"If you need the exact content again, repeat the call: {call}")
    return "\n".join(lines)


def trim_consumed_tool_results(
    messages: Sequence[BaseMessage], trimmable: frozenset[str], fmt: CitationFormat
) -> list[BaseMessage]:
    """``messages`` with consumed large tool results replaced by references."""
    indexes = trimmed_indexes(messages, trimmable, fmt)
    if not indexes:
        return list(messages)
    out = list(messages)
    saved = 0
    for index in indexes:
        original = out[index]
        reference = _reference(original, _tool_call_args(messages, original.tool_call_id), fmt)
        saved += len(original.content) - len(reference)
        # Same id / tool_call_id / name: the pairing with its AIMessage and
        # the provider's tool-call bookkeeping depend on them.
        out[index] = original.model_copy(update={"content": reference})
    log.info(
        "trimmed %d consumed tool result(s) from the model view, ~%d characters",
        len(indexes),
        saved,
    )
    return out


def trimmed_page_headers(
    messages: Sequence[BaseMessage], trimmable: frozenset[str], fmt: CitationFormat
) -> set[str]:
    """Page headers the model can no longer see anywhere in its view.

    ``case_search`` / ``read_pages_content`` answer a repeat request for a page
    with "already retrieved, it is above". Once the message holding that page
    is trimmed this is no longer true, so these headers have to be forgotten
    for the repeat call to return the text again.
    """
    trimmed = set(trimmed_indexes(messages, trimmable, fmt))
    gone: set[str] = set()
    visible: set[str] = set()
    for index, message in enumerate(messages):
        if isinstance(message, ToolMessage) and isinstance(message.content, str):
            if index in trimmed:
                gone.update(headers_in(message.content, fmt))
            else:
                visible.update(fmt.header_with_content.findall(message.content))
    return gone - visible


def labels_only_in_trimmed(
    messages: Sequence[BaseMessage],
    trimmable: frozenset[str],
    fmt: CitationFormat,
    labels: set[str],
) -> set[str]:
    """Of ``labels``, those that appear in trimmed results and in no visible one.

    Covers retrieved-context entries that are not page headers (e.g. document
    summaries), so their "already retrieved" pointer is dropped with the text.
    """
    trimmed = set(trimmed_indexes(messages, trimmable, fmt))
    if not trimmed or not labels:
        return set()
    gone, visible = [], []
    for index, message in enumerate(messages):
        if isinstance(message, ToolMessage) and isinstance(message.content, str):
            (gone if index in trimmed else visible).append(message.content)
    return labels_gone(labels, gone, visible)


def labels_gone(labels: set[str], gone: Sequence[str], visible: Sequence[str]) -> set[str]:
    gone_text, visible_text = "\n".join(gone), "\n".join(visible)
    return {label for label in labels if label in gone_text and label not in visible_text}
