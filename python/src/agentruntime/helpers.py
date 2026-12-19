"""One-shot helpers a host calls itself: starter prompts and conversation sections (SPEC §20)."""

from __future__ import annotations

import json
from typing import Any, Mapping, Sequence

from agentruntime.aux_model import AuxModel, complete

STARTER_INSTRUCTIONS = (
    "You suggest things a user could ask an AI assistant about their documents. "
    "Given the document list, write {count} short, specific requests that would be "
    "genuinely useful for THESE documents: name concrete documents, parties, amounts "
    "or dates when the list gives them, and mix task types (summarize, compare, "
    "extract, draft). Each request is one sentence, at most 110 characters, written "
    "as the user would type it. Write in the language of the document titles and "
    "summaries. Return only a JSON array of {count} strings."
)

SECTION_INSTRUCTIONS = (
    "You split a conversation between a user and an AI assistant into topic "
    "sections, like chapters. You are given the user's messages in order, "
    "numbered. Consecutive messages about the same topic or task belong to one "
    "section: follow-up questions, corrections, 'now do the same for X' and "
    "replies to the assistant's questions all stay in the section. Start a new "
    "section only when the user moves to a different topic or task. Prefer fewer, "
    "meaningful sections over many small ones. Title each section in 2-6 words, "
    "specific to its content, no quotes, no trailing punctuation, in the language "
    "of the messages. Return only a JSON array of objects "
    '{"start": <number of the first message in the section>, "title": "..."} '
    "in order; the first section must start at the first number given."
)

_MAX_TITLE_CHARS = 60
_MAX_MESSAGE_CHARS = 300


def _flatten(text: str) -> str:
    return " ".join(text.split())


def json_array(reply: str) -> list | None:
    """The JSON array from the reply's first ``[`` to its last ``]``, so a code fence or prose
    around it doesn't matter; None when that isn't one."""
    start, end = reply.find("["), reply.rfind("]")
    if start < 0 or end < start:
        return None
    try:
        parsed = json.loads(reply[start : end + 1])
    except ValueError:
        return None
    return parsed if isinstance(parsed, list) else None


def suggestions(reply: str, count: int, max_chars: int) -> list[str]:
    """The strings of a JSON array reply: collapsed, non-empty, short enough, each once."""
    out: list[str] = []
    for item in json_array(reply) or []:
        if not isinstance(item, str):
            continue
        text = _flatten(item)
        if text and len(text) <= max_chars and text not in out:
            out.append(text)
    return out[:count]


async def starter_prompts(
    model: AuxModel,
    corpus: str,
    *,
    instructions: str = STARTER_INSTRUCTIONS,
    count: int = 4,
    max_chars: int = 140,
) -> list[str]:
    """Requests a user could start a chat with, from ``corpus`` (the host's description of
    the documents). Raises ``ValueError`` when the model gives none."""
    system = instructions.replace("{count}", str(count))
    reply = await complete(model, system, f"{corpus}\n\nJSON array:", task="starter_prompts")
    prompts = suggestions(reply, count, max_chars)
    if not prompts:
        raise ValueError("the model returned no usable prompts")
    return prompts


def _clean_title(raw: Any) -> str:
    if not isinstance(raw, str):
        return ""
    title = _flatten(raw).lstrip("\"'“”").rstrip("\"'“”.:;, ")
    return title[:_MAX_TITLE_CHARS].rstrip()


def _start(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return int(value) if value == int(value) else None


def _parse(reply: str, first: int, last: int) -> list[tuple[int, str]]:
    out: list[tuple[int, str]] = []
    for item in json_array(reply) or []:
        if not isinstance(item, dict):
            continue
        start, title = _start(item.get("start")), _clean_title(item.get("title"))
        if start is None or not title:
            continue
        if not first <= start <= last or (out and start <= out[-1][0]):
            continue
        out.append((start, title))
    if not out or out[0][0] != first:
        return []
    return out


def _usable_cache(cached: Mapping[str, Any] | None, ids: Sequence[str]) -> list[dict[str, str]]:
    sections = (cached or {}).get("sections")
    if not isinstance(sections, list) or not sections:
        return []
    positions = []
    for section in sections:
        if (
            not isinstance(section, dict)
            or section.get("message_id") not in ids
            or not section.get("title")
        ):
            return []
        positions.append(ids.index(section["message_id"]))
    if positions != sorted(set(positions)) or positions[0] != 0:
        return []
    return [{"message_id": s["message_id"], "title": s["title"]} for s in sections]


async def segment(
    model: AuxModel,
    user_messages: Sequence[Mapping[str, Any]],
    cached: Mapping[str, Any] | None = None,
    *,
    instructions: str = SECTION_INSTRUCTIONS,
    min_messages: int = 4,
    window: int = 60,
) -> list[dict[str, str]]:
    """Topic sections ``[{message_id, title}]`` of a conversation's user messages, re-reading
    only from the last cached section. Raises ``ValueError`` when the reply can't be used."""
    messages = [m for m in user_messages if (m.get("content") or "").strip()]
    if len(messages) < min_messages:
        return []
    ids = [str(m["id"]) for m in messages]
    previous = _usable_cache(cached, ids)
    if previous and (cached or {}).get("count") == len(messages):
        return previous
    frozen, current_title = previous[:-1], (previous[-1]["title"] if previous else None)
    window_start = ids.index(previous[-1]["message_id"]) if previous else 0
    window_start = max(window_start, len(messages) - window)
    lines = [
        f"{n}. {_flatten(m['content'])[:_MAX_MESSAGE_CHARS]}"
        for n, m in enumerate(messages[window_start:], start=1)
    ]
    context = ""
    if frozen:
        context += (
            "Earlier sections (already fixed, for context only): "
            + "; ".join(s["title"] for s in frozen)
            + ".\n"
        )
    if current_title:
        context += (
            f'Message 1 opens an existing section titled "{current_title}". Find where that '
            "section ends: list it, reusing its title if it still fits, and then every new "
            "section that starts after it.\n"
        )
    user = f"{context}Messages:\n" + "\n".join(lines) + "\n\nJSON array:"
    reply = await complete(model, instructions, user, task="sections")
    parsed = _parse(reply, 1, len(lines))
    if not parsed:
        raise ValueError("the model returned no usable sections")
    fresh = [
        {"message_id": ids[window_start + start - 1], "title": title} for start, title in parsed
    ]
    fresh[0]["message_id"] = previous[-1]["message_id"] if previous else ids[0]
    return frozen + fresh


__all__ = [
    "SECTION_INSTRUCTIONS",
    "STARTER_INSTRUCTIONS",
    "json_array",
    "segment",
    "starter_prompts",
    "suggestions",
]
