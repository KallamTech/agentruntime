"""The built-in memory extractor, a turn hook (SPEC §16)."""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass, field
from typing import Awaitable, Callable, Mapping

from agentruntime.aux_model import AuxModel, complete
from agentruntime.helpers import json_array
from agentruntime.host import FinishedTurn

DEFAULT_KINDS: Mapping[str, str] = {
    "fact": "key facts about the subject at hand (dates, names, amounts)",
    "decision": "decisions or conclusions reached",
    "finding": "important findings from documents or tool results",
    "preference": "preferences the user expressed",
}

MEMORY_INSTRUCTIONS = """You review a conversation exchange and extract the information worth remembering in later conversations.

Kinds of memory:
{kinds}

Only extract genuinely important information. Skip greetings, small talk, questions without answers, and repetition of already-known information. Write each memory in one or two sentences.

Reply with a JSON array only, one object per memory: [{"type": "<kind>", "content": "<the memory>"}]. Reply [] when nothing is worth remembering."""


log = logging.getLogger(__name__)

MAX_KNOWN = 10
"""At most this many known memories go into the extractor's prompt."""

KNOWN_RULE = (
    "Return only what is not already remembered, however it is worded. When the exchange "
    'changes one of these, write it as it now stands and add "replaces": <its number>.'
)


def known_block(known: list[dict]) -> str:
    """The memories already kept, numbered, and how to treat them; empty when there are none."""
    if not known:
        return ""
    lines = "\n".join(f"{i}. [{m['type']}] {m['content']}" for i, m in enumerate(known, 1))
    return f"Already remembered:\n{lines}\n\n{KNOWN_RULE}"


def _exchange(question: str, answer: str) -> str:
    return (
        "Review this exchange and extract what is worth remembering.\n\n"
        f"User: {question}\nAssistant: {answer}"
    )


def _user_only(question: str) -> str:
    return (
        "Review this message from the user and extract what is worth remembering. Only extract "
        "what the user themselves says; skip questions, greetings and requests.\n\n"
        f"User: {question}"
    )


def memory_key(kind: str, content: str) -> str:
    """The content-hash key: the same memory stored twice is one row."""
    return hashlib.sha256(f"{kind}\x00{content}".encode("utf-8")).hexdigest()


def _object_end(text: str, start: int) -> int:
    """Where the ``{`` at ``start`` closes, braces in strings not counted; -1 when it doesn't."""
    depth, in_string, escaped = 0, False, False
    for at in range(start, len(text)):
        char = text[at]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
        elif char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return at
    return -1


def _json_objects(text: str) -> list[dict]:
    """The JSON objects written one after another in ``text`` (one per line, or comma-separated);
    a ``{`` that doesn't start one is skipped."""
    found: list[dict] = []
    start = text.find("{")
    while start >= 0:
        end = _object_end(text, start)
        if end >= 0:
            try:
                item = json.loads(text[start : end + 1])
            except ValueError:
                item = None
            if isinstance(item, dict):
                found.append(item)
                start = text.find("{", end + 1)
                continue
        start = text.find("{", start + 1)
    return found


def _whole(value: object) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and float(value).is_integer()
    )


def parse_memories(
    reply: str, kinds: Mapping[str, str], known: list[dict] | None = None
) -> list[dict]:
    """``[{key, type, content}]`` from the model's JSON array, or else from the JSON objects it
    wrote one after another; [] when there are none. An item that ``replaces`` a known memory
    takes its key; one that says what a known memory says, word for word, is left out."""
    known = known or []
    items = [item for item in json_array(reply) or [] if isinstance(item, dict)]
    memories: list[dict] = []
    seen: set[str] = set()
    for item in items or _json_objects(reply):
        kind, content = item.get("type"), item.get("content")
        if not isinstance(kind, str) or kind not in kinds or not isinstance(content, str):
            continue
        content = content.strip()
        if not content:
            continue
        replaces = item.get("replaces")
        old = known[int(replaces) - 1] if _whole(replaces) and 1 <= replaces <= len(known) else None
        key = old["key"] if old else memory_key(kind, content)
        if any(m["type"] == kind and m["content"] == content for m in known):
            continue
        if key not in seen:
            seen.add(key)
            memories.append({"key": key, "type": kind, "content": content})
    return memories


def _always(turn: FinishedTurn) -> bool:
    return True


@dataclass(frozen=True)
class MemoryExtractor:
    """A turn hook that asks ``model`` what to remember and hands it to ``save``.

    When the turn read outside content, only the user's own words are mined.
    """

    model: AuxModel
    save: Callable[[dict, list[dict]], Awaitable[None]]
    kinds: Mapping[str, str] = field(default_factory=lambda: dict(DEFAULT_KINDS))
    when: Callable[[FinishedTurn], bool] = _always
    instructions: str = MEMORY_INSTRUCTIONS
    known: Callable[[FinishedTurn, int], Awaitable[list[dict]]] | None = None
    """The memories already kept that bear on the turn, at most ``limit``
    (:func:`agentruntime.memories.known_memories`)."""
    max_known: int = MAX_KNOWN

    async def known_for(self, turn: FinishedTurn) -> list[dict]:
        """The known memories for ``turn``; none when there is no ``known`` or it fails."""
        if self.known is None or self.max_known < 1:
            return []
        try:
            found = await self.known(turn, self.max_known)
        except Exception as error:
            log.warning("memory_extract: reading known memories failed: %s", error)
            return []
        return [
            {"key": m["key"], "type": m["type"], "content": m["content"]}
            for m in found[: self.max_known]
        ]

    async def after_turn(self, turn: FinishedTurn) -> None:
        if not turn.question.strip() or not self.when(turn):
            return
        kinds = "\n".join(f"- {name}: {description}" for name, description in self.kinds.items())
        system = self.instructions.replace("{kinds}", kinds)
        known = await self.known_for(turn)
        said = (
            _user_only(turn.question)
            if turn.content_seen
            else _exchange(turn.question, turn.answer)
        )
        user = f"{said}\n\n{known_block(known)}" if known else said
        reply = await complete(self.model, system, user, task="memory_extract")
        memories = parse_memories(reply, self.kinds, known)
        if memories:
            await self.save(turn.configurable, memories)


__all__ = [
    "DEFAULT_KINDS",
    "KNOWN_RULE",
    "MAX_KNOWN",
    "MEMORY_INSTRUCTIONS",
    "MemoryExtractor",
    "known_block",
    "memory_key",
    "parse_memories",
]
