"""Memories and follow-ups from one model call after the turn, a turn hook (SPEC §16)."""

from __future__ import annotations

import json
from dataclasses import dataclass

from agentruntime.aux_model import AuxModel, complete
from agentruntime.followups import FollowUps
from agentruntime.helpers import suggestions
from agentruntime.host import FinishedTurn
from agentruntime.memory_extract import MemoryExtractor, known_block, parse_memories

TURN_NOTES_INSTRUCTIONS = """You review an exchange between a user and an AI assistant and do two things.

1. Memories: extract the information worth remembering in later conversations. Kinds of memory:
{kinds}
Only extract genuinely important information. Skip greetings, small talk, questions without answers, and repetition of already-known information. Write each memory in one or two sentences.

2. Follow-ups: suggest {count} short requests the user could make next that build on the conversation: go deeper, check something, or take the next step. Each is one sentence, at most 100 characters, written as the user would type it, in the language of the conversation.

Reply with one JSON object only: {"memories": [{"type": "<kind>", "content": "<the memory>"}], "followups": ["<request>"]}. Use [] for memories when nothing is worth remembering."""

_ONLY_USER = (
    "Only extract memories from what the user themselves says; skip questions, greetings and "
    "requests. Base the follow-ups on the user's message alone."
)


def _json_object(reply: str) -> dict | None:
    """The JSON object from the reply's first ``{`` to its last ``}``; None when that isn't one."""
    start, end = reply.find("{"), reply.rfind("}")
    if start < 0 or end < start:
        return None
    try:
        parsed = json.loads(reply[start : end + 1])
    except ValueError:
        return None
    return parsed if isinstance(parsed, dict) else None


@dataclass(frozen=True)
class TurnNotes:
    """``memories`` and ``follow_ups`` from one call to ``model``: each keeps its kinds or count,
    ``when`` and ``save``. When only one of them wants the turn, it runs alone, as its own hook
    would."""

    model: AuxModel
    memories: MemoryExtractor
    follow_ups: FollowUps
    instructions: str = TURN_NOTES_INSTRUCTIONS

    async def after_turn(self, turn: FinishedTurn) -> None:
        if not turn.question.strip():
            return
        remember = self.memories.when(turn)
        suggest = self.follow_ups.when(turn)
        if not remember or not suggest:
            if remember:
                await self.memories.after_turn(turn)
            if suggest:
                await self.follow_ups.after_turn(turn)
            return
        kinds = "\n".join(
            f"- {name}: {description}" for name, description in self.memories.kinds.items()
        )
        system = self.instructions.replace("{kinds}", kinds).replace(
            "{count}", str(self.follow_ups.count)
        )
        known = await self.memories.known_for(turn)
        if turn.content_seen:
            said = f"{_ONLY_USER}\n\nUser: {turn.question}"
        else:
            said = f"User: {turn.question}\nAssistant: {turn.answer}"
        block = f"{known_block(known)}\n\n" if known else ""
        user = f"{said}\n\n{block}JSON object:"
        reply = await complete(self.model, system, user, task="turn_notes")
        notes = _json_object(reply) or {}
        memories = parse_memories(
            json.dumps(notes.get("memories") or []), self.memories.kinds, known
        )
        found = suggestions(
            json.dumps(notes.get("followups") or []),
            self.follow_ups.count,
            self.follow_ups.max_chars,
        )
        if found:
            await self.follow_ups.save(turn.configurable, found)
        if memories:
            await self.memories.save(turn.configurable, memories)


__all__ = ["TURN_NOTES_INSTRUCTIONS", "TurnNotes"]
