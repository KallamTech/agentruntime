"""Follow-up suggestions, a turn hook (SPEC §16)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Awaitable, Callable, ClassVar

from agentruntime.aux_model import AuxModel, complete
from agentruntime.helpers import suggestions
from agentruntime.host import FinishedTurn

FOLLOWUP_INSTRUCTIONS = (
    "You suggest what the user could ask an AI assistant next, after its answer. "
    "Write {count} short follow-up requests that build on the conversation: go "
    "deeper, check something, or take the next step. Each is one sentence, at most "
    "100 characters, written as the user would type it, in the language of the "
    "conversation. Return only a JSON array of {count} strings."
)


def _always(turn: FinishedTurn) -> bool:
    return True


@dataclass(frozen=True)
class FollowUps:
    """A turn hook that asks ``model`` for next requests and hands them to ``save``; from the
    question alone once the turn read outside content."""

    model: AuxModel
    save: Callable[[dict, list[str]], Awaitable[None]]
    count: int = 3
    when: Callable[[FinishedTurn], bool] = _always
    instructions: str = FOLLOWUP_INSTRUCTIONS
    max_chars: int = 140
    # Suggestions for an answer the user has moved past are no use (SPEC §22).
    drop_when_superseded: ClassVar[bool] = True

    async def after_turn(self, turn: FinishedTurn) -> None:
        if not turn.question.strip() or not self.when(turn):
            return
        system = self.instructions.replace("{count}", str(self.count))
        if turn.content_seen:
            user = f"User: {turn.question}\n\nJSON array:"
        else:
            user = f"User: {turn.question}\nAssistant: {turn.answer}\n\nJSON array:"
        reply = await complete(self.model, system, user, task="followups")
        found = suggestions(reply, self.count, self.max_chars)
        if found:
            await self.save(turn.configurable, found)


__all__ = ["FOLLOWUP_INSTRUCTIONS", "FollowUps"]
