"""Chat titles (SPEC §17)."""

from __future__ import annotations

import inspect
import logging
import re
from dataclasses import dataclass
from typing import Awaitable, Callable, Mapping, Sequence

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

from agentruntime.aux_model import AuxModel, complete, message_text
from agentruntime.streaming import emit_event

log = logging.getLogger(__name__)

TITLE_INSTRUCTIONS = (
    "Generate concise, specific chat titles. Return only the title with no "
    "quotes or punctuation at the end. Prefer 3-7 words and include the "
    "concrete task when possible."
)

_QUOTE_ENDS = re.compile(r"^[\"']|[\"']$")


def _lines(conversation: Sequence[BaseMessage | Mapping]) -> list[str]:
    lines: list[str] = []
    for message in conversation:
        if isinstance(message, Mapping):
            role, text = str(message.get("role") or ""), message_text(message.get("content") or "")
        elif isinstance(message, HumanMessage):
            role, text = "user", message_text(message.content)
        elif isinstance(message, AIMessage):
            role, text = "assistant", message_text(message.content)
        else:
            continue
        if text.strip():
            lines.append(f"{role}: {text}")
    return lines


async def make_title(
    model: AuxModel,
    conversation: Sequence[BaseMessage | Mapping],
    *,
    instructions: str = TITLE_INSTRUCTIONS,
    max_chars: int = 80,
) -> str:
    """A short title for ``conversation`` (messages, or ``{role, content}`` maps).

    Raises ``ValueError`` when there is nothing to title or the model gives no title.
    """
    lines = _lines(conversation)
    if not lines:
        raise ValueError("nothing to title")
    user = "Conversation:\n" + "\n".join(lines) + "\n\nTitle:"
    raw = await complete(model, instructions, user, task="title")
    title = " ".join(_QUOTE_ENDS.sub("", raw).split())[:max_chars]
    if not title:
        raise ValueError("the model returned no title")
    return title


def _always(configurable: dict) -> bool:
    return True


@dataclass(frozen=True)
class Titles:
    """Titles a conversation on its first ``turns`` turns while ``wanted(configurable)``.

    ``save(configurable, title)`` keeps it; ``wanted`` may return an awaitable.
    """

    model: AuxModel
    save: Callable[[dict, str], Awaitable[None]]
    instructions: str = TITLE_INSTRUCTIONS
    turns: int = 2
    wanted: Callable[[dict], bool | Awaitable[bool]] = _always
    max_chars: int = 80

    def due(self, turn: int) -> bool:
        return 1 <= turn <= self.turns

    async def run(self, messages: Sequence[BaseMessage], configurable: dict) -> None:
        """Ask ``wanted``, make the title, emit it as a ``title`` event and save it."""
        try:
            wanted = self.wanted(configurable)
            if inspect.isawaitable(wanted):
                wanted = await wanted
            if not wanted:
                return
            title = await make_title(
                self.model, messages, instructions=self.instructions, max_chars=self.max_chars
            )
            emit_event({"type": "title", "title": title})
            await self.save(configurable, title)
        except Exception:
            log.warning("title for thread %s failed", configurable.get("thread_id"), exc_info=True)


__all__ = ["TITLE_INSTRUCTIONS", "Titles", "make_title"]
