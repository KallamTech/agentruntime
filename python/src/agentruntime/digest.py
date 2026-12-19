"""The built-in result digester (SPEC §8)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Callable

from agentruntime.aux_model import AuxModel, complete

DIGEST_INSTRUCTIONS = (
    "You write the note that replaces a tool result once it leaves an assistant's context. "
    "In at most three sentences, state the facts in the result that bear on the user's "
    "question: names, dates, amounts, conclusions. Keep every citation tag exactly as written. "
    "If nothing in it bears on the question, say what it covers. No preamble."
)


@dataclass(frozen=True)
class ModelDigester:
    """A ``ResultDigester`` that asks ``model`` for a few sentences on each stored result.

    ``wrap(digest, result)`` marks a digest written from outside content.
    """

    model: AuxModel
    instructions: str | None = None
    max_input_chars: int = 40_000
    max_chars: int = 1_200
    wrap: Callable[[str, str], str] | None = None

    async def digest(self, tool: str, args: dict, content: str, question: str) -> str | None:
        user = (
            f"Question: {question}\n\nTool: {tool}({json.dumps(args, default=str)[:500]})\n\n"
            f"Result:\n{content[: self.max_input_chars]}"
        )
        reply = await complete(
            self.model, self.instructions or DIGEST_INSTRUCTIONS, user, task="result_digest"
        )
        text = reply[: self.max_chars]
        if not text:
            return None
        return self.wrap(text, content) if self.wrap is not None else text


__all__ = ["DIGEST_INSTRUCTIONS", "ModelDigester"]
