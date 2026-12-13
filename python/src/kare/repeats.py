"""Exact repeats of a tool call within a turn.

Models re-issue a call they already made in the same turn: the same search,
the same ``cite_sources``, sometimes eight times over. Each repeat costs a model
round trip over the whole context. For tools the host lists in
``ToolPolicy.repeat_free``, a repeat is answered with a short note pointing at
the earlier result instead of running the tool again, and the note gets firmer
each time. A repeat still runs when the earlier result failed or has been
trimmed from the model's view, since then the model cannot see it.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage

# How the executor words a tool that raised (``graph.call_tools``).
FAILED = "Error executing "


def call_key(name: str, args) -> str:
    return name + json.dumps(args, sort_keys=True, default=str)


@dataclass
class TurnCalls:
    """This turn's finished calls, by name and arguments."""

    first: dict[str, str] = field(default_factory=dict)
    repeats: dict[str, int] = field(default_factory=dict)

    @classmethod
    def of(cls, messages: Sequence[BaseMessage], hidden: set[str]) -> TurnCalls:
        """Calls since the turn's user message whose result the model can still see.

        ``hidden``: tool_call_ids whose results are trimmed from the model's view.
        """
        start = max((i for i, m in enumerate(messages) if isinstance(m, HumanMessage)), default=0)
        answered = {m.tool_call_id: m for m in messages[start:] if isinstance(m, ToolMessage)}
        usable = {
            call_id
            for call_id, m in answered.items()
            if not str(m.content).startswith(FAILED) and call_id not in hidden
        }
        turn = cls()
        for message in messages[start:]:
            if not isinstance(message, AIMessage):
                continue
            for call in message.tool_calls or []:
                if call.get("id") not in answered:
                    continue
                key = call_key(call["name"], call.get("args"))
                if call.get("id") in usable and key not in turn.first:
                    turn.first[key] = call["id"]
                elif key in turn.first:
                    turn.repeats[key] = turn.repeats.get(key, 0) + 1
        return turn

    def earlier(self, name: str, args) -> str | None:
        return self.first.get(call_key(name, args))

    def note(self, name: str, args) -> str:
        """The reply to a repeat, counting it."""
        key = call_key(name, args)
        times = self.repeats.get(key, 0) + 1
        self.repeats[key] = times
        earlier = self.first[key]
        if times == 1:
            return (
                f"Same call as earlier in this turn ({earlier}); its result is above and "
                "unchanged. Use it instead of calling again."
            )
        return (
            f"You have repeated this exact `{name}` call {times} times in this turn; the result "
            f"is above ({earlier}). Do not call it again: continue with other work or write the "
            "answer."
        )

    def add(self, name: str, args, tool_call_id: str) -> None:
        self.first.setdefault(call_key(name, args), tool_call_id)
