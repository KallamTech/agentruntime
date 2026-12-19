"""The built-in running summarizer (SPEC §15)."""

from __future__ import annotations

import json
from dataclasses import dataclass

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage

from agentruntime.aux_model import AuxModel, complete, message_text

SUMMARY_HEADING = "## Earlier in this conversation"

SUMMARY_INSTRUCTIONS = """You maintain a running summary of an ongoing conversation between a user and an AI assistant. The conversation just exceeded its message-window budget, so the messages you are given are about to be removed from the live history. Your job is to absorb their gist into the running summary BEFORE they are dropped.

Preserve every fact, decision, citation, and pending question that mattered; these messages will not be visible to the assistant on its next turn. Tool results contain the substance: capture the findings, not just "ran tool X". Keep the existing summary intact; this is an additive update, not a rewrite.

Stay under {max_tokens} tokens. If the result would exceed that, compress the OLDER portions of the previous summary first, since the messages you are absorbing now are the most relevant new content.

Reply with the updated summary only, as plain text, with no preamble."""


# How much of a tool call's arguments, and of a tool result, the transcript shows (SPEC §15).
TRANSCRIPT_CALL_CHARS = 2000
TRANSCRIPT_RESULT_CHARS = 8000


def _up_to(text: str, limit: float) -> str:
    """``text``'s first ``limit`` characters, and how many more there were."""
    if len(text) <= limit:
        return text
    return f"{text[: int(limit)]} … [{len(text) - int(limit):,} more characters]"


def transcript(messages: list[BaseMessage]) -> str:
    """The messages as the chronological transcript the summarizer reads. A call's arguments
    show their first ``TRANSCRIPT_CALL_CHARS`` characters and a result its first
    ``TRANSCRIPT_RESULT_CHARS``: a whole page an agent wrote, or a long result (kept in the
    result store), would make the summary's call too big to finish."""
    return _lines(messages, TRANSCRIPT_CALL_CHARS, TRANSCRIPT_RESULT_CHARS)


def transcript_whole(messages: list[BaseMessage]) -> str:
    """The transcript with every argument and result whole: what compaction keeps when no
    summary came."""
    return _lines(messages, float("inf"), float("inf"))


def _lines(messages: list[BaseMessage], call_chars: float, result_chars: float) -> str:
    lines: list[str] = []
    for message in messages:
        text = message_text(message.content).strip()
        if isinstance(message, HumanMessage):
            lines.append(f"USER: {text}")
        elif isinstance(message, AIMessage):
            if text:
                lines.append(f"ASSISTANT: {text}")
            for call in message.tool_calls:
                args = json.dumps(call.get("args") or {}, default=str)
                lines.append(f"  → tool_call: {call.get('name')}({_up_to(args, call_chars)})")
        elif isinstance(message, ToolMessage):
            lines.append(f"TOOL[{message.name or 'tool'}]: {_up_to(text, result_chars)}")
        elif text:
            lines.append(text)
    return "\n".join(lines) if lines else "(no messages)"


@dataclass(frozen=True)
class ModelSummarizer:
    """A ``Summarizer`` that asks ``model`` to fold dropped messages into the summary."""

    model: AuxModel
    instructions: str = SUMMARY_INSTRUCTIONS
    max_tokens: int = 25_000
    heading: str = SUMMARY_HEADING
    # How long one summary may take; None (the default): as long as it takes, the agent
    # waiting ("Compacting earlier turns…"), stopped only with its run.
    timeout_seconds: float | None = None

    async def summarize(
        self, prior: str, dropped: list[BaseMessage], configurable: dict
    ) -> str | None:
        system = self.instructions.replace("{max_tokens}", str(self.max_tokens))
        user = (
            f"PREVIOUS SUMMARY:\n{prior or 'None yet.'}\n\n"
            f"MESSAGES BEING DROPPED (in order):\n{transcript(dropped)}"
        )
        return (
            await complete(
                self.model, system, user, task="summary", timeout_seconds=self.timeout_seconds
            )
            or None
        )


__all__ = [
    "ModelSummarizer",
    "SUMMARY_HEADING",
    "SUMMARY_INSTRUCTIONS",
    "TRANSCRIPT_CALL_CHARS",
    "TRANSCRIPT_RESULT_CHARS",
    "transcript",
    "transcript_whole",
]
