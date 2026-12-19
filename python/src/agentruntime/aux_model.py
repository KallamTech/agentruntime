"""One cheap model call through the host's own model provider (SPEC §2).

The engine's built-in digester, summarizer, memory extractor and titles call
models only through :func:`complete`, so a host's proxy, local-model switch
and usage tagging apply to them as to the agent's own calls.

(Not ``aux.py``: ``AUX`` is a reserved file name on Windows.)
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass

from langchain_core.messages import HumanMessage, SystemMessage

from agentruntime.host import ModelProvider
from agentruntime.side_work import gated
from agentruntime.task import report_usage


@dataclass(frozen=True)
class AuxModel:
    """A model of ``models`` for one-shot side calls: digests, summaries, memories, titles."""

    models: ModelProvider
    model_id: str
    effort: str = "fast"
    # A limit for each call; None (the default): the host's model client decides when a call
    # stalled.
    timeout_seconds: float | None = None


def message_text(content) -> str:
    """The text of a message's content: the string, or its text parts joined."""
    if isinstance(content, str):
        return content
    return "".join(
        part.get("text", "")
        for part in content or []
        if isinstance(part, dict)
        and part.get("type") == "text"
        and isinstance(part.get("text"), str)
    )


_OWN = object()


async def complete(
    aux: AuxModel,
    system: str,
    user: str | list[dict],
    *,
    task: str,
    timeout_seconds: float | None | object = _OWN,
) -> str:
    """One call with ``system`` and ``user`` (text, or text and image parts), no tools;
    reports a ``usage`` event tagged ``task``.

    Returns the reply's text, stripped. Raises what the call raises, and
    ``TimeoutError`` after ``timeout_seconds`` (``aux.timeout_seconds`` when not
    given; ``None``: no limit of its own, only the run's stop).
    """
    model = aux.models.chat_model(aux.model_id, aux.effort)
    messages = [SystemMessage(content=system), HumanMessage(content=user)]
    seconds = aux.timeout_seconds if timeout_seconds is _OWN else timeout_seconds
    async with asyncio.timeout(seconds):  # type: ignore[arg-type]
        response = await gated(lambda: model.ainvoke(messages))
    report_usage(response, task, model=aux.model_id)
    return message_text(getattr(response, "content", "")).strip()


__all__ = ["AuxModel", "complete", "message_text"]
