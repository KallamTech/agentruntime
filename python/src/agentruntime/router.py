"""Turn routing and fast-mode escalation (SPEC §18)."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Awaitable, Callable, Mapping

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from agentruntime.host import Choice, Classifier, Route, ToolPolicy, TurnRouter, YesNo
from agentruntime.modules import ToolModule
from agentruntime.streaming import emit_event

log = logging.getLogger(__name__)

ROUTE_MAX_CHARS = 4_000
EFFORT_INSTRUCTIONS = "Which assistant mode does this request need?"
DEFAULT_EFFORT_CRITERIA: Mapping[str, str] = {
    "fast": (
        "A question or lookup answered directly: facts from the documents, a "
        "summary of one document, lists, dates, short explanations, greetings; "
        "or one simple change the user states outright."
    ),
    "thinking": (
        "Work that needs planning or several steps: drafting a document, comparing "
        "or synthesizing several sources with citations, verifying citations, deep "
        "research, or many changes at once."
    ),
}

ESCALATION_TOOL = "request_thinking_mode"
ESCALATION_MODULE = "escalation"


def _always(configurable: dict) -> bool:
    return True


@dataclass(frozen=True)
class ClassifierRouter:
    """A router that asks ``classifier`` the turn's effort, and whether a rewrite may help."""

    classifier: Classifier
    criteria: Mapping[str, str] = field(default_factory=lambda: dict(DEFAULT_EFFORT_CRITERIA))
    threshold: float = 0.5
    upgrade_only: bool = True
    rewrite: YesNo | None = None
    rewrite_at: float = 0.5
    rewrite_when: Callable[[dict], bool] = _always

    async def route(self, text: str, requested: str, configurable: dict) -> Route | None:
        questions: dict = {}
        if not (self.upgrade_only and requested == "thinking"):
            questions["effort"] = Choice(EFFORT_INSTRUCTIONS, self.criteria)
        ask_rewrite = self.rewrite is not None and self.rewrite_when(configurable)
        if ask_rewrite:
            questions["rewrite"] = self.rewrite
        if not questions or not text.strip():
            return None
        answers = await self.classifier.classify(text[:ROUTE_MAX_CHARS], questions)
        return Route(
            self._effort(answers.get("effort"), requested),
            self._rewrite(answers.get("rewrite")) if ask_rewrite else None,
        )

    def _effort(self, answer: dict | None, requested: str) -> str:
        if not answer or answer.get("confidence", 0.0) < self.threshold:
            return requested
        choice = answer.get("choice")
        if self.upgrade_only:
            return "thinking" if choice == "thinking" else requested
        return choice if isinstance(choice, str) else requested

    def _rewrite(self, answer: dict | None) -> str:
        yes = (answer or {}).get("yes")
        if isinstance(yes, (int, float)) and not isinstance(yes, bool) and yes < self.rewrite_at:
            return "no"
        return "maybe"


class _Reason(BaseModel):
    reason: str = Field(
        description="One concrete sentence naming the specific requirement that exceeds fast mode."
    )


def _escalated(reason: str) -> str:
    return (
        f"Escalation marker recorded: {reason}. Now respond with a short prose message "
        "asking the user to switch to thinking mode and retry. No more tool calls."
    )


_NOT_SAVED = (
    "The escalation marker could not be saved; respond to the user with a plain prose "
    "message suggesting they switch to thinking mode and retry."
)


def escalation_module(
    criteria: str, save: Callable[[dict, str], Awaitable[None]] | None = None
) -> ToolModule:
    """``request_thinking_mode(reason)``, offered in fast effort only; ``criteria`` is its description."""

    def build(request) -> list:
        configurable = request.configurable

        async def request_thinking_mode(reason: str) -> str:
            text = (reason or "").strip()
            if save is not None:
                try:
                    await save(configurable, text)
                except Exception:
                    log.exception("escalation: saving the reason failed")
                    return _NOT_SAVED
            emit_event({"type": "escalation", "reason": text})
            return _escalated(text)

        return [
            StructuredTool.from_function(
                coroutine=request_thinking_mode,
                name=ESCALATION_TOOL,
                description=criteria,
                args_schema=_Reason,
            )
        ]

    return ToolModule(
        name=ESCALATION_MODULE,
        build=build,
        policy=ToolPolicy(untracked=frozenset({ESCALATION_TOOL})),
        when=lambda request: request.effort == "fast",
    )


__all__ = [
    "ClassifierRouter",
    "DEFAULT_EFFORT_CRITERIA",
    "EFFORT_INSTRUCTIONS",
    "ESCALATION_MODULE",
    "ESCALATION_TOOL",
    "Route",
    "TurnRouter",
    "escalation_module",
]
