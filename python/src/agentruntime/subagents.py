"""Sub-agents: tasks the agent hands work to through a tool.

A sub-agent runs in a conversation of its own, with its own modules and
model, and only its answer comes back as the tool result. Its tool calls
and their results never enter the caller's context, so a cheap model can
read widely while the caller pays only for the conclusion.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Annotated, Any

from langchain_core.tools import InjectedToolCallId, StructuredTool
from pydantic import BaseModel, Field, create_model

from agentruntime.host import ToolPolicy, ToolRequest
from agentruntime.modules import ToolModule
from agentruntime.runtime import step_progress
from agentruntime.streaming import emit_event
from agentruntime.task import Task, TaskSession

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class SubAgent:
    # The tool name the caller sees.
    name: str
    # When the caller should hand work to it, for the tool description.
    description: str
    task: Task
    # Its answer may carry outside content (web pages, third-party tools):
    # the caller's guard treats it as external.
    external: bool = False
    # Shown before its tools' status lines; defaults to ``name``.
    label: str | None = None
    # The caller may run it as a background job (``agentruntime.jobs``).
    background: bool = False
    # Caller tools it takes over: the caller isn't offered them while it is on.
    takes: frozenset[str] = frozenset()


_BACKGROUND = (
    "Run it in the background: you get its answer as a message when it ends, and can "
    "answer the user meanwhile. For work that takes a while and that the reply now "
    "doesn't need."
)


def _args(agent: SubAgent) -> type[BaseModel]:
    fields: dict[str, Any] = {
        "request": (str, Field(description="What to do, with everything needed to do it.")),
        "tool_call_id": (Annotated[str, InjectedToolCallId], ...),
    }
    if agent.background:
        fields["background"] = (bool, Field(default=False, description=_BACKGROUND))
    return create_model(f"{agent.name}_args", **fields)


def _answer(result) -> str:
    if result.output is not None:
        return json.dumps(result.output.model_dump(mode="json"), ensure_ascii=False)
    if result.pause is not None:
        return "The sub-agent stopped to ask a question it cannot ask from here: " + str(
            result.pause
        )
    return result.text or "The sub-agent returned no answer."


def _relay(agent: SubAgent, event: dict) -> None:
    """Show what the sub-agent is doing as the caller's tool status."""
    if event.get("type") == "tool_status" and event.get("text"):
        text = str(event["text"]).removeprefix("⏳ ")
        emit_event({"type": "tool_status", "text": f"⏳ {agent.label or agent.name}: {text}"})


def _tool(agent: SubAgent, tool_request: ToolRequest) -> StructuredTool:
    async def call(request: str, tool_call_id: str, background: bool = False) -> str:
        if tool_request.host is None:
            raise RuntimeError("sub-agents need ToolRequest.host")
        parent = tool_request.configurable
        session = TaskSession(
            tool_request.host,
            agent.task,
            store=tool_request.store,
            parent=parent,
            thread_id=f"{parent.get('thread_id')}:{agent.name}:{tool_call_id}",
            on_event=lambda event: _relay(agent, event),
        )
        # A request built from outside content carries its taint into the sub-agent.
        seen = tool_request.content_seen or bool(step_progress().get("content_seen"))
        result = await session.ask(request, content_seen=seen)
        if result.sources:
            tool_request.sources.add_explicit_sources(result.sources)
        if result.content_seen:
            # The caller's guard must treat its turn as having read outside content.
            step_progress()["content_seen"] = True
        log.info(
            "subagent %s finished: %d messages, usage=%s",
            agent.name,
            len(result.messages),
            result.usage,
        )
        return _answer(result)

    return StructuredTool.from_function(
        coroutine=call,
        name=agent.name,
        description=agent.description,
        args_schema=_args(agent),
    )


def subagent(agent: SubAgent, **kwargs: Any) -> ToolModule:
    """A module named after ``agent`` with its one tool."""
    names = frozenset({agent.name})
    return ToolModule(
        name=agent.name,
        build=lambda request: [_tool(agent, request)],
        policy=ToolPolicy(concurrent=names, background=names if agent.background else frozenset()),
        external=agent.external,
        **{"takes": frozenset(agent.takes), **kwargs},
    )
