"""Task mode: the agent loop for a job with no chat behind it.

A :class:`Task` is instructions, the modules it may use, a model and
optionally an output schema. :func:`run_task` runs it once;
:class:`TaskSession` keeps the conversation so later prompts extend it,
which is what lets a provider's prompt cache serve the earlier ones
(see ``PERFORMANCE.md``, "Provider prompt cache").

Structured output goes through a ``submit_result`` tool whose arguments are
the schema, not through ``response_format``: the request keeps the same
shape as plain prompts, so the cache still applies, and the run ends on the
call without another model round.
"""

from __future__ import annotations

import dataclasses
import inspect
import uuid
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Mapping, Sequence

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.tools import StructuredTool
from pydantic import BaseModel

from agentruntime.context import ENGINE_KEYS, RunContext
from agentruntime.host import EngineHost, EngineLimits, _NoMemory, _NoRunStore
from agentruntime.modules import NO_POLICY, ModularTools, ToolModule
from agentruntime.repeats import FAILED
from agentruntime.runtime import Resume
from agentruntime.streaming import emit_event
from agentruntime.threads import MemoryThreadStore, ThreadStore

SUBMIT_TOOL = "submit_result"

_SUBMIT_NOTE = (
    f"When you have the result, call `{SUBMIT_TOOL}` with it. That call ends the task; "
    "write nothing after it."
)
_SUBMIT_NUDGE = f"Call `{SUBMIT_TOOL}` with the result now."


Summarize = Callable[[str, list[BaseMessage]], Awaitable[str]]


@dataclass(frozen=True)
class Task:
    instructions: str
    modules: Sequence[ToolModule] = ()
    # None: the host's model provider picks, as for chat.
    model: str | None = None
    effort: str = "thinking"
    # A pydantic model the task returns through ``submit_result``.
    output: type[BaseModel] | None = None
    limits: EngineLimits | None = None
    # Shown in logs and usage tags.
    name: str = "task"
    # ``summarize(prior, dropped) -> summary``: compaction folds what it drops
    # into the thread's running summary, shown to later calls under
    # ``## Findings so far``. Without it they are dropped.
    summarize: Summarize | None = None
    # Each prompt's turn shows the modules' ``context`` for it as its memory context.
    module_context: bool = False


@dataclass
class TaskResult:
    text: str
    output: BaseModel | None = None
    # The question the run paused on (an ``ask_user`` module); answer with ``session.resume``.
    pause: Any = None
    # Messages this ask added.
    messages: list[BaseMessage] = field(default_factory=list)
    events: list[dict] = field(default_factory=list)
    usage: dict[str, int] = field(default_factory=dict)
    # Citable sources the thread has collected so far.
    sources: list[dict] = field(default_factory=list)
    # The thread has read outside content (``ToolGuard.is_content_tool`` or external tools).
    content_seen: bool = False


FINDINGS_HEADING = "## Findings so far"


@dataclass(frozen=True)
class _TaskSummarizer:
    """``Task.summarize`` as the task's summarizer: the summary lives in the thread's state."""

    summarize_fn: Summarize
    heading: str = FINDINGS_HEADING

    async def summarize(self, prior: str, dropped, configurable: dict) -> str | None:
        return await self.summarize_fn(prior, list(dropped))


class _TaskPrompts:
    def __init__(self, instructions: str, modules: Sequence[ToolModule] = ()):
        self.instructions = instructions
        self.modules = list(modules)
        # The text of the prompt being answered.
        self.prompt = ""

    def system_prompt(self, configurable: dict, effort: str) -> str:
        return self.instructions

    def attachment_manifest(self, configurable: dict) -> str:
        return ""

    async def memory_context(self, configurable, store, *, subgraph_research, retrieved_index):
        parts = []
        for module in self.modules:
            if module.context is not None:
                text = module.context(configurable, store, self.prompt)
                if inspect.isawaitable(text):
                    text = await text
                parts.append(text.strip())
        return "\n\n".join(p for p in parts if p)

    def plan_block(self, plan: list[dict]) -> str:
        return ""

    def loop_warning(self, tool_calls) -> str | None:
        return None


class _TaskModels:
    """The host's model provider for a task: its model when pinned, and none of the
    host's attachments (a sub-agent inherits the caller's keys, which may list them)."""

    def __init__(self, models, model_id: str | None):
        self._models = models
        self._model_id = model_id

    def model_id(self, configurable: dict) -> str:
        return self._model_id or self._models.model_id(configurable)

    async def add_attachments(self, messages, configurable, model_id):
        return messages

    def __getattr__(self, name: str):
        return getattr(self._models, name)


def _submit_module(output: type[BaseModel]) -> ToolModule:
    def submit(**kwargs: Any) -> str:
        return "Submitted."

    tool = StructuredTool.from_function(
        func=submit,
        name=SUBMIT_TOOL,
        description="Return the task's result. Ends the task.",
        args_schema=output,
    )
    return ToolModule(
        name="submit",
        build=lambda request: [tool],
        policy=dataclasses.replace(
            NO_POLICY, untracked=frozenset({SUBMIT_TOOL}), terminal=frozenset({SUBMIT_TOOL})
        ),
    )


def task_host(host: EngineHost, task: Task) -> EngineHost:
    """``host`` narrowed to ``task``: its instructions, modules and model; no plan, memory,
    turn hooks or titles.

    The host's guard, citations, call tags and ``on_usage`` stay.
    """
    modules = list(task.modules)
    instructions = task.instructions
    if task.output is not None:
        modules.append(_submit_module(task.output))
        instructions = f"{instructions.rstrip()}\n\n{_SUBMIT_NOTE}"
    return dataclasses.replace(
        host,
        models=_TaskModels(host.models, task.model),
        prompts=_TaskPrompts(instructions, modules if task.module_context else ()),
        tools=ModularTools(modules, label=host.tools.label),
        runs=_NoRunStore(),
        memory=_NoMemory(),
        enhancer=None,
        digester=None,
        limits=task.limits or host.limits,
        summarizer=_TaskSummarizer(task.summarize) if task.summarize else None,
        turn_hooks=(),
        titles=None,
    )


def _text_of(message: BaseMessage) -> str:
    content = message.content
    if isinstance(content, str):
        return content
    return "".join(
        part.get("text", "")
        for part in content
        if isinstance(part, dict) and part.get("type") == "text"
    )


def _usage(messages: Sequence[BaseMessage]) -> dict[str, int]:
    total: dict[str, int] = {}
    for m in messages:
        meta = getattr(m, "usage_metadata", None) or {}
        for key in ("input_tokens", "output_tokens", "total_tokens"):
            total[key] = total.get(key, 0) + int(meta.get(key) or 0)
        cached = (meta.get("input_token_details") or {}).get("cache_read") or 0
        total["cached_tokens"] = total.get("cached_tokens", 0) + int(cached)
    return total


def _report_call(call: dict, task: str) -> None:
    """A ``usage`` event for one of the task's model calls, to whoever streams the caller.

    The task's messages never join the caller's thread, so a host that bills
    from the thread's messages would miss them otherwise.
    """
    emit_event({**{k: v for k, v in call.items() if k != "type"}, "type": "usage", "task": task})


def report_usage(message: BaseMessage, task: str, *, model: str | None = None) -> None:
    """A ``usage`` event for a model call made outside the run's loop (a summary, say).

    ``model`` names the model when the reply doesn't.
    """
    meta = getattr(message, "usage_metadata", None)
    if not isinstance(message, AIMessage) or not meta:
        return
    details = meta.get("input_token_details") or {}
    out_details = meta.get("output_token_details") or {}
    model = (message.response_metadata or {}).get("model_name") or model or ""
    emit_event(
        {
            "type": "usage",
            "task": task,
            "model": str(model),
            "input_tokens": int(meta.get("input_tokens") or 0),
            "output_tokens": int(meta.get("output_tokens") or 0),
            "cached_tokens": int(details.get("cache_read") or 0),
            "reasoning_tokens": int(out_details.get("reasoning") or 0),
        }
    )


def _submitted(messages: Sequence[BaseMessage], output: type[BaseModel]) -> BaseModel | None:
    ok = {
        m.tool_call_id
        for m in messages
        if isinstance(m, ToolMessage)
        and m.name == SUBMIT_TOOL
        and not str(m.content).startswith(FAILED)
    }
    for m in reversed(messages):
        if isinstance(m, AIMessage):
            for call in m.tool_calls:
                if call["name"] == SUBMIT_TOOL and call["id"] in ok:
                    return output.model_validate(call["args"])
    return None


class TaskSession:
    """One task conversation; each :meth:`ask` extends it."""

    def __init__(
        self,
        host: EngineHost,
        task: Task,
        *,
        store: Any = None,
        threads: ThreadStore | None = None,
        thread_id: str | None = None,
        context: dict | None = None,
        parent: Mapping[str, Any] | None = None,
        on_event: Callable[[dict], Any] | None = None,
    ):
        from agentruntime.graph import create_agent_runtime

        self.task = task
        self.host = task_host(host, task)
        self.runtime = create_agent_runtime(
            threads or MemoryThreadStore(), host=self.host, store=store
        )
        self.thread_id = thread_id or f"task-{uuid.uuid4()}"
        # Host keys for the task's tools; ``parent`` (a run's configurable) passes on
        # its own, with its user, session and features.
        self._parent = dict(parent or {})
        self._context = {
            **{k: v for k, v in self._parent.items() if k not in ENGINE_KEYS},
            **dict(context or {}),
            "task": task.name,
        }
        self._on_event = on_event

    def _config(self) -> dict:
        run = RunContext(
            thread_id=self.thread_id,
            run_id=str(uuid.uuid4()),
            session_id=self._parent.get("session_id"),
            user_id=self._parent.get("user_id"),
            effort=self.task.effort,
            model=self.task.model,
            features=self._parent.get("features") or {},
        )
        return {"configurable": run.configurable(**self._context)}

    async def ask(
        self, prompt: str | list | BaseMessage, *, content_seen: bool = False
    ) -> TaskResult:
        """``content_seen``: the prompt may carry outside content (the caller read some)."""
        message = prompt if isinstance(prompt, BaseMessage) else HumanMessage(content=prompt)
        if isinstance(self.host.prompts, _TaskPrompts):
            self.host.prompts.prompt = _text_of(message)
        turn: dict = {"messages": [message]}
        if content_seen:
            turn["content_seen"] = True
        result = await self._run(turn)
        if self.task.output is not None and result.output is None and result.pause is None:
            nudged = await self._run({"messages": [HumanMessage(content=_SUBMIT_NUDGE)]})
            nudged.messages = result.messages + nudged.messages
            nudged.events = result.events + nudged.events
            nudged.usage = _usage(nudged.messages)
            nudged.content_seen = nudged.content_seen or result.content_seen
            return nudged
        return result

    async def resume(self, answer: Any) -> TaskResult:
        return await self._run(Resume(answer))

    async def messages(self) -> list[BaseMessage]:
        state = await self.runtime.aget_state(self._config())
        return list(state.values.get("messages") or [])

    async def _run(self, input) -> TaskResult:
        config = self._config()
        before = {m.id for m in await self.messages()}
        events: list[dict] = []
        async for kind, payload in self.runtime.astream(input, config):
            if kind == "custom" and isinstance(payload, dict):
                events.append(payload)
                if payload.get("type") == "model_call":
                    # Billed per call as it returns: compaction may drop its message
                    # later, and a run that fails leaves no messages to read.
                    _report_call(payload, self.task.name)
                if self._on_event is not None:
                    self._on_event(payload)
        state = await self.runtime.aget_state(config)
        added = [m for m in state.values.get("messages") or [] if m.id not in before]
        answer = next((m for m in reversed(added) if isinstance(m, AIMessage)), None)
        return TaskResult(
            text=_text_of(answer) if answer is not None else "",
            output=_submitted(added, self.task.output) if self.task.output else None,
            pause=state.pending.value if state.pending else None,
            messages=added,
            events=events,
            usage=_usage(added),
            sources=list(state.values.get("sources") or []),
            content_seen=bool(state.values.get("content_seen")),
        )


async def run_task(host: EngineHost, task: Task, prompt: str | list | BaseMessage, **kwargs):
    """Run ``task`` once on ``prompt``; ``kwargs`` go to :class:`TaskSession`."""
    return await TaskSession(host, task, **kwargs).ask(prompt)


__all__ = [
    "SUBMIT_TOOL",
    "report_usage",
    "Task",
    "TaskResult",
    "TaskSession",
    "run_task",
    "task_host",
]
