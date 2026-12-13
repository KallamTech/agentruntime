"""Fakes for driving the engine in tests without a model provider or a host app."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass, field
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import Field

from kare.host import PLAN_TOOLS, EngineHost, ToolPolicy, ToolRequest, ToolSet
from kare.retry import is_openai_transport_error
from kare.runtime import _writer

# What ``make_host`` assumes without a policy: a chat host's usual tool names.
CHAT_POLICY = ToolPolicy(
    pausing=frozenset({"ask_user"}),
    untracked=frozenset({"calc", "cite_sources"}),
    plan=PLAN_TOOLS,
    reasoning_owners=frozenset({"propose_plan"}),
)


class ScriptedChatModel(BaseChatModel):
    """Replies with ``responses`` in order and records what it was sent."""

    responses: list[Any]
    calls: list[list[BaseMessage]] = Field(default_factory=list)
    bindings: list[dict] = Field(default_factory=list)
    # The binding each call was made with (no tools: empty).
    call_bindings: list[dict] = Field(default_factory=list)
    bound: dict | None = None
    # Seconds each async call waits, standing in for provider latency.
    latency: float = 0.0

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        self.calls.append(list(messages))
        self.call_bindings.append(self.bound or {"tools": [], "tool_choice": None})
        self.bound = None
        if not self.responses:
            raise AssertionError(f"model called {len(self.calls)} times, script exhausted")
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return ChatResult(generations=[ChatGeneration(message=response)])

    async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        if self.latency:
            await asyncio.sleep(self.latency)
        return self._generate(messages, stop, run_manager, **kwargs)

    def bind_tools(self, tools, *, tool_choice=None, **kwargs):
        names = [t["function"]["name"] if isinstance(t, dict) else t.name for t in tools]
        self.bound = {"tools": names, "tool_choice": tool_choice}
        self.bindings.append(self.bound)
        return self


@contextmanager
def captured_into(events: list, kinds: tuple[str, ...] = ("custom",)):
    """Collect what the code inside streams (custom events by default) into ``events``."""
    token = _writer.set(lambda kind, payload: events.append(payload) if kind in kinds else None)
    try:
        yield events
    finally:
        _writer.reset(token)


def tool_call(name: str, call_id: str, **args: Any) -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id}])


@dataclass
class StaticModels:
    model: BaseChatModel
    model_name: str = "scripted"

    def model_id(self, configurable: dict) -> str:
        return configurable.get("model") or self.model_name

    def chat_model(self, model_id: str, effort: str) -> BaseChatModel:
        return self.model

    def prepare(self, messages: list) -> list:
        return messages

    async def add_attachments(self, messages: list, configurable: dict, model_id: str) -> list:
        return messages

    def is_retryable(self, exc: Exception) -> bool:
        return is_openai_transport_error(exc)


@dataclass
class StaticPrompts:
    system: str = "You are a test agent."
    memory: str = ""

    def system_prompt(self, configurable: dict, effort: str) -> str:
        return self.system

    def attachment_manifest(self, configurable: dict) -> str:
        return ""

    async def memory_context(self, configurable, store, *, subgraph_research, retrieved_index):
        return self.memory

    def plan_block(self, plan: list[dict]) -> str:
        if not plan:
            return ""
        return "Plan:\n" + "\n".join(f"- [{row['status']}] {row['label']}" for row in plan)

    def loop_warning(self, tool_calls) -> str | None:
        return None


@dataclass
class StaticTools:
    available: list = field(default_factory=list)
    policy: ToolPolicy = CHAT_POLICY
    external: frozenset[str] = frozenset()
    new_turns: int = 0
    requests: list[ToolRequest] = field(default_factory=list)

    async def tools(self, request: ToolRequest) -> ToolSet:
        self.requests.append(request)
        return ToolSet(tools=list(self.available), external=self.external)

    def label(self, name: str, args: Any) -> str:
        return name

    def new_turn(self, configurable: dict) -> None:
        self.new_turns += 1


@dataclass
class RecordingRunStore:
    """A run store that keeps plan rows, reasoning and tool steps in memory."""

    plan: list[dict] = field(default_factory=list)
    step_reasoning: dict[str, list[str]] = field(default_factory=dict)
    message_reasoning: dict[str, list[str]] = field(default_factory=dict)
    tool_steps: list[dict] = field(default_factory=list)

    async def load_plan(self, run_id: str) -> list[dict] | None:
        return list(self.plan)

    async def append_step_reasoning(self, step_id: str, text: str) -> None:
        self.step_reasoning.setdefault(step_id, []).append(text)

    async def append_message_reasoning(self, message_id: str, text: str) -> None:
        self.message_reasoning.setdefault(message_id, []).append(text)

    def tool_step(self, *, run_id, step_key, message_id, sse_push, parent_step_id, label):
        record = {"run_id": run_id, "step_key": step_key, "parent_step_id": parent_step_id}

        @asynccontextmanager
        async def step():
            record["status"] = "running"
            self.tool_steps.append(record)
            try:
                yield
            except BaseException:
                record["status"] = "failed"
                raise
            record["status"] = "completed"

        return step()


@dataclass
class RecordingPlanStore(RecordingRunStore):
    """A run store that also keeps plan rows per run, with ids ``p1``, ``p2``, … (``kare.tools.PLAN``)."""

    plans: dict[str, list[dict]] = field(default_factory=dict)
    notes: dict[str, str] = field(default_factory=dict)
    reasoning: dict[str, str] = field(default_factory=dict)
    created: list[dict] = field(default_factory=list)

    async def load_plan(self, run_id: str) -> list[dict] | None:
        return [dict(row) for row in self.plans.get(run_id, [])]

    def _row(self, run_id: str, step_key: str, label: str) -> dict:
        rows = self.plans.setdefault(run_id, [])
        row = {
            "id": f"p{len(self.created) + 1}",
            "step_key": step_key,
            "label": label,
            "step_index": len(rows),
            "status": "pending",
        }
        rows.append(row)
        self.created.append({"run_id": run_id, "row": row})
        return dict(row)

    async def create_plan(self, run_id: str, message_id, steps: list[dict]) -> list[dict]:
        return [self._row(run_id, s["step_key"], s["label"]) for s in steps]

    async def add_step(self, run_id: str, step_key: str, label: str) -> dict:
        return self._row(run_id, step_key, label)

    async def set_step(self, step_id: str, status: str, notes: str) -> None:
        for entry in self.created:
            if entry["row"]["id"] == step_id:
                entry["row"]["status"] = status
        self.notes[step_id] = notes

    async def set_message_reasoning(self, message_id: str, text: str) -> None:
        self.reasoning[message_id] = text

    def rows(self) -> list[dict]:
        """Every row, in creation order, with its run and notes."""
        return [
            {"run_id": e["run_id"], **e["row"], "notes": self.notes.get(e["row"]["id"], "")}
            for e in self.created
        ]


def make_host(
    model: BaseChatModel,
    tools: list | None = None,
    *,
    policy: ToolPolicy | None = None,
    external: frozenset[str] = frozenset(),
    prompts: StaticPrompts | None = None,
    **components: Any,
) -> EngineHost:
    """An ``EngineHost`` over ``model`` and ``tools`` (a list, or any tool provider).

    ``components`` override the rest, ``models`` included.
    """
    if tools is None or isinstance(tools, list):
        tool_provider = StaticTools(
            available=list(tools or []), policy=policy or CHAT_POLICY, external=external
        )
    else:
        tool_provider = tools
        if policy is not None:
            tool_provider.policy = policy
    return EngineHost(
        models=components.pop("models", None) or StaticModels(model),
        prompts=prompts or StaticPrompts(),
        tools=tool_provider,
        **components,
    )
