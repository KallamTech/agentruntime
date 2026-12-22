"""An agent from a model and a list of tools, and the simple host it runs on."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from langchain_core.language_models import BaseChatModel

from agentruntime.graph import create_agent_runtime
from agentruntime.host import (
    PLAN_TOOLS,
    EngineHost,
    PromptProvider,
    ToolPolicy,
    ToolRequest,
    ToolSet,
)
from agentruntime.results import ResultStore
from agentruntime.retry import is_openai_transport_error
from agentruntime.runtime import AgentRuntime
from agentruntime.threads import MemoryThreadStore, ThreadStore

DEFAULT_SYSTEM_PROMPT = "You are a helpful assistant."

# What ``make_host`` assumes without a policy: a chat host's usual tool names.
CHAT_POLICY = ToolPolicy(
    pausing=frozenset({"ask_user"}),
    untracked=frozenset({"calc", "cite_sources"}),
    plan=PLAN_TOOLS,
    reasoning_owners=frozenset({"propose_plan"}),
)


@dataclass
class StaticModels:
    """One chat model for every run."""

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
    """One system prompt for every run."""

    system: str = DEFAULT_SYSTEM_PROMPT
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
    """The same tools for every run."""

    available: list = field(default_factory=list)
    policy: ToolPolicy = CHAT_POLICY
    external: frozenset[str] = frozenset()
    new_turns: int = 0

    async def tools(self, request: ToolRequest) -> ToolSet:
        return ToolSet(tools=list(self.available), external=self.external)

    def label(self, name: str, args: Any) -> str:
        return name

    def new_turn(self, configurable: dict) -> None:
        self.new_turns += 1


def make_host(
    model: BaseChatModel,
    tools: list | None = None,
    *,
    policy: ToolPolicy | None = None,
    external: frozenset[str] = frozenset(),
    prompts: PromptProvider | None = None,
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
        models=components.pop("models", None) or StaticModels(model, model_name(model)),
        prompts=prompts or StaticPrompts(),
        tools=tool_provider,
        **components,
    )


def create_agent(
    model: BaseChatModel | str,
    tools: list | None = None,
    *,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    prompts: PromptProvider | None = None,
    threads: ThreadStore | None = None,
    results: ResultStore | None = None,
    policy: ToolPolicy | None = None,
    **components: Any,
) -> AgentRuntime:
    """An agent over ``model`` (a chat model, or a name such as ``"openai:gpt-4.1-mini"``) and ``tools``.

    Threads are kept in memory unless ``threads`` is given (``PostgresThreadStore``):
    then runs survive restarts. ``prompts`` takes the place of ``system_prompt``; with
    ``results``, large tool results are kept there (:mod:`agentruntime.results`). ``components`` go to the host
    (``EngineHost``), ``limits`` and ``models`` included.
    """
    host = make_host(
        chat_model(model),
        tools,
        policy=policy,
        prompts=prompts or StaticPrompts(system=system_prompt),
        **components,
    )
    return create_agent_runtime(
        threads if threads is not None else MemoryThreadStore(), host=host, results=results
    )


def chat_model(model: BaseChatModel | str) -> BaseChatModel:
    """``model``, or the chat model LangChain's ``init_chat_model`` makes from its name."""
    if not isinstance(model, str):
        return model
    try:
        from langchain.chat_models import init_chat_model
    except ImportError as exc:
        raise ImportError(
            f"the model {model!r} is given by name, which needs LangChain's init_chat_model: "
            "pip install langchain and the provider's package (langchain-openai for "
            "'openai:...'), or pass a chat model"
        ) from exc
    return init_chat_model(model)


def model_name(model: BaseChatModel) -> str:
    """The name ``model`` was made for, ``"scripted"`` when it names none."""
    for attribute in ("model_name", "model"):
        name = getattr(model, attribute, None)
        if isinstance(name, str) and name:
            return name
    return "scripted"
