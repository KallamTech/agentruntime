"""What a host application plugs into the engine.

The engine owns the loop, tool execution, HITL pauses, compaction, prompt-cache
layout and citations. Everything that touches the host's storage, prompts,
models or domain tools comes in through an :class:`EngineHost`.
"""

from __future__ import annotations

from contextlib import AbstractAsyncContextManager, AbstractContextManager, nullcontext
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Callable, Literal, Mapping, Protocol, Sequence

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage
from langchain_core.tools import BaseTool

from agentruntime.citations import DEFAULT_FORMAT, CitationFormat, SourceCollector
from agentruntime.compaction import COMPACT_TOKEN_THRESHOLD, KEEP_TOKEN_BUDGET
from agentruntime.retrieved_context import RetrievedContext
from agentruntime.state import (
    MAX_TOOL_CALLS_PER_TURN,
    WRAP_UP_AFTER_SECONDS,
    WRAP_UP_REMAINING_STEPS,
)
from agentruntime.usage import Price

if TYPE_CHECKING:
    from agentruntime.loops import NarrowCallRule
    from agentruntime.titles import Titles

# Share of the context window at which compaction starts (SPEC §7).
COMPACT_WINDOW_SHARE = 0.6
# Share of the context window from which a failed compaction puts the messages away at once
# (SPEC §15).
COMPACT_NOW_SHARE = 0.8

PLAN_TOOLS = frozenset({"propose_plan", "add_step", "complete_step", "cancel_step"})


@dataclass(frozen=True)
class ToolPolicy:
    """Per-tool behaviour the engine needs to know about, by tool name. Empty by default."""

    # Raise ``interrupt()``: run after their batch siblings and without a step
    # row (a pause inside a step would end it as failed). A pause a new message
    # abandons is closed with the "not answered" placeholder.
    pausing: frozenset[str] = frozenset()
    # Run without a step row of their own (bookkeeping, not user-visible work).
    untracked: frozenset[str] = frozenset()
    # Output is scanned for URLs to cite.
    web_sources: frozenset[str] = frozenset()
    # Large, re-fetchable results the model's view may trim once consumed.
    trimmable: frozenset[str] = frozenset()
    # Without side effects: an exact repeat within a turn is answered with a
    # note pointing at the earlier result instead of running again
    # (``agentruntime.repeats``).
    repeat_free: frozenset[str] = frozenset()
    # Change the plan rows; a batch calling one refreshes the plan.
    plan: frozenset[str] = frozenset()
    # Save and emit the iteration's narration themselves, so the agent node doesn't.
    reasoning_owners: frozenset[str] = frozenset()
    # A successful call ends the run after its batch, with no further model call.
    terminal: frozenset[str] = frozenset()
    # Independent of the rest of their batch: calls start together instead of in
    # turn. Results still enter the conversation in the model's order.
    concurrent: frozenset[str] = frozenset()
    # Run as background jobs (``agentruntime.jobs``): the call returns at once and
    # the result arrives as a message when the job ends; the run waits for it
    # before it ends. A tool that takes a ``background`` argument runs in the
    # background only when the call sets it true.
    background: frozenset[str] = frozenset()


@dataclass(frozen=True)
class EngineLimits:
    """Loop, wrap-up and compaction limits for one host."""

    # Tool calls per user turn before the agent is told to finalize.
    max_tool_calls: int = MAX_TOOL_CALLS_PER_TURN
    # Consecutive calls of one tool before the agent is told to stop calling it.
    same_tool_streak: int = 15
    # Graph steps left / seconds elapsed at which the agent answers with tools off.
    wrap_up_remaining_steps: int = WRAP_UP_REMAINING_STEPS
    wrap_up_after_seconds: float = WRAP_UP_AFTER_SECONDS
    # History size that triggers compaction, and how much stays after it.
    compact_threshold_tokens: int = COMPACT_TOKEN_THRESHOLD
    keep_tokens: int = KEEP_TOKEN_BUDGET
    # How often a running tool re-emits its status so the client sees it alive.
    tool_heartbeat_seconds: float = 8.0
    # Steps one run may take (a tool round is about three) before it is stopped.
    max_steps: int = 500
    # Wall clock one run may take before it fails (continuable). A run older
    # than this is never alive, so another process may take its thread over.
    max_run_seconds: float | None = 3600.0
    # A tool call that reports no progress (an event, or ``report_progress()``)
    # for this long is stopped; the model gets an error result and carries on.
    tool_stall_seconds: float | None = 300.0
    # With a result store: results from this many chars on are stored, and
    # replaced by references on a cold turn (``agentruntime.results``). With
    # ``result_window_turns`` set, warm turns also replace results older than
    # that many turns; None keeps them while the prompt cache holds them, so
    # follow-up questions still see them.
    store_results_from_chars: int = 2_000
    result_window_turns: int | None = None
    # With a result store: a tool call's text argument from this many chars on is put away at
    # the next turn (stored, a reference in its place); None keeps them (SPEC §8).
    put_away_args_from_chars: int | None = 8_000
    # With a result store: a stored text result from this many chars on reaches the model
    # condensed, long JSON lists and repeated lines shortened (``agentruntime.condense``); the store
    # keeps it whole for ``recall_result``. None (the default): never condensed.
    condense_results_from_chars: int | None = None
    # A turn that starts this long after the thread's last model call (or on
    # another model) finds the prompt cache gone: the history is re-read in
    # full anyway, so only the current turn keeps its results. Used when the
    # model provider gives no ``cache_ttl_seconds``; None: never cold.
    rest_after_seconds: float | None = 3600.0
    # A cold turn whose history is still above this many tokens folds its
    # older turns into host memory, keeping about ``rest_keep_tokens``. Off
    # by default: folding drops the references to stored results with the
    # turns, and in live runs the model then searched again for what they held.
    rest_compact_tokens: int | None = None
    rest_keep_tokens: int = 15_000
    # History size from which a failed compaction neither waits nor tries again: the messages it
    # drops are put away at once (SPEC §15); None: only after failures in a row.
    compact_now_tokens: int | None = None
    # Characters the scratchpad's notes may hold in all, keys included.
    scratchpad_chars: int = 8_000
    # Background jobs: how many may be open on a thread, and how long one may run.
    max_jobs: int = 3
    job_seconds: float = 1800.0
    # How long the router may take before the requested effort stands.
    route_seconds: float = 5.0
    # The model serves one request at a time (a local model): titles, digests and turn
    # hooks wait until no run is going, and background jobs' calls give way (SPEC §22).
    shared_model: bool = False
    # The turn's first model call starts while the router decides; its output waits for the
    # answer, and a changed effort cancels it and starts again (SPEC §18.1).
    route_ahead: bool = False
    # US dollars a run may spend on model calls, priced with ``EngineHost.prices``, before it
    # wraps up; ``configurable["max_run_usd"]`` overrides it for one run (SPEC §7).
    max_run_usd: float | None = None
    # Tries of a model call that fails in transit before any text streamed, the first
    # included (SPEC §4).
    model_attempts: int = 10
    # The trailing note tells the agent how full its context window is (SPEC §4).
    context_line: bool = False


@dataclass(frozen=True)
class ToolSet:
    tools: list[BaseTool]
    # Tools served by a third party (e.g. MCP); the guard treats them as outbound.
    external: frozenset[str] = frozenset()
    # Tool name -> module name, for selections by module (``agentruntime.modules``).
    modules: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class ToolRequest:
    configurable: dict
    store: Any
    sources: SourceCollector
    effort: str
    retrieved_context: RetrievedContext | None = None
    # The engine host the request is for; sub-agents run their tasks on it.
    host: Any = None
    # The turn has read outside content: sub-agents start from that.
    content_seen: bool = False
    # The thread's notes (``agentruntime.scratchpad``), for the ``note`` tool.
    scratchpad: list = field(default_factory=list)
    # The deferred modules the thread has opened, with their tools (SPEC §27).
    open_modules: Mapping[str, list] = field(default_factory=dict)


class ToolProvider(Protocol):
    policy: ToolPolicy

    async def tools(self, request: ToolRequest) -> ToolSet: ...

    def label(self, name: str, args: Any) -> str:
        """Short human label for a tool call, shown while it runs."""
        ...

    def new_turn(self, configurable: dict) -> None:
        """A new user turn started in the run ``configurable`` belongs to; drop per-turn caches."""
        ...


class ModelProvider(Protocol):
    def model_id(self, configurable: dict) -> str: ...

    def chat_model(self, model_id: str, effort: str) -> BaseChatModel: ...

    def prepare(self, messages: list[BaseMessage]) -> list[BaseMessage]:
        """Last rewrite of the message list before it is sent (e.g. provider block shapes)."""
        ...

    async def add_attachments(
        self, messages: list[BaseMessage], configurable: dict, model_id: str
    ) -> list[BaseMessage]: ...

    def is_retryable(self, exc: Exception) -> bool:
        """The call died in transit and one retry is worth it (before any text streamed).

        ``agentruntime.retry.is_openai_transport_error`` covers OpenAI-compatible clients.
        """
        ...

    # Optional: ``cache_ttl_seconds(model_id) -> float | None`` — how long the
    # provider keeps a prompt prefix after the last call (0: no prompt cache;
    # a local server: how long the model stays loaded). None or absent falls
    # back to ``EngineLimits.rest_after_seconds``.
    #
    # Optional: ``context_window(model_id) -> int | None`` — the model's context
    # window in tokens; compaction stays within it (SPEC §7).
    #
    # Optional: ``async prewarm(model_id, effort, messages, tools)`` — send
    # ``messages`` with ``tools`` (OpenAI tool definitions) so the provider
    # caches their prefix, asking for at most one output token (SPEC §22).


class PromptProvider(Protocol):
    def system_prompt(self, configurable: dict, effort: str) -> str:
        """Must be byte-stable for the session; it is computed once per turn and cached."""
        ...

    def attachment_manifest(self, configurable: dict) -> str: ...

    async def memory_context(
        self,
        configurable: dict,
        store: Any,
        *,
        subgraph_research: list | None,
        retrieved_index: list[str],
    ) -> str:
        """Per-turn context for the trailing note.

        The engine appends the retrieved index itself (``format_retrieved_index``);
        ``retrieved_index`` is for information. ``subgraph_research`` is deprecated:
        nothing writes it.
        """
        ...

    def plan_block(self, plan: list[dict]) -> str:
        """``agentruntime.plan.format_plan_block`` is the built-in renderer."""
        ...

    # Optional: ``loop_warning(tool_calls) -> str | None``, joined after the
    # ``EngineHost.loop_rules`` that fire.


class RunStore(Protocol):
    async def load_plan(self, run_id: str) -> list[dict] | None:
        """Plan rows ``{id, step_key, label, step_index, status}``; None on a read failure."""
        ...

    async def append_step_reasoning(self, step_id: str, text: str) -> None: ...

    async def append_message_reasoning(self, message_id: str, text: str) -> None: ...

    def tool_step(
        self,
        *,
        run_id: str,
        step_key: str,
        message_id: str | None,
        sse_push: Callable[[dict], Any],
        parent_step_id: str | None,
        label: str,
    ) -> AbstractAsyncContextManager | None:
        """A persisted step row around one tool call, or None to emit bare step events."""
        ...

    # Optional, for the plan module (``agentruntime.tools.PLAN``):
    # ``async create_plan(run_id, message_id, steps) -> rows``: insert the
    #   approved steps ``[{step_key, label}]``, returning their rows
    #   ``{id, step_key, label, step_index, status}``.
    # ``async add_step(run_id, step_key, label) -> row``.
    # ``async set_step(step_id, status, notes) -> None``: ``completed`` with the
    #   step's notes, or ``cancelled`` with the reason.
    # ``async set_message_reasoning(message_id, text) -> None``: the plan's
    #   reasoning on the assistant message (idempotent).


class ResultDigester(Protocol):
    async def digest(self, tool: str, args: dict, content: str, question: str) -> str | None:
        """A few sentences on what ``content`` holds for ``question``, for its stored reference.

        Runs in the background after the tool returns; a cheap model is enough.
        """
        ...


class Memory(Protocol):
    async def absorb(
        self, configurable: dict, store: Any, dropped: list[BaseMessage], subgraph_research: list
    ) -> bool:
        """Fold messages compaction is about to drop into durable memory.

        False means the result could not be saved, and the messages stay.
        ``subgraph_research`` is deprecated: nothing writes it.
        """
        ...


class Summarizer(Protocol):
    # Shown above the summary in the trailing note.
    heading: str

    async def summarize(
        self, prior: str, dropped: list[BaseMessage], configurable: dict
    ) -> str | None:
        """``prior`` with ``dropped`` folded in; None or empty keeps the messages."""
        ...


@dataclass(frozen=True)
class FinishedTurn:
    """A turn that ended with an answer, as turn hooks see it (SPEC §16)."""

    thread_id: str
    run_id: str
    turn: int
    # The user's messages the agent answered, after an accepted enhancement.
    question: str
    answer: str
    # The turn read outside content: keep only the user's own words.
    content_seen: bool
    configurable: dict


class TurnHook(Protocol):
    """Optional attribute ``drop_when_superseded``: with a shared model, a later turn of the
    thread starting before the hook ran drops it (SPEC §22)."""

    async def after_turn(self, turn: FinishedTurn) -> None: ...


@dataclass(frozen=True)
class Choice:
    """A multiple-choice question: option name -> what it covers."""

    instructions: str
    options: Mapping[str, str]


@dataclass(frozen=True)
class YesNo:
    instructions: str


class Classifier(Protocol):
    async def classify(
        self, text: str, questions: Mapping[str, Choice | YesNo]
    ) -> Mapping[str, dict]:
        """Per answered question ``{"choice", "confidence"}`` or ``{"yes"}``; a missing key is
        no answer."""
        ...


@dataclass(frozen=True)
class Route:
    effort: str
    rewrite: Literal["no", "maybe"] | None = None


class TurnRouter(Protocol):
    async def route(self, text: str, requested: str, configurable: dict) -> Route | None: ...


class Citations(Protocol):
    format: CitationFormat

    def known_documents(self, configurable: dict) -> set[int] | None:
        """Ids a citation may point at; None accepts any."""
        ...


class Exposure(Protocol):
    tainted: bool


class ToolGuard(Protocol):
    def exposure(
        self,
        tool_calls: Sequence[dict],
        configurable: dict,
        messages: Sequence[BaseMessage],
        *,
        content_seen: bool,
    ) -> Exposure: ...

    def gated(self, name: str) -> bool: ...

    def gate(
        self, name: str, args: dict, exposure: Exposure, *, outbound: bool
    ) -> tuple[str, str, str] | None:
        """``(title, prompt, declined_result)`` when the call must wait for the user."""
        ...

    async def confirm(self, tool_call_id: str, title: str, prompt: str) -> tuple[bool, str]: ...

    def wrap(
        self, name: str, result: Any, *, external: bool, configurable: dict, cache: dict
    ) -> Any:
        """Mark outside content in a tool result. Runs in a worker thread."""
        ...

    def is_content_tool(self, name: str) -> bool: ...


class Enhancement(Protocol):
    needs_enhancement: bool
    enhanced_prompt: str
    rationale: str


class PromptEnhancer(Protocol):
    async def propose(
        self, original: str, recent: list[str], configurable: dict
    ) -> Enhancement | None: ...


class _NoRunStore:
    async def load_plan(self, run_id: str) -> list[dict] | None:
        return []

    async def append_step_reasoning(self, step_id: str, text: str) -> None:
        return None

    async def append_message_reasoning(self, message_id: str, text: str) -> None:
        return None

    def tool_step(self, **_: Any) -> None:
        return None


class _NoMemory:
    async def absorb(self, configurable, store, dropped, subgraph_research) -> bool:
        return True


@dataclass
class _Unexposed:
    tainted: bool = False


class _NoGuard:
    def exposure(self, tool_calls, configurable, messages, *, content_seen) -> Exposure:
        return _Unexposed(tainted=content_seen)

    def gated(self, name: str) -> bool:
        return False

    def gate(self, name, args, exposure, *, outbound):
        return None

    async def confirm(self, tool_call_id, title, prompt) -> tuple[bool, str]:
        return True, ""

    def wrap(self, name, result, *, external, configurable, cache):
        return result

    def is_content_tool(self, name: str) -> bool:
        return False


class _AnyDocument:
    format = DEFAULT_FORMAT

    def known_documents(self, configurable: dict) -> set[int] | None:
        return None


@dataclass(frozen=True)
class EngineHost:
    models: ModelProvider
    prompts: PromptProvider
    tools: ToolProvider
    runs: RunStore = field(default_factory=_NoRunStore)
    memory: Memory = field(default_factory=_NoMemory)
    citations: Citations = field(default_factory=_AnyDocument)
    guard: ToolGuard = field(default_factory=_NoGuard)
    enhancer: PromptEnhancer | None = None
    digester: ResultDigester | None = None
    limits: EngineLimits = field(default_factory=EngineLimits)
    saved_keys: frozenset[str] = frozenset()
    # ``call_tags(configurable, **fields)`` wraps every model and tool call, e.g. to tag usage.
    call_tags: Callable[..., AbstractContextManager] = lambda configurable, **fields: nullcontext()
    summarizer: Summarizer | None = None
    turn_hooks: tuple[TurnHook, ...] = ()
    # ``on_usage(event, configurable)``: usage events made outside any stream (turn hooks).
    on_usage: Callable[[dict, dict], None] | None = None
    titles: Titles | None = None
    classifier: Classifier | None = None
    router: TurnRouter | None = None
    loop_rules: tuple[NarrowCallRule, ...] = ()
    # Model prices for the run budget (``agentruntime.usage.price_of``).
    prices: Mapping[str, Price] = field(default_factory=dict)
    price_aliases: Mapping[str, str] = field(default_factory=dict)

    def limits_for(self, configurable: dict) -> EngineLimits:
        """The limits for a run: with the model's context window, when its provider says one,
        compaction starts at 60% of it (and keeps about two fifths), never later than the limits
        say (SPEC §7)."""
        window_of = getattr(self.models, "context_window", None)
        window = window_of(self.models.model_id(configurable)) if window_of else None
        if not window or window <= 0:
            return self.limits
        threshold, keep = int(window * COMPACT_WINDOW_SHARE), int(window * 0.4)
        limits = self.limits
        return replace(
            limits,
            compact_threshold_tokens=min(limits.compact_threshold_tokens, threshold),
            keep_tokens=min(limits.keep_tokens, keep),
            rest_keep_tokens=min(limits.rest_keep_tokens, keep),
            compact_now_tokens=(
                limits.compact_now_tokens
                if limits.compact_now_tokens is not None
                else int(window * COMPACT_NOW_SHARE)
            ),
        )
