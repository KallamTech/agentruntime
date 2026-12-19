"""The engine's output contract: custom stream events and interrupt payloads.

Custom events reach the host through ``AgentRuntime.astream`` as ``("custom", event)``
(``runner.astream_turn``). Host tools may emit their own events alongside these;
the engine only promises the shapes below. ``tests/test_events.py``
checks every event the engine emits against them.
"""

from typing import Literal, NotRequired, TypedDict


class ToolStatus(TypedDict):
    """What is running now, re-sent while a tool runs (heartbeat)."""

    type: Literal["tool_status"]
    text: str
    stepId: NotRequired[str]
    messageId: NotRequired[str]


class StepStart(TypedDict):
    """A tool call started; emitted by the engine when the host keeps no step row."""

    type: Literal["step_start"]
    stepId: str
    stepType: Literal["tool"]
    stepKey: str
    index: int
    label: NotRequired[str]
    parentStepId: NotRequired[str]
    messageId: NotRequired[str]


class StepEnd(TypedDict):
    type: Literal["step_end"]
    stepId: str
    stepType: Literal["tool"]
    status: Literal["completed", "failed"]
    messageId: NotRequired[str]


class Reasoning(TypedDict):
    """Narration the model wrote alongside tool calls."""

    type: Literal["reasoning"]
    content: str
    messageId: str
    stepId: NotRequired[str]


class ModelStart(TypedDict):
    """The agent is about to call the model; ``phase`` is what it works from."""

    type: Literal["model_start"]
    phase: Literal["question", "message", "results", "user_answer", "job", "delivery", "wrap_up"]
    messageId: NotRequired[str]


class Thinking(TypedDict):
    """A piece of the provider's reasoning text, streamed as it comes (``agentruntime.thinking``)."""

    type: Literal["thinking"]
    delta: str
    messageId: NotRequired[str]


class Usage(TypedDict):
    """Tokens of one model call made inside the run outside its own loop (a sub-agent's,
    a digest, a summary, a title), which the run's own messages don't show."""

    type: Literal["usage"]
    task: str
    model: str
    input_tokens: int
    output_tokens: int
    cached_tokens: int
    reasoning_tokens: int
    messageId: NotRequired[str]


class ModelCall(TypedDict):
    """Tokens of one model call of this run, emitted as it returns (before compaction or a
    failure can lose its message). Diagnostic for a chat; a task bills from it."""

    type: Literal["model_call"]
    model: str
    input_tokens: int
    output_tokens: int
    cached_tokens: int
    reasoning_tokens: int


class NumberVerify(TypedDict):
    """Numbers in the final answer that no tool output contains."""

    type: Literal["number_verify"]
    unverified: list[str]
    total: int


class ContextWindow(TypedDict):
    """Tokens per part of one model call (``agentruntime.context_window.breakdown``)."""

    type: Literal["context_window"]
    call: int
    model: str
    estimated_tokens: int
    messages: int
    parts: dict
    media_blocks: int
    trimmed_saved: dict
    largest_tool_results: list
    largest_tool_schemas: dict
    provider: dict
    duration_ms: int
    first_token_ms: int | None
    # First call of a turn only: seconds since the thread's previous model
    # call, and how many earlier results this turn replaced by references.
    idle_seconds: NotRequired[float | None]
    evicted: NotRequired[int]


class RunTiming(TypedDict):
    """Where one run's time went (``TurnProfile.report``); one per run, at its end."""

    type: Literal["run_timing"]
    kind: Literal["turn", "resume", "continue"]
    outcome: Literal["finished", "paused", "error", "stopped", "failed", "lost"]
    wall_ms: float
    model_ms: float
    tool_ms: float
    host_ms: float
    engine_ms: float
    checkpoint_ms: float
    unattributed_ms: float
    model_calls: list
    tools: dict
    steps: dict
    segments: dict


class Delivered(TypedDict):
    interruptId: object
    chatMessageId: object


class UserMessageDelivered(TypedDict):
    """Mid-turn user messages were handed to the model."""

    type: Literal["user_message_delivered"]
    runId: object
    delivered: list[Delivered]


class JobRef(TypedDict):
    id: str
    name: NotRequired[str]


class JobsWaiting(TypedDict):
    """The reply is over; the run waits for these background jobs (or a message)."""

    type: Literal["jobs_waiting"]
    jobs: list[JobRef]
    messageId: NotRequired[str]


class JobDone(TypedDict):
    id: str
    ok: bool


class JobDelivered(TypedDict):
    """Results of ended background jobs joined the history; the agent answers next."""

    type: Literal["job_delivered"]
    runId: object
    jobs: list[JobDone]
    messageId: NotRequired[str]


class DeliveryRef(TypedDict):
    id: object
    name: str


class Deliveries(TypedDict):
    """Results handed in from outside the run (``delivery`` entries) joined the history."""

    type: Literal["delivered"]
    runId: object
    deliveries: list[DeliveryRef]


class LiveProgress(TypedDict):
    type: Literal["live_progress"]
    current: int
    total: int
    text: str
    canCancel: bool


class LiveProgressDone(TypedDict):
    type: Literal["live_progress_done"]


class Title(TypedDict):
    """The conversation's title, from the first turns (``agentruntime.titles``)."""

    type: Literal["title"]
    title: str
    messageId: NotRequired[str]


class EffortRouted(TypedDict):
    """The router changed the turn's effort (``agentruntime.router``)."""

    type: Literal["effort_routed"]
    requested: str
    effort: str
    messageId: NotRequired[str]


class Escalation(TypedDict):
    """The agent asked for thinking effort (``request_thinking_mode``)."""

    type: Literal["escalation"]
    reason: str
    messageId: NotRequired[str]


class ModelRetry(TypedDict):
    """A model call failed in transit before any text streamed; it is tried again in
    ``seconds`` (SPEC §4). ``attempt`` is the one that failed, from 1."""

    type: Literal["model_retry"]
    attempt: int
    attempts: int
    seconds: float
    error: str
    messageId: NotRequired[str]


class BudgetReached(TypedDict):
    """The run spent its budget (``EngineLimits.max_run_usd``): the next model call wraps up."""

    type: Literal["budget_reached"]
    spent_usd: float
    max_usd: float
    messageId: NotRequired[str]


class PlanStep(TypedDict):
    id: str
    step_key: str
    label: str
    index: int
    stepType: str


class PlanCreated(TypedDict):
    """Plan rows the plan module created (``agentruntime.tools.PLAN``)."""

    type: Literal["plan_created"]
    steps: list[PlanStep]
    messageId: NotRequired[str]


EVENT_TYPES: dict[str, type] = {
    "tool_status": ToolStatus,
    "step_start": StepStart,
    "step_end": StepEnd,
    "reasoning": Reasoning,
    "model_start": ModelStart,
    "thinking": Thinking,
    "usage": Usage,
    "number_verify": NumberVerify,
    "context_window": ContextWindow,
    "model_call": ModelCall,
    "run_timing": RunTiming,
    "user_message_delivered": UserMessageDelivered,
    "jobs_waiting": JobsWaiting,
    "job_delivered": JobDelivered,
    "delivered": Deliveries,
    "live_progress": LiveProgress,
    "live_progress_done": LiveProgressDone,
    "title": Title,
    "effort_routed": EffortRouted,
    "escalation": Escalation,
    "budget_reached": BudgetReached,
    "model_retry": ModelRetry,
    "plan_created": PlanCreated,
}


class InputRequestSpec(TypedDict):
    type: Literal["text", "confirm", "approve_action"]
    field: str
    prompt: NotRequired[str]
    confirmLabel: NotRequired[str]
    modifyLabel: NotRequired[str]
    modifyPlaceholder: NotRequired[str]
    defaultText: NotRequired[str]


class InputRequest(TypedDict):
    """The value of every ``interrupt()`` the engine raises (``ask_user``, the enhancer).

    ``tool_call_id`` names the tool call that paused. The resume value is the
    user's text, or a dict with ``response`` / ``accepted`` / ``approved``.
    """

    type: Literal["input_request"]
    title: NotRequired[str]
    prompt: str
    tool_call_id: NotRequired[str]
    inputRequest: InputRequestSpec


def conforms(event: dict, shape: type) -> list[str]:
    """Problems with ``event`` against a TypedDict ``shape`` (keys only); empty when it fits."""
    keys = set(event)
    missing = shape.__required_keys__ - keys
    unknown = keys - shape.__required_keys__ - shape.__optional_keys__
    return [f"missing {k}" for k in sorted(missing)] + [f"unknown {k}" for k in sorted(unknown)]
