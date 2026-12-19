"""Shared state schema + cross-cutting constants for the agent runtime."""

from typing import Sequence, TypedDict

from langchain_core.messages import BaseMessage


class ChatState(TypedDict):
    """State schema for the chat agent graph.

    Single-agent architecture: one ``agent`` node runs the full ReAct
    loop, calling tools (including rail-management tools that drive
    the plan/step rail) until it produces a final answer. The state
    surface is intentionally small — no executor pointers, no replan
    flags. Plan progress is tracked on each row's ``status`` field
    (sourced from ``agent_run_steps`` via the rail-management tools).
    """

    # Merged by id: a message with a known id replaces it, ``RemoveMessage``
    # deletes, anything else appends (``runtime.merge_messages``).
    messages: Sequence[BaseMessage]
    # Steps this run may still take; set by the runtime before each step, not saved.
    remaining_steps: int
    sources: list  # Document and web sources collected during tool use
    tool_calls: list  # Log of tool invocations for observability
    # HITL fields
    needs_human_input: bool  # True if waiting for user input
    human_input_request: dict  # Details about what input is needed
    human_feedback: dict  # User's response after interrupt
    # Plan rows for this turn, mirrored from ``agent_run_steps``.
    # Each row: ``{"id", "step_key", "label", "step_index", "status"}``.
    # The agent reads this in its system prompt to know what's pending
    # vs completed vs cancelled. Refreshed at agent-node entry from
    # the DB so external cancellations (e.g., cancel endpoint flipping
    # rows to ``cancelled``) are visible immediately.
    plan: list
    # Captures investigation done in nested LLM loops whose work isn't
    # in ``messages``. Subagent-style tools (deep_research, extraction)
    # append entries here so the main agent's prompt can render a
    # ``<subgraph_research>`` block on subsequent iterations.
    subgraph_research: list
    # Effort mode for this turn. ``"fast"`` (single light-model loop,
    # rail tools stripped, ``request_thinking_mode`` available for
    # escalation) or ``"thinking"`` (full toolbox including rail
    # management). Resolved in ``consume_pending`` and frozen on
    # state so routing can dispatch without re-reading the configurable.
    effort: str
    # Stable prefix of the agent's system prompt, cached for the turn.
    # ``build_system_prompt`` is byte-identical across every LLM call
    # in a turn (its inputs are loaded from ``configurable`` at turn
    # start), so computing it once and reusing it both saves CPU and
    # gives the gateway a stable prefix for implicit prompt caching
    # (Gemini, OpenAI, DeepSeek).
    system_prompt_stable: str
    # Per-session retrieved-context index (``agentruntime.retrieved_context``).
    # Tracks which bulky items (chunks, pages, summaries, timeline facts)
    # have already been fetched this session so a re-fetch returns a short
    # reference instead of re-inlining the body. Holds keys + light
    # metadata only — the content itself stays in ``messages`` (append-only
    # → cache-friendly). Written only by ``call_tools`` (plain replace,
    # like ``sources``); kept across turns and pauses with the thread;
    # cleared by the compact node when bodies leave the
    # window. Shape: ``{"items": [{"key","kind","label","refs","turn"}]}``.
    retrieved_context: dict
    content_seen: bool
    # The last tool batch called a terminal tool (``ToolPolicy.terminal``): the run ends.
    finished: bool
    # Delivery entries a run was started with, taken by ``consume_pending``.
    deliveries: list
    # Open background jobs, ``{"id", "name", "external"}`` (``agentruntime.jobs``).
    jobs: list
    host_keys: dict
    # Stashed ``format_memory_context`` output, frozen at the first
    # agent_node iteration of the turn. memory_context includes
    # ``<recent_messages>`` which would otherwise grow every iteration
    # (each tool call appends to ``messages``) and break the cacheable
    # prefix immediately after ``system_prompt_stable``. The agent
    # still sees the live, growing message list directly via
    # ``state["messages"]`` passed to the LLM — the system-prompt
    # snapshot here is just for ambient context. Plan block + loop
    # warning still get appended fresh after this stashed block.
    memory_context_stable: str
    # The running summary of what compaction dropped (SPEC §15).
    summary: str
    # Turns this thread started with a user message (SPEC §17).
    turn: int
    # The agent's notes (``agentruntime.scratchpad``): ``[{key, text, outside?}]``.
    scratchpad: list
    # The context line as this turn shows it (SPEC §4); frozen like ``memory_context_stable``.
    context_line_stable: str
    # The notes as this turn shows them; frozen like ``memory_context_stable``.
    scratchpad_stable: str
    # Deferred modules opened on this thread: module name -> its tools (SPEC §27).
    open_modules: dict
    # Epoch seconds and model id of the thread's last model call.
    last_model_call_at: float
    last_model_id: str
    # Results this turn replaced by references at its start (``results.evict``).
    turn_evicted: int
    # Seconds between the previous model call and this turn's start.
    turn_idle_seconds: float
    # This cold turn compacts before its first model call (see compact node).
    cold_fold: bool
    # Prompt-enhancer bookkeeping. When the enhancer node runs on a new
    # user turn, it stashes the proposal here BEFORE calling
    # ``interrupt()`` so the resume (which re-runs the node body from
    # the top) doesn't re-invoke the LLM. Shape:
    # ``{"proposal": str, "original": str, "status": "pending"|"resolved"}``.
    # Cleared to ``{}`` in ``consume_pending`` at new-turn detection.
    prompt_enhancement: dict
    # Message count before which compaction isn't retried after a failed memory save.
    compact_retry_at: int
    # Compactions that failed in a row (SPEC §15).
    compact_failures: int
    # Batches of dropped messages stored whole after compaction gave up (SPEC §15).
    compacted_kept: int


# Loop-protection: hard cap on tool calls per turn. Protects against a
# runaway agent that loops ``cancel_step → add_step → cancel_step`` or
# any similar pattern. When hit, the tools layer injects a synthetic
# ToolMessage telling the agent "tool budget exhausted, finalize with
# what you have"; the next agent iteration produces a prose final
# answer with no tool calls and the turn ends. Generous because real
# work can naturally accumulate calls.
MAX_TOOL_CALLS_PER_TURN = 300

# Wrap-up: the agent gets one last call with tools off to write its answer
# before the runtime's step limit (``EngineLimits.max_steps``) would stop the turn with
# nothing, or the 60-minute run watchdog would kill it. A tools round trip
# costs ~3 steps, so 8 leaves room for the final call and its exit.
WRAP_UP_REMAINING_STEPS = 8
WRAP_UP_AFTER_SECONDS = 25 * 60
