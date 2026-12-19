"""Conditional-edge routers + small routing helpers for the agent graph."""

import logging

from langchain_core.messages import AIMessage

from agentruntime.compaction import should_compact as _over_budget
from agentruntime.compaction import total_tokens
from agentruntime.host import EngineLimits
from agentruntime.profiling import segment
from agentruntime.state import ChatState

_DEFAULT_LIMITS = EngineLimits()

log = logging.getLogger(__name__)


def should_compact(state: ChatState, limits: EngineLimits = _DEFAULT_LIMITS) -> str:
    """Token-based compaction trigger.

    Routes to the ``compact`` node only when the message window
    exceeds ``limits.compact_threshold_tokens``
    AND a tool-pair-safe cut point exists. Otherwise routes straight
    to the agent node.
    """
    if state.get("cold_fold"):
        log.info("route:_should_compact -> compact (cold turn, rested history still large)")
        return "compact"
    messages = list(state.get("messages") or [])
    if len(messages) < (state.get("compact_retry_at") or 0) and (
        limits.compact_now_tokens is None or total_tokens(messages) < limits.compact_now_tokens
    ):
        log.info("route:_should_compact -> agent (backing off after a failed compaction)")
        return "agent"
    with segment("engine.tokens"):
        do_compact, _cut = _over_budget(
            messages,
            threshold=limits.compact_threshold_tokens,
            keep_token_budget=limits.keep_tokens,
        )
    route = "compact" if do_compact else "agent"
    log.info(
        "route:_should_compact -> %s (messages=%d do_compact=%s)",
        route,
        len(messages),
        do_compact,
    )
    return route


def resolve_effort(configurable: dict) -> str:
    """``"fast"`` or ``"thinking"`` from ``configurable["effort"]``.

    Anything else falls through to ``"thinking"`` — better to over-think
    than to silently skip the plan when the caller sends a typo.
    """
    raw = configurable.get("effort")
    if not isinstance(raw, str):
        return "thinking"
    value = raw.strip().lower()
    if value == "fast":
        return "fast"
    return "thinking"


def route_after_consume_pending(
    state: ChatState, config, *, can_enhance: bool, limits: EngineLimits = _DEFAULT_LIMITS
) -> str:
    """Route out of ``consume_pending``.

    Three destinations:

    - ``"enhance"``: the host has an enhancer and the ``prompt_enhancer``
      feature flag is on — go through the prompt-enhancer
      propose + ask pair before the agent.
    - ``"compact"``: flag off AND the window is over-budget — compact
      first, then agent.
    - ``"agent"``: flag off, no compact needed — straight to the agent.

    Keeping the flag-gate on the route (not the step body) means
    disabled turns don't pay for two extra step saves.
    """
    configurable = (config or {}).get("configurable", {}) if config else {}
    features = configurable.get("features") or {}
    if can_enhance and features.get("prompt_enhancer"):
        log.info(
            "route:_route_after_consume_pending -> enhance (session=%s prompt_enhancer=True)",
            configurable.get("session_id"),
        )
        return "enhance"
    route = should_compact(state, limits)
    log.info(
        "route:_route_after_consume_pending -> %s (session=%s prompt_enhancer=False)",
        route,
        configurable.get("session_id"),
    )
    return route


def route_after_agent(state: ChatState, config=None) -> str:
    """Continue the ReAct loop if there are tool calls, else end the turn.

    Single-agent architecture: the agent itself decides when to stop
    by emitting a response with no tool calls. No replan/critic/
    advance_step routing — those are all handled by the agent's tool
    choices.

    A user message that arrived during the final answer is not lost: the
    runtime does not end a run while its inbox holds messages, and carries
    on at ``check_pending`` with them.
    """
    messages = state.get("messages") or []
    if not messages:
        log.info("route:_route_after_agent -> end (empty messages)")
        return "end"
    last_message = messages[-1]
    tool_calls = _calls_of(last_message)
    if tool_calls:
        tool_names = [tc.get("name", "?") for tc in tool_calls]
        log.info(
            "route:_route_after_agent -> tools (%d call(s): %s)",
            len(tool_calls),
            tool_names,
        )
        return "tools"
    content = getattr(last_message, "content", "") or ""
    log.info(
        "route:_route_after_agent -> end (last_msg=%s content_len=%d)",
        type(last_message).__name__,
        len(str(content)),
    )
    return "end"


def route_after_check_pending(state: ChatState, limits: EngineLimits = _DEFAULT_LIMITS) -> str:
    """After draining mid-turn messages: carry on, or end if the drain delivered nothing.

    ``check_pending`` follows either a tools batch (tail is a ToolMessage) or
    a final answer that had a message queued behind it. If that queue held
    nothing deliverable, the tail is still the answer and the turn is over;
    going back to the agent would make it answer itself.
    """
    messages = state.get("messages") or []
    last = messages[-1] if messages else None
    if isinstance(last, AIMessage) and not _calls_of(last):
        log.info("route:check_pending -> end (nothing delivered after the final answer)")
        return "end"
    return should_compact(state, limits)


def _calls_of(message) -> list:
    return list(getattr(message, "tool_calls", None) or []) + list(
        getattr(message, "invalid_tool_calls", None) or []
    )
