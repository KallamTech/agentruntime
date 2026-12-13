"""Ensure AIMessage(tool_calls) / ToolMessage pairing before model invoke.

Gemini hard-rejects any history where
an ``AIMessage`` with ``N`` tool_calls is not immediately followed by
exactly ``N`` matching ``ToolMessage`` parts in the same turn. OpenAI's
Chat Completions API rejects any orphan tool_call with 400
``No tool output found for function call call_XXX``. Anthropic
tolerates stragglers; the other two do not.

Pairings can drift out of sync in a few places we don't fully control:

* user cancels mid-tool — the AI message is saved before the
  tools node finishes writing every ``ToolMessage``;
* server / event-loop interruption between two sequential tool calls
  in the same node invocation;
* HITL abandonment — the run pauses at ``ask_user`` / ``propose_plan``
  and the user closes the tab or starts a fresh turn instead of
  resuming. The AIMessage with the HITL tool_call stays in the thread forever
  and every subsequent invoke re-sends the orphan;
* future bugs in the tools node that early-return.

This module fills in the gaps with synthetic ``ToolMessage`` entries
so the model always sees a well-formed conversation, regardless of how
the thread got into its current shape.

Live-interrupt safety
---------------------
When ``sanitize_tool_pairs`` is called while an interrupt is actually
paused (e.g. from a diagnostic path that peeks at pre-resume state),
the caller should pass ``live_interrupt_ids`` — the tool_call_ids of
the pending pause. Those specific
orphans are preserved so the resume path can attach the real
``ToolMessage`` with the user's reply.

The default (``live_interrupt_ids=None``) treats every orphan as stale
and seals it. This is correct for the primary caller, ``agent_node``:
if the agent is executing, no pause is open (a pause lives in the
tools step, and the run does not reach ``agent_node`` until it is answered).
"""

from __future__ import annotations

import logging
from typing import Iterable, Optional

from langchain_core.messages import AIMessage, BaseMessage, ToolMessage

log = logging.getLogger(__name__)

# Both placeholders tell the model what happened to a call that never got a result.
ABANDONED_HITL_PLACEHOLDER = (
    "<the user did not respond to this prompt; the interrupt was abandoned "
    "(session ended, tab closed, or user moved on). Treat as cancelled and "
    "continue with whatever comes next in the conversation>"
)

INTERRUPTED_PLACEHOLDER = (
    "<tool call was interrupted before a result was produced (server restart, "
    "run cancel, or upstream failure); treat as no output and continue>"
)

# Closes a turn a new message found unfinished.
CUT_OFF_NOTE = (
    "<this answer was cut off before it finished. Answer the user's next message; "
    "carry on with the earlier request only if they ask>"
)
# Ends an unfinished turn when what comes next is a delivery (SPEC §6.2), not the user.
CUT_OFF_DELIVERY_NOTE = (
    "<this answer was cut off before it finished. What follows is a result that arrived "
    "for this conversation, not a new request; carry on with the earlier request only if "
    "the user asks>"
)

# Tools that pause the graph via ``interrupt()``, unless the host's
# ``ToolPolicy.pausing`` says otherwise. Only picks the placeholder wording —
# pairing repair is id-based, not name-based.
PAUSING_TOOLS = frozenset({"ask_user"})


def placeholder_for(tool_name: str, pausing_tools: frozenset[str] = PAUSING_TOOLS) -> str:
    return ABANDONED_HITL_PLACEHOLDER if tool_name in pausing_tools else INTERRUPTED_PLACEHOLDER


def tool_calls_of(msg: AIMessage) -> list[dict]:
    """Every call the provider will see on this message, parsed or not.

    Calls whose arguments weren't valid JSON land in ``invalid_tool_calls``
    but are still sent back as assistant tool calls, so they need a reply too.
    """
    return [
        *(getattr(msg, "tool_calls", None) or []),
        *(getattr(msg, "invalid_tool_calls", None) or []),
    ]


def _find_orphans(messages: list[BaseMessage]) -> list[tuple[str, str]]:
    """Return ``[(tool_call_id, tool_name), ...]`` for every orphan.

    An orphan is a ``tool_call`` on an ``AIMessage`` with no matching
    ``ToolMessage`` in the contiguous run that immediately follows it.
    """
    orphans: list[tuple[str, str]] = []
    n = len(messages)
    i = 0
    while i < n:
        msg = messages[i]
        if isinstance(msg, AIMessage) and tool_calls_of(msg):
            expected: list[tuple[str, str]] = []
            for tc in tool_calls_of(msg):
                tc_id = tc.get("id")
                if not tc_id:
                    continue
                expected.append((str(tc_id), str(tc.get("name") or "unknown")))
            seen: set[str] = set()
            j = i + 1
            while j < n and isinstance(messages[j], ToolMessage):
                tm_id = getattr(messages[j], "tool_call_id", None)
                if tm_id:
                    seen.add(str(tm_id))
                j += 1
            for tc_id, tc_name in expected:
                if tc_id not in seen:
                    orphans.append((tc_id, tc_name))
            i = j
            continue
        i += 1
    return orphans


def _tool_call_ids(msg: AIMessage) -> list[str]:
    return [str(tc["id"]) for tc in tool_calls_of(msg) if tc.get("id")]


def _tool_call_name(msg: AIMessage, tc_id: str) -> str:
    for tc in tool_calls_of(msg):
        if tc.get("id") == tc_id:
            return str(tc.get("name") or "unknown")
    return "unknown"


def sanitize_tool_pairs(
    messages: list[BaseMessage],
    live_interrupt_ids: Optional[Iterable[str]] = None,
    pausing_tools: frozenset[str] = PAUSING_TOOLS,
) -> list[BaseMessage]:
    """Return a copy of ``messages`` with orphan tool_calls paired.

    Walks forward. When an ``AIMessage`` carries ``tool_calls``, we
    scan the contiguous ``ToolMessage`` run that follows it and synth a
    placeholder ``ToolMessage`` for any ``tool_call_id`` that's
    missing. Originals (including their order) are preserved; we only
    *append* missing pairs immediately after the existing ones for that
    AI message.

    Args:
        messages: The message history to sanitize.
        live_interrupt_ids: Optional set of tool_call_ids that are
            owned by the pending pause. Only those
            specific orphans are preserved (the resume path will attach
            the real ``ToolMessage``). When ``None`` (default), every
            orphan is sealed with a placeholder — the correct choice
            for callers that run outside a paused window (agent_node,
            a new turn closing out the previous run, etc.).

    Out-of-order ``ToolMessage`` entries that don't belong to any
    immediately-preceding ``AIMessage`` with tool_calls are kept as-is
    — they're not the failure mode we're guarding against, and dropping
    them silently would hide a real bug.
    """
    if not messages:
        return messages

    live_ids: frozenset[str] = frozenset(str(i) for i in (live_interrupt_ids or ()))

    out: list[BaseMessage] = []
    i = 0
    n = len(messages)
    repaired = 0
    skipped_live = 0

    while i < n:
        msg = messages[i]
        out.append(msg)

        if isinstance(msg, AIMessage) and tool_calls_of(msg):
            expected_ids = _tool_call_ids(msg)
            seen_ids: set[str] = set()
            j = i + 1
            while j < n and isinstance(messages[j], ToolMessage):
                out.append(messages[j])
                tc_id = getattr(messages[j], "tool_call_id", None)
                if tc_id:
                    seen_ids.add(str(tc_id))
                j += 1

            missing = [tc_id for tc_id in expected_ids if tc_id not in seen_ids]
            for tc_id in missing:
                tool_name = _tool_call_name(msg, tc_id)
                if tc_id in live_ids:
                    # A GraphInterrupt is currently paused on this
                    # exact tool_call. Leave it alone — resume will
                    # attach the real ToolMessage.
                    skipped_live += 1
                    continue

                log.warning(
                    "sanitize_tool_pairs: orphan tool_call for tool=%r tc_id=%s "
                    "— synthesizing placeholder (checkpoint had an unpaired "
                    "tool_call and no live interrupt owns it)",
                    tool_name,
                    tc_id,
                )
                out.append(
                    ToolMessage(
                        content=placeholder_for(tool_name, pausing_tools),
                        name=tool_name,
                        tool_call_id=tc_id,
                        status="error",
                    )
                )
                repaired += 1

            i = j
            continue

        i += 1

    if repaired:
        log.warning(
            "sanitize_tool_pairs: synthesized %d placeholder ToolMessage(s) "
            "for orphan tool_call ids — checkpoint had unpaired tool calls",
            repaired,
        )
    if skipped_live:
        log.debug(
            "sanitize_tool_pairs: left %d live interrupt tool_call(s) untouched",
            skipped_live,
        )

    return out
