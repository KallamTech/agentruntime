"""Tests for tool_call / ToolMessage pairing sanitizer."""

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from agentruntime.message_sanitize import sanitize_tool_pairs


def _ai_with_tool_calls(*calls: tuple[str, str]) -> AIMessage:
    """``calls`` is a list of (tool_call_id, tool_name) tuples."""
    return AIMessage(
        content="",
        tool_calls=[{"id": tc_id, "name": name, "args": {}} for tc_id, name in calls],
    )


def test_sanitize_passthrough_when_all_pairs_present():
    msgs = [
        HumanMessage(content="hi"),
        _ai_with_tool_calls(("c1", "search")),
        ToolMessage(content="result", name="search", tool_call_id="c1"),
        AIMessage(content="done"),
    ]
    out = sanitize_tool_pairs(msgs)
    assert len(out) == len(msgs)
    assert out[2].tool_call_id == "c1"


def test_sanitize_inserts_missing_tool_message():
    msgs = [
        HumanMessage(content="hi"),
        _ai_with_tool_calls(("c1", "search"), ("c2", "fetch")),
        ToolMessage(content="result", name="search", tool_call_id="c1"),
        HumanMessage(content="follow-up"),
    ]
    out = sanitize_tool_pairs(msgs)
    # original + 1 synth for c2
    assert len(out) == len(msgs) + 1
    synth = out[3]
    assert isinstance(synth, ToolMessage)
    assert synth.tool_call_id == "c2"
    assert synth.name == "fetch"
    assert isinstance(out[4], HumanMessage)


def test_sanitize_inserts_when_no_tool_messages_at_all_cross_turn():
    """Cross-turn orphan: AIMessage(tool_calls) sits BEFORE the latest
    HumanMessage — a prior turn was cut off (cancel mid-tool, etc.).
    Sanitize so the next invoke doesn't trip Gemini's pairing check.
    """
    msgs = [
        HumanMessage(content="hi"),
        _ai_with_tool_calls(("c1", "search"), ("c2", "fetch")),
        HumanMessage(content="new turn"),
    ]
    out = sanitize_tool_pairs(msgs)
    assert len(out) == 5
    assert isinstance(out[2], ToolMessage)
    assert isinstance(out[3], ToolMessage)
    assert {out[2].tool_call_id, out[3].tool_call_id} == {"c1", "c2"}
    assert isinstance(out[4], HumanMessage)


def test_sanitize_seals_abandoned_hitl_orphan_by_default():
    """Regression: HITL abandonment.

    User was shown ``ask_user``, closed the tab / watchdog fired /
    started a fresh turn. Next agent invoke sees an orphan HITL
    tool_call and no live interrupt owns it. It MUST be sealed —
    OpenAI 400s otherwise ("No tool output found for function call"),
    and every retry re-sends the same corrupt tail.

    See incident 2026-07-20 session 225 (call_ldV8ZbwwkCWoDPQfvMlcxygQ).
    """
    msgs = [
        HumanMessage(content="please draft a plan"),
        _ai_with_tool_calls(("call_ask_user_1", "ask_user")),
        HumanMessage(content="actually forget that, do this instead"),
    ]
    out = sanitize_tool_pairs(msgs)
    # AI + synth ToolMessage + new Human
    assert len(out) == 4
    synth = out[2]
    assert isinstance(synth, ToolMessage)
    assert synth.tool_call_id == "call_ask_user_1"
    assert synth.name == "ask_user"
    assert synth.status == "error"


def test_sanitize_preserves_live_interrupt_by_id():
    """When the caller can prove an interrupt is currently paused
    (via ``live_interrupt_ids``), that specific orphan is preserved
    so the resume path can attach the real ToolMessage.
    """
    msgs = [
        HumanMessage(content="please draft a plan"),
        _ai_with_tool_calls(("call_ask_user_1", "ask_user")),
    ]
    out = sanitize_tool_pairs(msgs, live_interrupt_ids={"call_ask_user_1"})
    assert len(out) == 2
    assert isinstance(out[1], AIMessage)
    assert out[1].tool_calls


def test_sanitize_seals_hitl_orphan_when_not_in_live_set():
    """A HITL tool_call id NOT in the live-interrupt set is stale
    (abandoned by the user) and must be sealed.
    """
    msgs = [
        HumanMessage(content="please draft a plan"),
        _ai_with_tool_calls(("call_stale_hitl", "ask_user")),
    ]
    out = sanitize_tool_pairs(msgs, live_interrupt_ids={"some_other_id"})
    assert len(out) == 3
    assert isinstance(out[2], ToolMessage)
    assert out[2].tool_call_id == "call_stale_hitl"


def test_sanitize_mixed_live_and_stale_hitl():
    """Two HITL orphans: one live, one abandoned. Repair only the
    abandoned one.
    """
    msgs = [
        HumanMessage(content="first turn"),
        _ai_with_tool_calls(("c_abandoned", "ask_user")),
        HumanMessage(content="second turn"),
        _ai_with_tool_calls(("c_live", "propose_plan")),
    ]
    out = sanitize_tool_pairs(msgs, live_interrupt_ids={"c_live"})
    # original 4 + 1 synth for c_abandoned, NONE for c_live
    assert len(out) == 5
    synth_ids = [m.tool_call_id for m in out if isinstance(m, ToolMessage)]
    assert synth_ids == ["c_abandoned"]
    final_ai = out[-1]
    assert isinstance(final_ai, AIMessage)
    assert final_ai.tool_calls[0]["id"] == "c_live"


def test_sanitize_handles_empty():
    assert sanitize_tool_pairs([]) == []


def test_sanitize_handles_empty_live_iterable():
    """An empty iterable is equivalent to None — every orphan sealed."""
    msgs = [
        HumanMessage(content="hi"),
        _ai_with_tool_calls(("c1", "ask_user")),
    ]
    out = sanitize_tool_pairs(msgs, live_interrupt_ids=[])
    assert len(out) == 3
    assert isinstance(out[2], ToolMessage)
