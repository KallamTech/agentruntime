"""``EngineLimits`` reach every place that used to read a module constant."""

from unittest.mock import patch

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool

from agentruntime.graph import call_tools
from agentruntime.host import EngineLimits
from agentruntime.routing import route_after_check_pending, should_compact
from agentruntime.testing import ScriptedChatModel, make_host


@tool
def echo(text: str) -> str:
    """Echo."""
    return text


def _batch(log):
    call = AIMessage(content="", tool_calls=[{"name": "echo", "args": {"text": "x"}, "id": "e1"}])
    return {"messages": [HumanMessage(content="go"), call], "tool_calls": log}


async def test_streak_and_budget_follow_the_host():
    host = make_host(
        ScriptedChatModel(responses=[]), [echo], limits=EngineLimits(same_tool_streak=2)
    )
    log = [{"name": "echo", "args": {}, "status": "complete"}] * 2
    streak = await call_tools(_batch(log), {}, host=host)
    assert "2 times in a row" in streak["messages"][0].content

    host = make_host(ScriptedChatModel(responses=[]), [echo], limits=EngineLimits(max_tool_calls=1))
    budget = await call_tools(
        _batch([{"name": "other", "args": {}, "status": "complete"}]), {}, host=host
    )
    assert budget["messages"][0].content.startswith("Tool budget exhausted")


async def test_heartbeat_interval_follows_the_host():
    host = make_host(
        ScriptedChatModel(responses=[]), [echo], limits=EngineLimits(tool_heartbeat_seconds=0.25)
    )
    with patch("agentruntime.graph._run_with_tool_heartbeat") as beat:
        beat.return_value = ("x", False)
        await call_tools(_batch([]), {}, host=host)
    assert beat.call_args.kwargs["interval"] == 0.25


def test_compaction_threshold_follows_the_host():
    messages = [HumanMessage(content="word " * 400, id=f"h{i}") for i in range(6)]
    small = EngineLimits(compact_threshold_tokens=500, keep_tokens=300)

    assert should_compact({"messages": messages}) == "agent"
    assert should_compact({"messages": messages}, small) == "compact"
    tail = [
        AIMessage(content="", tool_calls=[{"name": "e", "args": {}, "id": "1"}]),
        ToolMessage(content="x", tool_call_id="1"),
    ]
    assert route_after_check_pending({"messages": messages + tail}, small) == "compact"
