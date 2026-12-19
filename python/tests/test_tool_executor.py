"""``call_tools`` driven directly: loop guards, result shapes, step tracking, sources."""

import asyncio
from contextlib import asynccontextmanager
from typing import Annotated

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import InjectedToolCallId, tool

from agentruntime import graph as graph_mod
from agentruntime.graph import _run_with_tool_heartbeat, _tool_wants_full_tool_call, call_tools
from agentruntime.host import ToolPolicy
from agentruntime.state import MAX_TOOL_CALLS_PER_TURN
from agentruntime.testing import RecordingRunStore, ScriptedChatModel, captured_into, make_host


def _host(tools, **components):
    return make_host(ScriptedChatModel(responses=[]), tools, **components)


def _state(*calls, log=None, **extra):
    message = AIMessage(content="", tool_calls=list(calls))
    return {"messages": [HumanMessage(content="go"), message], "tool_calls": log or [], **extra}


def _call(name, call_id, **args):
    return {"name": name, "args": args, "id": call_id}


@tool
def echo(text: str) -> str:
    """Echo text."""
    return text


@tool
def boom() -> str:
    """Always fails."""
    raise RuntimeError("disk full")


@tool
def picture() -> list:
    """Return content parts."""
    return [
        {"type": "text", "text": "[Document 4, Page 1] a chart"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA"}},
    ]


@tool
def fetch(url: str) -> str:
    """Fetch a page."""
    return f"Read https://example.com/{url} and [Document 2]"


async def _events(coro):
    events: list[dict] = []
    with captured_into(events):
        result = await coro
    return result, events


class TestGuards:
    async def test_same_tool_streak_injects_a_finalize_message(self):
        log = [{"name": "echo", "args": {}, "status": "complete"}] * 15
        result = await call_tools(
            _state(_call("echo", "e1", text="x"), log=log), {}, host=_host([echo])
        )

        assert len(result) == 1
        assert "15 times in a row" in result["messages"][0].content
        assert result["messages"][0].tool_call_id == "e1"

    async def test_budget_exhaustion_injects_a_finalize_message(self):
        log = [
            {"name": f"t{i % 7}", "args": {}, "status": "complete"}
            for i in range(MAX_TOOL_CALLS_PER_TURN)
        ]
        result = await call_tools(
            _state(_call("echo", "e1", text="x"), log=log), {}, host=_host([echo])
        )

        assert result["messages"][0].content.startswith("Tool budget exhausted")

    async def test_repeated_pattern_prefixes_the_status_line(self):
        log = [{"name": n, "args": {}, "status": "complete"} for n in ["a", "b"] * 15]
        (result, events) = await _events(
            call_tools(_state(_call("echo", "e1", text="x"), log=log), {}, host=_host([echo]))
        )

        statuses = [e["text"] for e in events if e.get("type") == "tool_status"]
        assert statuses[0] == "⏳ Still working: echo"
        assert result["messages"][0].content == "x"


class TestResults:
    async def test_tool_errors_are_returned_to_the_model_and_logged_as_failed(self):
        result, events = await _events(
            call_tools(_state(_call("boom", "b1")), {}, host=_host([boom]))
        )

        assert result["messages"][0].content == "Error executing boom: disk full"
        assert result["tool_calls"][-1]["status"] == "failed"
        assert [e["status"] for e in events if e.get("type") == "step_end"] == ["failed"]

    async def test_content_parts_reach_the_model_as_a_list_and_still_cite(self):
        result = await call_tools(_state(_call("picture", "p1")), {}, host=_host([picture]))

        assert isinstance(result["messages"][0].content, list)
        assert [s["document_id"] for s in result["sources"]] == [4]

    async def test_urls_are_only_harvested_from_web_source_tools(self):
        plain = await call_tools(_state(_call("fetch", "f1", url="a")), {}, host=_host([fetch]))
        web = await call_tools(
            _state(_call("fetch", "f1", url="a")),
            {},
            host=_host([fetch], policy=ToolPolicy(web_sources=frozenset({"fetch"}))),
        )

        assert [s["url"] for s in plain["sources"]] == [None]
        assert [s["url"] for s in web["sources"]] == [None, "https://example.com/a"]

    async def test_earlier_sources_are_kept(self):
        prior = [
            {
                "document_id": 9,
                "pages": [1],
                "url": None,
                "title": None,
                "snippet": None,
                "position": 0,
            }
        ]
        result = await call_tools(
            _state(_call("echo", "e1", text="x"), sources=prior), {}, host=_host([echo])
        )

        assert [s["document_id"] for s in result["sources"]] == [9]

    async def test_external_tools_count_as_content_seen(self):
        host = _host([echo], external=frozenset({"echo"}))
        result = await call_tools(_state(_call("echo", "e1", text="x")), {}, host=host)

        assert result["content_seen"] is True


class TestStepTracking:
    async def test_step_events_carry_plan_parent_and_message(self):
        plan = [
            {"id": "s1", "status": "completed"},
            {"id": "s2", "status": "running"},
            {"id": None, "status": "pending"},
        ]
        config = {"configurable": {"assistant_message_id": "m1"}}
        _, events = await _events(
            call_tools(_state(_call("echo", "e1", text="x"), plan=plan), config, host=_host([echo]))
        )

        start = next(e for e in events if e.get("type") == "step_start")
        assert start["parentStepId"] == "s2"
        assert start["messageId"] == "m1"
        assert start["label"] == "echo"

    async def test_without_a_running_row_the_last_plan_row_is_the_parent(self):
        plan = [{"id": "s1", "status": "completed"}, {"id": "s2", "status": "pending"}]
        _, events = await _events(
            call_tools(_state(_call("echo", "e1", text="x"), plan=plan), {}, host=_host([echo]))
        )

        assert next(e for e in events if e.get("type") == "step_start")["parentStepId"] == "s2"

    async def test_a_broken_step_wrapper_still_runs_the_tool_once(self):
        ran: list[str] = []

        @tool
        def count() -> str:
            """Count a call."""
            ran.append("x")
            return "ok"

        class BrokenStore(RecordingRunStore):
            def tool_step(self, **kwargs):
                @asynccontextmanager
                async def step():
                    raise RuntimeError("db down")
                    yield

                return step()

        result = await call_tools(
            _state(_call("count", "c1")),
            {"configurable": {"run_id": "r1"}},
            host=_host([count], runs=BrokenStore()),
        )

        assert ran == ["x"]
        assert result["messages"][0].content == "ok"

    async def test_a_wrapper_failure_after_the_tool_ran_does_not_rerun_it(self):
        ran: list[str] = []

        @tool
        def count() -> str:
            """Count a call."""
            ran.append("x")
            return "ok"

        class FailsOnExit(RecordingRunStore):
            def tool_step(self, **kwargs):
                @asynccontextmanager
                async def step():
                    yield
                    raise RuntimeError("finalize failed")

                return step()

        await call_tools(
            _state(_call("count", "c1")),
            {"configurable": {"run_id": "r1"}},
            host=_host([count], runs=FailsOnExit()),
        )

        assert ran == ["x"]


class TestHelpers:
    def test_detects_tools_that_want_their_call_id(self):
        @tool
        def needs_id(x: str, tool_call_id: Annotated[str, InjectedToolCallId]) -> str:
            """Needs the call id."""
            return x

        class NoSchema:
            args_schema = None

        assert _tool_wants_full_tool_call(needs_id) is True
        assert _tool_wants_full_tool_call(echo) is False
        assert _tool_wants_full_tool_call(NoSchema()) is False

    async def test_heartbeat_repeats_the_status_while_a_tool_runs(self):
        pushed: list[dict] = []

        async def push(event):
            pushed.append(event)
            if len(pushed) == 1:
                raise RuntimeError("client gone")

        async def slow():
            await asyncio.sleep(0.05)
            return "done"

        result = await _run_with_tool_heartbeat(
            slow, header_text="Reading", sse_push=push, step_id="s1", message_id="m1", interval=0.01
        )

        assert result == "done"
        assert len(pushed) >= 2
        assert pushed[-1] == {
            "type": "tool_status",
            "text": "⏳ Reading",
            "stepId": "s1",
            "messageId": "m1",
        }

    def test_pausing_sort_keeps_order_within_groups(self):
        calls = [_call("ask_user", "q1"), _call("a", "1"), _call("ask_user", "q2"), _call("b", "2")]
        ordered = graph_mod._sorted_tool_calls_hitl_last(calls, lambda n: n == "ask_user")

        assert [c["id"] for c in ordered] == ["1", "2", "q1", "q2"]
        assert graph_mod._sorted_tool_calls_hitl_last([], lambda n: True) == []
