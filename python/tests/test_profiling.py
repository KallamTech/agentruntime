"""The turn profile attributes time to model, tools, host and engine correctly."""

import asyncio
import time

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import tool

from agentruntime.graph import create_agent_runtime
from agentruntime.profiling import (
    TurnProfile,
    current_profile,
    profile_turn,
    segment,
    segment_excluding,
)
from agentruntime.testing import RecordingRunStore, ScriptedChatModel, make_host, tool_call
from agentruntime.threads import MemoryThreadStore


class SlowModel(ScriptedChatModel):
    delay: float = 0.05

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        time.sleep(self.delay)
        return super()._generate(messages, stop, run_manager, **kwargs)


@tool
async def slow_tool() -> str:
    """Takes 80ms."""
    await asyncio.sleep(0.08)
    return "done"


async def test_a_turn_splits_into_model_tool_host_and_engine():
    model = SlowModel(responses=[tool_call("slow_tool", "t1"), AIMessage(content="ok")])
    host = make_host(model, [slow_tool], runs=RecordingRunStore())
    graph = create_agent_runtime(MemoryThreadStore(), host=host)
    config = {"configurable": {"thread_id": "t", "run_id": "r1"}}

    with profile_turn() as profile:
        await graph.ainvoke({"messages": [HumanMessage(content="go")]}, config)
    summary = profile.summary()

    assert summary["segments"]["model"]["count"] == 2
    assert 95 <= summary["model_ms"] < 400
    assert summary["segments"]["tool.slow_tool"]["count"] == 1
    assert 75 <= summary["tool_ms"] < 300
    assert summary["segments"]["host.runs"]["count"] >= 1
    assert summary["segments"]["host.runs"]["ms"] < 50
    for name in ("engine.sanitize", "engine.tokens", "engine.trim", "host.tools", "host.prompts"):
        assert name in summary["segments"], name
    assert 0 <= summary["unattributed_ms"] < summary["wall_ms"]
    assert abs(profile.busy() * 1000 + summary["unattributed_ms"] - summary["wall_ms"]) < 0.01


async def test_profile_reaches_threads_and_tasks_started_inside_the_turn():
    def in_thread():
        with segment("host.thread"):
            return current_profile()

    with profile_turn() as profile:
        seen = await asyncio.to_thread(in_thread)
        await asyncio.create_task(asyncio.sleep(0))
    assert seen is profile
    assert profile.segments["host.thread"]


def test_segments_outside_a_turn_record_nothing():
    with segment("engine.x"):
        pass
    assert current_profile() is None


def test_excluding_subtracts_nested_time():
    with profile_turn() as profile:
        with segment_excluding("host.runs", "tool"):
            with segment("tool"):
                time.sleep(0.03)
            time.sleep(0.01)
    assert profile.total("tool") >= 0.03
    assert 0.005 < profile.total("host.runs") < 0.025


def test_total_matches_whole_names_and_children_only():
    profile = TurnProfile()
    profile.add("tool", 1.0)
    profile.add("toolbox", 5.0)
    profile.add("tool.child", 2.0)
    assert profile.total("tool") == 3.0


async def test_thread_loads_and_saves_are_their_own_category():
    model = ScriptedChatModel(responses=[AIMessage(content="ok")])
    runtime = create_agent_runtime(MemoryThreadStore(), host=make_host(model))
    with profile_turn() as profile:
        await runtime.ainvoke(
            {"messages": [HumanMessage(content="hi")]}, {"configurable": {"thread_id": "t"}}
        )

    names = profile.summary()["segments"]
    assert names["checkpoint.load"]["count"] == 1
    # One per step that changed something; the turn's message rides with the first.
    assert names["checkpoint.save"]["count"] == 2
    assert profile.summary()["checkpoint_ms"] >= 0


def test_busy_counts_overlapping_spans_once():
    profile = TurnProfile()
    profile.add("checkpoint.aput", 2.0, (0.0, 2.0))
    profile.add("checkpoint.aput", 2.0, (1.0, 3.0))
    profile.add("model", 1.0, (5.0, 6.0))
    profile.add("checkpoint.aget_tuple", 0.5, (1.5, 2.0))

    assert profile.busy("checkpoint") == 3.0
    assert profile.busy() == 4.0
    assert profile.total("checkpoint") == 4.5


async def _timed(graph, payload, config):
    from agentruntime.testing import captured_into

    events: list = []
    with captured_into(events):
        await graph.ainvoke(payload, config)
    return [e for e in events if e.get("type") == "run_timing"]


async def test_every_run_reports_its_own_timing():
    model = SlowModel(responses=[tool_call("slow_tool", "t1"), AIMessage(content="ok")])
    graph = create_agent_runtime(MemoryThreadStore(), host=make_host(model, [slow_tool]))

    (timing,) = await _timed(
        graph, {"messages": [HumanMessage(content="go")]}, {"configurable": {"thread_id": "t"}}
    )

    assert (timing["kind"], timing["outcome"]) == ("turn", "finished")
    assert len(timing["model_calls"]) == 2
    assert all(call["ms"] >= 45 for call in timing["model_calls"])
    assert timing["tools"]["slow_tool"]["count"] == 1
    assert 75 <= timing["tools"]["slow_tool"]["ms"] < 300
    assert timing["steps"]["agent"]["count"] == 2 and timing["steps"]["tools"]["count"] == 1
    assert timing["wall_ms"] >= timing["model_ms"] + timing["tool_ms"]
    assert "checkpoint.load" in timing["segments"]


async def test_pauses_resumes_and_failures_are_reported_too(caplog):
    import logging

    from agentruntime.runtime import Resume
    from agentruntime.tools.ask_user import create_ask_user_tool

    model = ScriptedChatModel(
        responses=[tool_call("ask_user", "a1", question="Which?"), AIMessage(content="ok")]
    )
    graph = create_agent_runtime(
        MemoryThreadStore(), host=make_host(model, [create_ask_user_tool()])
    )
    config = {"configurable": {"thread_id": "t", "run_id": "r9"}}

    (paused,) = await _timed(graph, {"messages": [HumanMessage(content="go")]}, config)
    (resumed,) = await _timed(graph, Resume({"response": "that one"}), config)
    assert (paused["kind"], paused["outcome"]) == ("turn", "paused")
    assert (resumed["kind"], resumed["outcome"]) == ("resume", "finished")

    failing = create_agent_runtime(
        MemoryThreadStore(), host=make_host(ScriptedChatModel(responses=[]))
    )
    with caplog.at_level(logging.INFO, logger="agentruntime.runtime"):
        try:
            await failing.ainvoke({"messages": [HumanMessage(content="go")]}, config)
        except AssertionError:
            pass
    line = next(r.getMessage() for r in caplog.records if r.getMessage().startswith("run_timing"))
    assert "thread=t run=r9" in line and '"outcome":"error"' in line


async def test_a_host_profile_around_several_runs_collects_all_of_them():
    model = SlowModel(responses=[AIMessage(content="one"), AIMessage(content="two")])
    graph = create_agent_runtime(MemoryThreadStore(), host=make_host(model))
    config = {"configurable": {"thread_id": "t"}}

    with profile_turn() as outer:
        await graph.ainvoke({"messages": [HumanMessage(content="a")]}, config)
        await graph.ainvoke({"messages": [HumanMessage(content="b")]}, config)

    assert outer.summary()["segments"]["model"]["count"] == 2
    assert len(outer.model_calls) == 2


async def test_the_stream_ends_with_the_timing_and_calls_carry_their_duration():
    model = SlowModel(responses=[AIMessage(content="hello there")])
    graph = create_agent_runtime(MemoryThreadStore(), host=make_host(model))

    items = [
        item
        async for item in graph.astream(
            {"messages": [HumanMessage(content="hi")]}, {"configurable": {"thread_id": "t"}}
        )
    ]

    customs = [payload for kind, payload in items if kind == "custom"]
    assert customs[-1]["type"] == "run_timing"
    window = next(e for e in customs if e["type"] == "context_window")
    assert window["duration_ms"] >= 45
    assert window["first_token_ms"] is None or window["first_token_ms"] <= window["duration_ms"]
