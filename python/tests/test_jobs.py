"""Background jobs: a call that returns at once, a run that waits for its result
and answers messages meanwhile, and jobs that stop, fail or outlive their process."""

import asyncio
import os

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool

from agentruntime.graph import create_agent_runtime
from agentruntime.host import EngineLimits, ToolPolicy
from agentruntime.jobs import STARTED
from agentruntime.runtime import Resume, RunStopRequested
from agentruntime.streaming import emit_event
from agentruntime.testing import CHAT_POLICY, ScriptedChatModel, captured_into, make_host
from agentruntime.threads import DONE, STOPPED, MemoryThreadStore
from agentruntime.tools.ask_user import create_ask_user_tool

CONFIG = {"configurable": {"thread_id": "t"}}


def _turn(text="go"):
    return {"messages": [HumanMessage(content=text)]}


def _call(name, call_id, **args):
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id}])


def _policy(*background):
    return ToolPolicy(**{**CHAT_POLICY.__dict__, "background": frozenset(background)})


class Gate:
    """A background tool that ends when the test opens it."""

    def __init__(self, result="the report"):
        self.opened = asyncio.Event()
        self.started = 0
        self.result = result
        gate = self

        @tool
        async def research(topic: str) -> str:
            """Research a topic."""
            gate.started += 1
            emit_event({"type": "tool_status", "text": "inside the job"})
            emit_event({"type": "usage", "task": "research", "model": "m", "input_tokens": 3})
            await gate.opened.wait()
            return f"{gate.result} on {topic}"

        self.tool = research


def _runtime(model, tools, *background, threads=None, limits=None, owner=None):
    host = make_host(model, tools, policy=_policy(*background))
    if limits is not None:
        host = make_host(model, tools, policy=_policy(*background), limits=limits)
    return create_agent_runtime(threads or MemoryThreadStore(), host=host, owner=owner)


def _texts(messages):
    return [m.content for m in messages if isinstance(m, HumanMessage)]


def _reports(values):
    """The delivered job results, in order."""
    return [
        m.content
        for m in values["messages"]
        if m.type == "tool" and m.additional_kwargs.get("job_id")
    ]


async def _until(predicate, timeout=5.0):
    async def poll():
        while not predicate():
            await asyncio.sleep(0.01)

    await asyncio.wait_for(poll(), timeout)


async def test_the_run_waits_for_its_job_and_answers_with_the_result():
    gate = Gate()
    model = ScriptedChatModel(
        responses=[
            _call("research", "c1", topic="liens"),
            AIMessage(content="I started the research."),
            AIMessage(content="Here is what it found."),
        ]
    )
    runtime = _runtime(model, [gate.tool], "research")
    events: list = []
    with captured_into(events):
        run = asyncio.create_task(runtime.ainvoke(_turn(), CONFIG))
        await _until(lambda: any(e.get("type") == "jobs_waiting" for e in events))
        assert not run.done()
        assert [j["id"] for j in await runtime.waiting_for(CONFIG)] == ["c1"]
        gate.opened.set()
        values = await run

    assert await runtime.waiting_for(CONFIG) == []
    assert values["messages"][2].content == STARTED.format(id=_job_id(values))
    assert values["messages"][3].content == "I started the research."
    call, delivered = values["messages"][4:6]
    # Delivered as a call/result pair in the job's tool's name.
    assert call.tool_calls == [
        {"name": "research", "args": {"job": "c1"}, "id": "c1_result", "type": "tool_call"}
    ]
    assert isinstance(delivered, ToolMessage) and delivered.tool_call_id == "c1_result"
    assert delivered.content.startswith(f"[Background job {_job_id(values)} (research) finished]")
    assert "The job: research\nThe user can't see this result." in delivered.content
    assert "the report on liens" in delivered.content
    assert values["messages"][-1].content == "Here is what it found."
    assert values["jobs"] == []
    assert (await runtime.run_of(CONFIG)).state == DONE

    kinds = [e["type"] for e in events]
    assert kinds.index("jobs_waiting") < kinds.index("job_delivered")
    assert {"type": "model_start", "phase": "job"} in events
    # The job's own status stays out of the stream; its usage is billed.
    assert not any(e.get("text") == "inside the job" for e in events)
    assert any(e.get("type") == "usage" for e in events)


def _job_id(values):
    return next(
        m.additional_kwargs["job_id"]
        for m in values["messages"]
        if m.additional_kwargs.get("job_id")
    )


async def test_a_message_sent_while_it_waits_is_answered_before_the_job_ends():
    gate = Gate()
    model = ScriptedChatModel(
        responses=[
            _call("research", "c1", topic="liens"),
            AIMessage(content="Started."),
            AIMessage(content="Still on it; the hearing is on Monday."),
            AIMessage(content="The research is done."),
        ]
    )
    runtime = _runtime(model, [gate.tool], "research")
    events: list = []
    with captured_into(events):
        run = asyncio.create_task(runtime.ainvoke(_turn(), CONFIG))
        await _until(lambda: any(e.get("type") == "jobs_waiting" for e in events))
        assert await runtime.send(CONFIG, {"id": "i1", "message": "When is the hearing?"})
        await _until(lambda: len(model.calls) == 3)
        assert not run.done()
        gate.opened.set()
        values = await run

    replies = [m.content for m in values["messages"] if isinstance(m, AIMessage) and m.content]
    assert replies == [
        "Started.",
        "Still on it; the hearing is on Monday.",
        "The research is done.",
    ]
    assert [e["type"] for e in events].count("jobs_waiting") == 2


async def test_stop_while_waiting_cancels_the_job_and_the_next_turn_hears_of_it():
    gate = Gate()
    model = ScriptedChatModel(
        responses=[
            _call("research", "c1", topic="liens"),
            AIMessage(content="Started."),
            AIMessage(content="Understood."),
        ]
    )
    runtime = _runtime(model, [gate.tool], "research")
    events: list = []
    with captured_into(events):
        run = asyncio.create_task(runtime.ainvoke(_turn(), CONFIG))
        await _until(lambda: any(e.get("type") == "jobs_waiting" for e in events))
        assert await runtime.request_stop(CONFIG, (await runtime.run_of(CONFIG)).id)
        with pytest.raises(RunStopRequested):
            await run
    assert (await runtime.run_of(CONFIG)).state == STOPPED

    values = await runtime.ainvoke(_turn("next"), CONFIG)
    assert "The user stopped it." in _reports(values)[0]
    assert _texts(values["messages"])[-1] == "next"
    assert values["jobs"] == []


async def test_a_job_the_thread_lists_but_no_process_holds_is_reported_lost():
    gate = Gate()
    threads = MemoryThreadStore()
    model = ScriptedChatModel(
        responses=[_call("research", "c1", topic="liens"), AIMessage(content="Started.")]
    )
    first = _runtime(model, [gate.tool], "research", threads=threads, owner="pod-a")
    events: list = []
    with captured_into(events):
        run = asyncio.create_task(first.ainvoke(_turn(), CONFIG))
        await _until(lambda: any(e.get("type") == "jobs_waiting" for e in events))
        run.cancel()
        first.shutdown()
        with pytest.raises(asyncio.CancelledError):
            await run

    model.responses.append(AIMessage(content="It was cut off; starting again would help."))
    second = _runtime(model, [gate.tool], "research", threads=threads, owner="pod-b")
    values = await second.ainvoke(None, CONFIG)
    delivered = _reports(values)[-1]
    assert "failed]" in delivered and "when the run it belonged to ended" in delivered
    assert values["messages"][-1].content == "It was cut off; starting again would help."
    assert values["jobs"] == []


async def test_a_tool_with_a_background_argument_runs_in_the_background_only_when_asked():
    calls = []

    @tool
    async def delegate(request: str, background: bool = False) -> str:
        """Hand work over."""
        calls.append(background)
        return f"did {request}"

    model = ScriptedChatModel(
        responses=[
            _call("delegate", "c1", request="a"),
            AIMessage(content="first"),
        ]
    )
    runtime = _runtime(model, [delegate], "delegate")
    values = await runtime.ainvoke(_turn(), CONFIG)
    assert values["messages"][2].content == "did a"
    assert not values.get("jobs")

    model.responses += [
        _call("delegate", "c2", request="b", background=True),
        AIMessage(content="done"),
        AIMessage(content="reported"),
    ]
    values = await runtime.ainvoke(_turn("again"), CONFIG)
    started = next(m for m in values["messages"] if getattr(m, "tool_call_id", None) == "c2")
    assert started.content.startswith("Started as background job")
    assert "did b" in _reports(values)[-1]
    assert calls == [False, True]


async def test_jobs_past_the_limit_are_refused():
    gate = Gate()
    model = ScriptedChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "research", "args": {"topic": t}, "id": f"c{t}"} for t in "ab"
                ],
            ),
            AIMessage(content="One started."),
            AIMessage(content="Done."),
        ]
    )
    runtime = _runtime(model, [gate.tool], "research", limits=EngineLimits(max_jobs=1))
    events: list = []
    with captured_into(events):
        run = asyncio.create_task(runtime.ainvoke(_turn(), CONFIG))
        await _until(lambda: any(e.get("type") == "jobs_waiting" for e in events))
        gate.opened.set()
        values = await run
    assert values["messages"][2].content.startswith("Started as background job")
    assert values["messages"][3].content.startswith("Not started: 1 background jobs are open")
    assert gate.started == 1


async def test_a_pause_stops_the_jobs_and_the_resumed_run_hears_why():
    gate = Gate()
    model = ScriptedChatModel(
        responses=[
            _call("research", "c1", topic="liens"),
            _call("ask_user", "q1", question="Which year?"),
            AIMessage(content="Noted; I'll start the research again."),
        ]
    )
    runtime = _runtime(model, [gate.tool, create_ask_user_tool()], "research")
    await runtime.ainvoke(_turn(), CONFIG)
    assert (await runtime.aget_state(CONFIG)).pending is not None
    await _until(lambda: not runtime._jobs["t"].running)

    values = await runtime.ainvoke(Resume({"response": "2023"}), CONFIG)
    assert "paused for the user's answer" in _reports(values)[-1]
    assert values["messages"][-1].content == "Noted; I'll start the research again."
    assert values["jobs"] == []
    assert "t" not in runtime._jobs


async def test_a_job_started_beside_a_pause_is_reported_when_a_new_message_answers():
    gate = Gate()
    model = ScriptedChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "research", "args": {"topic": "liens"}, "id": "c1"},
                    {"name": "ask_user", "args": {"question": "Which year?"}, "id": "q1"},
                ],
            ),
            AIMessage(content="Understood."),
        ]
    )
    runtime = _runtime(model, [gate.tool, create_ask_user_tool()], "research")
    await runtime.ainvoke(_turn(), CONFIG)
    assert (await runtime.aget_state(CONFIG)).pending is not None

    values = await runtime.ainvoke(_turn("Never mind, use 2024."), CONFIG)
    reports = _reports(values)
    assert len(reports) == 1 and "paused for the user's answer" in reports[0]
    assert values["messages"][-1].content == "Understood."
    assert values["jobs"] == []


async def test_resuming_on_another_process_reports_the_jobs_stopped_and_does_not_hang():
    gate = Gate()
    threads = MemoryThreadStore()
    model = ScriptedChatModel(
        responses=[
            _call("research", "c1", topic="liens"),
            _call("ask_user", "q1", question="Which year?"),
            AIMessage(content="Starting it again would help."),
        ]
    )
    tools = [gate.tool, create_ask_user_tool()]
    first = _runtime(model, tools, "research", threads=threads, owner="pod-a")
    await first.ainvoke(_turn(), CONFIG)
    await _until(lambda: not first._jobs["t"].running)

    second = _runtime(model, tools, "research", threads=threads, owner="pod-b")
    values = await asyncio.wait_for(second.ainvoke(Resume("2023"), CONFIG), 5)
    assert "when the run it belonged to ended" in _reports(values)[-1]
    assert values["jobs"] == []


async def test_a_job_that_ignores_its_cancellation_ends_once():
    from agentruntime.jobs import Jobs

    jobs = Jobs()
    release = asyncio.Event()

    async def stubborn():
        try:
            await asyncio.sleep(10)
        except asyncio.CancelledError:
            await release.wait()
            return "finished anyway"

    jobs.start(
        "j1", "stubborn", stubborn, seconds=60, stall_seconds=None, sources=list, tainted=False
    )
    await asyncio.sleep(0)
    jobs.stop("The user stopped it.")
    release.set()
    await asyncio.sleep(0.05)
    assert [(f.id, f.content) for f in jobs.finished] == [("j1", "The user stopped it.")]


async def test_a_job_that_runs_too_long_is_stopped():
    gate = Gate()
    model = ScriptedChatModel(
        responses=[
            _call("research", "c1", topic="liens"),
            AIMessage(content="Started."),
            AIMessage(content="It took too long."),
        ]
    )
    runtime = _runtime(model, [gate.tool], "research", limits=EngineLimits(job_seconds=0.05))
    values = await runtime.ainvoke(_turn(), CONFIG)
    assert "ran longer than" in _reports(values)[-1]
    assert values["messages"][-1].content == "It took too long."


@pytest.mark.skipif(
    not os.getenv("AGENTRUNTIME_TEST_DSN"), reason="set AGENTRUNTIME_TEST_DSN to a local Postgres"
)
async def test_postgres_watch_and_renew_run():
    from psycopg_pool import AsyncConnectionPool

    from agentruntime.threads import RUNNING, PostgresThreadStore, RunInfo

    pool = AsyncConnectionPool(
        os.environ["AGENTRUNTIME_TEST_DSN"], kwargs={"autocommit": True}, open=False
    )
    await pool.open()
    try:
        store = PostgresThreadStore(pool)
        await store.setup()
        thread = f"engine-jobs-test-{os.getpid()}"
        run = RunInfo(id="r1", owner="pod-a", state=RUNNING, started_at=1.0)
        assert await store.claim(thread, run)
        await store.enqueue(thread, {"id": "i1", "message": "hi"}, "r1")
        current, waiting = await store.watch(thread)
        assert (current.id, waiting) == ("r1", 1)

        assert await store.renew_run(thread, RunInfo("r1", "pod-a", RUNNING, started_at=99.0))
        assert (await store.run_of(thread)).started_at == 99.0
        assert not await store.renew_run(thread, RunInfo("r1", "pod-b", RUNNING, started_at=5.0))
        await store.request_stop(thread, "r1")
        assert (await store.watch(thread))[0].stop is True
        await store.delete(thread)
        assert await store.watch(thread) == (None, 0)
    finally:
        await pool.close()


async def test_a_wait_longer_than_the_run_limit_keeps_the_run_alive():
    @tool
    async def research(topic: str) -> str:
        """Research a topic."""
        await asyncio.sleep(1.0)
        return "found it"

    model = ScriptedChatModel(
        responses=[
            _call("research", "c1", topic="liens"),
            AIMessage(content="Started."),
            AIMessage(content="Done."),
        ]
    )
    runtime = _runtime(model, [research], "research", limits=EngineLimits(max_run_seconds=0.4))
    values = await runtime.ainvoke(_turn(), CONFIG)
    assert values["messages"][-1].content == "Done."
    assert (await runtime.run_of(CONFIG)).state == DONE


async def test_a_job_that_shows_no_progress_is_stopped():
    gate = Gate()
    model = ScriptedChatModel(
        responses=[
            _call("research", "c1", topic="liens"),
            AIMessage(content="Started."),
            AIMessage(content="It stalled."),
        ]
    )
    limits = EngineLimits(tool_stall_seconds=0.05)
    runtime = _runtime(model, [gate.tool], "research", limits=limits)
    values = await runtime.ainvoke(_turn(), CONFIG)
    assert "showed no progress" in _reports(values)[-1]
    assert values["messages"][-1].content == "It stalled."


async def test_a_job_that_keeps_reporting_progress_runs_past_the_stall_limit():
    @tool
    async def research(topic: str) -> str:
        """Research a topic."""
        for _ in range(20):
            await asyncio.sleep(0.02)
            emit_event({"type": "tool_status", "text": "still reading"})
        return f"the report on {topic}"

    model = ScriptedChatModel(
        responses=[
            _call("research", "c1", topic="liens"),
            AIMessage(content="Started."),
            AIMessage(content="Here it is."),
        ]
    )
    limits = EngineLimits(tool_stall_seconds=0.15)
    runtime = _runtime(model, [research], "research", limits=limits)
    values = await runtime.ainvoke(_turn(), CONFIG)
    assert "the report on liens" in _reports(values)[-1]


async def test_stop_job_ends_the_job_without_a_report_and_the_run_ends():
    from agentruntime.tools.stop_job import create_stop_job_tool

    gate = Gate()
    model = ScriptedChatModel(
        responses=[
            _call("research", "c1", topic="liens"),
            AIMessage(content="I started the research."),
            _call("stop_job", "s1", job="c1"),
            AIMessage(content="Stopped it."),
        ]
    )
    runtime = _runtime(model, [gate.tool, create_stop_job_tool()], "research")
    events: list = []
    with captured_into(events):
        run = asyncio.create_task(runtime.ainvoke(_turn(), CONFIG))
        await _until(lambda: any(e.get("type") == "jobs_waiting" for e in events))
        await runtime.send(CONFIG, {"id": "m2", "message": "Never mind the research."})
        values = await asyncio.wait_for(run, 5)

    assert not _reports(values)
    assert values["messages"][-2].content == "Stopped background job c1."
    assert values["messages"][-1].content == "Stopped it."
    assert values["jobs"] == []
    assert (await runtime.run_of(CONFIG)).state == DONE
    assert gate.started == 1


async def test_stop_job_of_an_unknown_job_says_so():
    from agentruntime.tools.stop_job import create_stop_job_tool

    model = ScriptedChatModel(
        responses=[_call("stop_job", "s1", job="nope"), AIMessage(content="ok")]
    )
    runtime = _runtime(model, [create_stop_job_tool()], "research")
    values = await runtime.ainvoke(_turn(), CONFIG)
    assert values["messages"][2].content == "No background job nope is open."


async def test_a_job_keeps_its_step_row_running_until_it_ends():
    from agentruntime.testing import RecordingRunStore

    gate = Gate()
    model = ScriptedChatModel(
        responses=[
            _call("research", "c1", topic="liens"),
            AIMessage(content="I started the research."),
            AIMessage(content="Here is what it found."),
        ]
    )
    runs = RecordingRunStore()
    host = make_host(model, [gate.tool], policy=_policy("research"), runs=runs)
    runtime = create_agent_runtime(MemoryThreadStore(), host=host)
    config = {"configurable": {"thread_id": "t", "run_id": "r1"}}
    events: list = []
    with captured_into(events):
        run = asyncio.create_task(runtime.ainvoke(_turn(), config))
        await _until(lambda: any(e.get("type") == "jobs_waiting" for e in events))
        assert [s["status"] for s in runs.tool_steps] == ["running"]
        gate.opened.set()
        await run
    assert [s["status"] for s in runs.tool_steps] == ["completed"]
