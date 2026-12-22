"""How a run ends, and carrying on after it: failures at every step, dead processes,
the inbox under concurrent senders, stalled tools, the time limit, stop and shutdown."""

import asyncio
import json
import os
import random
import time

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool

from agentruntime.graph import create_agent_runtime
from agentruntime.host import EngineLimits
from agentruntime.messages import FORMAT, to_json
from agentruntime.runtime import (
    RunLost,
    RunStopRequested,
    RunTimedOut,
    ThreadBusy,
    report_progress,
)
from agentruntime.streaming import emit_event
from agentruntime.testing import ScriptedChatModel, make_host
from agentruntime.threads import (
    DONE,
    FAILED,
    PAUSED,
    RUNNING,
    STOPPED,
    MemoryThreadStore,
    RunInfo,
)
from agentruntime.tools.ask_user import create_ask_user_tool

CONFIG = {"configurable": {"thread_id": "t"}}


def _turn(text="go"):
    return {"messages": [HumanMessage(content=text)]}


def _batch(*labels, call="c"):
    return AIMessage(
        content="",
        tool_calls=[
            {"name": "record", "args": {"label": label}, "id": f"{call}-{label}"}
            for label in labels
        ],
    )


def _script():
    return [_batch("a", "b"), _batch("c", call="d"), AIMessage(content="done")]


class Boom(Exception):
    pass


class _Effects:
    """Tools whose every run is recorded, so a repeat shows."""

    def __init__(self):
        self.runs: list[str] = []

        @tool
        async def record(label: str) -> str:
            """Record a side effect."""
            self.runs.append(label)
            return f"recorded {label}"

        self.tools = [record, create_ask_user_tool()]


class AlwaysAnswers(ScriptedChatModel):
    """Answers every call, after a short think."""

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.responses.append(AIMessage(content="ok"))
        return super()._generate(messages, stop, run_manager, **kwargs)


async def _live(store, *owners):
    """Other runtimes alive: their leases renewed."""
    for owner in owners:
        await store.renew_lease(owner, 60)


class _Process(MemoryThreadStore):
    """One process's view of a shared store; once killed, none of its writes land."""

    def __init__(self, shared: MemoryThreadStore):
        self.shared = shared
        self.dead = False

    def __getattribute__(self, name):
        if name in (
            "load",
            "save",
            "save_progress",
            "run_of",
            "claim",
            "end",
            "enqueue",
            "take",
            "peek_inbox",
            "drop_from_inbox",
            "renew_lease",
            "end_lease",
            "lease_alive",
            "orphans",
        ):
            method = getattr(object.__getattribute__(self, "shared"), name)
            if name in ("load", "run_of", "lease_alive", "orphans"):
                return method

            async def guarded(*args, **kwargs):
                if object.__getattribute__(self, "dead"):
                    raise ConnectionError("the process is gone")
                return await method(*args, **kwargs)

            return guarded
        return object.__getattribute__(self, name)


def _runtime(model, tools, threads=None, **options):
    owner = options.pop("owner", None)
    return create_agent_runtime(
        threads or MemoryThreadStore(), host=make_host(model, tools, **options), owner=owner
    )


def _human(values):
    return [m.content for m in values["messages"] if isinstance(m, HumanMessage)]


async def _reference_steps():
    names = []
    runtime = _runtime(ScriptedChatModel(responses=_script()), _Effects().tools)
    for name, step in list(runtime._steps.items()):

        async def counted(state, config, _step=step, _name=name):
            names.append(_name)
            return await _step(state, config)

        runtime._steps[name] = counted
    await runtime.ainvoke(_turn(), CONFIG)
    return names


class TestFailureAndContinue:
    async def test_a_failure_at_any_step_continues_to_the_same_answer_without_repeats(self):
        steps = await _reference_steps()
        assert len(steps) >= 8

        for n, failing in enumerate(steps):
            effects = _Effects()
            model = ScriptedChatModel(responses=_script())
            runtime = _runtime(model, effects.tools)
            seen = {"n": 0}
            for name, step in list(runtime._steps.items()):

                async def flaky(state, config, _step=step, _seen=seen, _n=n):
                    _seen["n"] += 1
                    if _seen["n"] == _n + 1:
                        raise Boom(f"step {_n}")
                    return await _step(state, config)

                runtime._steps[name] = flaky

            with pytest.raises(Boom):
                await runtime.ainvoke(_turn(), CONFIG)
            run = await runtime.run_of(CONFIG)
            assert (run.state, run.step) == (FAILED, failing), n
            assert run.error == f"Boom: step {n}"

            values = await runtime.ainvoke(None, CONFIG)

            assert values["messages"][-1].content == "done", n
            assert effects.runs == ["a", "b", "c"], n
            assert len(model.calls) == 3, n
            assert (await runtime.run_of(CONFIG)).state == DONE

    async def test_a_model_error_fails_the_run_and_continue_makes_that_call_again(self):
        effects = _Effects()
        model = ScriptedChatModel(responses=_script())
        runtime = _runtime(model, effects.tools)
        calls = {"n": 0}
        original = model._agenerate

        async def failing_second_call(*args, **kwargs):
            calls["n"] += 1
            if calls["n"] == 2:
                raise ConnectionError("provider down")
            return await original(*args, **kwargs)

        object.__setattr__(model, "_agenerate", failing_second_call)

        with pytest.raises(ConnectionError):
            await runtime.ainvoke(_turn(), CONFIG)
        assert (await runtime.run_of(CONFIG)).step == "agent"
        assert effects.runs == ["a", "b"]

        values = await runtime.ainvoke(None, CONFIG)

        assert values["messages"][-1].content == "done"
        assert effects.runs == ["a", "b", "c"]

    async def test_a_new_message_after_a_failure_starts_a_turn_with_the_finished_work_kept(self):
        effects = _Effects()
        model = ScriptedChatModel(responses=[_batch("a", "b"), AIMessage(content="second")])
        runtime = _runtime(model, effects.tools)
        original = runtime._steps["check_pending"]

        async def fail_after_tools(state, config):
            raise Boom("after the tools")

        runtime._steps["check_pending"] = fail_after_tools
        with pytest.raises(Boom):
            await runtime.ainvoke(_turn("first"), CONFIG)
        runtime._steps["check_pending"] = original

        values = await runtime.ainvoke(_turn("never mind"), CONFIG)

        assert _human(values) == ["first", "never mind"]
        results = [m.content for m in values["messages"] if isinstance(m, ToolMessage)]
        assert results == ["recorded a", "recorded b"]
        assert values["messages"][-1].content == "second"


class TestDeadProcess:
    async def test_a_run_whose_process_died_mid_batch_is_continued_by_another(self):
        shared = MemoryThreadStore()
        effects = _Effects()
        process_a = _Process(shared)
        holder: dict = {}

        @tool
        async def record(label: str) -> str:
            """Record a side effect."""
            if label == "b" and not process_a.dead:
                process_a.dead = True
                holder["task"].cancel()
                await asyncio.sleep(1)
            effects.runs.append(label)
            return f"recorded {label}"

        model = ScriptedChatModel(responses=_script())
        a = _runtime(model, [record], process_a)
        holder["task"] = asyncio.ensure_future(a.ainvoke(_turn(), CONFIG))
        with pytest.raises(asyncio.CancelledError):
            await holder["task"]
        assert effects.runs == ["a"]
        assert (await shared.run_of("t")).state == RUNNING

        b = _runtime(model, [record], shared)
        values = await b.ainvoke(None, CONFIG)

        assert values["messages"][-1].content == "done"
        # Only work whose save had not landed when the process died runs again.
        assert effects.runs[-2:] == ["b", "c"] and effects.runs.count("a") <= 2
        assert (await shared.run_of("t")).owner == b.owner_id

    async def test_finished_calls_of_a_dead_run_are_not_run_again(self):
        shared = MemoryThreadStore()
        process_a = _Process(shared)
        runs: list[str] = []
        holder: dict = {}

        @tool
        async def record(label: str) -> str:
            """Record a side effect."""
            runs.append(label)
            if label == "b" and not process_a.dead:
                # The finished call's save lands, then the process dies.
                await asyncio.sleep(0.01)
                process_a.dead = True
                holder["task"].cancel()
                await asyncio.sleep(1)
            return f"recorded {label}"

        model = ScriptedChatModel(responses=_script())
        a = _runtime(model, [record], process_a)
        holder["task"] = asyncio.ensure_future(a.ainvoke(_turn(), CONFIG))
        with pytest.raises(asyncio.CancelledError):
            await holder["task"]

        b = _runtime(model, [record], shared)
        await b.ainvoke(None, CONFIG)

        assert runs == ["a", "b", "b", "c"]

    async def test_a_live_run_on_another_process_holds_the_thread(self):
        shared = MemoryThreadStore()
        await shared.claim(
            "t", RunInfo(id="r-a", owner="pod-a", state=RUNNING, started_at=time.time())
        )
        await _live(shared, "pod-a")
        b = _runtime(ScriptedChatModel(responses=[]), [], shared, owner="pod-b")

        with pytest.raises(ThreadBusy) as busy:
            await b.ainvoke(_turn(), CONFIG)
        assert busy.value.run.id == "r-a"
        assert await b.send(CONFIG, {"id": "i1", "message": "also this"}) is not None
        assert await shared.take("t") == [{"id": "i1", "message": "also this"}]

    async def test_a_run_past_the_time_limit_is_dead_whoever_owns_it(self):
        shared = MemoryThreadStore()
        stale = RunInfo(id="r-a", owner="pod-a", state=RUNNING, started_at=time.time() - 7200)
        await shared.claim("t", stale)
        await _live(shared, "pod-a")
        b = _runtime(
            ScriptedChatModel(responses=[AIMessage(content="hi")]),
            [],
            shared,
            owner="pod-b",
            limits=EngineLimits(max_run_seconds=3600),
        )

        assert await b.send(CONFIG, {"message": "x"}) is None
        values = await b.ainvoke(_turn(), CONFIG)

        assert values["messages"][-1].content == "hi"

    async def test_two_processes_starting_at_once_get_one_run(self):
        shared = MemoryThreadStore()
        runtimes = [
            _runtime(AlwaysAnswers(responses=[]), [], shared, owner=f"pod-{i}") for i in range(5)
        ]
        await _live(shared, *(f"pod-{i}" for i in range(5)))
        outcomes = await asyncio.gather(
            *(r.ainvoke(_turn(f"m{i}"), CONFIG) for i, r in enumerate(runtimes)),
            return_exceptions=True,
        )

        assert sum(not isinstance(o, BaseException) for o in outcomes) >= 1
        assert all(isinstance(o, (dict, ThreadBusy)) for o in outcomes)


class TestInbox:
    @pytest.mark.parametrize("seed", range(8))
    async def test_every_message_sent_while_running_is_delivered_exactly_once(self, seed):
        rng = random.Random(seed)
        threads = MemoryThreadStore()
        model = AlwaysAnswers(responses=[], latency=0.002)
        runtime = _runtime(model, [], threads)
        texts = [f"message {i}" for i in range(25)]
        refused: list[str] = []

        async def sender():
            for text in texts:
                await asyncio.sleep(rng.random() * 0.004)
                if await runtime.send(CONFIG, {"id": text, "message": text}) is None:
                    refused.append(text)

        await asyncio.gather(runtime.ainvoke(_turn("start"), CONFIG), sender())
        for text in refused:
            await runtime.ainvoke(_turn(text), CONFIG)

        values = (await runtime.aget_state(CONFIG)).values
        # Delivered once each; refused ones started their own turn afterwards, in order.
        delivered = [t for t in _human(values) if t != "start"]
        assert sorted(delivered) == sorted(texts)
        accepted = [t for t in texts if t not in refused]
        assert [t for t in delivered if t in accepted] == accepted
        assert await threads.take("t") == []
        assert (await runtime.run_of(CONFIG)).state == DONE

    async def test_a_message_arriving_as_the_run_ends_is_taken_not_spun_on(self):
        """The inbox was already emptied and no save reported the new message: a
        refused ``done`` alone must send the run back to the inbox."""

        class ArrivesAtTheEnd(MemoryThreadStore):
            sent = False

            async def end(self, thread_id, run):
                if run.state == DONE and not self.sent:
                    self.sent = True
                    await self.enqueue(thread_id, {"id": "late", "message": "late"})
                return await super().end(thread_id, run)

        threads = ArrivesAtTheEnd()
        runtime = _runtime(AlwaysAnswers(responses=[]), [], threads)
        async with asyncio.timeout(5):
            values = await runtime.ainvoke(_turn("start"), CONFIG)

        assert _human(values) == ["start", "late"]
        assert (await runtime.run_of(CONFIG)).state == DONE

    async def test_a_message_sent_during_a_pause_waits_for_the_answer(self):
        effects = _Effects()
        model = ScriptedChatModel(
            responses=[
                AIMessage(
                    content="",
                    tool_calls=[{"name": "ask_user", "args": {"question": "Which?"}, "id": "q"}],
                ),
                AIMessage(content="answered"),
            ]
        )
        runtime = _runtime(model, effects.tools)
        await runtime.ainvoke(_turn(), CONFIG)

        assert (await runtime.run_of(CONFIG)).state == PAUSED
        assert await runtime.send(CONFIG, {"message": "x"}) is None


class TestStalledTools:
    async def test_a_silent_tool_is_stopped_and_the_model_carries_on(self):
        @tool
        async def hang() -> str:
            """Never answers."""
            await asyncio.sleep(5)
            return "late"

        model = ScriptedChatModel(
            responses=[
                AIMessage(content="", tool_calls=[{"name": "hang", "args": {}, "id": "h"}]),
                AIMessage(content="tried another way"),
            ]
        )
        runtime = _runtime(model, [hang], limits=EngineLimits(tool_stall_seconds=0.05))
        values = await runtime.ainvoke(_turn(), CONFIG)

        result = next(m for m in values["messages"] if isinstance(m, ToolMessage))
        assert "no progress for 0 s and was stopped" in result.content
        assert values["messages"][-1].content == "tried another way"

    async def test_a_slow_tool_that_reports_progress_is_left_to_finish(self):
        @tool
        async def research() -> str:
            """Works for a while, saying so."""
            for i in range(8):
                await asyncio.sleep(0.02)
                if i % 2:
                    report_progress()
                else:
                    emit_event({"type": "tool_status", "text": f"step {i}"})
            return "findings"

        model = ScriptedChatModel(
            responses=[
                AIMessage(content="", tool_calls=[{"name": "research", "args": {}, "id": "r"}]),
                AIMessage(content="done"),
            ]
        )
        runtime = _runtime(model, [research], limits=EngineLimits(tool_stall_seconds=0.05))
        values = await runtime.ainvoke(_turn(), CONFIG)

        result = next(m for m in values["messages"] if isinstance(m, ToolMessage))
        assert result.content == "findings"

    async def test_the_status_heartbeat_is_not_progress(self):
        @tool
        async def hang() -> str:
            """Never answers."""
            await asyncio.sleep(5)
            return "late"

        model = ScriptedChatModel(
            responses=[
                AIMessage(content="", tool_calls=[{"name": "hang", "args": {}, "id": "h"}]),
                AIMessage(content="ok"),
            ]
        )
        limits = EngineLimits(tool_stall_seconds=0.1, tool_heartbeat_seconds=0.01)
        runtime = _runtime(model, [hang], limits=limits)
        started = time.monotonic()
        await runtime.ainvoke(_turn(), CONFIG)

        assert time.monotonic() - started < 1


class TestStopTimeLimitAndShutdown:
    async def _slow_turn(self, runtime):
        task = asyncio.ensure_future(runtime.ainvoke(_turn(), CONFIG))
        await self._started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    def _slow(self, effects, seconds=0.5):
        tried: list[str] = []
        self._started = asyncio.Event()

        @tool
        async def record(label: str) -> str:
            """Record a side effect, slowly the first time."""
            tried.append(label)
            if tried == ["a"]:
                self._started.set()
                await asyncio.sleep(seconds)
            effects.runs.append(label)
            return f"recorded {label}"

        return [record]

    async def test_a_stopped_run_can_be_continued(self):
        effects = _Effects()
        runtime = _runtime(ScriptedChatModel(responses=_script()), self._slow(effects))
        await self._slow_turn(runtime)

        run = await runtime.run_of(CONFIG)
        assert (run.state, run.step, run.error) == (STOPPED, "tools", None)
        values = await runtime.ainvoke(None, CONFIG)
        assert values["messages"][-1].content == "done"
        assert effects.runs == ["a", "b", "c"]

    async def test_runs_cut_by_a_shutdown_are_left_for_another_runtime_to_continue(self):
        shared = MemoryThreadStore()
        effects = _Effects()
        model, tools = ScriptedChatModel(responses=_script()), self._slow(effects)
        a = _runtime(model, tools, shared, owner="pod-a")
        await a.start()
        a.shutdown()
        await self._slow_turn(a)

        run = await a.run_of(CONFIG)
        assert (run.state, run.owner, run.handed_off, run.step) == (
            RUNNING,
            "pod-a",
            True,
            "tools",
        )
        await a.stop()
        b = _runtime(model, tools, shared, owner="pod-b")
        ((thread_id, orphan),) = await b.orphans()
        adopted = await b.adopt(thread_id, orphan)
        assert (adopted.takeovers, adopted.started_at, adopted.handed_off) == (
            0,
            run.started_at,
            False,
        )
        values = await b.ainvoke(
            None, {"configurable": {"thread_id": thread_id, "run_id": orphan.id}}
        )

        assert values["messages"][-1].content == "done"
        assert (await b.run_of(CONFIG)).state == DONE

    async def test_a_run_past_its_time_limit_fails_and_can_be_continued(self):
        effects = _Effects()
        tools = self._slow(effects, seconds=2.0)
        runtime = _runtime(
            ScriptedChatModel(responses=_script()),
            tools,
            limits=EngineLimits(max_run_seconds=0.5, tool_stall_seconds=None),
        )
        with pytest.raises(RunTimedOut):
            await runtime.ainvoke(_turn(), CONFIG)
        assert (await runtime.run_of(CONFIG)).state == FAILED

        values = await runtime.ainvoke(None, CONFIG)
        assert values["messages"][-1].content == "done"

    async def test_a_resume_with_nothing_paused_keeps_the_run_record(self):
        from agentruntime.runtime import NothingToResume, Resume

        runtime = _runtime(ScriptedChatModel(responses=[AIMessage(content="hi")]), [])
        await runtime.ainvoke(_turn(), CONFIG)
        with pytest.raises(NothingToResume):
            await runtime.ainvoke(Resume("x"), CONFIG)
        assert (await runtime.run_of(CONFIG)).state == DONE


@pytest.mark.skipif(
    not os.getenv("AGENTRUNTIME_TEST_DSN"), reason="set AGENTRUNTIME_TEST_DSN to a local Postgres"
)
async def test_postgres_claims_and_inbox_under_concurrency():
    from psycopg_pool import AsyncConnectionPool

    from agentruntime.threads import INBOX_LIMIT, InboxFull, PostgresThreadStore

    pool = AsyncConnectionPool(
        os.environ["AGENTRUNTIME_TEST_DSN"],
        kwargs={"autocommit": True},
        min_size=4,
        max_size=20,
        open=False,
    )
    await pool.open()
    store = PostgresThreadStore(pool)
    await store.setup()
    thread = f"lifecycle-{os.getpid()}-{time.time_ns()}"
    try:
        runs = [
            RunInfo(id=f"r{i}", owner=f"p{i}", state=RUNNING, started_at=time.time())
            for i in range(10)
        ]
        claimed = await asyncio.gather(*(store.claim(thread, r) for r in runs))
        assert sum(claimed) == 1
        holder = runs[claimed.index(True)]
        assert (await store.run_of(thread)).id == holder.id
        assert await store.load(thread) == ({"format": FORMAT, "values": {"messages": []}}, 0)

        taken: list[dict] = []

        async def take_some():
            for _ in range(20):
                taken.extend(await store.take(thread))
                await asyncio.sleep(0)

        async def send(n):
            try:
                return n if await store.enqueue(thread, {"n": n}) else None
            except InboxFull:
                return None

        sent, *_ = await asyncio.gather(
            asyncio.gather(*(send(n) for n in range(100))), take_some(), take_some()
        )
        taken.extend(await store.take(thread))
        accepted = [n for n in sent if n is not None]
        # Every accepted message is taken exactly once; a full inbox refuses, never drops.
        assert sorted(e["n"] for e in taken) == accepted and len(accepted) >= INBOX_LIMIT

        await store.enqueue(thread, {"n": "late"})
        done = RunInfo(**{**holder.__dict__, "state": DONE})
        assert await store.end(thread, done) is False
        assert await store.take(thread) == [{"n": "late"}]
        assert await store.end(thread, done) is True
        assert await store.enqueue(thread, {"n": "after"}) is None
        assert await store.end(thread, RunInfo(**{**holder.__dict__, "id": "other"})) is False

        dead = RunInfo(id="r-new", owner="p-new", state=RUNNING, started_at=time.time())
        assert await store.claim(thread, dead) is True
        replacement = RunInfo(id="r-next", owner="p-next", state=RUNNING, started_at=time.time())
        assert await store.claim(thread, replacement) is False
        stale = RunInfo(id="r-new", owner="p-old", state=RUNNING, started_at=time.time())
        assert await store.claim(thread, replacement, replacing=stale) is False
        assert await store.claim(thread, replacement, replacing=dead) is True
    finally:
        await store.delete(thread)
        await pool.close()


class TestStopFromAnotherProcess:
    def _slow_rounds(self, rounds=6):
        @tool
        async def step(n: int) -> str:
            """One slow step."""
            await asyncio.sleep(0.05)
            return f"step {n}"

        replies = [
            AIMessage(content="", tool_calls=[{"name": "step", "args": {"n": i}, "id": f"s{i}"}])
            for i in range(rounds)
        ]
        return [step], [*replies, AIMessage(content="done")]

    async def test_a_stop_asked_elsewhere_stops_the_run_before_its_next_step(self, monkeypatch):
        monkeypatch.setattr("agentruntime.runtime._HOLD_CHECK_SECONDS", 0.0)
        tools, replies = self._slow_rounds()
        shared = MemoryThreadStore()
        a = _runtime(ScriptedChatModel(responses=replies), tools, shared)
        b = _runtime(ScriptedChatModel(responses=[]), [], shared, owner="pod-b")
        task = asyncio.ensure_future(
            a.ainvoke(_turn(), {"configurable": {"thread_id": "t", "run_id": "r1"}})
        )
        await asyncio.sleep(0.12)

        assert await b.request_stop(CONFIG, "r1") is True
        with pytest.raises(RunStopRequested):
            await task
        run = await shared.run_of("t")
        assert run.state == STOPPED
        assert await b.request_stop(CONFIG, "r1") is False

        values = await a.ainvoke(None, CONFIG)
        assert values["messages"][-1].content == "done"

    async def test_a_run_whose_thread_was_taken_over_stops_writing(self, monkeypatch):
        monkeypatch.setattr("agentruntime.runtime._HOLD_CHECK_SECONDS", 0.0)
        tools, replies = self._slow_rounds()
        shared = MemoryThreadStore()
        a = _runtime(ScriptedChatModel(responses=replies), tools, shared)
        task = asyncio.ensure_future(
            a.ainvoke(_turn(), {"configurable": {"thread_id": "t", "run_id": "r1"}})
        )
        await asyncio.sleep(0.08)
        other = RunInfo(id="r2", owner="pod-b", state=RUNNING, started_at=time.time())
        assert await shared.claim("t", other, replacing=await shared.run_of("t"))

        with pytest.raises(RunLost):
            await task
        assert (await shared.run_of("t")).id == "r2"


class TestReviewRegressions:
    async def test_a_run_whose_thread_is_taken_during_its_answer_stops_and_leaves_the_inbox(self):
        shared = MemoryThreadStore()
        owner = "pod-a"

        class SlowAnswer(ScriptedChatModel):
            async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
                other = RunInfo(id="r2", owner="pod-b", state=RUNNING, started_at=time.time())
                assert await shared.claim("t", other, replacing=await shared.run_of("t"))
                assert await shared.enqueue("t", {"id": "m", "message": "for r2"}, "r2")
                return self._generate(messages, stop, run_manager, **kwargs)

        a = _runtime(SlowAnswer(responses=[AIMessage(content="done")]), [], shared, owner=owner)
        with pytest.raises(RunLost):
            await a.ainvoke(_turn(), {"configurable": {"thread_id": "t", "run_id": "r1"}})

        assert await shared.take("t") == [{"id": "m", "message": "for r2"}]
        assert (await shared.run_of("t")).id == "r2"

    async def test_a_steps_own_timeout_is_reported_as_itself(self):
        class TimesOut(ScriptedChatModel):
            async def _agenerate(self, *args, **kwargs):
                raise TimeoutError("upstream read timed out")

        for limit in (3600, None):
            runtime = _runtime(
                TimesOut(responses=[]), [], limits=EngineLimits(max_run_seconds=limit)
            )
            with pytest.raises(TimeoutError, match="upstream read timed out"):
                await runtime.ainvoke(_turn(), CONFIG)
            run = await runtime.run_of(CONFIG)
            assert run.state == FAILED and "upstream read timed out" in run.error
            assert not await runtime.alive(run)

    async def test_a_stray_resume_or_continue_keeps_a_failed_runs_record(self):
        from agentruntime.runtime import NothingToResume, Resume

        effects = _Effects()
        runtime = _runtime(ScriptedChatModel(responses=_script()), effects.tools)
        original = runtime._steps["check_pending"]

        async def fail(state, config):
            raise Boom("provider 500")

        runtime._steps["check_pending"] = fail
        with pytest.raises(Boom):
            await runtime.ainvoke(_turn(), CONFIG)
        runtime._steps["check_pending"] = original

        with pytest.raises(NothingToResume):
            await runtime.ainvoke(Resume("late"), CONFIG)
        run = await runtime.run_of(CONFIG)
        assert (run.state, run.error) == (FAILED, "Boom: provider 500")
        values = await runtime.ainvoke(None, CONFIG)
        assert values["messages"][-1].content == "done"

    async def test_continuing_a_finished_thread_claims_nothing(self):
        runtime = _runtime(ScriptedChatModel(responses=[AIMessage(content="hi")]), [])
        await runtime.ainvoke(_turn(), CONFIG)
        before = await runtime.run_of(CONFIG)

        await runtime.ainvoke(None, CONFIG)

        assert await runtime.run_of(CONFIG) == before

    async def test_the_run_is_alive_until_its_background_jobs_are_done(self):
        from agentruntime.runtime import in_background

        runtime_box: dict = {}
        seen: list[str] = []

        @tool
        async def look() -> str:
            """Look."""

            async def job():
                await asyncio.sleep(0.05)
                run = await runtime_box["r"].run_of(CONFIG)
                seen.append(run.state)

            in_background(job())
            return "seen"

        model = ScriptedChatModel(
            responses=[
                AIMessage(content="", tool_calls=[{"name": "look", "args": {}, "id": "l"}]),
                AIMessage(content="done"),
            ]
        )
        runtime_box["r"] = _runtime(model, [look])
        await runtime_box["r"].ainvoke(_turn(), CONFIG)

        assert seen == [RUNNING]
        assert (await runtime_box["r"].run_of(CONFIG)).state == DONE

    async def test_a_stop_asked_before_the_run_began_is_kept(self):
        threads = MemoryThreadStore()
        runtime = _runtime(ScriptedChatModel(responses=[AIMessage(content="never")]), [], threads)
        config = {"configurable": {"thread_id": "t", "run_id": "r1"}}
        await runtime.claim(config, "r1")
        assert await runtime.request_stop(config, "r1")

        with pytest.raises(RunStopRequested):
            await runtime.ainvoke(_turn(), config)
        assert (await runtime.run_of(config)).state == STOPPED

    async def test_messages_left_in_the_inbox_come_before_the_next_turns_message(self):
        threads = MemoryThreadStore()
        model = AlwaysAnswers(responses=[])
        runtime = _runtime(model, [], threads)
        await runtime.claim(CONFIG, "r1")
        await threads.enqueue("t", {"id": "a", "message": "first"})
        await threads.enqueue("t", {"id": "b", "message": "second"})
        await runtime.release(CONFIG, "r1")

        values = await runtime.ainvoke(_turn("third"), CONFIG)

        assert _human(values) == ["first", "second", "third"]

    async def test_an_own_run_with_no_task_here_is_not_alive(self):
        runtime = _runtime(ScriptedChatModel(responses=[]), [])
        own = RunInfo(id="r9", owner=runtime.owner_id, state=RUNNING, started_at=time.time())
        await runtime.threads.claim("t", own)

        assert not await runtime.alive(own)
        values = await _runtime_with_answer(runtime.threads, runtime.owner_id).ainvoke(
            _turn(), CONFIG
        )
        assert values["messages"][-1].content == "taken over"


def _runtime_with_answer(threads, owner):
    return _runtime(
        ScriptedChatModel(responses=[AIMessage(content="taken over")]), [], threads, owner=owner
    )


@pytest.mark.skipif(
    not os.getenv("AGENTRUNTIME_TEST_DSN"), reason="set AGENTRUNTIME_TEST_DSN to a local Postgres"
)
async def test_postgres_fences_a_superseded_runs_writes_and_keeps_a_stop():
    from psycopg_pool import AsyncConnectionPool

    from agentruntime.threads import PostgresThreadStore

    pool = AsyncConnectionPool(
        os.environ["AGENTRUNTIME_TEST_DSN"], kwargs={"autocommit": True}, open=False
    )
    await pool.open()
    store = PostgresThreadStore(pool)
    await store.setup()
    thread = f"fence-{os.getpid()}-{time.time_ns()}"
    try:
        r1 = RunInfo(id="r1", owner="a", state=RUNNING, started_at=time.time())
        assert await store.claim(thread, r1)
        assert await store.request_stop(thread, "r1")
        assert await store.claim(thread, r1)
        assert (await store.run_of(thread)).stop is True

        await store.save(thread, '{"values": {"messages": []}, "n": 1}', 1, "r1")
        r2 = RunInfo(id="r2", owner="b", state=RUNNING, started_at=time.time())
        assert await store.claim(thread, r2, replacing=await store.run_of(thread))
        await store.save(thread, '{"values": {"messages": []}, "n": 2}', 2, "r1")
        await store.save_progress(thread, '{"done": {}}', "tools", 3, "r1")
        assert (await store.load(thread)) == ({"values": {"messages": []}, "n": 1}, 1)
        await store.enqueue(thread, {"m": 1}, "r2")
        assert await store.enqueue(thread, {"m": 2}, "r1") is None
        assert await store.take(thread, "r1") == []
        assert await store.take(thread, "r2") == [{"m": 1}]
    finally:
        await store.delete(thread)
        await pool.close()


@pytest.mark.skipif(
    not os.getenv("AGENTRUNTIME_TEST_DSN"), reason="set AGENTRUNTIME_TEST_DSN to a local Postgres"
)
async def test_postgres_keeps_a_stop_when_a_run_is_handed_off():
    from dataclasses import replace

    from psycopg_pool import AsyncConnectionPool

    from agentruntime.threads import PostgresThreadStore

    pool = AsyncConnectionPool(
        os.environ["AGENTRUNTIME_TEST_DSN"], kwargs={"autocommit": True}, open=False
    )
    await pool.open()
    store = PostgresThreadStore(pool)
    await store.setup()
    thread = f"handoff-{os.getpid()}-{time.time_ns()}"
    try:
        run = RunInfo(id="r1", owner="a", state=RUNNING, started_at=time.time(), began=True)
        assert await store.claim(thread, run)
        assert await store.request_stop(thread, "r1")
        assert await store.end(thread, replace(run, handed_off=True))
        stored = await store.run_of(thread)
        assert (stored.stop, stored.handed_off, stored.began) == (True, True, True)
    finally:
        await store.delete(thread)
        await pool.close()


class TestLeases:
    async def test_a_runtime_with_a_lease_is_alive_to_others_until_it_stops(self):
        shared = MemoryThreadStore()
        a = _runtime(ScriptedChatModel(responses=[]), [], shared, owner="pod-a")
        b = _runtime(ScriptedChatModel(responses=[]), [], shared, owner="pod-b")
        await a.start()
        run = await a.claim(CONFIG, "r1")

        assert await b.alive(run)
        assert await b.orphans() == []
        await a.stop()

        assert not await b.alive(run)
        assert [t for t, _ in await b.orphans()] == ["t"]

    async def test_a_run_claimed_ahead_has_not_begun_and_keeps_its_start_once_it_does(self):
        shared = MemoryThreadStore()
        runtime = _runtime(ScriptedChatModel(responses=[AIMessage(content="hi")]), [], shared)
        config = {"configurable": {"thread_id": "t", "run_id": "r1"}}
        claimed = await runtime.claim(config, "r1")
        assert (await runtime.run_of(config)).began is False

        await runtime.ainvoke(_turn(), config)

        run = await runtime.run_of(config)
        assert (run.began, run.started_at) == (True, claimed.started_at)

    async def test_ending_a_run_keeps_a_stop_asked_meanwhile(self):
        from dataclasses import replace

        store = MemoryThreadStore()
        run = RunInfo(id="r1", owner="a", state=RUNNING, started_at=time.time(), began=True)
        await store.claim("t", run)
        await store.request_stop("t", "r1")
        await store.end("t", replace(run, handed_off=True))

        assert (await store.run_of("t")).stop is True

    async def test_a_handed_off_run_past_its_time_limit_times_out_where_it_is_taken_over(self):
        shared = MemoryThreadStore()
        limits = EngineLimits(max_run_seconds=60)
        old = RunInfo(
            id="r1",
            owner="pod-a",
            state=RUNNING,
            started_at=time.time() - 120,
            began=True,
            handed_off=True,
        )
        await shared.claim("t", old)
        b = _runtime(
            ScriptedChatModel(responses=_script()),
            _Effects().tools,
            shared,
            owner="pod-b",
            limits=limits,
        )
        document = {
            "format": FORMAT,
            "values": {"messages": [to_json(HumanMessage(content="Go"))]},
            "next": "agent",
            "progress": {},
            "pending": None,
        }
        await shared.save("t", json.dumps(document), 1)
        await b.adopt("t", old)

        with pytest.raises(RunTimedOut):
            await b.ainvoke(None, {"configurable": {"thread_id": "t", "run_id": "r1"}})

    async def test_a_runtime_that_died_is_found_by_its_expired_lease_and_continued_once(self):
        shared = MemoryThreadStore()
        process_a = _Process(shared)
        effects = _Effects()
        holder: dict = {}

        @tool
        async def record(label: str) -> str:
            """Record a side effect."""
            if label == "b" and not process_a.dead:
                await asyncio.sleep(0.01)
                process_a.dead = True
                holder["a"]._lease_task.cancel()  # it stops renewing: it died
                holder["task"].cancel()
                await asyncio.sleep(1)
            effects.runs.append(label)
            return f"recorded {label}"

        model = ScriptedChatModel(responses=_script())
        a = create_agent_runtime(
            process_a, host=make_host(model, [record]), owner="pod-a", lease_seconds=0.2
        )
        holder["a"] = a
        await a.start()
        b = create_agent_runtime(shared, host=make_host(model, [record]), owner="pod-b")
        config = {"configurable": {"thread_id": "t", "run_id": "r1"}}
        holder["task"] = asyncio.ensure_future(a.ainvoke(_turn(), config))
        with pytest.raises(asyncio.CancelledError):
            await holder["task"]

        assert await b.orphans() == []  # the lease still holds
        await asyncio.sleep(0.25)
        ((thread_id, run),) = await b.orphans()
        adopted = await b.adopt(thread_id, run)
        with pytest.raises(ThreadBusy):
            await b.adopt(thread_id, run)
        values = await b.ainvoke(None, config)

        assert values["messages"][-1].content == "done"
        assert effects.runs == ["a", "b", "c"]
        final = await b.run_of(config)
        assert (adopted.takeovers, final.takeovers, final.state) == (1, 1, DONE)

    async def test_a_runtime_whose_lease_lapsed_stops_once_its_run_is_adopted(self, monkeypatch):
        monkeypatch.setattr("agentruntime.runtime._HOLD_CHECK_SECONDS", 0.0)
        tools, replies = TestStopFromAnotherProcess()._slow_rounds()
        shared = MemoryThreadStore()
        a = _runtime(ScriptedChatModel(responses=replies), tools, shared, owner="pod-a")
        b = _runtime(ScriptedChatModel(responses=[]), [], shared, owner="pod-b")
        config = {"configurable": {"thread_id": "t", "run_id": "r1"}}
        task = asyncio.ensure_future(a.ainvoke(_turn(), config))
        await asyncio.sleep(0.08)
        # pod-a never held a lease here: to pod-b its run is an orphan.
        ((thread_id, run),) = await b.orphans()
        await b.adopt(thread_id, run)

        with pytest.raises(RunLost):
            await task
        assert (await shared.run_of("t")).owner == "pod-b"


class TestTakeoverRaces:
    """Taking a run over replaces exactly the (id, owner) found dead, once."""

    async def _orphan(self, shared, owner="pod-x", takeovers=0):
        run = RunInfo(
            id="r1", owner=owner, state=RUNNING, started_at=time.time(), takeovers=takeovers
        )
        assert await shared.claim("t", run)
        return run

    def _pods(self, shared, *names):
        return [_runtime(ScriptedChatModel(responses=[]), [], shared, owner=n) for n in names]

    async def test_two_runtimes_adopting_one_orphan_one_wins(self):
        shared = MemoryThreadStore()
        orphan = await self._orphan(shared)
        b, c = self._pods(shared, "pod-b", "pod-c")

        results = await asyncio.gather(
            b.adopt("t", orphan), c.adopt("t", orphan), return_exceptions=True
        )

        assert sorted(type(r).__name__ for r in results) == ["RunInfo", "ThreadBusy"]
        assert (await shared.run_of("t")).takeovers == 1

    async def test_one_runtime_adopting_one_orphan_twice_adopts_it_once(self):
        shared = MemoryThreadStore()
        orphan = await self._orphan(shared)
        (b,) = self._pods(shared, "pod-b")

        results = await asyncio.gather(
            b.adopt("t", orphan), b.adopt("t", orphan), return_exceptions=True
        )

        assert sorted(type(r).__name__ for r in results) == ["RunInfo", "ThreadBusy"]

    async def test_a_runtime_never_adopts_its_own_runs(self):
        shared = MemoryThreadStore()
        (a,) = self._pods(shared, "pod-a")
        orphan = await self._orphan(shared, owner="pod-a")

        assert await a.orphans() == []
        with pytest.raises(ThreadBusy):
            await a.adopt("t", orphan)

    async def test_a_stale_runtime_cleaning_up_leaves_the_adopted_run_alone(self):
        shared = MemoryThreadStore()
        orphan = await self._orphan(shared, owner="pod-a")
        a, b = self._pods(shared, "pod-a", "pod-b")
        await b.adopt("t", orphan)

        assert not await a.release(CONFIG, "r1", state=STOPPED)
        current = await shared.run_of("t")
        assert (current.owner, current.state) == ("pod-b", RUNNING)

    async def test_failing_a_twice_dead_run_spares_one_the_user_continued(self):
        shared = MemoryThreadStore()
        dead = await self._orphan(shared, owner="pod-x", takeovers=1)
        b, c = self._pods(shared, "pod-b", "pod-c")
        await c.claim(CONFIG, "r1")  # the user pressed Continue on pod-c

        assert not await b.release(CONFIG, "r1", state=FAILED, owner=dead.owner)
        current = await shared.run_of("t")
        assert (current.owner, current.state, current.takeovers) == ("pod-c", RUNNING, 1)

    async def test_a_second_driver_of_a_run_in_one_runtime_is_refused(self):
        tools, replies = TestStopFromAnotherProcess()._slow_rounds()
        runtime = _runtime(ScriptedChatModel(responses=replies), tools, owner="pod-a")
        config = {"configurable": {"thread_id": "t", "run_id": "r1"}}
        first = asyncio.ensure_future(runtime.ainvoke(_turn(), config))
        await asyncio.sleep(0.08)

        with pytest.raises(ThreadBusy):
            await runtime.claim(config, "r1")
        with pytest.raises(ThreadBusy):
            await runtime.ainvoke(_turn("again"), config)
        assert not await runtime.release(config, "r1", state=STOPPED)
        values = await first
        assert values["messages"][-1].content
        assert (await runtime.run_of(config)).state == DONE


@pytest.mark.skipif(
    not os.getenv("AGENTRUNTIME_TEST_DSN"), reason="set AGENTRUNTIME_TEST_DSN to a local Postgres"
)
async def test_postgres_leases_and_orphans():
    from psycopg_pool import AsyncConnectionPool

    from agentruntime.threads import PostgresThreadStore

    pool = AsyncConnectionPool(
        os.environ["AGENTRUNTIME_TEST_DSN"], kwargs={"autocommit": True}, open=False
    )
    await pool.open()
    store = PostgresThreadStore(pool)
    await store.setup()
    thread = f"lease-{os.getpid()}-{time.time_ns()}"
    owner = f"pod-{time.time_ns()}"
    try:
        await store.claim(
            thread, RunInfo(id="r1", owner=owner, state=RUNNING, started_at=time.time())
        )
        assert thread in [t for t, _ in await store.orphans(1000)]
        await store.renew_lease(owner, 0.3)
        assert await store.lease_alive(owner)
        assert thread not in [t for t, _ in await store.orphans(1000)]
        await asyncio.sleep(0.4)
        assert not await store.lease_alive(owner)
        orphaned = dict(await store.orphans(1000))
        assert orphaned[thread].id == "r1"

        adopted = RunInfo(
            id="r1", owner="pod-b", state=RUNNING, started_at=time.time(), takeovers=1
        )
        assert not await store.claim(thread, adopted)
        assert await store.claim(thread, adopted, replacing=orphaned[thread])
        assert not await store.claim(
            thread,
            adopted.__class__(**{**adopted.__dict__, "owner": "pod-c"}),
            replacing=orphaned[thread],
        )
        again = RunInfo(id="r1", owner="pod-b", state=RUNNING, started_at=time.time())
        assert await store.claim(thread, again)
        assert (await store.run_of(thread)).takeovers == 1
    finally:
        await store.end_lease(owner)
        await store.delete(thread)
        await pool.close()


@pytest.mark.skipif(
    not os.getenv("AGENTRUNTIME_TEST_DSN"), reason="set AGENTRUNTIME_TEST_DSN to a local Postgres"
)
async def test_processes_starting_together_set_up_a_fresh_database_once():
    """Several pods booting at once ran the same ``CREATE ... IF NOT EXISTS`` and one crashed."""
    import uuid

    from psycopg_pool import AsyncConnectionPool

    from agentruntime.results import PostgresResultStore
    from agentruntime.threads import PostgresThreadStore

    dsn = os.environ["AGENTRUNTIME_TEST_DSN"]
    schema = f"boot_{uuid.uuid4().hex[:10]}"
    scoped = f"{dsn}{'&' if '?' in dsn else '?'}options=-csearch_path%3D{schema}"
    async with AsyncConnectionPool(dsn, kwargs={"autocommit": True}, open=False) as admin:
        async with admin.connection() as conn:
            await conn.execute(f"CREATE SCHEMA {schema}")
    try:
        pools = [
            AsyncConnectionPool(scoped, kwargs={"autocommit": True}, open=False) for _ in range(5)
        ]
        for pool in pools:
            await pool.open()

        async def boot(pool):
            await PostgresThreadStore(pool).setup()
            await PostgresResultStore(pool).setup()

        await asyncio.gather(*(boot(pool) for pool in pools))
        for pool in pools:
            await pool.close()
    finally:
        async with AsyncConnectionPool(dsn, kwargs={"autocommit": True}, open=False) as admin:
            async with admin.connection() as conn:
                await conn.execute(f"DROP SCHEMA {schema} CASCADE")


class TestReviewFindings:
    async def test_a_stop_during_a_save_keeps_the_step_so_continue_does_not_redo_it(self):
        effects = _Effects()

        class SlowStore(MemoryThreadStore):
            writing = asyncio.Event()

            async def save(self, thread_id, document, *args, **kwargs):
                if json.loads(document)["next"] == "check_pending" and not self.writing.is_set():
                    self.writing.set()
                    await asyncio.sleep(0.3)
                return await super().save(thread_id, document, *args, **kwargs)

        store = SlowStore()
        model = ScriptedChatModel(responses=[_batch("a"), AIMessage(content="done")])
        runtime = _runtime(model, effects.tools, store)
        task = asyncio.ensure_future(runtime.ainvoke(_turn(), CONFIG))
        await asyncio.wait_for(store.writing.wait(), 10)
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await asyncio.sleep(0.4)

        values = await runtime.ainvoke(None, CONFIG)
        assert values["messages"][-1].content == "done"
        assert effects.runs == ["a"]

    async def test_a_run_claimed_here_is_not_claimed_twice(self):
        runtime = _runtime(ScriptedChatModel(responses=[]), [], owner="pod-a")
        await runtime.claim(CONFIG, "r1")

        with pytest.raises(ThreadBusy):
            await runtime.claim(CONFIG, "r1")

    async def test_a_deleted_thread_is_not_brought_back_by_its_run(self):
        store = MemoryThreadStore()
        run = RunInfo(id="r1", owner="a", state=RUNNING, started_at=time.time())
        assert await store.claim("t", run)
        await store.save("t", '{"values": {"messages": []}}', 1, "r1", "a")
        await store.delete("t")

        assert await store.save("t", '{"values": {"messages": []}}', 2, "r1", "a") is None
        assert await store.load("t") is None

    async def test_the_inbox_holds_a_bounded_number_of_messages(self):
        from agentruntime.threads import INBOX_LIMIT, InboxFull

        store = MemoryThreadStore()
        assert await store.claim(
            "t", RunInfo(id="r1", owner="a", state=RUNNING, started_at=time.time())
        )
        for i in range(INBOX_LIMIT):
            assert await store.enqueue("t", {"id": str(i), "message": "m"})
        with pytest.raises(InboxFull):
            await store.enqueue("t", {"id": "x", "message": "m"})
        assert len(await store.take("t")) == INBOX_LIMIT
        assert await store.enqueue("t", {"id": "y", "message": "m"})

    async def test_an_inbox_entry_is_bounded_in_size(self):
        from agentruntime.threads import INBOX_ENTRY_LIMIT, InboxEntryTooLarge

        store = MemoryThreadStore()
        assert await store.claim(
            "t", RunInfo(id="r1", owner="a", state=RUNNING, started_at=time.time())
        )
        with pytest.raises(InboxEntryTooLarge):
            await store.enqueue("t", {"id": "x", "message": "m" * INBOX_ENTRY_LIMIT})
        assert await store.take("t") == []
        assert await store.enqueue("t", {"id": "y", "message": "m"})

    def test_a_malformed_run_record_is_refused(self):
        from agentruntime.threads import UnknownFormat

        assert RunInfo.of(None) is None
        with pytest.raises(UnknownFormat):
            RunInfo.of({"id": "r1"})
        with pytest.raises(UnknownFormat):
            RunInfo.of('{"id": "r1", "owner": "a", "state": "running", "started_at": "soon"}')


@pytest.mark.skipif(
    not os.getenv("AGENTRUNTIME_TEST_DSN"), reason="set AGENTRUNTIME_TEST_DSN to a local Postgres"
)
async def test_postgres_deleted_threads_stay_deleted_and_inboxes_are_bounded():
    from psycopg_pool import AsyncConnectionPool

    from agentruntime.results import PostgresResultStore, StoredResult
    from agentruntime.threads import (
        INBOX_ENTRY_LIMIT,
        INBOX_LIMIT,
        InboxEntryTooLarge,
        InboxFull,
        PostgresThreadStore,
    )

    pool = AsyncConnectionPool(
        os.environ["AGENTRUNTIME_TEST_DSN"], kwargs={"autocommit": True}, open=False
    )
    await pool.open()
    store = PostgresThreadStore(pool)
    results = PostgresResultStore(pool)
    await store.setup()
    thread = f"review-{os.getpid()}-{time.time_ns()}"
    try:
        run = RunInfo(id="r1", owner="a", state=RUNNING, started_at=time.time())
        assert await store.claim(thread, run)
        with pytest.raises(InboxEntryTooLarge):
            await store.enqueue(thread, {"id": "big", "message": "m" * INBOX_ENTRY_LIMIT})
        for i in range(INBOX_LIMIT):
            assert await store.enqueue(thread, {"id": str(i), "message": "m"})
        with pytest.raises(InboxFull):
            await store.enqueue(thread, {"id": "x", "message": "m"})
        assert await store.save(thread, '{"values": {"messages": []}}', 1, "r1", "a")

        await store.delete(thread)
        assert await store.save(thread, '{"values": {"messages": []}}', 2, "r1", "a") is None
        assert await store.load(thread) is None
        await results.save(
            thread, StoredResult(ref="x", tool="search", args={}, content="case text")
        )
        assert await results.get(thread, "x") is None
    finally:
        await store.delete(thread)
        await results.delete_thread(thread)
        await pool.close()
