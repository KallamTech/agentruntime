"""The runtime itself: merging, exact resume, abandoned pauses, crash recovery, saving."""

import asyncio
import json
import os

import pytest
from langchain_core.messages import AIMessage, HumanMessage, RemoveMessage, ToolMessage
from langchain_core.tools import tool

from agentruntime.graph import create_agent_runtime
from agentruntime.host import EngineLimits, ToolPolicy
from agentruntime.message_sanitize import ABANDONED_HITL_PLACEHOLDER, INTERRUPTED_PLACEHOLDER
from agentruntime.runner import pending_interrupt
from agentruntime.runtime import (
    NothingToContinue,
    NothingToResume,
    Pause,
    Resume,
    StepLimitReached,
    interrupt,
    merge_messages,
)
from agentruntime.testing import ScriptedChatModel, make_host
from agentruntime.threads import MemoryThreadStore
from agentruntime.tools.ask_user import create_ask_user_tool

CONFIG = {"configurable": {"thread_id": "t1"}}


def _turn(text="go"):
    return {"messages": [HumanMessage(content=text)]}


def _batch(*calls):
    return AIMessage(
        content="",
        tool_calls=[{"name": name, "args": args, "id": call_id} for name, call_id, args in calls],
    )


def _results(messages):
    return {m.tool_call_id: m.content for m in messages if isinstance(m, ToolMessage)}


class _Counting:
    def __init__(self):
        self.runs: list[str] = []

        @tool
        def record(label: str) -> str:
            """Record a side effect."""
            self.runs.append(label)
            return f"recorded {label}"

        @tool
        def approve(item: str) -> str:
            """Ask before acting."""
            self.runs.append(f"approve-start {item}")
            return f"answer: {interrupt({'type': 'input_request', 'prompt': f'ok {item}?'})}"

        self.tools = [record, approve, create_ask_user_tool()]


class TestMerge:
    def test_append_replace_remove_and_ids(self):
        a = HumanMessage(content="a", id="1")
        merged = merge_messages([a], [AIMessage(content="b"), HumanMessage(content="A", id="1")])

        assert [m.content for m in merged] == ["A", "b"]
        assert merged[1].id
        assert merge_messages(merged, [RemoveMessage(id="1")])[0].content == "b"

    def test_removing_an_unknown_message_fails_loudly(self):
        with pytest.raises(ValueError):
            merge_messages([], [RemoveMessage(id="nope")])


class TestPause:
    def test_interrupt_outside_a_run_is_an_error(self):
        with pytest.raises(RuntimeError):
            interrupt({"prompt": "?"})

    def test_a_pause_slips_past_except_exception(self):
        def tool_body():
            try:
                raise Pause({"prompt": "?"}, "s")
            except Exception:
                return "swallowed"

        with pytest.raises(Pause):
            tool_body()


class TestExactResume:
    async def test_finished_siblings_never_run_again(self):
        counting = _Counting()
        model = ScriptedChatModel(
            responses=[
                _batch(
                    ("record", "r1", {"label": "before"}),
                    ("approve", "p1", {"item": "x"}),
                    ("record", "r2", {"label": "after"}),
                ),
                AIMessage(content="done"),
            ]
        )
        policy = ToolPolicy(pausing=frozenset({"approve", "ask_user"}))
        runtime = create_agent_runtime(
            MemoryThreadStore(), host=make_host(model, counting.tools, policy=policy)
        )

        await runtime.ainvoke(_turn(), CONFIG)
        assert counting.runs == ["before", "after", "approve-start x"]
        assert (await pending_interrupt(runtime, CONFIG))["prompt"] == "ok x?"

        values = await runtime.ainvoke(Resume("yes"), CONFIG)
        assert counting.runs == ["before", "after", "approve-start x", "approve-start x"]
        assert _results(values["messages"]) == {
            "r1": "recorded before",
            "r2": "recorded after",
            "p1": "answer: yes",
        }
        assert values["messages"][-1].content == "done"

    async def test_two_questions_in_one_batch_get_their_own_answers(self):
        model = ScriptedChatModel(
            responses=[
                _batch(
                    ("ask_user", "q1", {"question": "first?"}),
                    ("ask_user", "q2", {"question": "second?"}),
                ),
                AIMessage(content="done"),
            ]
        )
        runtime = create_agent_runtime(
            MemoryThreadStore(), host=make_host(model, _Counting().tools)
        )

        await runtime.ainvoke(_turn(), CONFIG)
        assert (await pending_interrupt(runtime, CONFIG))["prompt"] == "first?"
        await runtime.ainvoke(Resume("one"), CONFIG)
        assert (await pending_interrupt(runtime, CONFIG))["prompt"] == "second?"
        values = await runtime.ainvoke(Resume("two"), CONFIG)

        assert {k: v for k, v in _results(values["messages"]).items()} == {"q1": "one", "q2": "two"}

    async def test_resuming_with_nothing_pending_is_an_error(self):
        runtime = create_agent_runtime(
            MemoryThreadStore(), host=make_host(ScriptedChatModel(responses=[]))
        )
        with pytest.raises(NothingToResume):
            await runtime.ainvoke(Resume("x"), CONFIG)


class TestAbandonedPause:
    async def test_a_new_message_keeps_real_results_and_seals_the_question(self):
        counting = _Counting()
        model = ScriptedChatModel(
            responses=[
                _batch(
                    ("record", "r1", {"label": "kept"}), ("ask_user", "q1", {"question": "which?"})
                ),
                AIMessage(content="moving on"),
            ]
        )
        runtime = create_agent_runtime(MemoryThreadStore(), host=make_host(model, counting.tools))
        await runtime.ainvoke(_turn(), CONFIG)

        values = await runtime.ainvoke(_turn("never mind, do something else"), CONFIG)

        results = _results(values["messages"])
        assert results["r1"] == "recorded kept"
        assert results["q1"] == ABANDONED_HITL_PLACEHOLDER
        assert counting.runs == ["kept"]
        assert (await runtime.aget_state(CONFIG)).pending is None
        last_call = model.calls[-1]
        assert isinstance(last_call[-1], HumanMessage)


class _Crash(BaseException):
    """Stands in for the process dying mid-step."""


class TestCrashRecovery:
    def _crashing_runtime(self, store, crash_on: set):
        runs: list[str] = []

        @tool
        def work(label: str) -> str:
            """Do some work."""
            if label in crash_on:
                crash_on.discard(label)
                raise _Crash
            runs.append(label)
            return f"did {label}"

        model = ScriptedChatModel(
            responses=[
                _batch(("work", "w1", {"label": "a"}), ("work", "w2", {"label": "b"})),
                AIMessage(content="all done"),
            ]
        )
        runtime = create_agent_runtime(store, host=make_host(model, [work]))
        return runtime, runs

    async def test_continuing_a_dead_run_skips_finished_calls(self):
        store = MemoryThreadStore()
        runtime, runs = self._crashing_runtime(store, crash_on={"b"})
        with pytest.raises(_Crash):
            await runtime.ainvoke(_turn(), CONFIG)
        state = await runtime.aget_state(CONFIG)
        assert state.next == "tools"
        assert list(state.progress["done"]) == ["w1"]

        values = await runtime.ainvoke(None, CONFIG)

        assert runs == ["a", "b"]
        assert _results(values["messages"]) == {"w1": "did a", "w2": "did b"}
        assert values["messages"][-1].content == "all done"
        assert (await runtime.aget_state(CONFIG)).next == "end"

    async def test_a_new_message_after_a_crash_closes_the_dead_batch(self):
        store = MemoryThreadStore()
        runtime, runs = self._crashing_runtime(store, crash_on={"b"})
        with pytest.raises(_Crash):
            await runtime.ainvoke(_turn(), CONFIG)

        model = ScriptedChatModel(responses=[AIMessage(content="fresh")])
        fresh = create_agent_runtime(store, host=make_host(model))
        values = await fresh.ainvoke(_turn("start over"), CONFIG)

        assert _results(values["messages"]) == {"w1": "did a", "w2": INTERRUPTED_PLACEHOLDER}
        assert values["messages"][-1].content == "fresh"

    async def test_continue_is_a_no_op_when_nothing_is_unfinished_and_refused_while_a_pause_waits(
        self,
    ):
        model = ScriptedChatModel(responses=[AIMessage(content="ok")])
        runtime = create_agent_runtime(MemoryThreadStore(), host=make_host(model))
        await runtime.ainvoke(_turn(), CONFIG)
        before = await runtime.aget_state(CONFIG)

        await runtime.ainvoke(None, CONFIG)
        assert (await runtime.aget_state(CONFIG)).version == before.version

        model = ScriptedChatModel(responses=[_batch(("ask_user", "q", {"question": "?"}))])
        paused = create_agent_runtime(MemoryThreadStore(), host=make_host(model, _Counting().tools))
        await paused.ainvoke(_turn(), CONFIG)
        with pytest.raises(NothingToContinue):
            await paused.ainvoke(None, CONFIG)
        assert (await pending_interrupt(paused, CONFIG))["prompt"] == "?"
        assert (await paused.run_of(CONFIG)).state == "paused"


class TestSaving:
    async def test_progress_saves_do_not_resend_the_history(self):
        class CountingStore(MemoryThreadStore):
            def __init__(self):
                super().__init__()
                self.full, self.progress = [], []

            async def save(self, thread_id, document, version, run_id=None, owner=None):
                self.full.append(version)
                return await super().save(thread_id, document, version, run_id, owner)

            async def save_progress(
                self, thread_id, progress, next_step, version, run_id=None, owner=None
            ):
                self.progress.append((next_step, json.loads(progress)))
                return await super().save_progress(
                    thread_id, progress, next_step, version, run_id, owner
                )

        @tool
        async def look(n: int) -> str:
            """Look."""
            await asyncio.sleep(0.01)
            return f"seen {n}"

        store = CountingStore()
        model = ScriptedChatModel(
            responses=[
                _batch(("look", "l1", {"n": 1}), ("look", "l2", {"n": 2})),
                AIMessage(content="ok"),
            ]
        )
        runtime = create_agent_runtime(store, host=make_host(model, [look]))
        values = await runtime.ainvoke(_turn(), CONFIG)

        assert store.progress and {step for step, _ in store.progress} == {"tools"}
        assert all(
            "values" not in payload and set(payload["done"]) <= {"l1", "l2"}
            for _, payload in store.progress
        )
        assert len(store.full) <= 6
        state = await runtime.aget_state(CONFIG)
        assert state.next == "end" and state.progress == {}
        assert [m.id for m in state.values["messages"]] == [m.id for m in values["messages"]]

    async def test_a_failed_write_fails_the_run(self):
        class Failing(MemoryThreadStore):
            async def save(self, thread_id, document, version, run_id=None, owner=None):
                raise ConnectionResetError("db gone")

        model = ScriptedChatModel(responses=[AIMessage(content="ok")])
        runtime = create_agent_runtime(Failing(), host=make_host(model))
        with pytest.raises(ConnectionResetError):
            await runtime.ainvoke(_turn(), CONFIG)

    async def test_a_new_turn_is_saved_before_its_first_step_runs(self):
        store = MemoryThreadStore()
        model = ScriptedChatModel(responses=[])
        runtime = create_agent_runtime(store, host=make_host(model))
        with pytest.raises(AssertionError):
            await runtime.ainvoke(_turn("kept"), CONFIG)

        document, _ = await store.load("t1")
        assert document["values"]["messages"][0] == {
            "role": "user",
            "content": "kept",
            "id": document["values"]["messages"][0]["id"],
        }
        assert document["format"] == 1
        assert document["next"] == "agent"

    async def test_an_older_version_never_overwrites_a_newer_one(self):
        store = MemoryThreadStore()
        await store.save("t", json.dumps({"values": {"messages": []}, "n": 2}), 2)
        await store.save("t", json.dumps({"values": {"messages": []}, "n": 1}), 1)

        document, version = await store.load("t")
        assert (document["n"], version) == (2, 2)

    async def test_state_that_json_cannot_hold_fails_loudly(self):
        @tool
        def look() -> str:
            """Look."""
            return "seen"

        model = ScriptedChatModel(responses=[AIMessage(content="ok")])
        runtime = create_agent_runtime(MemoryThreadStore(), host=make_host(model, [look]))
        with pytest.raises(TypeError):
            await runtime.ainvoke(
                {"messages": [HumanMessage(content="hi")], "bad": object()}, CONFIG
            )

    async def test_the_step_limit_stops_the_run_and_keeps_its_state(self):
        @tool
        def look() -> str:
            """Look."""
            return "seen"

        model = ScriptedChatModel(
            responses=[_batch(("look", f"l{i}", {})) for i in range(20)], latency=0
        )
        runtime = create_agent_runtime(
            MemoryThreadStore(),
            host=make_host(
                model, [look], limits=EngineLimits(max_steps=6, wrap_up_remaining_steps=-1)
            ),
        )
        with pytest.raises(StepLimitReached):
            await runtime.ainvoke(_turn(), CONFIG)
        state = await runtime.aget_state(CONFIG)
        assert len(state.values["messages"]) > 1


class TestStreaming:
    async def test_closing_the_stream_cancels_the_run(self):
        started = asyncio.Event()

        @tool
        async def slow() -> str:
            """Takes forever."""
            started.set()
            await asyncio.sleep(30)
            return "never"

        model = ScriptedChatModel(responses=[_batch(("slow", "s1", {}))])
        runtime = create_agent_runtime(MemoryThreadStore(), host=make_host(model, [slow]))
        stream = runtime.astream(_turn(), CONFIG)
        async for kind, payload in stream:
            if kind == "custom" and payload.get("type") == "step_start":
                break
        await asyncio.wait_for(started.wait(), timeout=2)
        await asyncio.wait_for(stream.aclose(), timeout=2)

    async def test_a_failing_run_raises_from_the_stream(self):
        @tool
        def boom() -> str:
            """Fails hard."""
            raise _Crash

        model = ScriptedChatModel(responses=[_batch(("boom", "b1", {}))])
        runtime = create_agent_runtime(MemoryThreadStore(), host=make_host(model, [boom]))
        with pytest.raises(_Crash):
            [item async for item in runtime.astream(_turn(), CONFIG)]

    async def test_a_failing_load_is_marked_retryable(self):
        class Broken(MemoryThreadStore):
            async def load(self, thread_id):
                raise ConnectionResetError

        runtime = create_agent_runtime(Broken(), host=make_host(ScriptedChatModel(responses=[])))
        with pytest.raises(ConnectionResetError) as info:
            [item async for item in runtime.astream(_turn(), CONFIG)]
        assert info.value.before_run is True


@pytest.mark.skipif(
    not os.getenv("AGENTRUNTIME_TEST_DSN"), reason="set AGENTRUNTIME_TEST_DSN to a local Postgres"
)
async def test_postgres_thread_store_round_trip():
    from psycopg_pool import AsyncConnectionPool

    from agentruntime.threads import PostgresThreadStore

    pool = AsyncConnectionPool(
        os.environ["AGENTRUNTIME_TEST_DSN"], kwargs={"autocommit": True}, open=False
    )
    await pool.open()
    try:
        store = PostgresThreadStore(pool)
        await store.setup()
        thread = f"engine-test-{os.getpid()}"
        model = ScriptedChatModel(
            responses=[_batch(("ask_user", "q", {"question": "?"})), AIMessage(content="ok")]
        )
        runtime = create_agent_runtime(store, host=make_host(model, _Counting().tools))
        config = {"configurable": {"thread_id": thread}}

        await runtime.ainvoke(_turn(), config)
        assert (await pending_interrupt(runtime, config))["prompt"] == "?"
        values = await runtime.ainvoke(Resume("fine"), config)

        assert values["messages"][-1].content == "ok"
        assert (await runtime.aget_state(config)).version >= 5
        await store.save(thread, json.dumps({"values": {"messages": []}}), 1)
        assert (await runtime.aget_state(config)).values["messages"]
        await store.delete(thread)
        assert await store.load(thread) is None
    finally:
        await pool.close()
