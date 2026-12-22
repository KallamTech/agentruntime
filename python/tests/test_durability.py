"""What a thread keeps when its process dies, its store fails or its text is one Postgres refuses."""

from __future__ import annotations

import asyncio
import copy
import json
import os
import time
import uuid
from contextlib import asynccontextmanager

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import tool

from agentruntime.drafting import DraftEdit, PostgresDraftStore
from agentruntime.graph import create_agent_runtime
from agentruntime.host import EngineLimits, Route, ToolPolicy
from agentruntime.results import MemoryResultStore, PostgresResultStore, StoredResult
from agentruntime.runtime import NothingToContinue, Resume, ThreadBusy, current_spend
from agentruntime.testing import ScriptedChatModel, make_host, tool_call
from agentruntime.threads import (
    DONE,
    FAILED,
    PAUSED,
    RUNNING,
    MemoryThreadStore,
    PostgresThreadStore,
    RunInfo,
)
from agentruntime.tools.ask_user import create_ask_user_tool
from agentruntime.usage import Price

DSN = os.getenv("AGENTRUNTIME_TEST_DSN")
postgres = pytest.mark.skipif(not DSN, reason="set AGENTRUNTIME_TEST_DSN to a local Postgres")


def _config(thread="t", **configurable):
    return {"configurable": {"thread_id": thread, **configurable}}


def _turn(text="go"):
    return {"messages": [HumanMessage(content=text)]}


@asynccontextmanager
async def _pool():
    from psycopg_pool import AsyncConnectionPool

    async with AsyncConnectionPool(DSN, kwargs={"autocommit": True}, open=False) as pool:
        yield pool


def _messages(values) -> list:
    return [m.content for m in values["messages"]]


def _survivor(threads: MemoryThreadStore) -> MemoryThreadStore:
    """What a database holds when the process using it dies now."""
    kept = MemoryThreadStore()
    vars(kept).update({k: copy.deepcopy(v) for k, v in vars(threads).items() if k != "_leases"})
    return kept


async def _adopted(threads: MemoryThreadStore, host):
    runtime = create_agent_runtime(threads, host=host, owner="survivor")
    [(thread_id, run)] = await runtime.orphans()
    await runtime.adopt(thread_id, run)
    return runtime


async def test_a_process_killed_in_the_first_step_leaves_the_message_to_continue_from():
    left = []

    class DiesWhileRouting:
        async def route(self, *args, **kwargs):
            left.append(_survivor(threads))
            return Route("low")

    threads = MemoryThreadStore()
    limits = EngineLimits(route_ahead=False)
    host = make_host(
        ScriptedChatModel(responses=[AIMessage(content="ok")]),
        router=DiesWhileRouting(),
        limits=limits,
    )
    await create_agent_runtime(threads, host=host).ainvoke(_turn("hello"), _config(run_id="r1"))

    model = ScriptedChatModel(responses=[AIMessage(content="answered")])
    runtime = await _adopted(left[0], make_host(model))
    values = await runtime.ainvoke(None, _config(run_id="r1"))

    assert _messages(values) == ["hello", "answered"]
    assert (await left[0].run_of("t")).state == DONE


async def test_a_process_killed_while_resuming_keeps_the_answer():
    left = []

    @tool
    def pay(amount: int) -> str:
        """Pay."""
        from agentruntime.runtime import interrupt

        answer = interrupt({"type": "input_request", "prompt": "Pay?"})
        left.append(_survivor(threads))
        return f"{answer}: paid {amount}"

    policy = ToolPolicy(pausing=frozenset({"pay"}))
    threads = MemoryThreadStore()
    model = ScriptedChatModel(responses=[tool_call("pay", "c1", amount=5), AIMessage("done")])
    runtime = create_agent_runtime(threads, host=make_host(model, [pay], policy=policy))
    await runtime.ainvoke(_turn(), _config(run_id="r1"))
    await runtime.ainvoke(Resume("yes"), _config(run_id="r2"))

    model = ScriptedChatModel(responses=[AIMessage("continued")])
    second = await _adopted(left[0], make_host(model, [pay], policy=policy))
    values = await second.ainvoke(None, _config(run_id="r2"))

    assert _messages(values) == ["go", "", "yes: paid 5", "continued"]


async def test_a_turn_writes_its_input_once_more_than_its_steps():
    writes = []

    class Counting(MemoryThreadStore):
        async def save(self, thread_id, document, version, run_id=None, owner=None):
            document_now = json.loads(document)
            writes.append((document_now["next"], len(document_now["values"]["messages"])))
            return await super().save(thread_id, document, version, run_id, owner)

    host = make_host(ScriptedChatModel(responses=[AIMessage(content="ok")]))
    await create_agent_runtime(Counting(), host=host).ainvoke(_turn(), _config())

    assert writes[0] == ("consume_pending", 1)
    assert [step for step, _ in writes].count("consume_pending") == 1


async def test_continuing_an_adopted_run_that_waits_for_an_answer_records_it_paused():
    ask = tool_call("ask_user", "q", question="Which?")
    threads = MemoryThreadStore()
    host = make_host(
        ScriptedChatModel(responses=[ask, AIMessage("done")]), [create_ask_user_tool()]
    )
    await create_agent_runtime(threads, host=host).ainvoke(_turn(), _config(run_id="r1"))
    paused = await threads.run_of("t")
    paused.state = RUNNING
    threads._runs["t"] = paused.to_json()

    runtime = await _adopted(threads, host)
    with pytest.raises(NothingToContinue):
        await runtime.ainvoke(None, _config(run_id="r1"))
    assert (await threads.run_of("t")).state == PAUSED

    values = await runtime.ainvoke(Resume("the lease"), _config(run_id="r2"))
    assert _messages(values)[-1] == "done"


async def test_continuing_an_adopted_run_that_had_finished_ends_it():
    threads = MemoryThreadStore()
    host = make_host(ScriptedChatModel(responses=[AIMessage("one"), AIMessage("two")]))
    await create_agent_runtime(threads, host=host).ainvoke(_turn(), _config(run_id="r1"))
    finished = await threads.run_of("t")
    finished.state = RUNNING
    threads._runs["t"] = finished.to_json()

    runtime = await _adopted(threads, host)
    values = await runtime.ainvoke(None, _config(run_id="r1"))
    assert _messages(values) == ["go", "one"]
    assert (await threads.run_of("t")).state == DONE

    values = await runtime.ainvoke(_turn("next"), _config(run_id="r2"))
    assert _messages(values)[-1] == "two"


class _FailsOnce(MemoryThreadStore):
    """A store whose next call of ``failing`` raises."""

    failing: str | None = None

    async def claim(self, thread_id, run, *, replacing=None):
        self._fail("claim")
        return await super().claim(thread_id, run, replacing=replacing)

    async def run_of(self, thread_id):
        self._fail("run_of")
        return await super().run_of(thread_id)

    def _fail(self, name):
        if self.failing == name:
            self.failing = None
            raise ConnectionError("the database is gone")


async def test_a_run_id_is_usable_after_the_store_failed_its_claim():
    threads = _FailsOnce()
    runtime = create_agent_runtime(threads, host=make_host(ScriptedChatModel(responses=[])))
    threads.failing = "claim"
    with pytest.raises(ConnectionError):
        await runtime.claim(_config(), "r1")
    assert (await runtime.claim(_config(), "r1")).id == "r1"


@pytest.mark.parametrize("failing", ["run_of", "claim"])
async def test_a_run_can_be_adopted_after_the_store_failed_its_adoption(failing):
    threads = _FailsOnce()
    await threads.claim("t", RunInfo(id="r1", owner="gone", state=RUNNING, started_at=time.time()))
    runtime = create_agent_runtime(threads, host=make_host(ScriptedChatModel(responses=[])))
    [(thread_id, run)] = await runtime.orphans()
    threads.failing = failing
    with pytest.raises(ConnectionError):
        await runtime.adopt(thread_id, run)
    assert (await runtime.adopt(thread_id, run)).owner == runtime.owner_id
    with pytest.raises(ThreadBusy):
        await runtime.adopt(thread_id, run)


async def test_a_run_handed_off_while_it_waits_for_jobs_keeps_its_renewed_start():
    renewed = asyncio.Event()

    @tool
    async def crawl() -> str:
        """Crawl."""
        await asyncio.Event().wait()

    class Renewing(MemoryThreadStore):
        async def renew_run(self, thread_id, run):
            kept = await super().renew_run(thread_id, run)
            renewed.set()
            return kept

    threads = Renewing()
    host = make_host(
        ScriptedChatModel(responses=[tool_call("crawl", "c1"), AIMessage("started")]),
        [crawl],
        policy=ToolPolicy(background=frozenset({"crawl"})),
    )
    runtime = create_agent_runtime(threads, host=host)
    run = asyncio.create_task(runtime.ainvoke(_turn(), _config(run_id="r1")))
    await asyncio.wait_for(renewed.wait(), 20)
    started = (await threads.run_of("t")).started_at
    waiting = runtime.shutdown(0)
    run.cancel()
    with pytest.raises(asyncio.CancelledError):
        await run
    await waiting

    handed = await threads.run_of("t")
    assert handed.handed_off
    assert handed.started_at == started


class _SendsOnFirstCall(ScriptedChatModel):
    threads: object
    entry: dict

    async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
        if not self.calls:
            await self.threads.enqueue("t", self.entry)
        return self._generate(messages, stop, run_manager, **kwargs)


@pytest.mark.parametrize("dies_at", ["save", "drop_from_inbox"])
async def test_a_message_read_by_a_run_that_dies_is_delivered_once(dies_at):
    left = []

    class Dying(MemoryThreadStore):
        async def save(self, thread_id, document, version, run_id=None, owner=None):
            if dies_at == "save" and "and this?" in document and not left:
                left.append(_survivor(self))
            return await super().save(thread_id, document, version, run_id, owner)

        async def drop_from_inbox(self, thread_id, keys, run_id=None, owner=None):
            if dies_at == "drop_from_inbox" and not left:
                left.append(_survivor(self))
            return await super().drop_from_inbox(thread_id, keys, run_id, owner)

    threads = Dying()
    model = _SendsOnFirstCall(
        responses=[AIMessage("first"), AIMessage("second")],
        threads=threads,
        entry={"id": "i1", "message": "and this?"},
    )
    values = await create_agent_runtime(threads, host=make_host(model)).ainvoke(
        _turn(), _config(run_id="r1")
    )
    assert _messages(values) == ["go", "first", "and this?", "second"]
    assert await threads.take("t") == []

    model = ScriptedChatModel(responses=[AIMessage("continued"), AIMessage("extra")])
    runtime = await _adopted(left[0], make_host(model))
    values = await runtime.ainvoke(None, _config(run_id="r1"))
    assert _messages(values) == ["go", "first", "and this?", "continued"]
    assert await left[0].take("t") == []


async def test_a_message_read_by_a_run_that_dies_is_not_repeated_in_the_next_turn():
    left = []

    class Dying(MemoryThreadStore):
        async def drop_from_inbox(self, thread_id, keys, run_id=None, owner=None):
            if not left:
                left.append(_survivor(self))
            return await super().drop_from_inbox(thread_id, keys, run_id, owner)

    threads = Dying()
    model = _SendsOnFirstCall(
        responses=[AIMessage("first"), AIMessage("second")],
        threads=threads,
        entry={"message": "and this?"},
    )
    await create_agent_runtime(threads, host=make_host(model)).ainvoke(
        _turn(), _config(run_id="r1")
    )

    model = ScriptedChatModel(responses=[AIMessage("answered")])
    runtime = create_agent_runtime(left[0], host=make_host(model), owner="survivor")
    values = await runtime.ainvoke(_turn("new"), _config(run_id="r2"))
    assert _messages(values).count("and this?") == 1


async def test_a_store_with_only_take_still_delivers_messages():
    class OnlyTakes:
        def __init__(self):
            self.inner = MemoryThreadStore()

        def __getattr__(self, name):
            if name in ("peek_inbox", "drop_from_inbox"):
                raise AttributeError(name)
            return getattr(self.inner, name)

    threads = OnlyTakes()
    model = _SendsOnFirstCall(
        responses=[AIMessage("first"), AIMessage("second")],
        threads=threads,
        entry={"message": "and this?"},
    )
    values = await create_agent_runtime(threads, host=make_host(model)).ainvoke(_turn(), _config())
    assert _messages(values) == ["go", "first", "and this?", "second"]


async def test_a_job_result_survives_a_failure_of_the_step_that_took_it():
    @tool
    async def crawl() -> str:
        """Crawl."""
        return "crawled the site"

    class FailsToRead(MemoryThreadStore):
        waited = False
        failed = False

        async def peek_inbox(self, thread_id, run_id=None, owner=None):
            if self.waited and not self.failed:
                self.failed = True
                raise ConnectionError("the database is gone")
            return await super().peek_inbox(thread_id, run_id, owner)

        async def renew_run(self, thread_id, run):
            self.waited = True
            return await super().renew_run(thread_id, run)

    threads = FailsToRead()
    host = make_host(
        ScriptedChatModel(
            responses=[tool_call("crawl", "c1"), AIMessage("started"), AIMessage("told")]
        ),
        [crawl],
        policy=ToolPolicy(background=frozenset({"crawl"})),
    )
    runtime = create_agent_runtime(threads, host=host)
    with pytest.raises(ConnectionError):
        await runtime.ainvoke(_turn(), _config(run_id="r1"))
    assert (await threads.run_of("t")).state == FAILED

    values = await runtime.ainvoke(None, _config(run_id="r2"))
    assert any("crawled the site" in str(text) for text in _messages(values))


async def test_a_run_whose_end_cannot_be_recorded_waits_before_it_tries_again():
    attempts = []

    class NeverEnds(MemoryThreadStore):
        async def end(self, thread_id, run):
            if run.state == DONE and len(attempts) < 4:
                attempts.append(time.monotonic())
                raise ConnectionError("read-only")
            return await super().end(thread_id, run)

    threads = NeverEnds()
    host = make_host(ScriptedChatModel(responses=[AIMessage("ok")]))
    values = await create_agent_runtime(threads, host=host).ainvoke(_turn(), _config())

    assert _messages(values) == ["go", "ok"]
    assert (await threads.run_of("t")).state == DONE
    gaps = [after - before for before, after in zip(attempts, attempts[1:], strict=False)]
    assert gaps[0] >= 0.05 and gaps[1] >= 0.1 and gaps[2] >= 0.2


async def test_a_turn_hook_starts_without_the_finished_runs_budget():
    seen = []

    class Hook:
        async def after_turn(self, turn):
            seen.append(current_spend())

    host = make_host(
        ScriptedChatModel(responses=[AIMessage("ok")]),
        turn_hooks=[Hook()],
        prices={"scripted": Price(input=1, output=1)},
        limits=EngineLimits(max_run_usd=0.5),
    )
    runtime = create_agent_runtime(MemoryThreadStore(), host=host)
    await runtime.ainvoke(_turn(), _config())
    assert await runtime.settled(5)
    assert seen == [None]


async def test_a_condensed_result_stays_condensed_after_a_pause():
    rows = json.dumps([{"id": i, "status": "paid"} for i in range(600)])

    @tool
    def export() -> str:
        """Export."""
        return rows

    calls = AIMessage(
        content="",
        tool_calls=[
            {"name": "export", "args": {}, "id": "c1"},
            {"name": "ask_user", "args": {"question": "Which?"}, "id": "c2"},
        ],
    )
    model = ScriptedChatModel(responses=[calls, AIMessage("done")])
    host = make_host(
        model,
        [export, create_ask_user_tool()],
        limits=EngineLimits(store_results_from_chars=1000, condense_results_from_chars=1000),
    )
    results = MemoryResultStore()
    runtime = create_agent_runtime(MemoryThreadStore(), host=host, results=results)
    await runtime.ainvoke(_turn(), _config(run_id="r1"))
    values = await runtime.ainvoke(Resume("all"), _config(run_id="r2"))

    assert values["messages"][2].content.startswith("[Condensed:")
    assert (await results.get("t", "c1")).content == rows


async def test_calls_that_share_an_id_each_run_and_keep_their_own_result():
    paid = []

    @tool
    def pay(amount: int) -> str:
        """Pay."""
        paid.append(amount)
        return f"paid {amount}"

    def call(*amounts):
        return AIMessage(
            content="",
            tool_calls=[{"name": "pay", "args": {"amount": a}, "id": "call_0"} for a in amounts],
        )

    model = ScriptedChatModel(responses=[call(1, 2), call(3), AIMessage("done")])
    runtime = create_agent_runtime(MemoryThreadStore(), host=make_host(model, [pay]))
    values = await runtime.ainvoke(_turn(), _config())

    assert paid == [1, 2, 3]
    assert _messages(values) == ["go", "", "paid 1", "paid 2", "", "paid 3", "done"]
    ids = [c["id"] for m in values["messages"] for c in getattr(m, "tool_calls", None) or []]
    assert ids[0] == "call_0" and len(set(ids)) == 3
    answered = [m.tool_call_id for m in values["messages"] if hasattr(m, "tool_call_id")]
    assert answered == ids


@postgres
async def test_postgres_threads_keep_text_holding_nul_and_lone_surrogates():
    runs = []

    @tool
    def read_file(path: str) -> str:
        """Read a file."""
        runs.append(path)
        return "a\x00b \ud800 \\u0000 \U0001f680"

    model = ScriptedChatModel(
        responses=[tool_call("read_file", "c1", path="x\x00\udfff"), AIMessage(content="done")]
    )
    thread = f"text-{uuid.uuid4()}"
    async with _pool() as pool:
        threads = PostgresThreadStore(pool)
        await threads.setup()
        runtime = create_agent_runtime(
            threads, host=make_host(model, [read_file]), results=PostgresResultStore(pool)
        )
        try:
            await runtime.ainvoke(_turn("read\x00 it \udc00"), _config(thread, run_id="r1"))

            kept = (await runtime.aget_state(_config(thread))).values["messages"]
            assert [m.content for m in kept] == [
                "read it \ufffd",
                "",
                "ab \ufffd \\u0000 \U0001f680",
                "done",
            ]
            assert kept[1].tool_calls[0]["args"] == {"path": "x\ufffd"}
            assert len(runs) == 1
            assert (await threads.run_of(thread)).state == DONE
        finally:
            await threads.delete(thread)


@postgres
async def test_postgres_inbox_run_record_and_results_keep_text_holding_nul_and_lone_surrogates():
    thread = f"text-{uuid.uuid4()}"
    async with _pool() as pool:
        threads = PostgresThreadStore(pool)
        results = PostgresResultStore(pool)
        await threads.setup()
        run = RunInfo(id="r1", owner="a", state=RUNNING, started_at=1.0, error="bad\x00 \ud800")
        try:
            assert await threads.claim(thread, run)
            assert (await threads.run_of(thread)).error == "bad \ufffd"

            assert await threads.enqueue(thread, {"message": "hi\x00 \ud800 \U0001f680"})
            assert await threads.take(thread) == [{"message": "hi \ufffd \U0001f680"}]

            part = {"type": "text", "text": "p\x00\udfff"}
            await results.save(
                thread,
                StoredResult("c\x00", "read", {"q": "a\x00"}, "one\x00 \ud800", parts=[part]),
            )
            await results.set_digest(thread, "c\x00", "short\x00 \ud800")
            stored = await results.get(thread, "c\x00")
            assert (stored.args, stored.content, stored.digest, stored.parts) == (
                {"q": "a"},
                "one \ufffd",
                "short \ufffd",
                [{"type": "text", "text": "p\ufffd"}],
            )
        finally:
            await results.delete_thread(thread)
            await threads.delete(thread)


@postgres
async def test_postgres_inbox_entries_are_dropped_once_each_by_the_run_that_read_them():
    thread = f"inbox-{uuid.uuid4()}"
    async with _pool() as pool:
        threads = PostgresThreadStore(pool)
        await threads.setup()
        try:
            run = RunInfo(id="r1", owner="a", state=RUNNING, started_at=time.time())
            assert await threads.claim(thread, run)
            sent = [{"message": "yes"}, {"message": "two", "n": 2**60}, {"message": "yes"}]
            for entry in sent[:2]:
                await threads.enqueue(thread, entry)
            read = await threads.peek_inbox(thread, "r1", "a")
            assert [entry for _, entry in read] == sent[:2]
            assert await threads.peek_inbox(thread, "r2", "a") == []
            await threads.enqueue(thread, sent[2])

            keys = [key for key, _ in read]
            assert await threads.drop_from_inbox(thread, keys, "r1", "b") is False
            assert (await threads.watch(thread))[1] == 3
            assert await threads.drop_from_inbox(thread, keys, "r1", "a") is True
            assert await threads.take(thread) == [sent[2]]
            assert await threads.drop_from_inbox(thread, keys, "r1", "a") is False
        finally:
            await threads.delete(thread)


@postgres
async def test_postgres_removing_a_draft_being_edited_leaves_nothing_of_it():
    async with _pool() as pool:
        store = PostgresDraftStore(pool)
        await store.setup()
        for _ in range(20):
            made = await store.create("Memo", "One.", "a")
            _, removed = await asyncio.gather(
                store.apply(made.draft, DraftEdit("append", "Two."), "a"),
                store.remove(made.draft),
                return_exceptions=True,
            )
            assert removed is True
            assert await store.get(made.draft) is None
            async with pool.connection() as conn:
                left = await conn.execute(
                    "SELECT count(*) FROM kare_draft_versions WHERE draft = %s", (int(made.draft),)
                )
                assert (await left.fetchone())[0] == 0
