"""Empty replies, the context window, side work on a shared model, the model gate and prewarm."""

import asyncio
from dataclasses import dataclass, field

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool

from agentruntime.aux_model import AuxModel
from agentruntime.graph import create_agent_runtime
from agentruntime.host import EngineLimits, FinishedTurn
from agentruntime.nodes.agent import EMPTY_REPLY_NOTE
from agentruntime.results import MemoryResultStore
from agentruntime.side_work import ModelGate, SideJob, SideWork
from agentruntime.testing import ScriptedChatModel, StaticModels, make_host
from agentruntime.threads import MemoryThreadStore
from agentruntime.titles import Titles

SHARED = EngineLimits(shared_model=True)


def _config(run_id: str, thread_id: str = "t") -> dict:
    return {"configurable": {"thread_id": thread_id, "run_id": run_id}}


def _texts(messages) -> list:
    return [m.content for m in messages]


class SlowHook:
    """Takes ``seconds`` (cancellable) and logs when it starts and ends."""

    def __init__(self, seconds: float, drop_when_superseded: bool = False):
        self.seconds = seconds
        self.drop_when_superseded = drop_when_superseded
        self.log: list[str] = []

    async def after_turn(self, turn: FinishedTurn) -> None:
        self.log.append(f"start {turn.run_id}")
        await asyncio.sleep(self.seconds)
        self.log.append(f"end {turn.run_id}")


@tool
def cite() -> str:
    """Cite."""
    return "Cited."


@tool
def search() -> str:
    """Search."""
    return "x" * 3000


async def test_an_empty_reply_is_asked_for_again_with_a_note():
    model = ScriptedChatModel(responses=[AIMessage(""), AIMessage("The rent is 3,500.")])
    runtime = create_agent_runtime(MemoryThreadStore(), host=make_host(model))
    values = await runtime.ainvoke({"messages": [HumanMessage("Rent?")]}, _config("r1"))
    assert len(model.calls) == 2
    assert _texts(model.calls[1]) == ["You are a test agent.", "Rent?", EMPTY_REPLY_NOTE]
    assert _texts(values["messages"]) == ["Rent?", "The rent is 3,500."]


async def test_no_second_try_once_the_turn_showed_text():
    model = ScriptedChatModel(
        responses=[
            AIMessage("Rent is 3,500.", tool_calls=[{"id": "c1", "name": "cite", "args": {}}]),
            AIMessage(""),
        ]
    )
    runtime = create_agent_runtime(MemoryThreadStore(), host=make_host(model, [cite]))
    await runtime.ainvoke({"messages": [HumanMessage("Rent?")]}, _config("r1"))
    assert len(model.calls) == 2


def test_the_context_window_caps_compaction():
    model = ScriptedChatModel(responses=[])

    @dataclass
    class Windowed(StaticModels):
        def context_window(self, model_id: str) -> int:
            return 32_000

    host = make_host(model, models=Windowed(model))
    limits = host.limits_for({})
    assert (limits.compact_threshold_tokens, limits.keep_tokens, limits.rest_keep_tokens) == (
        19_200,
        12_800,
        12_800,
    )
    assert limits.compact_now_tokens == 25_600
    plain = make_host(model)
    assert plain.limits_for({}) is plain.limits


def test_a_large_window_starts_compacting_at_200k_at_the_latest():
    model = ScriptedChatModel(responses=[])

    @dataclass
    class Windowed(StaticModels):
        def context_window(self, model_id: str) -> int:
            return 1_000_000

    limits = make_host(model, models=Windowed(model)).limits_for({})
    assert (limits.compact_threshold_tokens, limits.keep_tokens) == (200_000, 100_000)
    assert limits.compact_now_tokens == 800_000


async def test_titles_wait_for_the_run_on_a_shared_model():
    main = ScriptedChatModel(responses=[AIMessage("Hi.")])
    titler = ScriptedChatModel(responses=[AIMessage("Greeting")])
    saved: list[str] = []

    async def save(configurable, title):
        saved.append(title)

    titles = Titles(AuxModel(StaticModels(titler), "aux"), save=save)
    runtime = create_agent_runtime(
        MemoryThreadStore(), host=make_host(main, titles=titles, limits=SHARED)
    )
    events = []
    async for kind, payload in runtime.astream(
        {"messages": [HumanMessage("Hello")]}, _config("r1")
    ):
        if kind == "custom":
            events.append(payload)
    assert not any(e.get("type") == "title" for e in events)
    assert await runtime.settled(5)
    assert saved == ["Greeting"]


async def test_digests_wait_for_the_run_on_a_shared_model():
    main = ScriptedChatModel(
        responses=[
            AIMessage("", tool_calls=[{"id": "c1", "name": "search", "args": {}}]),
            AIMessage("Done."),
        ]
    )
    seen: list[str] = []

    class Digester:
        async def digest(self, tool, args, content, question):
            seen.append("after" if len(main.calls) == 2 else "during")
            return "short"

    runtime = create_agent_runtime(
        MemoryThreadStore(),
        host=make_host(main, [search], digester=Digester(), limits=SHARED),
        results=MemoryResultStore(),
    )
    await runtime.ainvoke({"messages": [HumanMessage("Find it")]}, _config("r1"))
    await runtime.settled(5)
    assert seen == ["after"]


async def test_side_work_gives_way_to_a_new_turn_and_runs_again():
    hook = SlowHook(0.15)
    model = ScriptedChatModel(responses=[AIMessage("One."), AIMessage("Two.")])
    runtime = create_agent_runtime(
        MemoryThreadStore(), host=make_host(model, turn_hooks=(hook,), limits=SHARED)
    )
    await runtime.ainvoke({"messages": [HumanMessage("1")]}, _config("r1"))
    await asyncio.sleep(0.03)
    assert hook.log == ["start r1"]
    await runtime.ainvoke({"messages": [HumanMessage("2")]}, _config("r2"))
    assert await runtime.settled(5)
    assert hook.log == ["start r1", "start r1", "end r1", "start r2", "end r2"]


async def test_follow_ups_a_later_turn_superseded_are_dropped():
    hook = SlowHook(0.15, drop_when_superseded=True)
    model = ScriptedChatModel(responses=[AIMessage("One."), AIMessage("Two.")])
    runtime = create_agent_runtime(
        MemoryThreadStore(), host=make_host(model, turn_hooks=(hook,), limits=SHARED)
    )
    await runtime.ainvoke({"messages": [HumanMessage("1")]}, _config("r1"))
    await asyncio.sleep(0.03)
    await runtime.ainvoke({"messages": [HumanMessage("2")]}, _config("r2"))
    await runtime.settled(5)
    assert hook.log == ["start r1", "start r2", "end r2"]


async def test_side_work_runs_one_at_a_time():
    hooks = (SlowHook(0.04), SlowHook(0.04))
    model = ScriptedChatModel(responses=[AIMessage("One.")])
    runtime = create_agent_runtime(
        MemoryThreadStore(), host=make_host(model, turn_hooks=hooks, limits=SHARED)
    )
    await runtime.ainvoke({"messages": [HumanMessage("1")]}, _config("r1"))
    await asyncio.sleep(0.02)
    assert hooks[0].log + hooks[1].log == ["start r1"]
    await runtime.settled(5)
    assert hooks[1].log == ["start r1", "end r1"]


async def test_the_gate_holds_background_calls_and_redoes_an_interrupted_one():
    gate = ModelGate()
    order: list[str] = []
    tries = 0

    async def background():
        nonlocal tries
        tries += 1
        order.append(f"bg start {tries}")
        await asyncio.sleep(0.06)
        order.append(f"bg end {tries}")
        return tries

    async def foreground():
        order.append("fg")
        await asyncio.sleep(0.03)

    task = asyncio.ensure_future(gate.as_background(background))
    await asyncio.sleep(0.01)
    await gate.as_foreground(foreground)
    assert await task == 2
    assert order == ["bg start 1", "fg", "bg start 2", "bg end 2"]


async def test_cancelling_the_caller_cancels_a_background_call():
    gate = ModelGate()
    task = asyncio.ensure_future(gate.as_background(lambda: asyncio.sleep(10)))
    await asyncio.sleep(0.01)
    task.cancel()
    try:
        await task
    except asyncio.CancelledError:
        pass
    assert task.cancelled()


@dataclass
class Prewarming(StaticModels):
    sent: list = field(default_factory=list)

    async def prewarm(self, model_id, effort, messages, tools):
        self.sent.append((messages, [t["function"]["name"] for t in tools]))


async def test_prewarm_sends_system_prompt_history_and_tools():
    model = ScriptedChatModel(responses=[AIMessage("Hi.")])
    models = Prewarming(model)
    runtime = create_agent_runtime(
        MemoryThreadStore(), host=make_host(model, [cite], models=models)
    )
    await runtime.ainvoke({"messages": [HumanMessage("Hello")]}, _config("r1"))
    assert await runtime.prewarm(_config("r2"))
    messages, tools = models.sent[0]
    assert isinstance(messages[0], SystemMessage)
    assert _texts(messages) == ["You are a test agent.", "Hello", "Hi."]
    assert tools == ["cite"]


async def test_prewarm_without_the_providers_hook_does_nothing():
    model = ScriptedChatModel(responses=[AIMessage("Hi.")])
    runtime = create_agent_runtime(MemoryThreadStore(), host=make_host(model))
    await runtime.ainvoke({"messages": [HumanMessage("Hello")]}, _config("r1"))
    assert not await runtime.prewarm(_config("r2"))


async def test_prewarm_shows_earlier_results_as_the_cold_turn_will():
    model = ScriptedChatModel(
        responses=[
            AIMessage("", tool_calls=[{"id": "c1", "name": "search", "args": {}}]),
            AIMessage("Done."),
        ]
    )
    models = Prewarming(model)
    runtime = create_agent_runtime(
        MemoryThreadStore(),
        host=make_host(model, [search], models=models, limits=EngineLimits(rest_after_seconds=0)),
        results=MemoryResultStore(),
    )
    await runtime.ainvoke({"messages": [HumanMessage("Find it")]}, _config("r1"))
    await runtime.prewarm(_config("r2"))
    result = next(m for m in models.sent[0][0] if isinstance(m, ToolMessage))
    assert result.content.startswith("[Stored result ref='c1'")


@tool
def read() -> str:
    """Read."""
    return "ledger " * 400


async def test_near_the_window_with_nowhere_to_put_away_a_failing_summary_waits_its_back_off():
    rounds = 12
    model = ScriptedChatModel(
        responses=[
            *[
                AIMessage("", tool_calls=[{"id": f"c{k}", "name": "read", "args": {}}])
                for k in range(rounds)
            ],
            AIMessage("Done."),
        ]
    )
    summaries = 0

    class Summarizer:
        heading = "Earlier"

        async def summarize(self, prior, dropped, configurable):
            nonlocal summaries
            summaries += 1
            raise RuntimeError("the summary model is down")

    @dataclass
    class Windowed(StaticModels):
        def context_window(self, model_id: str) -> int:
            return 4_000

    host = make_host(model, [read], models=Windowed(model), summarizer=Summarizer())
    runtime = create_agent_runtime(MemoryThreadStore(), host=host)
    await runtime.ainvoke({"messages": [HumanMessage("Read the ledger.")]}, _config("r1"))
    assert 0 < summaries <= -(-rounds // 3)


async def test_a_stop_asked_of_a_run_ends_a_task_s_waits_to_try_its_model_again():
    import time

    import httpx
    import openai

    threads = MemoryThreadStore()
    request = httpx.Request("POST", "http://proxy.test/v1/chat/completions")
    failing = ScriptedChatModel(
        responses=[openai.APIConnectionError(request=request) for _ in range(20)]
    )
    inner = create_agent_runtime(threads, host=make_host(failing))

    @tool
    async def delegate() -> str:
        """Delegate."""
        await inner.ainvoke(
            {"messages": [HumanMessage("Sum the ledger.")]}, _config("sub", "t:sub")
        )
        return "Summed."

    model = ScriptedChatModel(
        responses=[
            AIMessage("", tool_calls=[{"id": "c1", "name": "delegate", "args": {}}]),
            AIMessage("Done."),
        ]
    )
    outer = create_agent_runtime(threads, host=make_host(model, [delegate]))
    started = time.monotonic()
    running = asyncio.ensure_future(
        outer.ainvoke({"messages": [HumanMessage("Sum it.")]}, _config("r1"))
    )
    while await threads.run_of("t:sub") is None:
        await asyncio.sleep(0.05)
    await asyncio.sleep(0.5)
    assert await outer.request_stop(_config("r1"), "r1")
    await asyncio.gather(running, return_exceptions=True)
    assert time.monotonic() - started < 5


async def test_side_work_is_superseded_only_by_a_later_turn_of_its_thread():
    done = []

    def job(name, thread_id):
        async def run():
            done.append(name)

        return SideJob(name, thread_id, run, drop_when_superseded=True)

    side = SideWork(lambda run, writer: asyncio.ensure_future(run()))
    side.enter("a")
    side.add(job("a1", "a"))
    side.add(job("b1", "b"))
    side.leave()
    side.enter("a")
    side.add(job("a2", "a"))
    side.leave()
    await side.drained()
    assert done == ["b1", "a2"]


async def test_side_work_keeps_nothing_of_the_threads_it_has_served():
    side = SideWork(lambda run, writer: asyncio.ensure_future(run()))
    before = len(str(vars(side)))
    for n in range(50):
        side.enter(f"thread-{n}")
        side.leave()
    assert len(str(vars(side))) == before
