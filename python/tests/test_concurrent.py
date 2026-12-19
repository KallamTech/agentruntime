"""``ToolPolicy.concurrent``: independent calls in a batch start together."""

import asyncio
import time

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool

from agentruntime.graph import create_agent_runtime
from agentruntime.host import ToolPolicy
from agentruntime.testing import CHAT_POLICY, ScriptedChatModel, make_host
from agentruntime.threads import MemoryThreadStore

order: list[str] = []


@tool
async def fetch(url: str) -> str:
    """Fetch a page."""
    order.append(f"start {url}")
    await asyncio.sleep(0.2 if url == "slow" else 0.05)
    order.append(f"end {url}")
    if url == "bad":
        raise ValueError("404")
    return f"Page {url}."


@tool
def note(text: str) -> str:
    """Write a note."""
    order.append(f"note {text}")
    return "ok"


def _batch(*calls):
    return AIMessage(
        content="",
        tool_calls=[{"name": n, "args": a, "id": i} for i, n, a in calls],
    )


async def _run(batch, concurrent=frozenset({"fetch"})):
    order.clear()
    model = ScriptedChatModel(responses=[batch, AIMessage("done")])
    policy = ToolPolicy(**{**CHAT_POLICY.__dict__, "concurrent": concurrent})
    runtime = create_agent_runtime(
        MemoryThreadStore(), host=make_host(model, [fetch, note], policy=policy)
    )
    t0 = time.perf_counter()
    values = await runtime.ainvoke(
        {"messages": [HumanMessage("Q")]}, {"configurable": {"thread_id": "t"}}
    )
    replies = [m for m in values["messages"] if isinstance(m, ToolMessage)]
    return replies, time.perf_counter() - t0


async def test_concurrent_calls_overlap_and_keep_the_models_order():
    replies, took = await _run(
        _batch(
            ("a", "fetch", {"url": "slow"}),
            ("b", "fetch", {"url": "x"}),
            ("c", "fetch", {"url": "y"}),
        )
    )

    assert [r.tool_call_id for r in replies] == ["a", "b", "c"]
    assert [r.content for r in replies] == ["Page slow.", "Page x.", "Page y."]
    assert order[:3] == ["start slow", "start x", "start y"]
    assert took < 0.35


async def test_without_the_policy_calls_run_in_turn():
    _, took = await _run(
        _batch(("a", "fetch", {"url": "slow"}), ("b", "fetch", {"url": "x"})),
        concurrent=frozenset(),
    )

    assert order == ["start slow", "end slow", "start x", "end x"]
    assert took >= 0.25


async def test_a_failure_stays_with_its_call():
    replies, _ = await _run(_batch(("a", "fetch", {"url": "bad"}), ("b", "fetch", {"url": "x"})))

    assert replies[0].content == "Error executing fetch: 404"
    assert replies[1].content == "Page x."


async def test_other_tools_and_duplicates_still_run_in_turn():
    replies, _ = await _run(
        _batch(
            ("a", "fetch", {"url": "x"}),
            ("b", "note", {"text": "n"}),
            ("c", "fetch", {"url": "x"}),
        )
    )

    assert [r.tool_call_id for r in replies] == ["a", "b", "c"]
    assert order.count("start x") == 2
    assert order.index("note n") > order.index("end x")
