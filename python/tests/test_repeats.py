"""Exact repeats of a tool call within a turn are answered with a note, not run again."""

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool

from agentruntime.graph import create_agent_runtime
from agentruntime.host import ToolPolicy
from agentruntime.testing import ScriptedChatModel, make_host
from agentruntime.threads import MemoryThreadStore

CONFIG = {"configurable": {"thread_id": "t"}}
runs: list[str] = []


@tool
def search(query: str) -> str:
    """Search the documents."""
    runs.append(query)
    if query == "boom":
        raise ValueError("index offline")
    return f"[Document 1, Page 1]\nResult for {query}. " + (
        "Long text. " * 1_400 if query == "big" else ""
    )


def _calls(*calls):
    return AIMessage(
        content="",
        tool_calls=[{"name": "search", "args": {"query": q}, "id": i} for i, q in calls],
    )


REPEAT_FREE = ToolPolicy(repeat_free=frozenset({"search"}))


async def _chat(turns, policy=REPEAT_FREE):
    runs.clear()
    model = ScriptedChatModel(responses=[r for turn in turns for r in turn])
    runtime = create_agent_runtime(
        MemoryThreadStore(), host=make_host(model, [search], policy=policy)
    )
    for n, _ in enumerate(turns):
        values = await runtime.ainvoke({"messages": [HumanMessage(content=f"Q{n}")]}, CONFIG)
    results = {m.tool_call_id: m.content for m in values["messages"] if isinstance(m, ToolMessage)}
    return results, list(runs)


async def test_a_repeat_later_in_the_turn_points_at_the_earlier_result():
    results, ran = await _chat(
        [[_calls(("a", "lease")), _calls(("b", "lease")), AIMessage(content="Done.")]]
    )

    assert ran == ["lease"]
    assert results["b"].startswith("Same call as earlier in this turn (a)")


async def test_repeats_in_one_batch_and_again_get_a_firmer_note():
    results, ran = await _chat(
        [
            [
                _calls(("a", "lease"), ("b", "lease"), ("c", "rent")),
                _calls(("d", "lease")),
                AIMessage(content="Done."),
            ]
        ]
    )

    assert ran == ["lease", "rent"]
    assert results["b"].startswith("Same call as earlier")
    assert "repeated this exact `search` call 2 times" in results["d"]


async def test_the_next_turn_runs_the_same_call_again():
    _, ran = await _chat(
        [
            [_calls(("a", "lease")), AIMessage(content="One.")],
            [_calls(("b", "lease")), AIMessage(content="Two.")],
        ]
    )

    assert ran == ["lease", "lease"]


async def test_a_failed_call_is_tried_again():
    results, ran = await _chat(
        [[_calls(("a", "boom")), _calls(("b", "boom")), AIMessage(content="Done.")]]
    )

    assert ran == ["boom", "boom"]
    assert results["b"].startswith("Error executing search")


async def test_a_result_trimmed_from_the_view_is_fetched_again():
    policy = ToolPolicy(repeat_free=frozenset({"search"}), trimmable=frozenset({"search"}))
    results, ran = await _chat(
        [
            [
                _calls(("a", "big")),
                _calls(("b", "lease")),
                _calls(("c", "rent")),
                _calls(("d", "big")),
                AIMessage(content="Done."),
            ]
        ],
        policy,
    )

    assert ran == ["big", "lease", "rent", "big"]
    assert results["d"].startswith("[Document 1, Page 1]")


async def test_tools_not_declared_repeat_free_always_run():
    _, ran = await _chat(
        [[_calls(("a", "lease")), _calls(("b", "lease")), AIMessage(content="Done.")]],
        ToolPolicy(),
    )

    assert ran == ["lease", "lease"]
