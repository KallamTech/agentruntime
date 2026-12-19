"""The per-call context window breakdown."""

from unittest.mock import patch

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool

from agentruntime.compaction import _count_text, message_tokens
from agentruntime.context_window import breakdown, provider_usage, schema_tokens
from agentruntime.graph import create_agent_runtime
from agentruntime.testing import ScriptedChatModel, StaticPrompts, captured_into, make_host
from agentruntime.threads import MemoryThreadStore

CONFIG = {"configurable": {"thread_id": "t1"}}


@tool
def search(query: str) -> str:
    """Search the documents."""
    return "found " + query


@tool
def lookup(term: str, limit: int = 5) -> str:
    """Look a term up."""
    return term


def _history():
    call = AIMessage(
        content="Let me check.",
        id="a1",
        tool_calls=[
            {"name": "search", "args": {"query": "lease"}, "id": "c1"},
            {"name": "lookup", "args": {"term": "rent"}, "id": "c2"},
        ],
    )
    return [
        HumanMessage(
            content=[
                {"type": "text", "text": "What does the lease say?"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
            ],
            id="h1",
        ),
        call,
        ToolMessage(content="x " * 400, tool_call_id="c1", id="t1"),
        ToolMessage(content="rent is due monthly", tool_call_id="c2", name="lookup", id="t2"),
    ]


def test_every_part_is_counted_once():
    history = _history()
    note = [("memory", "Known: tenant is Acme."), ("plan", "Plan:\n- read the lease")]
    sent = [
        SystemMessage(content="You are careful."),
        *history,
        SystemMessage(content="\n\n".join(text for _, text in note)),
    ]

    window = breakdown(sent, note_parts=note, tools=[search, lookup])
    parts = window["parts"]

    assert parts["system_prompt"] == message_tokens(sent[0])
    assert parts["note"] == {"memory": _count_text(note[0][1]), "plan": _count_text(note[1][1])}
    # The image is its own part; an unreadable size counts as 1024×1024.
    assert parts["images"] == 765
    assert parts["user"] == message_tokens(history[0]) - 765
    assert parts["tool_calls"] > 0
    assert parts["assistant_text"] + parts["tool_calls"] == message_tokens(history[1])
    assert list(parts["tool_results"]) == ["search", "lookup"]
    assert parts["tool_results"]["search"] == message_tokens(history[2])
    assert parts["tool_schemas"] == sum(schema_tokens([search, lookup]).values())
    assert window["media_blocks"] == 1
    assert window["largest_tool_results"][0] == {
        "tool": "search",
        "tokens": message_tokens(history[2]),
    }
    assert window["estimated_tokens"] == (
        parts["system_prompt"]
        + sum(parts["note"].values())
        + parts["user"]
        + parts["assistant_text"]
        + parts["tool_calls"]
        + sum(parts["tool_results"].values())
        + parts["tool_schemas"]
        + parts["images"]
    )


def test_trimming_savings_are_reported_per_tool():
    history = _history()
    trimmed = list(history)
    trimmed[2] = history[2].model_copy(update={"content": "[search result, see above]"})

    window = breakdown(trimmed, untrimmed=history)

    saved = message_tokens(history[2]) - message_tokens(trimmed[2])
    assert window["trimmed_saved"] == {"search": saved}
    assert window["parts"]["tool_results"]["search"] == message_tokens(trimmed[2])


def test_provider_usage_reads_cached_and_reasoning_tokens():
    response = AIMessage(
        content="ok",
        usage_metadata={
            "input_tokens": 1200,
            "output_tokens": 80,
            "total_tokens": 1280,
            "input_token_details": {"cache_read": 1024},
            "output_token_details": {"reasoning": 50},
        },
    )
    assert provider_usage(response) == {
        "input": 1200,
        "cached": 1024,
        "output": 80,
        "reasoning": 50,
    }
    assert provider_usage(AIMessage(content="ok")) == {}


async def test_each_model_call_reports_its_window():
    model = ScriptedChatModel(
        responses=[
            AIMessage(
                content="", tool_calls=[{"name": "search", "args": {"query": "q"}, "id": "c1"}]
            ),
            AIMessage(
                content="done",
                usage_metadata={"input_tokens": 300, "output_tokens": 5, "total_tokens": 305},
            ),
        ]
    )
    prompts = StaticPrompts()
    prompts.memory = "Remember: the tenant is Acme."
    runtime = create_agent_runtime(
        MemoryThreadStore(), host=make_host(model, [search], prompts=prompts)
    )

    events: list = []
    with captured_into(events):
        await runtime.ainvoke({"messages": [HumanMessage(content="find q")]}, CONFIG)

    windows = [e for e in events if e.get("type") == "context_window"]
    assert [w["call"] for w in windows] == [1, 2]
    assert windows[0]["model"] == "scripted"
    assert "memory" in windows[1]["parts"]["note"]
    assert windows[1]["parts"]["tool_results"] == {
        "search": message_tokens(ToolMessage(content="found q", tool_call_id="c1"))
    }
    assert windows[1]["provider"] == {
        "input": 300,
        "cached": 0,
        "output": 5,
        "reasoning": 0,
        "unexplained": 300 - windows[1]["estimated_tokens"],
    }
    assert windows[1]["estimated_tokens"] > windows[0]["estimated_tokens"]


async def test_a_failing_breakdown_never_fails_the_call():
    model = ScriptedChatModel(responses=[AIMessage(content="fine")])
    runtime = create_agent_runtime(MemoryThreadStore(), host=make_host(model))

    events: list = []
    with (
        patch("agentruntime.nodes.agent.breakdown", side_effect=ValueError("bad")),
        captured_into(events),
    ):
        values = await runtime.ainvoke({"messages": [HumanMessage(content="hi")]}, CONFIG)

    assert values["messages"][-1].content == "fine"
    assert not [e for e in events if e.get("type") == "context_window"]


async def test_a_saved_thread_shows_the_window_of_each_past_call():
    from agentruntime.context_window import for_thread

    model = ScriptedChatModel(
        responses=[
            AIMessage(
                content="", tool_calls=[{"name": "search", "args": {"query": "q"}, "id": "c1"}]
            ),
            AIMessage(content="done"),
        ]
    )
    runtime = create_agent_runtime(MemoryThreadStore(), host=make_host(model, [search]))
    await runtime.ainvoke({"messages": [HumanMessage(content="find q")]}, CONFIG)
    values = (await runtime.aget_state(CONFIG)).values

    windows = for_thread(values)

    assert [w["call"] for w in windows] == [1, 2]
    assert windows[0]["parts"]["system_prompt"] == message_tokens(
        SystemMessage(content="You are a test agent.")
    )
    assert windows[0]["parts"]["tool_results"] == {}
    assert list(windows[1]["parts"]["tool_results"]) == ["search"]
    assert windows[1]["estimated_tokens"] > windows[0]["estimated_tokens"]
