"""Every event and interrupt payload the engine emits matches ``agentruntime.events``."""

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import tool

from agentruntime.events import EVENT_TYPES, InputRequest, conforms
from agentruntime.graph import create_agent_runtime
from agentruntime.runner import pending_interrupt
from agentruntime.runtime import Resume
from agentruntime.testing import (
    RecordingRunStore,
    ScriptedChatModel,
    StaticPrompts,
    make_host,
    tool_call,
)
from agentruntime.threads import MemoryThreadStore
from agentruntime.tools.ask_user import create_ask_user_tool


@tool
def lookup(query: str) -> str:
    """Look something up."""
    return f"[Document 3, Page 1] {query} 1,234.56"


@tool
def broken() -> str:
    """Fails."""
    raise RuntimeError("x")


class _Enhancer:
    async def propose(self, original, recent, configurable):
        class R:
            needs_enhancement = True
            enhanced_prompt = "Look up the 2023 lease."
            rationale = "named it"

        return R()


async def _collect(graph, state, config):
    events = []
    async for mode, chunk in graph.astream(state, config):
        if mode == "custom":
            events.append(chunk)
    return events


def _check(events):
    problems = []
    for event in events:
        shape = EVENT_TYPES.get(event.get("type"))
        if shape is None:
            problems.append(f"undeclared event {event.get('type')!r}")
        else:
            problems += [f"{event['type']}: {p}" for p in conforms(event, shape)]
    return problems


async def test_every_emitted_event_is_declared():
    threads = MemoryThreadStore()
    narrated = AIMessage(
        content="Checking the lease.",
        tool_calls=[
            {"name": "lookup", "args": {"query": "lease"}, "id": "c1"},
            {"name": "broken", "args": {}, "id": "c2"},
        ],
    )
    model = ScriptedChatModel(responses=[narrated, AIMessage(content="It was 9,999.00 EUR.")])
    runs = RecordingRunStore(plan=[{"id": "s1", "label": "Read", "status": "running"}])
    host = make_host(model, [lookup, broken], prompts=StaticPrompts(), runs=runs)
    graph = create_agent_runtime(threads, host=host)
    config = {"configurable": {"thread_id": "t", "assistant_message_id": "m1"}}
    original = threads.claim

    async def claim_then_message(thread_id, run, **kwargs):
        claimed = await original(thread_id, run, **kwargs)
        await threads.enqueue(
            thread_id, {"id": "i1", "message": "also 2022", "chat_message_id": "m2"}
        )
        return claimed

    threads.claim = claim_then_message
    events = await _collect(graph, {"messages": [HumanMessage(content="go")]}, config)

    seen = {e["type"] for e in events}
    assert {
        "tool_status",
        "step_start",
        "step_end",
        "reasoning",
        "number_verify",
        "user_message_delivered",
    } <= seen
    assert _check(events) == []


async def test_interrupt_payloads_are_input_requests():
    model = ScriptedChatModel(
        responses=[tool_call("ask_user", "q1", question="Which one?"), AIMessage(content="ok")]
    )
    host = make_host(model, [create_ask_user_tool()], enhancer=_Enhancer())
    graph = create_agent_runtime(MemoryThreadStore(), host=host)
    config = {"configurable": {"thread_id": "t", "features": {"prompt_enhancer": True}}}

    await graph.ainvoke({"messages": [HumanMessage(content="check it")]}, config)
    enhancer_pause = await pending_interrupt(graph, config)
    await graph.ainvoke(Resume({"accepted": True}), config)
    ask_pause = await pending_interrupt(graph, config)

    for payload in (enhancer_pause, ask_pause):
        assert conforms(payload, InputRequest) == []
        assert conforms(payload["inputRequest"], InputRequest.__annotations__["inputRequest"]) == []
    assert ask_pause["tool_call_id"] == "q1"


def test_conforms_reports_missing_and_unknown_keys():
    assert conforms({"type": "tool_status", "extra": 1}, EVENT_TYPES["tool_status"]) == [
        "missing text",
        "unknown extra",
    ]
