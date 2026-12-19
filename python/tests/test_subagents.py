"""Sub-agents: a task behind a tool, on its own model and context."""

from dataclasses import dataclass, field, replace

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool
from pydantic import BaseModel

from agentruntime.graph import create_agent_runtime
from agentruntime.modules import ModularTools, ToolModule, module_of
from agentruntime.subagents import SubAgent, subagent
from agentruntime.task import SUBMIT_TOOL, Task
from agentruntime.testing import ScriptedChatModel, StaticModels, make_host, tool_call
from agentruntime.threads import MemoryThreadStore


@tool
def search(query: str) -> str:
    """Search the documents."""
    return f"Long result for {query}. " * 50


@dataclass
class ByModel(StaticModels):
    others: dict = field(default_factory=dict)

    def chat_model(self, model_id, effort):
        return self.others.get(model_id, self.model)


RESEARCHER = SubAgent(
    name="researcher",
    description="Reads the documents and reports what they say.",
    task=Task(
        instructions="Research, then answer in one line.",
        modules=[module_of("docs", [search])],
        model="cheap",
    ),
)


class Found(BaseModel):
    answer: str


def _parent(*responses):
    return ScriptedChatModel(responses=list(responses))


async def _run(parent, cheap, agent=RESEARCHER, configurable=None):
    host = make_host(
        parent, ModularTools([subagent(agent)]), models=ByModel(parent, others={"cheap": cheap})
    )
    config = {"configurable": {"thread_id": "chat", "case_id": "c9", **(configurable or {})}}
    return await create_agent_runtime(MemoryThreadStore(), host=host).ainvoke(
        {"messages": [HumanMessage("What does the lease say?")]}, config
    )


async def test_the_caller_sees_only_the_sub_agents_answer():
    parent = _parent(
        tool_call("researcher", "r1", request="Find the rent clause."), AIMessage("Rent is 5k.")
    )
    cheap = ScriptedChatModel(
        responses=[tool_call("search", "s1", query="rent"), AIMessage("Rent: 5k a month.")]
    )

    values = await _run(parent, cheap)

    reply = next(m for m in values["messages"] if isinstance(m, ToolMessage))
    assert reply.content == "Rent: 5k a month."
    assert all("Long result" not in str(m.content) for m in values["messages"])
    assert cheap.calls[0][-1].content == "Find the rent clause."
    assert cheap.bindings[0]["tools"] == ["search"]
    assert parent.bindings[0]["tools"] == ["researcher"]


async def test_the_sub_agent_inherits_the_callers_host_keys():
    """Without a model of its own it runs on the caller's, with the caller's host keys."""
    captured = []
    agent = SubAgent(
        name="helper",
        description="Helps.",
        task=Task(
            instructions="Help.",
            modules=[ToolModule(name="ctx", build=lambda r: captured.append(r.configurable) or [])],
        ),
    )
    parent = _parent(
        tool_call("helper", "h1", request="Go."), AIMessage("Helped."), AIMessage("Done.")
    )

    await _run(parent, ScriptedChatModel(responses=[]), agent=agent, configurable={"user_id": "u1"})

    sub = captured[-1]
    assert (sub["case_id"], sub["user_id"], sub["task"]) == ("c9", "u1", "task")
    assert sub["thread_id"] == "chat:helper:h1"


async def test_a_structured_sub_agent_returns_json():
    agent = SubAgent(
        name="finder",
        description="Finds.",
        task=Task(instructions="Find.", output=Found, model="cheap"),
    )
    parent = _parent(tool_call("finder", "f1", request="Rent?"), AIMessage("5k."))
    cheap = ScriptedChatModel(responses=[tool_call(SUBMIT_TOOL, "s1", answer="5k")])

    values = await _run(parent, cheap, agent=agent)

    reply = next(m for m in values["messages"] if isinstance(m, ToolMessage))
    assert reply.content == '{"answer": "5k"}'


@tool
def cite_page(page: int) -> str:
    """Read a page."""
    return f"[Document 3, Page {page}]\nThe rent is 5k."


READER = SubAgent(
    name="reader",
    label="Reader",
    description="Reads pages.",
    task=Task(instructions="Read.", modules=[module_of("pages", [cite_page])], model="cheap"),
)


async def test_sources_status_and_outside_content_reach_the_caller():
    from agentruntime.host import ToolPolicy

    parent = _parent(tool_call("reader", "r1", request="Rent?"), AIMessage("5k [1]."))
    cheap = ScriptedChatModel(
        responses=[tool_call("cite_page", "p1", page=4), AIMessage("5k, Document 3 p.4.")]
    )
    outside = module_of("pages", [cite_page], external=True)
    tainting = replace(READER, task=replace(READER.task, modules=[outside]))
    host = make_host(
        parent,
        ModularTools([subagent(tainting)], policy=ToolPolicy()),
        models=ByModel(parent, others={"cheap": cheap}),
    )
    runtime = create_agent_runtime(MemoryThreadStore(), host=host)
    config = {"configurable": {"thread_id": "chat"}}
    statuses = []
    async for kind, payload in runtime.astream({"messages": [HumanMessage("Rent?")]}, config):
        if kind == "custom" and payload.get("type") == "tool_status":
            statuses.append(payload["text"])
    values = (await runtime.aget_state(config)).values

    assert "⏳ Reader: cite_page" in statuses
    assert [(s["document_id"], s["pages"]) for s in values["sources"]] == [(3, [4])]
    assert values["content_seen"] is True


async def test_cancelling_the_caller_stops_the_sub_agent():
    import asyncio

    started = asyncio.Event()

    @tool
    async def slow(query: str) -> str:
        """Takes long."""
        started.set()
        await asyncio.sleep(30)
        return "late"

    agent = SubAgent(
        name="slowpoke",
        description="Slow.",
        task=Task(instructions="x", modules=[module_of("s", [slow])], model="cheap"),
    )
    parent = _parent(tool_call("slowpoke", "s1", request="Go."), AIMessage("never"))
    cheap = ScriptedChatModel(responses=[tool_call("slow", "q1", query="a"), AIMessage("late")])

    run = asyncio.create_task(_run(parent, cheap, agent=agent))
    await asyncio.wait_for(started.wait(), 5)
    run.cancel()
    try:
        await run
    except asyncio.CancelledError:
        pass

    assert len(cheap.calls) == 1
    assert len(parent.calls) == 1


async def test_a_sub_agent_in_the_background_reports_as_a_message():
    agent = replace(RESEARCHER, background=True)
    parent = _parent(
        tool_call("researcher", "r1", request="Find the rent clause.", background=True),
        AIMessage("I asked the researcher."),
        AIMessage("Rent is 5k."),
    )
    cheap = ScriptedChatModel(
        responses=[tool_call("search", "s1", query="rent"), AIMessage("Rent: 5k a month.")]
    )
    cheap.latency = 0.05

    values = await _run(parent, cheap, agent)

    started = next(m for m in values["messages"] if isinstance(m, ToolMessage))
    assert started.content.startswith("Started as background job r1.")
    report = [
        m
        for m in values["messages"]
        if isinstance(m, ToolMessage) and m.tool_call_id == "r1_result"
    ]
    head, body = report[0].content.split("\n\n", 1)
    assert head.startswith("[Background job r1 (researcher) finished]\nThe job: ")
    assert head.endswith(
        "Use it as it is: search or read again only for what it says is missing or what looks "
        "wrong."
    )
    assert body == "Rent: 5k a month."
    assert [m.content for m in values["messages"] if isinstance(m, AIMessage) and m.content] == [
        "I asked the researcher.",
        "Rent is 5k.",
    ]
