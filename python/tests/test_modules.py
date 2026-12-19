"""Tool modules and per-run selection."""

from dataclasses import replace

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool

from agentruntime.citations import SourceCollector
from agentruntime.graph import create_agent_runtime
from agentruntime.host import ToolPolicy, ToolRequest
from agentruntime.modules import (
    ModularTools,
    ToolModule,
    ToolSelection,
    merge_policies,
    module_of,
)
from agentruntime.results import MemoryResultStore
from agentruntime.testing import ScriptedChatModel, make_host, tool_call
from agentruntime.threads import MemoryThreadStore
from agentruntime.tools import ASK_USER, CALC, CITATIONS


@tool
def search(query: str) -> str:
    """Search the documents."""
    return f"Found {query}."


@tool
def fetch_url(url: str) -> str:
    """Fetch a web page."""
    return f"Page {url}."


DOCS = module_of("docs", [search], ToolPolicy(trimmable=frozenset({"search"})))
WEB = module_of("web", [fetch_url], external=True)


def _request(configurable=None):
    return ToolRequest(
        configurable=configurable or {}, store=None, sources=SourceCollector(), effort="thinking"
    )


def _names(toolset):
    return [t.name for t in toolset.tools]


async def test_modules_merge_their_tools_policies_and_external_marks():
    provider = ModularTools([ASK_USER, CALC, CITATIONS, DOCS, WEB])

    toolset = await provider.tools(_request())

    assert _names(toolset) == ["ask_user", "calc", "cite_sources", "search", "fetch_url"]
    assert toolset.external == frozenset({"fetch_url"})
    assert toolset.modules["cite_sources"] == "citations"
    assert provider.policy.pausing == frozenset({"ask_user"})
    assert provider.policy.untracked == frozenset({"ask_user", "calc", "cite_sources"})
    assert provider.policy.trimmable == frozenset({"search"})
    assert provider.policy.plan == frozenset()


async def test_a_dropped_module_is_not_even_built():
    built = []
    counted = ToolModule(name="counted", build=lambda r: built.append(1) or [search])
    provider = ModularTools([counted, WEB])

    toolset = await provider.tools(_request({"tool_selection": {"without": ["counted"]}}))

    assert _names(toolset) == ["fetch_url"]
    assert built == []


async def test_when_gates_a_module_per_request():
    provider = ModularTools([DOCS, replace(CALC, when=lambda r: r.effort == "fast")])

    assert _names(await provider.tools(_request())) == ["search"]


def test_selection_accepts_module_or_tool_names():
    only_docs = ToolSelection(only=frozenset({"docs", "calc"}))

    assert only_docs.allows("search", "docs")
    assert only_docs.allows("calc", "calc")
    assert not only_docs.allows("fetch_url", "web")
    assert not ToolSelection(without=frozenset({"search"})).allows("search", "docs")
    assert ToolSelection.of({"tool_selection": only_docs.to_config()}) == only_docs


def test_duplicate_names_are_rejected():
    with pytest.raises(ValueError, match="duplicate module"):
        ModularTools([DOCS, DOCS])


async def test_a_tool_in_two_modules_is_rejected():
    with pytest.raises(ValueError, match="in both"):
        await ModularTools([DOCS, module_of("again", [search])]).tools(_request())


def test_merge_is_a_union():
    merged = merge_policies(
        ToolPolicy(pausing=frozenset({"a"})), ToolPolicy(pausing=frozenset({"b"}))
    )
    assert merged.pausing == frozenset({"a", "b"})


async def test_the_engine_applies_a_selection_to_any_provider():
    """A provider not built from modules is narrowed by tool name, recall included."""
    model = ScriptedChatModel(responses=[tool_call("fetch_url", "c1", url="x"), AIMessage("ok")])
    runtime = create_agent_runtime(
        MemoryThreadStore(),
        host=make_host(model, [search, fetch_url]),
        results=MemoryResultStore(),
    )
    config = {
        "configurable": {
            "thread_id": "t",
            "tool_selection": {"without": ["fetch_url", "results"]},
        }
    }

    values = await runtime.ainvoke({"messages": [HumanMessage("Q")]}, config)

    assert model.bindings[0]["tools"] == ["search"]
    reply = next(m for m in values["messages"] if isinstance(m, ToolMessage))
    assert reply.content == "Unknown tool: fetch_url"


async def test_modular_host_runs_a_turn():
    model = ScriptedChatModel(
        responses=[tool_call("search", "c1", query="lease"), AIMessage("The lease.")]
    )
    host = make_host(model, ModularTools([CALC, DOCS]))

    values = await create_agent_runtime(MemoryThreadStore(), host=host).ainvoke(
        {"messages": [HumanMessage("Q")]}, {"configurable": {"thread_id": "t"}}
    )

    assert model.bindings[0]["tools"] == ["calc", "search"]
    assert values["messages"][-1].content == "The lease."
