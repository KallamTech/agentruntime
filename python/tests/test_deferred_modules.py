"""Deferred modules and open_tools (SPEC §27), and cleaned tool schemas (SPEC §4)."""

from typing import Optional

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import StructuredTool, tool
from pydantic import BaseModel, Field

from agentruntime.citations import SourceCollector
from agentruntime.context_window import tool_definition
from agentruntime.graph import create_agent_runtime
from agentruntime.host import ToolRequest
from agentruntime.modules import (
    OPEN_TOOLS,
    ModularTools,
    ToolModule,
    module_of,
    selected,
    still_open,
)
from agentruntime.testing import ScriptedChatModel, make_host, tool_call
from agentruntime.threads import MemoryThreadStore


@tool
def search(query: str) -> str:
    """Search the documents."""
    return f"Found {query}."


@tool
def build_sheet(title: str) -> str:
    """Build a spreadsheet."""
    return f"Built {title}."


DOCS = module_of("docs", [search])


def _sheets(builds: list | None = None) -> ToolModule:
    def build(request):
        if builds is not None:
            builds.append(request)
        return [build_sheet]

    return ToolModule("sheets", build=build, deferred=True, summary="Spreadsheets.")


def _request(configurable=None, open_modules=None):
    return ToolRequest(
        configurable=configurable or {},
        store=None,
        sources=SourceCollector(),
        effort="thinking",
        open_modules=open_modules or {},
    )


def _names(toolset):
    return [t.name for t in toolset.tools]


async def test_a_closed_deferred_module_is_listed_not_built():
    builds: list = []
    provider = ModularTools([DOCS, _sheets(builds)])

    toolset = await provider.tools(_request())

    assert _names(toolset) == ["search", OPEN_TOOLS]
    assert builds == []
    assert toolset.modules[OPEN_TOOLS] == "open_tools"
    assert "- sheets: Spreadsheets." in toolset.tools[-1].description
    assert OPEN_TOOLS in provider.policy.untracked


async def test_an_open_deferred_module_is_built_and_open_tools_stays_last():
    provider = ModularTools([DOCS, _sheets()])

    toolset = await provider.tools(_request(open_modules={"sheets": ["build_sheet"]}))

    assert _names(toolset) == ["search", "build_sheet", OPEN_TOOLS]


async def test_a_selection_with_only_builds_deferred_modules_without_open_tools():
    provider = ModularTools([DOCS, _sheets()])

    configurable = {"tool_selection": {"only": ["sheets"]}}
    toolset = await provider.tools(_request(configurable))

    assert _names(toolset) == ["search", "build_sheet"]
    assert [t.name for t in selected(toolset.tools, toolset.modules, configurable)] == [
        "build_sheet"
    ]


async def test_no_deferred_module_means_no_open_tools():
    provider = ModularTools([DOCS])

    assert _names(await provider.tools(_request())) == ["search"]
    assert OPEN_TOOLS not in provider.policy.untracked


async def test_a_host_tool_named_open_tools_is_rejected_beside_deferred_modules():
    clash = StructuredTool.from_function(func=lambda: "", name=OPEN_TOOLS, description="x")
    provider = ModularTools([module_of("mine", [clash]), _sheets()])

    with pytest.raises(ValueError, match="open_tools"):
        await provider.tools(_request())


async def test_deferred_module_names_the_closed_module_offering_a_tool():
    provider = ModularTools([DOCS, _sheets()])

    assert await provider.deferred_module("build_sheet", _request()) == (
        "sheets",
        ["build_sheet"],
    )
    assert await provider.deferred_module("search", _request()) is None
    opened = _request(open_modules={"sheets": ["build_sheet"]})
    assert await provider.deferred_module("build_sheet", opened) is None


def test_compaction_keeps_modules_used_or_opened_in_the_turn():
    opened = {"sheets": ["build_sheet"], "graph": ["graph_find"], "web": ["fetch"]}
    kept = [AIMessage("", tool_calls=[{"name": "build_sheet", "args": {}, "id": "b1"}])]
    turn = [
        HumanMessage("Q"),
        AIMessage(
            "", tool_calls=[{"name": OPEN_TOOLS, "args": {"groups": [" graph "]}, "id": "o1"}]
        ),
    ]

    assert still_open(opened, kept, turn) == {
        "sheets": ["build_sheet"],
        "graph": ["graph_find"],
    }
    assert still_open(opened, [], [HumanMessage("Q")]) == {}


async def test_an_opened_module_is_offered_from_the_next_call_and_stays_open():
    model = ScriptedChatModel(
        responses=[
            tool_call(OPEN_TOOLS, "o1", groups=["sheets"]),
            tool_call("build_sheet", "b1", title="Costs"),
            AIMessage("Built."),
            AIMessage("Yes."),
        ]
    )
    runtime = create_agent_runtime(
        MemoryThreadStore(), host=make_host(model, ModularTools([DOCS, _sheets()]))
    )
    config = {"configurable": {"thread_id": "t"}}

    await runtime.ainvoke({"messages": [HumanMessage("Make a sheet.")]}, config)
    values = await runtime.ainvoke({"messages": [HumanMessage("Still there?")]}, config)

    assert [b["tools"] for b in model.bindings] == [
        ["search", OPEN_TOOLS],
        ["search", "build_sheet", OPEN_TOOLS],
        ["search", "build_sheet", OPEN_TOOLS],
        ["search", "build_sheet", OPEN_TOOLS],
    ]
    results = [m.content for m in values["messages"] if isinstance(m, ToolMessage)]
    assert results == ["Opened sheets: build_sheet.", "Built Costs."]
    assert values["open_modules"] == {"sheets": ["build_sheet"]}


class _Row(BaseModel):
    title: Optional[str] = Field(default=None, description="The row's title.")
    cells: list[str]


class _Args(BaseModel):
    title: str = Field(description="The sheet's title.")
    limit: Optional[int] = Field(default=None, description="How many.")
    must: Optional[str]
    rows: list[_Row] | None = None


def test_bound_schemas_drop_what_tells_the_model_nothing():
    sheet = StructuredTool.from_function(
        func=lambda **kwargs: "", name="sheet", description="Make one.", args_schema=_Args
    )

    parameters = tool_definition(sheet)["function"]["parameters"]

    assert parameters["properties"]["title"] == {
        "description": "The sheet's title.",
        "type": "string",
    }
    assert parameters["properties"]["limit"] == {"type": "integer", "description": "How many."}
    assert parameters["properties"]["must"] == {"anyOf": [{"type": "string"}, {"type": "null"}]}
    row = parameters["properties"]["rows"]["items"]
    assert row["properties"]["title"] == {"type": "string", "description": "The row's title."}
    assert parameters["required"] == ["title", "must"]
