import ast
import sys
import types
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool

import agentruntime
from agentruntime import create_agent
from agentruntime.agent import DEFAULT_SYSTEM_PROMPT, StaticPrompts, StaticTools, make_host
from agentruntime.host import EngineLimits, ToolRequest
from agentruntime.results import MemoryResultStore
from agentruntime.runtime import StepLimitReached
from agentruntime.testing import ScriptedChatModel, tool_call

CONFIG = {"configurable": {"thread_id": "t1"}}


@tool
def lookup_order(order_id: str) -> str:
    """Look up an order."""
    return f"order {order_id}: shipped"


def scripted(*responses):
    return ScriptedChatModel(responses=list(responses))


async def test_an_agent_calls_its_tools_and_answers():
    model = scripted(tool_call("lookup_order", "c1", order_id="1042"), AIMessage("It shipped."))
    agent = create_agent(model, [lookup_order])

    values = await agent.ainvoke({"messages": [HumanMessage("Where is 1042?")]}, CONFIG)

    assert values["messages"][-1].content == "It shipped."
    assert "order 1042: shipped" in [m.content for m in values["messages"]]
    assert model.bindings[0]["tools"] == ["lookup_order"]


async def test_the_system_prompt_is_the_one_given_or_a_helpful_assistant():
    default = scripted(AIMessage("hi"))
    given = scripted(AIMessage("hi"))

    await create_agent(default).ainvoke({"messages": [HumanMessage("hello")]}, CONFIG)
    await create_agent(given, system_prompt="You sell shoes.").ainvoke(
        {"messages": [HumanMessage("hello")]}, CONFIG
    )

    for model, text in ((default, DEFAULT_SYSTEM_PROMPT), (given, "You sell shoes.")):
        system = model.calls[0][0]
        assert isinstance(system, SystemMessage)
        assert text in system.content


async def test_a_thread_continues_from_its_earlier_turns():
    model = scripted(AIMessage("Nice to meet you, Sam."), AIMessage("You are Sam."))
    agent = create_agent(model)

    await agent.ainvoke({"messages": [HumanMessage("I am Sam.")]}, CONFIG)
    values = await agent.ainvoke({"messages": [HumanMessage("Who am I?")]}, CONFIG)

    assert [m.content for m in values["messages"]] == [
        "I am Sam.",
        "Nice to meet you, Sam.",
        "Who am I?",
        "You are Sam.",
    ]
    assert "I am Sam." in [m.content for m in model.calls[1]]


async def test_a_model_given_by_name_is_made_by_init_chat_model(monkeypatch):
    made = scripted(AIMessage("hi"))
    names = []

    def init_chat_model(name):
        names.append(name)
        return made

    chat_models = types.ModuleType("langchain.chat_models")
    chat_models.init_chat_model = init_chat_model
    monkeypatch.setitem(sys.modules, "langchain", types.ModuleType("langchain"))
    monkeypatch.setitem(sys.modules, "langchain.chat_models", chat_models)

    values = await create_agent("openai:gpt-4.1-mini").ainvoke(
        {"messages": [HumanMessage("hello")]}, CONFIG
    )

    assert names == ["openai:gpt-4.1-mini"]
    assert values["messages"][-1].content == "hi"


def test_a_model_given_by_name_without_langchain_says_what_to_install(monkeypatch):
    monkeypatch.setitem(sys.modules, "langchain", None)
    monkeypatch.setitem(sys.modules, "langchain.chat_models", None)

    with pytest.raises(ImportError, match="pip install langchain"):
        create_agent("openai:gpt-4.1-mini")


def test_the_host_names_the_model_it_was_made_for():
    named = ScriptedChatModel(responses=[])
    object.__setattr__(named, "model_name", "gpt-4.1-mini")

    assert make_host(named).models.model_id({}) == "gpt-4.1-mini"
    assert make_host(scripted()).models.model_id({}) == "scripted"
    assert make_host(named).models.model_id({"model": "other"}) == "other"


async def test_static_tools_keep_no_record_of_requests():
    tools = StaticTools(available=[lookup_order])

    for _ in range(3):
        await tools.tools(ToolRequest(configurable={}, store=None, sources=None, effort="fast"))

    assert not hasattr(tools, "requests")


async def test_an_agent_takes_its_own_prompts_and_a_result_store():
    @tool
    def export() -> str:
        """Export."""
        return "row " * 500

    model = scripted(tool_call("export", "c1"), AIMessage("done"))
    results = MemoryResultStore()
    agent = create_agent(
        model,
        [export],
        prompts=StaticPrompts(system="You audit."),
        results=results,
        limits=EngineLimits(store_results_from_chars=1000),
    )

    await agent.ainvoke({"messages": [HumanMessage("go")]}, CONFIG)

    assert model.calls[0][0].content == "You audit."
    assert (await results.get("t1", "c1")).content == "row " * 500


def test_type_checkers_see_every_name_of_the_package():
    stub = Path(agentruntime.__file__).with_suffix(".pyi").read_text()
    seen = {
        alias.asname: node.module
        for node in ast.parse(stub).body
        if isinstance(node, ast.ImportFrom)
        for alias in node.names
        if alias.name == alias.asname
    }
    assert seen == {
        name: f"agentruntime.{module}" for name, module in agentruntime._EXPORTS.items()
    }
    assert agentruntime.StepLimitReached is StepLimitReached
