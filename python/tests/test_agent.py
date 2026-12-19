import sys
import types

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool

from agentruntime import create_agent
from agentruntime.agent import DEFAULT_SYSTEM_PROMPT, StaticTools, make_host
from agentruntime.host import ToolRequest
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
