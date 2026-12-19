"""A message in the inbox may carry host keys; the run uses them from that message on."""

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import tool

from agentruntime.graph import create_agent_runtime
from agentruntime.testing import ScriptedChatModel, StaticTools, make_host
from agentruntime.threads import MemoryThreadStore


async def test_a_message_with_host_keys_changes_them_for_the_rest_of_the_run():
    runtime = None
    config = {"configurable": {"thread_id": "t", "draft": "v1", "features": {"a": True}}}

    @tool
    async def lookup(query: str) -> str:
        """Look something up."""
        await runtime.send(
            config,
            {
                "id": "m2",
                "message": "Use the new draft.",
                "configurable": {
                    "draft": "v2",
                    "features": {"a": False},
                    "run_id": "x",
                    "run_started_at": 1.0,
                },
            },
        )
        return "found"

    seen = []

    class Recording(StaticTools):
        async def tools(self, request):
            seen.append((request.configurable["draft"], dict(request.configurable["features"])))
            return await super().tools(request)

    tools = Recording(available=[lookup])
    model = ScriptedChatModel(
        responses=[
            AIMessage(
                content="", tool_calls=[{"name": "lookup", "args": {"query": "q"}, "id": "c1"}]
            ),
            AIMessage(content="Done with the new draft."),
        ]
    )
    runtime = create_agent_runtime(MemoryThreadStore(), host=make_host(model, tools))
    values = await runtime.ainvoke({"messages": [HumanMessage(content="Go.")]}, config)

    assert values["messages"][-2].content == "Use the new draft."
    assert seen[0] == ("v1", {"a": True})
    assert seen[-1] == ("v2", {"a": True})
    assert config["configurable"].get("run_id") != "x"
    assert "run_started_at" not in config["configurable"]


async def test_a_pausing_tool_that_did_not_ask_is_read_as_results():
    from agentruntime.host import ToolPolicy
    from agentruntime.testing import captured_into

    @tool
    async def propose(steps: str) -> str:
        """Propose a plan; small plans need no approval."""
        return "Plan accepted."

    model = ScriptedChatModel(
        responses=[
            AIMessage(
                content="", tool_calls=[{"name": "propose", "args": {"steps": "a"}, "id": "p1"}]
            ),
            AIMessage(content="Done."),
        ]
    )
    host = make_host(model, [propose], policy=ToolPolicy(pausing=frozenset({"propose"})))
    runtime = create_agent_runtime(MemoryThreadStore(), host=host)
    events: list = []
    with captured_into(events):
        await runtime.ainvoke(
            {"messages": [HumanMessage(content="Go.")]}, {"configurable": {"thread_id": "t"}}
        )
    phases = [e["phase"] for e in events if e.get("type") == "model_start"]
    assert phases == ["question", "results"]


async def test_saved_keys_go_with_the_thread_and_follow_an_inbox_message():
    runtime = None
    config = {"configurable": {"thread_id": "t", "draft": "v1", "secret": "s"}}

    @tool
    async def lookup(query: str) -> str:
        """Look something up."""
        await runtime.send(
            config, {"id": "m2", "message": "Use v2.", "configurable": {"draft": "v2"}}
        )
        return "found"

    model = ScriptedChatModel(
        responses=[
            AIMessage(
                content="", tool_calls=[{"name": "lookup", "args": {"query": "q"}, "id": "c1"}]
            ),
            AIMessage(content="Done."),
        ]
    )
    store = MemoryThreadStore()
    runtime = create_agent_runtime(
        store, host=make_host(model, [lookup], saved_keys=frozenset({"draft"}))
    )
    await runtime.ainvoke({"messages": [HumanMessage(content="Go.")]}, config)

    state = await runtime.aget_state(config)
    assert state.values["host_keys"] == {"draft": "v2"}
