"""Thread data written by the Python reference, for the TypeScript interop tests.

    python python_interop.py write python-interop.json   # regenerate the fixture
    python python_interop.py check typescript-out.json    # decode what TypeScript wrote
    python python_interop.py pg-pause DSN SCHEMA THREAD   # start a turn on Postgres; it pauses
    python python_interop.py pg-resume DSN SCHEMA THREAD  # answer a thread's pause on Postgres

Needs the `agentruntime` package (the Python reference) importable.
"""

import asyncio
import json
import sys

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import StructuredTool
from pydantic import Field, create_model

from agentruntime.graph import create_agent_runtime
from agentruntime.messages import from_json, to_json
from agentruntime.runtime import interrupt
from agentruntime.testing import ScriptedChatModel, make_host
from agentruntime.threads import RunInfo, MemoryThreadStore, decode, encode, check_format
from agentruntime.host import ToolPolicy


def messages():
    return [
        SystemMessage(id=None, content="Rules."),
        HumanMessage(
            id="u1",
            content=[
                {"type": "text", "text": "Look at this, café ☕"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}},
            ],
            additional_kwargs={"message_id": "m-9"},
        ),
        AIMessage(
            id="a1",
            content=[{"type": "thinking", "thinking": "hm", "signature": "s"}, {"type": "text", "text": "Here."}],
            tool_calls=[{"id": "c1", "name": "search", "args": {"q": "lease", "n": 3, "f": 1.5, "on": True, "x": None}}],
            invalid_tool_calls=[
                {"id": "c2", "name": "read", "args": "{bad", "error": "not JSON", "type": "invalid_tool_call"}
            ],
            usage_metadata={
                "input_tokens": 10,
                "output_tokens": 2,
                "total_tokens": 12,
                "input_token_details": {"cache_read": 8},
                "output_token_details": {"reasoning": 1},
            },
            response_metadata={"model_name": "model-a", "finish_reason": "tool_calls", "id": "x"},
            additional_kwargs={"tool_calls": [{"raw": True}], "refusal": None, "custom": {"k": [1, 2]}},
        ),
        ToolMessage(id="t1", content="Found.", tool_call_id="c1", name="search"),
        ToolMessage(id="t2", content="Error", tool_call_id="c2", name="read", status="error"),
        AIMessage(
            id="a2",
            content="",
            tool_calls=[{"id": "c3_result", "name": "research", "args": {"job": "c3"}}],
            additional_kwargs={"job_id": "c3"},
        ),
        ToolMessage(
            id="t3",
            content="[Background job c3 (research) finished]\n\nReport.",
            tool_call_id="c3_result",
            name="research",
            additional_kwargs={"job_id": "c3", "job_failed": False},
        ),
        AIMessage(id="a3", content="Ünïcødé answer — done.", response_metadata={"model": "model-b"}),
    ]


def ask_tool():
    async def ask(question: str) -> str:
        answer = interrupt({"type": "input_request", "prompt": question})
        return f"User said: {answer}"

    return StructuredTool.from_function(
        coroutine=ask,
        name="ask",
        description="Ask the user.",
        args_schema=create_model("ask_args", question=(str, Field(description="question"))),
    )


async def paused_thread():
    """A thread the Python engine paused at a tool's question, as its store holds it."""
    model = ScriptedChatModel(
        responses=[
            AIMessage(content="", tool_calls=[{"name": "ask", "args": {"question": "Which lease?"}, "id": "q1"}])
        ]
    )
    store = MemoryThreadStore()
    host = make_host(model, [ask_tool()], policy=ToolPolicy(pausing=frozenset({"ask"}), untracked=frozenset({"ask"})))
    runtime = create_agent_runtime(store, host=host, owner="python-runtime")
    config = {"configurable": {"thread_id": "shared", "run_id": "py-run-1"}}
    await runtime.ainvoke({"messages": [HumanMessage(content="Q")]}, config)
    document, version = await store.load("shared")
    run = await store.run_of("shared")
    return {"document": document, "version": version, "run": json.loads(run.to_json())}


def write(path: str) -> None:
    fixture = {
        "messages": [to_json(m) for m in messages()],
        "values": encode({"messages": messages(), "sources": [], "tool_calls": [{"name": "search"}]}),
        "run": json.loads(
            RunInfo(
                id="r1",
                owner="host/abc",
                state="running",
                started_at=1729700000.25,
                step="tools",
                takeovers=2,
                handed_off=True,
                began=True,
            ).to_json()
        ),
        "paused": asyncio.run(paused_thread()),
    }
    with open(path, "w") as f:
        json.dump(fixture, f, indent=2, ensure_ascii=False)
        f.write("\n")


def check(path: str) -> None:
    with open(path) as f:
        data = json.load(f)
    decoded = [from_json(m) for m in data["messages"]]
    assert [to_json(m) for m in decoded] == data["messages"], "messages changed in a round trip"
    expected = [to_json(m) for m in messages()]
    assert data["messages"] == expected, "TypeScript encoded the messages differently"
    run = RunInfo.of(data["run"])
    assert json.loads(run.to_json()) == data["run"], "run record changed in a round trip"
    for document in data.get("documents", []):
        check_format(document)
        values = decode(document["values"])
        assert encode(values)["messages"] == document["values"]["messages"]
    print("ok")


def _pg_host(replies):
    return make_host(
        ScriptedChatModel(responses=replies),
        [ask_tool()],
        policy=ToolPolicy(pausing=frozenset({"ask"}), untracked=frozenset({"ask"})),
    )


async def _on_postgres(dsn, schema, run):
    from psycopg_pool import AsyncConnectionPool

    from agentruntime.threads import PostgresThreadStore

    scoped = f"{dsn}{'&' if '?' in dsn else '?'}options=-csearch_path%3D{schema}"
    async with AsyncConnectionPool(scoped, kwargs={"autocommit": True}, open=False) as pool:
        store = PostgresThreadStore(pool)
        await store.setup()
        return await run(store)


def pg_pause(dsn, schema, thread):
    async def run(store):
        reply = AIMessage(content="", tool_calls=[{"name": "ask", "args": {"question": "Which lease?"}, "id": "q1"}])
        runtime = create_agent_runtime(store, host=_pg_host([reply]), owner="python-runtime")
        config = {"configurable": {"thread_id": thread, "run_id": "py-pause"}}
        await runtime.ainvoke({"messages": [HumanMessage(content="Q")]}, config)
        print(json.dumps((await runtime.aget_state(config)).pending.value))

    asyncio.run(_on_postgres(dsn, schema, run))


def pg_resume(dsn, schema, thread):
    async def run(store):
        from agentruntime.runtime import Resume

        runtime = create_agent_runtime(
            store, host=_pg_host([AIMessage(content="The 2023 lease.")]), owner="python-runtime"
        )
        config = {"configurable": {"thread_id": thread, "run_id": "py-resume"}}
        values = await runtime.ainvoke(Resume("2023"), config)
        print(json.dumps([to_json(m) for m in values["messages"]]))

    asyncio.run(_on_postgres(dsn, schema, run))


if __name__ == "__main__":
    command, *args = sys.argv[1:]
    {"write": write, "check": check, "pg-pause": pg_pause, "pg-resume": pg_resume}[command](*args)
