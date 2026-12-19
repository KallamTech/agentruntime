"""A model service that fails, met by LangChain's own OpenAI client through the whole runtime."""

import asyncio
import json
import os
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from langchain_core.messages import HumanMessage

from agentruntime.graph import create_agent_runtime
from agentruntime.host import EngineLimits
from agentruntime.testing import make_host
from agentruntime.threads import MemoryThreadStore

langchain_openai = pytest.importorskip("langchain_openai")

OPENING = {"role": "assistant", "content": ""}


def _service(faults: list[dict]):
    """A model service speaking OpenAI's chat API that does what each fault says, in order."""
    asked: list[int] = []

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def _chunk(self, data: bytes) -> None:
            self.wfile.write(f"{len(data):x}\r\n".encode() + data + b"\r\n")
            self.wfile.flush()

        def _send(self, chunk: dict) -> None:
            self._chunk(f"data: {json.dumps(chunk)}\n\n".encode())

        def _cut(self) -> None:
            self.close_connection = True
            self.connection.shutdown(socket.SHUT_RDWR)

        def do_POST(self):
            self.rfile.read(int(self.headers.get("content-length") or 0))
            fault = faults[min(len(asked), len(faults) - 1)]
            asked.append(1)
            if fault.get("drop"):
                self._cut()
                return
            if "status" in fault:
                body = json.dumps(fault["body"]).encode()
                self.send_response(fault["status"])
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(200)
            self.send_header("content-type", "text/event-stream")
            self.send_header("transfer-encoding", "chunked")
            self.end_headers()
            deltas = [OPENING] + (
                [{"content": t} for t in fault["text"]]
                if "text" in fault
                else [
                    {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "c1",
                                "type": "function",
                                "function": {"name": "calc", "arguments": ""},
                            }
                        ]
                    },
                    {"tool_calls": [{"index": 0, "function": {"arguments": '{"x":'}}]},
                ]
            )
            cut = fault.get("cut_after")
            for k, delta in enumerate(deltas):
                if cut is not None and k >= cut:
                    self._cut()
                    return
                self._send(
                    {
                        "id": "x",
                        "object": "chat.completion.chunk",
                        "created": 0,
                        "model": "faulty",
                        "choices": [{"index": 0, "delta": delta}],
                    }
                )
            self._send(
                {
                    "id": "x",
                    "object": "chat.completion.chunk",
                    "created": 0,
                    "model": "faulty",
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                }
            )
            self._chunk(b"data: [DONE]\n\n")
            self._chunk(b"")

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_address[1]}/v1", asked


async def _ask(faults: list[dict], stop_after: float | None = None):
    server, url, asked = _service(faults)
    try:
        model = langchain_openai.ChatOpenAI(
            base_url=url, api_key="k", model="faulty", max_retries=0, timeout=10
        )
        host = make_host(model, limits=EngineLimits(model_attempts=3))
        runtime = create_agent_runtime(MemoryThreadStore(), host=host)
        config = {"configurable": {"thread_id": "t"}}
        events: list[dict] = []
        tokens: list[str] = []

        async def run():
            async for kind, payload in runtime.astream(
                {"messages": [HumanMessage(content="What do we owe?")]}, config
            ):
                if kind == "token":
                    tokens.append(payload)
                elif kind == "custom" and isinstance(payload, dict):
                    events.append(payload)

        async def stop():
            await asyncio.sleep(stop_after)
            run_info = await runtime.threads.run_of("t")
            await runtime.request_stop(config, run_info.id)

        error = None
        try:
            if stop_after is None:
                await run()
            else:
                await asyncio.gather(run(), stop())
        except Exception as exc:
            error = exc
        state = await runtime.aget_state(config)
        return {
            "asked": len(asked),
            "retries": [e for e in events if e.get("type") == "model_retry"],
            "tokens": "".join(tokens),
            "messages": state.values.get("messages", []),
            "error": error,
        }
    finally:
        server.shutdown()


async def test_a_dropped_connection_and_a_busy_service_are_tried_again_then_answered():
    out = await _ask(
        [
            {"drop": True},
            {"status": 529, "body": {"error": {"message": "Overloaded", "type": "overloaded"}}},
            {"text": ["We owe ", "EUR 1,240."]},
        ]
    )
    assert out["asked"] == 3
    assert [r["attempt"] for r in out["retries"]] == [1, 2]
    assert out["messages"][-1].content == "We owe EUR 1,240."


async def test_the_opening_chunk_alone_does_not_stop_a_retry():
    out = await _ask([{"text": ["We owe"], "cut_after": 1}, {"text": ["We owe ", "EUR 1,240."]}])
    assert out["asked"] == 2
    assert out["messages"][-1].content == "We owe EUR 1,240."


async def test_an_answer_cut_off_is_not_asked_again_nor_said_twice():
    out = await _ask([{"text": ["We owe ", "EUR 1,240."], "cut_after": 2}])
    assert out["asked"] == 1
    assert out["retries"] == []
    assert out["tokens"].count("We owe") == 1


async def test_a_tool_call_cut_off_is_not_asked_again():
    out = await _ask([{"call": True, "cut_after": 2}])
    assert out["asked"] == 1
    assert out["retries"] == []


async def test_an_account_out_of_credit_fails_at_once():
    out = await _ask(
        [
            {
                "status": 429,
                "body": {
                    "error": {
                        "message": "You exceeded your current quota.",
                        "type": "insufficient_quota",
                        "code": "insufficient_quota",
                    }
                },
            }
        ]
    )
    assert out["asked"] == 1
    assert out["retries"] == []
    assert out["error"] is not None


async def test_a_stop_asked_during_the_waits_ends_them():
    started = time.monotonic()
    out = await _ask([{"drop": True}], stop_after=0.5)
    assert out["asked"] == 1
    assert time.monotonic() - started < 4.5


@pytest.mark.skipif(
    not os.getenv("AGENTRUNTIME_TEST_DSN"), reason="set AGENTRUNTIME_TEST_DSN to a local Postgres"
)
async def test_a_stop_asked_by_another_process_ends_the_waits():
    from psycopg_pool import AsyncConnectionPool

    from agentruntime.threads import PostgresThreadStore

    server, url, asked = _service([{"drop": True}])
    pools = [
        AsyncConnectionPool(
            os.environ["AGENTRUNTIME_TEST_DSN"], kwargs={"autocommit": True}, open=False
        )
        for _ in range(2)
    ]
    try:
        for pool in pools:
            await pool.open()
        working, asking = PostgresThreadStore(pools[0]), PostgresThreadStore(pools[1])
        await working.setup()
        model = langchain_openai.ChatOpenAI(
            base_url=url, api_key="k", model="faulty", max_retries=0, timeout=10
        )
        host = make_host(model, limits=EngineLimits(model_attempts=6))
        runtime = create_agent_runtime(working, host=host, owner="worker")
        other = create_agent_runtime(asking, host=host, owner="page")
        thread = f"faults-{os.getpid()}-{time.time_ns()}"
        config = {"configurable": {"thread_id": thread}}

        async def stop():
            await asyncio.sleep(0.5)
            run_info = await asking.run_of(thread)
            assert await other.request_stop(config, run_info.id)

        started = time.monotonic()
        results = await asyncio.gather(
            runtime.ainvoke({"messages": [HumanMessage(content="What do we owe?")]}, config),
            stop(),
            return_exceptions=True,
        )
        assert time.monotonic() - started < 4.5
        assert len(asked) == 1
        assert results[1] is None
    finally:
        for pool in pools:
            await pool.close()
        server.shutdown()
