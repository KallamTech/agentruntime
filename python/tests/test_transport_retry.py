"""Which model-call failures the agent node retries once."""

import httpx
import openai

from agentruntime.retry import is_openai_transport_error as _is_transport_error

_REQUEST = httpx.Request("POST", "http://proxy.test/v1/chat/completions")


def test_connection_and_timeout_errors_are_retried():
    assert _is_transport_error(openai.APIConnectionError(request=_REQUEST))
    assert _is_transport_error(
        httpx.RemoteProtocolError("peer closed connection without sending complete message body")
    )
    assert _is_transport_error(httpx.ReadError("connection reset"))
    assert _is_transport_error(openai.APITimeoutError(request=_REQUEST))


def test_error_reported_inside_an_open_stream_is_retried():
    # LiteLLM >= 1.101 surfaces an upstream stall/drop mid-stream as an SSE error
    # event, which the OpenAI client raises as a bare APIError.
    exc = openai.APIError(
        "litellm.APIConnectionError: Timeout on reading data from socket", _REQUEST, body=None
    )
    assert _is_transport_error(exc)


def test_a_refused_request_is_not_retried_but_a_busy_or_failing_service_is():
    response = httpx.Response(400, request=_REQUEST)
    assert not _is_transport_error(
        openai.BadRequestError("bad request", response=response, body=None)
    )
    response = httpx.Response(401, request=_REQUEST)
    assert not _is_transport_error(
        openai.AuthenticationError("bad key", response=response, body=None)
    )
    response = httpx.Response(429, request=_REQUEST)
    assert _is_transport_error(openai.RateLimitError("slow down", response=response, body=None))
    assert not _is_transport_error(
        openai.RateLimitError(
            "You exceeded your current quota.",
            response=response,
            body={"type": "insufficient_quota", "code": "insufficient_quota"},
        )
    )
    assert not _is_transport_error(
        openai.RateLimitError(
            "Out of credit.", response=response, body={"type": "insufficient_quota", "code": 429}
        )
    )
    response = httpx.Response(503, request=_REQUEST)
    assert _is_transport_error(
        openai.InternalServerError("unavailable", response=response, body=None)
    )


class TestAnswerTextSeen:
    """The tracker that stops retries once text streamed also relays that text."""

    async def test_streamed_tokens_reach_the_stream_and_the_tracker_sees_them(self):
        from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
        from langchain_core.messages import AIMessage, HumanMessage

        from agentruntime.graph import create_agent_runtime
        from agentruntime.testing import make_host
        from agentruntime.threads import MemoryThreadStore

        model = GenericFakeChatModel(messages=iter([AIMessage(content="hello there")]))
        runtime = create_agent_runtime(MemoryThreadStore(), host=make_host(model))
        tokens = [
            payload
            async for kind, payload in runtime.astream(
                {"messages": [HumanMessage(content="hi")]}, {"configurable": {"thread_id": "t"}}
            )
            if kind == "token"
        ]

        assert len(tokens) > 1
        assert "".join(tokens) == "hello there"

    async def test_tool_call_chunks_do_not_count_as_text(self):
        from agentruntime.nodes.agent import _AnswerTextSeen

        tracker = _AnswerTextSeen()
        await tracker.on_llm_new_token("")
        assert not tracker.seen


def test_non_openai_errors_are_not_transport_errors():
    assert not _is_transport_error(ValueError("bad"))


async def test_the_host_decides_what_is_retried():
    from unittest.mock import patch

    from langchain_core.messages import AIMessage, HumanMessage

    from agentruntime.nodes.agent import agent_node
    from agentruntime.testing import ScriptedChatModel, StaticModels, make_host

    class RetriesValueErrors(StaticModels):
        def is_retryable(self, exc):
            return isinstance(exc, ValueError)

    model = ScriptedChatModel(responses=[AIMessage(content="ok")])
    real, attempts = model._generate, []

    def flaky(*args, **kwargs):
        attempts.append(1)
        if len(attempts) == 1:
            raise ValueError("provider hiccup")
        return real(*args, **kwargs)

    object.__setattr__(model, "_generate", flaky)
    host = make_host(model)
    host = host.__class__(**{**host.__dict__, "models": RetriesValueErrors(model)})
    with patch("agentruntime.nodes.agent.asyncio.sleep", return_value=None):
        result = await agent_node({"messages": [HumanMessage(content="hi")]}, {}, host=host)

    assert len(attempts) == 2
    assert result["messages"][0].content == "ok"


async def test_a_failing_call_is_tried_ten_times_with_growing_waits_each_announced():
    from unittest.mock import patch

    from langchain_core.messages import HumanMessage

    from agentruntime.nodes.agent import agent_node
    from agentruntime.testing import ScriptedChatModel, StaticModels, make_host

    class RetriesValueErrors(StaticModels):
        def is_retryable(self, exc):
            return isinstance(exc, ValueError)

    model = ScriptedChatModel(responses=[])
    attempts: list[int] = []

    def down(*args, **kwargs):
        attempts.append(1)
        raise ValueError("Can't reach the API server (ENOTFOUND)")

    object.__setattr__(model, "_generate", down)
    host = make_host(model)
    host = host.__class__(**{**host.__dict__, "models": RetriesValueErrors(model)})
    waits: list[float] = []
    events: list[dict] = []

    async def wait(seconds):
        waits.append(seconds)

    with (
        patch("agentruntime.nodes.agent.asyncio.sleep", side_effect=wait),
        patch("agentruntime.nodes.agent.emit_event", side_effect=events.append),
    ):
        try:
            await agent_node({"messages": [HumanMessage(content="hi")]}, {}, host=host)
        except ValueError:
            pass
        else:
            raise AssertionError("the tenth failure fails the call")

    assert len(attempts) == 10
    assert waits == [2, 4, 8, 16, 32, 60, 60, 60, 60]
    retries = [e for e in events if e["type"] == "model_retry"]
    assert [(e["attempt"], e["attempts"], e["seconds"]) for e in retries][:2] == [
        (1, 10, 2),
        (2, 10, 4),
    ]
    assert retries[0]["error"] == "Can't reach the API server (ENOTFOUND)"


async def test_a_call_is_tried_again_only_before_any_of_its_reply_streamed():
    from unittest.mock import patch

    from langchain_core.messages import HumanMessage

    from agentruntime.nodes.agent import agent_node
    from agentruntime.testing import ScriptedChatModel, StaticModels, make_host

    class RetriesValueErrors(StaticModels):
        def is_retryable(self, exc):
            return isinstance(exc, ValueError)

    from langchain_core.messages import AIMessageChunk
    from langchain_core.outputs import ChatGenerationChunk

    def flaky(opening: AIMessageChunk):
        attempts: list[int] = []

        class StreamsThenDrops(ScriptedChatModel):
            async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
                attempts.append(1)
                await run_manager.on_llm_new_token("", chunk=ChatGenerationChunk(message=opening))
                raise ValueError("ECONNRESET")

        model = StreamsThenDrops(responses=[])
        host = make_host(model)
        host = host.__class__(**{**host.__dict__, "models": RetriesValueErrors(model)})
        return host, attempts

    async def run(opening: AIMessageChunk) -> int:
        host, attempts = flaky(opening)
        with patch("agentruntime.nodes.agent.asyncio.sleep", return_value=None):
            try:
                await agent_node({"messages": [HumanMessage(content="hi")]}, {}, host=host)
            except ValueError:
                pass
        return len(attempts)

    part = [{"name": "read", "args": "", "id": "c1", "index": 0}]
    assert await run(AIMessageChunk(content="", tool_call_chunks=part)) == 1
    assert await run(AIMessageChunk(content="")) == 10
