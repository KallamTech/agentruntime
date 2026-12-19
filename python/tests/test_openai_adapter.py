"""Tests for agentruntime/fallback_safe_chat.py."""

from functools import reduce

from langchain_core.messages import AIMessageChunk
from langchain_core.outputs import ChatGenerationChunk

from agentruntime.adapters.openai_chat import _AbandonedToolCallFilter


def _tool_chunk(index, call_id=None, name=None, args=""):
    message = AIMessageChunk(
        content="",
        tool_call_chunks=[
            {"index": index, "id": call_id, "name": name, "args": args, "type": "tool_call_chunk"}
        ],
    )
    return ChatGenerationChunk(message=message)


def _final_message(chunks):
    calls = _AbandonedToolCallFilter()
    passed = [c for c in chunks if not calls.accept(c)]
    return reduce(lambda a, b: a + b, passed + calls.held).message


class TestAbandonedToolCallFilter:
    def test_mid_stream_fallback_keeps_only_the_restarted_call(self):
        # sol streams half an edit_document call, stalls; the proxy continues the
        # same response with claude's own call at index 0.
        message = _final_message(
            [
                _tool_chunk(0, "call_first", "edit_document", ""),
                _tool_chunk(0, args='{"operation": "replace", "blocks": [{"type": "hea'),
                _tool_chunk(0, "toolu_claude", "complete_step", ""),
                _tool_chunk(0, args='{"step_id": "abc"}'),
            ]
        )
        assert [(tc["name"], tc["args"], tc["id"]) for tc in message.tool_calls] == [
            ("complete_step", {"step_id": "abc"}, "toolu_claude")
        ]
        assert message.invalid_tool_calls == []

    def test_parallel_calls_on_distinct_indexes_are_untouched(self):
        message = _final_message(
            [
                _tool_chunk(0, "toolu_1", "get_weather", ""),
                _tool_chunk(0, args='{"city": "Berlin"}'),
                _tool_chunk(1, "toolu_2", "get_time", ""),
                _tool_chunk(1, args='{"city": "Berlin"}'),
            ]
        )
        assert [tc["name"] for tc in message.tool_calls] == ["get_weather", "get_time"]

    def test_restart_on_one_index_leaves_the_other_call_alone(self):
        message = _final_message(
            [
                _tool_chunk(0, "call_a", "get_weather", '{"city": "Berlin"}'),
                _tool_chunk(1, "call_b", "edit_document", '{"blocks": ['),
                _tool_chunk(1, "toolu_c", "get_time", '{"city": "Rome"}'),
            ]
        )
        assert [(tc["name"], tc["id"]) for tc in message.tool_calls] == [
            ("get_weather", "call_a"),
            ("get_time", "toolu_c"),
        ]

    def test_provider_repeating_the_same_id_is_not_a_restart(self):
        message = _final_message(
            [
                _tool_chunk(0, "call_a", "get_weather", '{"city": '),
                _tool_chunk(0, "call_a", None, '"Berlin"}'),
            ]
        )
        assert message.tool_calls[0]["args"] == {"city": "Berlin"}

    def test_raw_newline_inside_an_argument_is_not_a_truncation(self):
        calls = _AbandonedToolCallFilter()
        calls.accept(_tool_chunk(0, "call_1", "edit_document", '{"text": "line one\nline two"}'))
        calls.raise_if_truncated()

    def test_text_chunks_pass_straight_through(self):
        calls = _AbandonedToolCallFilter()
        text = ChatGenerationChunk(message=AIMessageChunk(content="Hello"))
        assert calls.accept(text) is False
        assert calls.held == []


def _sse(chunks: list[dict]) -> bytes:
    import json

    return b"".join(f"data: {json.dumps(c)}\n\n".encode() for c in chunks) + b"data: [DONE]\n\n"


def _delta(model, *, call_id=None, name=None, args=None, finish=None, index=0):
    function = {k: v for k, v in (("name", name), ("arguments", args)) if v is not None}
    tool_call = {"index": index, "function": function}
    if call_id:
        tool_call.update({"id": call_id, "type": "function"})
    return {
        "id": "chatcmpl-1",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": model,
        "choices": [
            {
                "index": 0,
                "delta": {"tool_calls": [tool_call]} if not finish else {},
                "finish_reason": finish,
            }
        ],
    }


class TestSplicedStreamEndToEnd:
    """The wire format the proxy produced on 2026-09-19, through the real parser."""

    async def test_ainvoke_returns_only_the_fallback_models_call(self):
        import httpx
        from langchain_core.tools import tool

        from agentruntime.adapters.openai_chat import FallbackSafeChatOpenAI

        body = _sse(
            [
                _delta("gpt-5.6", call_id="call_first", name="edit_document", args=""),
                _delta("gpt-5.6", args='{"operation": "replace", "blocks": [{"type": "hea'),
                # the first model stalls; the router continues the same response with the fallback
                _delta("claude-opus-5.5", call_id="toolu_claude", name="complete_step", args=""),
                _delta("claude-opus-5.5", args='{"step_id": "abc"}'),
                _delta("claude-opus-5.5", finish="tool_calls"),
            ]
        )

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, content=body, headers={"content-type": "text/event-stream"})

        @tool
        def edit_document(operation: str, blocks: list) -> str:
            "Edit the document"
            return "ok"

        @tool
        def complete_step(step_id: str) -> str:
            "Complete a plan step"
            return "ok"

        model = FallbackSafeChatOpenAI(
            model="gpt-5.6",
            api_key="sk-test",
            base_url="http://proxy.test/v1",
            streaming=True,
            http_async_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        ).bind_tools([edit_document, complete_step])

        message = await model.ainvoke("finish the step")

        assert [(tc["name"], tc["args"]) for tc in message.tool_calls] == [
            ("complete_step", {"step_id": "abc"})
        ]
        assert message.invalid_tool_calls == []

    async def test_plain_chatopenai_shows_the_bug_this_class_fixes(self):
        import httpx
        from langchain_openai import ChatOpenAI

        body = _sse(
            [
                _delta(
                    "gpt-5.6",
                    call_id="call_first",
                    name="edit_document",
                    args='{"operation": "rep',
                ),
                _delta(
                    "claude-opus-5.5",
                    call_id="toolu_claude",
                    name="complete_step",
                    args='{"step_id": "abc"}',
                ),
                _delta("claude-opus-5.5", finish="tool_calls"),
            ]
        )
        model = ChatOpenAI(
            model="gpt-5.6",
            api_key="sk-test",
            base_url="http://proxy.test/v1",
            streaming=True,
            use_responses_api=False,
            http_async_client=httpx.AsyncClient(
                transport=httpx.MockTransport(
                    lambda request: httpx.Response(
                        200, content=body, headers={"content-type": "text/event-stream"}
                    )
                )
            ),
        )
        message = await model.ainvoke("finish the step")
        names = [tc["name"] for tc in message.tool_calls] + [
            tc["name"] for tc in message.invalid_tool_calls
        ]
        assert names in (["edit_documentcomplete_step"], ["edit_document", "complete_step"])

    async def test_stream_that_ends_mid_tool_call_raises_instead_of_running_half_a_call(self):
        import httpx
        import openai
        import pytest

        from agentruntime.adapters.openai_chat import FallbackSafeChatOpenAI

        # Upstream connection dropped: no fallback, and the proxy closes the
        # stream with a fabricated "stop", so finish_reason can't be trusted.
        body = _sse(
            [
                _delta(
                    "gpt-5.6",
                    call_id="call_first",
                    name="edit_document",
                    args='{"operation": "rep',
                ),
                _delta("gpt-5.6", finish="stop"),
            ]
        )
        model = FallbackSafeChatOpenAI(
            model="gpt-5.6",
            api_key="sk-test",
            base_url="http://proxy.test/v1",
            streaming=True,
            max_retries=0,
            http_async_client=httpx.AsyncClient(
                transport=httpx.MockTransport(
                    lambda request: httpx.Response(
                        200, content=body, headers={"content-type": "text/event-stream"}
                    )
                )
            ),
        )
        with pytest.raises(openai.APIConnectionError, match="middle of a tool call"):
            await model.ainvoke("write the document")


class TestSyncStream:
    def _model(self, body):
        import httpx

        from agentruntime.adapters.openai_chat import FallbackSafeChatOpenAI

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, content=body, headers={"content-type": "text/event-stream"})

        return FallbackSafeChatOpenAI(
            model="gpt-5.6",
            api_key="sk-test",
            base_url="http://proxy.test/v1",
            streaming=True,
            http_client=httpx.Client(transport=httpx.MockTransport(handler)),
        )

    def test_invoke_keeps_only_the_restarted_call(self):
        body = _sse(
            [
                _delta("a", call_id="call_a", name="first", args='{"x": '),
                _delta("b", call_id="call_b", name="second", args='{"y": 1}'),
                _delta("b", finish="tool_calls"),
            ]
        )
        message = self._model(body).invoke("go")

        assert [(tc["name"], tc["args"]) for tc in message.tool_calls] == [("second", {"y": 1})]

    def test_truncated_arguments_raise(self):
        import openai
        import pytest

        body = _sse([_delta("a", call_id="call_a", name="first", args='{"x": ')])
        with pytest.raises(openai.APIConnectionError):
            self._model(body).invoke("go")


def test_raw_tool_call_deltas_for_the_dropped_index_are_removed_too():
    message = AIMessageChunk(
        content="",
        tool_call_chunks=[
            {"index": 0, "id": "a", "name": "x", "args": "", "type": "tool_call_chunk"}
        ],
        additional_kwargs={"tool_calls": [{"index": 0, "id": "a"}, {"index": 1, "id": "b"}]},
    )
    from agentruntime.adapters.openai_chat import _without_index

    rebuilt = _without_index(ChatGenerationChunk(message=message), 0).message
    assert rebuilt.additional_kwargs["tool_calls"] == [{"index": 1, "id": "b"}]
