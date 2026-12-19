"""Interrupt queue, assistant message ref, stream events, runner and the cite_sources tool."""

import pytest

from agentruntime.citations import SourceCollector
from agentruntime.message_ref import (
    REF_KEY,
    current_assistant_message_id,
    init_assistant_message_ref,
)
from agentruntime.runner import agent_token, astream_turn, pending_interrupt
from agentruntime.streaming import (
    emit_event,
    emit_live_progress,
    emit_live_progress_done,
)
from agentruntime.testing import captured_into
from agentruntime.tools.cite_sources import create_sources_tool


class TestMessageRef:
    def test_ref_wins_over_the_original_id(self):
        configurable = {"assistant_message_id": "m1"}
        ref = init_assistant_message_ref(configurable, "m1")
        ref["id"] = "m2"

        assert configurable[REF_KEY] is ref
        assert current_assistant_message_id(configurable) == "m2"

    def test_falls_back_to_the_configurable_id(self):
        configurable = {"assistant_message_id": "m1"}
        init_assistant_message_ref(configurable, None)

        assert current_assistant_message_id(configurable) == "m1"

    def test_non_dict_has_no_id(self):
        assert current_assistant_message_id(None) is None


class TestStreaming:
    def test_events_go_to_the_stream_writer(self):
        events: list[dict] = []
        with captured_into(events):
            emit_event({"type": "x"})
            emit_live_progress(1, 3, "Reading 1 of 3", can_cancel=False)
            emit_live_progress_done()

        assert events == [
            {"type": "x"},
            {
                "type": "live_progress",
                "current": 1,
                "total": 3,
                "text": "Reading 1 of 3",
                "canCancel": False,
            },
            {"type": "live_progress_done"},
        ]

    def test_emitting_outside_a_graph_is_a_no_op(self):
        emit_event({"type": "x"})


def _load_error():
    """What the runtime raises when loading the thread fails before anything ran."""
    exc = ConnectionResetError("stale connection")
    exc.before_run = True
    return exc


class _Runtime:
    def __init__(self, scripts, state=None):
        self.scripts = list(scripts)
        self.state = state
        self.calls = 0

    async def astream(self, *_args, **_kwargs):
        self.calls += 1
        for item in self.scripts.pop(0):
            if isinstance(item, BaseException):
                raise item
            yield item

    async def aget_state(self, _config):
        return self.state


class TestRunner:
    async def test_a_load_failure_is_retried_once(self):
        runtime = _Runtime([[_load_error()], [("custom", {"type": "x"})]])
        chunks = [
            c async for c in astream_turn(runtime, None, {}, retry_on=(ConnectionResetError,))
        ]

        assert chunks == [("custom", {"type": "x"})]
        assert runtime.calls == 2

    async def test_a_second_load_failure_is_raised(self):
        runtime = _Runtime([[_load_error()], [_load_error()]])
        with pytest.raises(ConnectionResetError):
            [c async for c in astream_turn(runtime, None, {}, retry_on=(ConnectionResetError,))]
        assert runtime.calls == 2

    async def test_a_failure_after_the_run_started_is_never_retried(self):
        runtime = _Runtime([[ConnectionResetError("mid-run")]])
        with pytest.raises(ConnectionResetError):
            [c async for c in astream_turn(runtime, None, {}, retry_on=(ConnectionResetError,))]
        assert runtime.calls == 1

    async def test_failure_after_a_chunk_is_not_retried(self):
        runtime = _Runtime([[("custom", {}), _load_error()]])
        seen = []
        with pytest.raises(ConnectionResetError):
            async for chunk in astream_turn(runtime, None, {}, retry_on=(ConnectionResetError,)):
                seen.append(chunk)
        assert seen == [("custom", {})] and runtime.calls == 1

    async def test_other_errors_are_not_retried(self):
        error = ValueError("bad")
        error.before_run = True
        with pytest.raises(ValueError):
            [
                c
                async for c in astream_turn(
                    _Runtime([[error]]), None, {}, retry_on=(ConnectionResetError,)
                )
            ]

    async def test_empty_stream_ends_quietly(self):
        assert [c async for c in astream_turn(_Runtime([[]]), None, {})] == []

    async def test_pending_interrupt_shapes(self):
        from agentruntime.runtime import PendingPause, ThreadState

        def state(value=None):
            pending = PendingPause("tools", "q1", value) if value is not None else None
            return ThreadState(values={}, pending=pending)

        assert await pending_interrupt(_Runtime([], state=state()), {}) is None
        assert await pending_interrupt(_Runtime([], state=state("Pick one")), {}) == {
            "prompt": "Pick one"
        }
        assert await pending_interrupt(
            _Runtime([], state=state({"type": "input_request"})), {}
        ) == {"type": "input_request"}

    def test_agent_token_only_takes_token_items(self):
        assert agent_token(("token", "hi")) == "hi"
        assert agent_token(("token", "")) is None
        assert agent_token(("custom", {"type": "x"})) is None
        assert agent_token("not a tuple") is None


class TestCiteSourcesTool:
    def _tool(self):
        collector = SourceCollector()
        return create_sources_tool(collector), collector

    def test_records_documents_and_urls(self):
        tool, collector = self._tool()
        result = tool.invoke(
            {
                "sources": [
                    {"document_id": 3, "page_numbers": [1, 2]},
                    {"url": "https://example.com/a?utm_source=x", "title": "A"},
                    "junk",
                ]
            }
        )

        assert result == "Recorded 2 source citations. Ignored 1 invalid source entry."
        assert [(s["document_id"], s["url"]) for s in collector.get_all()] == [
            (3, None),
            (None, "https://example.com/a"),
        ]

    @pytest.mark.parametrize(
        "sources, expected",
        [
            (None, "No sources to record."),
            ({}, "No sources to record."),
            ([], "Recorded 0 source citations."),
            (["a", "b"], "Recorded 0 source citations. Ignored 2 invalid source entries."),
            ({"document_id": 4}, "Recorded 1 source citations."),
        ],
    )
    def test_payload_shapes(self, sources, expected):
        tool, _ = self._tool()
        args = {} if sources is None else {"sources": sources}
        assert tool.invoke(args) == expected

    def test_duplicate_citation_is_not_recorded_twice(self):
        tool, _ = self._tool()
        tool.invoke({"sources": [{"document_id": 3, "page_numbers": [1]}]})
        assert tool.invoke({"sources": [{"document_id": 3, "page_numbers": [1]}]}) == (
            "Recorded 0 source citations."
        )
