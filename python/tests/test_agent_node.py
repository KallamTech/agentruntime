"""``agent_node`` on its own: plan refresh, reasoning, retries, wrap-up and number checks."""

import time
from unittest.mock import patch

import httpx
import openai
import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from agentruntime.host import EngineLimits
from agentruntime.nodes import agent as agent_mod
from agentruntime.nodes.agent import (
    _call_index,
    _heal_missing_tool_call_ids,
    _new_tool_results,
    _wrap_up_reason,
    agent_node,
)
from agentruntime.testing import (
    RecordingRunStore,
    ScriptedChatModel,
    StaticPrompts,
    captured_into,
    make_host,
)

PLAN = [{"id": "s1", "step_key": "read", "label": "Read it", "status": "running"}]


def _state(*messages, **extra):
    return {"messages": list(messages) or [HumanMessage(content="go")], **extra}


async def _run(host, state, configurable=None):
    events: list[dict] = []
    with captured_into(events):
        result = await agent_node(state, {"configurable": configurable or {}}, host=host)
    return result, events


class FailingRunStore(RecordingRunStore):
    async def load_plan(self, run_id):
        raise RuntimeError("db down")

    async def append_step_reasoning(self, step_id, text):
        raise RuntimeError("db down")

    async def append_message_reasoning(self, message_id, text):
        raise RuntimeError("db down")


class TestPlanRefresh:
    async def test_first_pass_loads_the_plan(self):
        model = ScriptedChatModel(responses=[AIMessage(content="ok")])
        result, _ = await _run(
            make_host(model, runs=RecordingRunStore(plan=PLAN)), _state(), {"run_id": "r1"}
        )

        assert result["plan"] == PLAN

    async def test_without_a_run_the_plan_is_empty(self):
        model = ScriptedChatModel(responses=[AIMessage(content="ok")])
        result, _ = await _run(make_host(model, runs=RecordingRunStore(plan=PLAN)), _state())

        assert result["plan"] == []

    async def test_a_failed_read_keeps_the_previous_plan(self):
        model = ScriptedChatModel(responses=[AIMessage(content="ok")])
        result, _ = await _run(
            make_host(model, runs=FailingRunStore()), _state(plan=PLAN), {"run_id": "r1"}
        )

        assert "plan" not in result

    async def test_a_plan_less_later_pass_skips_the_read(self):
        class Counting(RecordingRunStore):
            reads = 0

            async def load_plan(self, run_id):
                Counting.reads += 1
                return []

        history = [
            HumanMessage(content="go"),
            AIMessage(content="", tool_calls=[{"name": "calc", "args": {}, "id": "c1"}]),
            ToolMessage(content="2", tool_call_id="c1", name="calc"),
        ]
        model = ScriptedChatModel(responses=[AIMessage(content="ok")])
        result, _ = await _run(
            make_host(model, runs=Counting()), _state(*history), {"run_id": "r1"}
        )

        assert Counting.reads == 0
        assert result["plan"] == []

    async def test_after_a_plan_tool_the_plan_is_read_again(self):
        history = [
            HumanMessage(content="go"),
            AIMessage(content="", tool_calls=[{"name": "add_step", "args": {}, "id": "p1"}]),
            ToolMessage(content="added", tool_call_id="p1", name="add_step"),
        ]
        model = ScriptedChatModel(responses=[AIMessage(content="ok")])
        result, _ = await _run(
            make_host(model, runs=RecordingRunStore(plan=PLAN)), _state(*history), {"run_id": "r1"}
        )

        assert result["plan"] == PLAN

    async def test_fast_mode_never_has_a_plan_block(self):
        model = ScriptedChatModel(responses=[AIMessage(content="ok")])
        result, _ = await _run(
            make_host(model, runs=RecordingRunStore(plan=PLAN)),
            _state(effort="fast"),
            {"run_id": "r1"},
        )

        assert result["plan"] == []
        assert not any("Plan:" in str(m.content) for m in model.calls[0])


class TestPromptStash:
    async def test_stashed_prompt_and_memory_are_reused(self):
        model = ScriptedChatModel(responses=[AIMessage(content="ok")])
        host = make_host(model, prompts=StaticPrompts(system="NEW", memory="NEW MEMORY"))
        result, _ = await _run(
            host,
            _state(system_prompt_stable="OLD", memory_context_stable="OLD MEMORY"),
        )

        assert model.calls[0][0] == SystemMessage(content="OLD")
        assert "OLD MEMORY" in model.calls[0][-1].content
        assert "system_prompt_stable" not in result
        assert "memory_context_stable" not in result

    async def test_memory_is_fetched_once_and_stashed_even_when_empty(self):
        model = ScriptedChatModel(responses=[AIMessage(content="ok")])
        result, _ = await _run(make_host(model), _state())

        assert result["memory_context_stable"] == ""
        assert len(model.calls[0]) == 2

    async def test_loop_warning_and_attachment_manifest_join_the_trailing_note(self):
        class Prompts(StaticPrompts):
            def attachment_manifest(self, configurable):
                return "ATTACHMENTS"

            def loop_warning(self, tool_calls):
                return "STOP LOOPING"

        model = ScriptedChatModel(responses=[AIMessage(content="ok")])
        await _run(make_host(model, prompts=Prompts()), _state())

        note = model.calls[0][-1].content
        assert note.index("ATTACHMENTS") < note.index("STOP LOOPING")


class TestReasoning:
    def _narrating(self, tool="lookup"):
        return AIMessage(
            content="Let me check the lease first.",
            tool_calls=[{"name": tool, "args": {}, "id": "t1"}],
        )

    async def test_narration_goes_to_the_running_step_and_the_message(self):
        runs = RecordingRunStore(plan=PLAN)
        model = ScriptedChatModel(responses=[self._narrating()])
        _, events = await _run(
            make_host(model, runs=runs), _state(), {"run_id": "r1", "assistant_message_id": "m1"}
        )

        assert runs.step_reasoning == {"s1": ["Let me check the lease first."]}
        assert runs.message_reasoning == {"m1": ["Let me check the lease first."]}
        assert events[-1] == {
            "type": "reasoning",
            "content": "Let me check the lease first.",
            "messageId": "m1",
            "stepId": "s1",
        }

    async def test_pending_row_is_used_when_nothing_runs(self):
        runs = RecordingRunStore(plan=[{**PLAN[0], "status": "pending"}])
        model = ScriptedChatModel(responses=[self._narrating()])
        await _run(
            make_host(model, runs=runs), _state(), {"run_id": "r1", "assistant_message_id": "m1"}
        )

        assert runs.step_reasoning == {"s1": ["Let me check the lease first."]}

    async def test_the_event_is_shown_even_when_saving_it_fails(self):
        model = ScriptedChatModel(responses=[self._narrating()])
        host = make_host(model, runs=FailingRunStore())
        _, events = await _run(
            host, _state(plan=PLAN), {"run_id": "r1", "assistant_message_id": "m1"}
        )

        assert events[-1] == {
            "type": "reasoning",
            "content": "Let me check the lease first.",
            "messageId": "m1",
            "stepId": "s1",
        }

    @pytest.mark.parametrize(
        "response, configurable",
        [
            (AIMessage(content="Final answer."), {"assistant_message_id": "m1"}),
            (
                AIMessage(content="", tool_calls=[{"name": "x", "args": {}, "id": "t"}]),
                {"assistant_message_id": "m1"},
            ),
            (
                AIMessage(
                    content="Planning.",
                    tool_calls=[{"name": "propose_plan", "args": {}, "id": "t"}],
                ),
                {"assistant_message_id": "m1"},
            ),
            (
                AIMessage(content="Narration.", tool_calls=[{"name": "x", "args": {}, "id": "t"}]),
                {},
            ),
        ],
    )
    async def test_no_reasoning_event(self, response, configurable):
        runs = RecordingRunStore()
        model = ScriptedChatModel(responses=[response])
        _, events = await _run(make_host(model, runs=runs), _state(), configurable)

        assert not [e for e in events if e.get("type") == "reasoning"]
        assert runs.message_reasoning == {}

    async def test_content_blocks_are_joined(self):
        runs = RecordingRunStore()
        response = AIMessage(
            content=[{"type": "text", "text": "Part one. "}, {"type": "text", "text": "Part two."}],
            tool_calls=[{"name": "x", "args": {}, "id": "t"}],
        )
        model = ScriptedChatModel(responses=[response])
        await _run(make_host(model, runs=runs), _state(), {"assistant_message_id": "m1"})

        assert runs.message_reasoning == {"m1": ["Part one. Part two."]}


class TestModelCall:
    def _flaky(self, model, error):
        real = model._generate
        attempts: list[int] = []

        def generate(*args, **kwargs):
            attempts.append(1)
            if len(attempts) == 1:
                raise error
            return real(*args, **kwargs)

        object.__setattr__(model, "_generate", generate)
        return attempts

    async def test_http_errors_are_not_retried(self):
        request = httpx.Request("POST", "http://proxy")
        error = openai.BadRequestError(
            "bad", response=httpx.Response(400, request=request), body=None
        )
        model = ScriptedChatModel(responses=[AIMessage(content="ok")])
        attempts = self._flaky(model, error)
        with pytest.raises(openai.BadRequestError):
            await _run(make_host(model), _state())
        assert len(attempts) == 1

    async def test_a_second_transport_failure_is_raised(self):
        request = httpx.Request("POST", "http://proxy")
        model = ScriptedChatModel(responses=[])

        def always(*args, **kwargs):
            raise openai.APIConnectionError(request=request)

        object.__setattr__(model, "_generate", always)
        with patch.object(agent_mod.asyncio, "sleep", return_value=None):
            with pytest.raises(openai.APIConnectionError):
                await _run(make_host(model), _state())

    async def test_tool_calls_without_ids_get_one(self):
        response = AIMessage(content="", tool_calls=[{"name": "x", "args": {}, "id": "a"}])
        response.tool_calls[0]["id"] = None
        model = ScriptedChatModel(responses=[response])
        result, _ = await _run(make_host(model), _state())

        assert result["messages"][0].tool_calls[0]["id"].startswith("synth_")

    async def test_unbacked_numbers_in_the_answer_are_reported(self):
        history = [
            HumanMessage(content="What did it cost?"),
            AIMessage(content="", tool_calls=[{"name": "lookup", "args": {}, "id": "l1"}]),
            ToolMessage(
                content="The invoice total was 1,250.00 EUR.", tool_call_id="l1", name="lookup"
            ),
        ]
        model = ScriptedChatModel(
            responses=[AIMessage(content="It cost 1,250.00 EUR plus 9,999.00 EUR in fees.")]
        )
        _, events = await _run(make_host(model), _state(*history))

        report = next(e for e in events if e.get("type") == "number_verify")
        assert "9,999.00" in report["unverified"]
        assert "1,250.00" not in report["unverified"]

    async def test_a_failing_number_check_does_not_fail_the_turn(self):
        model = ScriptedChatModel(responses=[AIMessage(content="ok")])
        with patch.object(agent_mod, "verify_response", side_effect=RuntimeError("bug")):
            result, _ = await _run(make_host(model), _state())
        assert result["messages"][0].content == "ok"


class TestWrapUpReason:
    def test_reasons(self):
        assert (
            _wrap_up_reason({"remaining_steps": 8}, {}, 0, EngineLimits()) == "8 graph steps left"
        )
        assert _wrap_up_reason({"remaining_steps": 50}, {}, 0, EngineLimits()) is None
        started = time.time() - 26 * 60
        assert _wrap_up_reason({}, {"run_started_at": started}, 0, EngineLimits()).endswith(
            "s elapsed"
        )
        assert _wrap_up_reason({}, {"run_started_at": time.time()}, 0, EngineLimits()) is None
        assert _wrap_up_reason({}, {}, 300, EngineLimits()) == "300 tool calls"


class TestHelpers:
    def test_healing_leaves_complete_calls_alone(self):
        response = AIMessage(content="", tool_calls=[{"name": "x", "args": {}, "id": "a"}])
        assert _heal_missing_tool_call_ids(response) is response
        plain = AIMessage(content="hi")
        assert _heal_missing_tool_call_ids(plain) is plain

    def test_call_index_and_new_tool_results(self):
        history = [
            HumanMessage(content="go"),
            AIMessage(content="", tool_calls=[{"name": "a", "args": {}, "id": "1"}]),
            ToolMessage(content="x" * 40, tool_call_id="1", name="a"),
            AIMessage(content="", tool_calls=[{"name": "b", "args": {}, "id": "2"}]),
            ToolMessage(content="y", tool_call_id="2", name="b"),
        ]

        assert _call_index(history) == 3
        assert _new_tool_results(history).startswith("b:")
        assert _new_tool_results(history[:1]) == ""
