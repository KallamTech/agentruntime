"""The agent engine on its own: scripted model, fake host, no host imports."""

import asyncio
from unittest.mock import patch

import httpx
import openai
import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool

from agentruntime.citations import CitationFormat
from agentruntime.context import RunContext
from agentruntime.graph import create_agent_runtime
from agentruntime.host import EngineLimits, ToolPolicy
from agentruntime.nodes.compact import compact_messages
from agentruntime.runner import pending_interrupt
from agentruntime.runtime import Resume, per_run
from agentruntime.testing import (
    RecordingRunStore,
    ScriptedChatModel,
    StaticTools,
    make_host,
    tool_call,
)
from agentruntime.threads import MemoryThreadStore
from agentruntime.tools.ask_user import create_ask_user_tool
from agentruntime.tools.calc import create_calc_tool


def _config(thread: str = "t1", **configurable) -> dict:
    return {"configurable": {"thread_id": thread, **configurable}}


def _turn(text: str) -> dict:
    return {"messages": [HumanMessage(content=text)]}


@tool
def lookup(query: str) -> str:
    """Look something up."""
    return f"[Document 7, Page 2] notes about {query}"


async def _run(host, state, config, threads=None):
    graph = create_agent_runtime(threads or MemoryThreadStore(), host=host)
    custom: list[dict] = []
    async for mode, chunk in graph.astream(state, config):
        if mode == "custom":
            custom.append(chunk)
    return graph, (await graph.aget_state(config)).values, custom


class TestLoop:
    async def test_answer_without_tools_ends_the_turn(self):
        model = ScriptedChatModel(responses=[AIMessage(content="Hello there.")])
        _, values, _ = await _run(make_host(model), _turn("hi"), _config())

        assert values["messages"][-1].content == "Hello there."
        assert isinstance(model.calls[0][0], SystemMessage)
        assert values["system_prompt_stable"] == "You are a test agent."

    async def test_tool_result_reaches_the_next_model_call(self):
        model = ScriptedChatModel(
            responses=[tool_call("calc", "c1", expression="6*7"), AIMessage(content="42.")]
        )
        _, values, custom = await _run(
            make_host(model, [create_calc_tool()]), _turn("6*7?"), _config()
        )

        tool_messages = [m for m in model.calls[1] if isinstance(m, ToolMessage)]
        assert "42" in tool_messages[0].content
        assert values["tool_calls"] == [
            {"name": "calc", "args": {"expression": "6*7"}, "status": "complete"}
        ]
        assert values["messages"][-1].content == "42."

    async def test_untracked_tool_emits_no_step_events_but_tracked_tool_does(self):
        model = ScriptedChatModel(
            responses=[
                AIMessage(
                    content="",
                    tool_calls=[
                        {"name": "calc", "args": {"expression": "1+1"}, "id": "c1"},
                        {"name": "lookup", "args": {"query": "x"}, "id": "c2"},
                    ],
                ),
                AIMessage(content="done"),
            ]
        )
        _, _, custom = await _run(
            make_host(model, [create_calc_tool(), lookup]), _turn("go"), _config()
        )

        steps = [e for e in custom if e.get("type") == "step_start"]
        assert [e["stepKey"] for e in steps] == ["lookup"]
        assert [e["status"] for e in custom if e.get("type") == "step_end"] == ["completed"]

    async def test_run_store_wraps_tracked_tools_when_the_run_has_an_id(self):
        runs = RecordingRunStore()
        model = ScriptedChatModel(
            responses=[tool_call("lookup", "c1", query="x"), AIMessage(content="done")]
        )
        host = make_host(model, [lookup], runs=runs)
        await _run(host, _turn("go"), _config(run_id="r1"))

        assert runs.tool_steps == [
            {"run_id": "r1", "step_key": "lookup", "parent_step_id": None, "status": "completed"}
        ]

    async def test_tools_are_built_once_per_round_and_run_with_fresh_closures(self):
        model = ScriptedChatModel(
            responses=[
                tool_call("lookup", "c1", query="a"),
                tool_call("lookup", "c2", query="b"),
                tool_call("lookup", "c3", query="c"),
                AIMessage(content="done"),
            ]
        )
        tools = StaticTools(available=[lookup])
        await _run(make_host(model, tools), _turn("go"), _config())

        assert len(model.calls) == 4
        assert len(tools.requests) == 4
        assert len({id(r.sources) for r in tools.requests}) == 4

    async def test_per_run_values_are_made_once_per_run(self):
        made: list[object] = []

        @tool
        def client_id(query: str) -> str:
            """Which client the run uses."""
            return str(id(per_run("client", lambda: made.append(object()) or made[-1])))

        def calls():
            return ScriptedChatModel(
                responses=[
                    tool_call("client_id", "c1", query="a"),
                    tool_call("client_id", "c2", query="b"),
                    AIMessage(content="done"),
                ]
            )

        threads = MemoryThreadStore()
        await _run(make_host(calls(), [client_id]), _turn("go"), _config(), threads)
        await _run(make_host(calls(), [client_id]), _turn("again"), _config(), threads)

        assert len(made) == 2

    async def test_reasoning_is_saved_in_order_before_the_run_returns(self):
        class SlowFirstWrite(RecordingRunStore):
            async def append_message_reasoning(self, message_id, text):
                await asyncio.sleep(0.05 if text == "First." else 0)
                await super().append_message_reasoning(message_id, text)

        runs = SlowFirstWrite()
        model = ScriptedChatModel(
            responses=[
                AIMessage(
                    content="First.",
                    tool_calls=[{"name": "lookup", "args": {"query": "a"}, "id": "c1"}],
                ),
                AIMessage(
                    content="Second.",
                    tool_calls=[{"name": "lookup", "args": {"query": "b"}, "id": "c2"}],
                ),
                AIMessage(content="done"),
            ]
        )
        host = make_host(model, [lookup], runs=runs)
        await _run(host, _turn("go"), _config(assistant_message_id="m1"))

        assert runs.message_reasoning == {"m1": ["First.", "Second."]}

    async def test_a_reasoning_owner_runs_after_the_queued_reasoning_is_saved(self):
        class SlowWrite(RecordingRunStore):
            async def append_message_reasoning(self, message_id, text):
                await asyncio.sleep(0.05)
                await super().append_message_reasoning(message_id, text)

        runs = SlowWrite()
        seen: list[dict] = []

        @tool
        def propose_plan(steps: str) -> str:
            """Propose a plan."""
            seen.append({k: list(v) for k, v in runs.message_reasoning.items()})
            return "proposed"

        model = ScriptedChatModel(
            responses=[
                AIMessage(
                    content="First.",
                    tool_calls=[{"name": "lookup", "args": {"query": "a"}, "id": "c1"}],
                ),
                tool_call("propose_plan", "c2", steps="x"),
                AIMessage(content="done"),
            ]
        )
        host = make_host(model, [lookup, propose_plan], runs=runs)
        await _run(host, _turn("go"), _config(assistant_message_id="m1"))

        assert seen == [{"m1": ["First."]}]

    async def test_unknown_tool_is_reported_to_the_model_not_raised(self):
        model = ScriptedChatModel(responses=[tool_call("nope", "c1"), AIMessage(content="ok")])
        await _run(make_host(model), _turn("go"), _config())

        result = [m for m in model.calls[1] if isinstance(m, ToolMessage)][0]
        assert result.content == "Unknown tool: nope"

    async def test_new_user_turn_resets_per_turn_state_and_tells_the_host(self):
        model = ScriptedChatModel(responses=[AIMessage(content="one"), AIMessage(content="two")])
        host = make_host(model)
        graph = create_agent_runtime(MemoryThreadStore(), host=host)
        await graph.ainvoke(_turn("first"), _config())
        await graph.ainvoke(_turn("second"), _config())

        assert host.tools.new_turns == 2
        assert len(model.calls[1]) == 4


class TestPromptCacheLayout:
    async def test_system_prompt_is_stable_and_turn_notes_trail(self):
        runs = RecordingRunStore(
            plan=[{"id": "s1", "step_key": "read", "label": "Read it", "status": "running"}]
        )
        model = ScriptedChatModel(
            responses=[tool_call("lookup", "c1", query="x"), AIMessage(content="done")]
        )
        host = make_host(model, [lookup], runs=runs)
        await _run(host, _turn("go"), _config(run_id="r1"))

        first, second = model.calls
        assert first[0] == second[0]
        assert isinstance(second[-1], SystemMessage)
        assert "[running] Read it" in second[-1].content
        assert not any("Plan:" in str(m.content) for m in second[:-1])


class TestCitations:
    async def test_document_references_in_tool_output_become_sources(self):
        model = ScriptedChatModel(
            responses=[tool_call("lookup", "c1", query="x"), AIMessage(content="See [1].")]
        )
        _, values, _ = await _run(make_host(model, [lookup]), _turn("go"), _config())

        assert values["sources"] == [
            {
                "document_id": 7,
                "pages": [2],
                "url": None,
                "title": None,
                "snippet": None,
                "position": 0,
            }
        ]

    async def test_documents_outside_the_known_set_are_dropped(self):
        class OnlyDocumentOne:
            format = CitationFormat()

            def known_documents(self, configurable):
                return {1}

        model = ScriptedChatModel(
            responses=[tool_call("lookup", "c1", query="x"), AIMessage(content="ok")]
        )
        host = make_host(model, [lookup], citations=OnlyDocumentOne())
        _, values, _ = await _run(host, _turn("go"), _config())

        assert values["sources"] == []

    def test_label_drives_every_pattern(self):
        fmt = CitationFormat(label="Exhibit")

        assert fmt.with_pages.findall("[Exhibit 3, Pages 1, 2]") == [("3", "1, 2")]
        assert fmt.bare.findall("[Exhibit 4]") == ["4"]
        assert not CitationFormat().bare.findall("[Exhibit 4]")
        assert fmt.name(9) == "Exhibit 9"


class TestHumanInTheLoop:
    async def test_ask_user_pauses_and_resumes_with_the_answer(self):
        model = ScriptedChatModel(
            responses=[
                tool_call("ask_user", "q1", question="Which contract?"),
                AIMessage(content="Using the 2023 one."),
            ]
        )
        graph, _, _ = await _run(
            make_host(model, [create_ask_user_tool()]), _turn("check it"), _config()
        )

        payload = await pending_interrupt(graph, _config())
        assert payload["type"] == "input_request"
        assert payload["prompt"] == "Which contract?"
        assert payload["tool_call_id"] == "q1"

        await graph.ainvoke(Resume({"response": "the 2023 one"}), _config())

        assert await pending_interrupt(graph, _config()) is None
        answer = [m for m in model.calls[1] if isinstance(m, ToolMessage)][0]
        assert answer.content == "the 2023 one"

    async def test_pausing_tools_run_after_their_siblings(self):
        order: list[str] = []

        @tool
        def record(name: str) -> str:
            """Record a name."""
            order.append(name)
            return name

        model = ScriptedChatModel(
            responses=[
                AIMessage(
                    content="",
                    tool_calls=[
                        {"name": "ask_user", "args": {"question": "ok?"}, "id": "q1"},
                        {"name": "record", "args": {"name": "sibling"}, "id": "r1"},
                    ],
                )
            ]
        )
        graph, _, _ = await _run(
            make_host(model, [create_ask_user_tool(), record]), _turn("go"), _config()
        )

        assert order == ["sibling"]
        assert (await pending_interrupt(graph, _config()))["tool_call_id"] == "q1"


class TestTrackedToolThatPauses:
    async def test_runs_once_and_the_pause_reaches_the_graph(self):
        from agentruntime.runtime import interrupt

        runs: list[str] = []

        @tool
        def approve(item: str) -> str:
            """Ask before acting on an item."""
            runs.append(item)
            return str(interrupt({"type": "input_request", "prompt": f"Act on {item}?"}))

        model = ScriptedChatModel(responses=[tool_call("approve", "a1", item="x")])
        host = make_host(model, [approve], runs=RecordingRunStore())
        graph, _, _ = await _run(host, _turn("go"), _config(run_id="r1"))

        assert runs == ["x"]
        assert (await pending_interrupt(graph, _config(run_id="r1")))["prompt"] == "Act on x?"


class _TaintedGuard:
    def __init__(self):
        self.confirmations: list[tuple[str, str]] = []

    def exposure(self, tool_calls, configurable, messages, *, content_seen):
        class Exposed:
            tainted = True

        return Exposed()

    def gated(self, name):
        return name == "send"

    def gate(self, name, args, exposure, *, outbound):
        return ("Send it?", f"Send {args['text']}?", "Not sent: declined.")

    async def confirm(self, tool_call_id, title, prompt):
        self.confirmations.append((title, prompt))
        return False, "no"

    def wrap(self, name, result, *, external, configurable, cache):
        return f"<<data>>{result}<</data>>"

    def is_content_tool(self, name):
        return name == "lookup"


class TestGuard:
    async def test_declined_gated_call_does_not_run(self):
        ran: list[str] = []

        @tool
        def send(text: str) -> str:
            """Send text somewhere."""
            ran.append(text)
            return "sent"

        guard = _TaintedGuard()
        model = ScriptedChatModel(
            responses=[tool_call("send", "s1", text="secret"), AIMessage(content="ok")]
        )
        await _run(make_host(model, [send], guard=guard), _turn("go"), _config())

        assert ran == []
        assert guard.confirmations == [("Send it?", "Send secret?")]
        result = [m for m in model.calls[1] if isinstance(m, ToolMessage)][0]
        assert result.content == "Not sent: declined. Their answer: no"

    async def test_tool_output_is_wrapped_and_marks_content_seen(self):
        model = ScriptedChatModel(
            responses=[tool_call("lookup", "c1", query="x"), AIMessage(content="ok")]
        )
        _, values, _ = await _run(
            make_host(model, [lookup], guard=_TaintedGuard()), _turn("go"), _config()
        )

        result = [m for m in model.calls[1] if isinstance(m, ToolMessage)][0]
        assert result.content.startswith("<<data>>")
        assert values["content_seen"] is True

    async def test_a_tool_error_is_wrapped_too(self):
        @tool
        def lookup(query: str) -> str:
            """Look a query up."""
            raise RuntimeError("offline")

        model = ScriptedChatModel(
            responses=[tool_call("lookup", "c1", query="x"), AIMessage(content="ok")]
        )
        await _run(make_host(model, [lookup], guard=_TaintedGuard()), _turn("go"), _config())

        result = [m for m in model.calls[1] if isinstance(m, ToolMessage)][0]
        assert result.content == "<<data>>Error executing lookup: offline<</data>>"


class TestMidTurnMessages:
    async def test_message_sent_during_a_tool_reaches_the_next_model_call(self):
        threads = MemoryThreadStore()

        @tool
        async def slow() -> str:
            """Takes a while."""
            entry = {"id": "i1", "message": "also check 2023", "chat_message_id": "m9"}
            assert await threads.enqueue("t1", entry)
            return "done"

        model = ScriptedChatModel(responses=[tool_call("slow", "c1"), AIMessage(content="ok")])
        _, _, custom = await _run(
            make_host(model, [slow]), _turn("go"), _config(run_id="r1"), threads
        )

        assert model.calls[1][-1] == HumanMessage(
            content="also check 2023",
            id=model.calls[1][-1].id,
            additional_kwargs={"message_id": "m9"},
        )
        delivered = [e for e in custom if e.get("type") == "user_message_delivered"]
        assert delivered[0]["delivered"] == [{"interruptId": "i1", "chatMessageId": "m9"}]


class TestWrapUp:
    async def test_last_call_has_tools_off_and_any_tool_call_is_stripped(self):
        model = ScriptedChatModel(responses=[tool_call("lookup", "c1", query="x")])
        host = make_host(model, [lookup], limits=EngineLimits(max_tool_calls=0))
        graph = create_agent_runtime(MemoryThreadStore(), host=host)
        values = await graph.ainvoke(_turn("go"), _config())

        assert model.bindings[-1]["tool_choice"] == "none"
        assert values["messages"][-1].tool_calls == []
        assert "work limit" in model.calls[-1][-1].content


class TestTransportRetry:
    async def test_connection_error_before_any_text_is_retried_once(self):
        request = httpx.Request("POST", "http://proxy")
        model = ScriptedChatModel(responses=[AIMessage(content="ok")])
        real_generate = model._generate
        attempts = []

        def flaky(*args, **kwargs):
            attempts.append(1)
            if len(attempts) == 1:
                raise openai.APIConnectionError(request=request)
            return real_generate(*args, **kwargs)

        object.__setattr__(model, "_generate", flaky)
        with patch("agentruntime.nodes.agent.asyncio.sleep") as sleep:
            sleep.return_value = None
            _, values, _ = await _run(make_host(model), _turn("hi"), _config())

        assert len(attempts) == 2
        assert values["messages"][-1].content == "ok"


class _Enhancer:
    def __init__(self, proposal: str):
        self.proposal = proposal

    async def propose(self, original, recent, configurable):
        class Result:
            needs_enhancement = True
            enhanced_prompt = self.proposal
            rationale = "named the contract"

        return Result()


class TestPromptEnhancer:
    async def test_accepted_proposal_replaces_the_user_message(self):
        model = ScriptedChatModel(responses=[AIMessage(content="ok")])
        host = make_host(model, enhancer=_Enhancer("Check the 2023 lease."))
        config = _config(features={"prompt_enhancer": True})
        graph, _, _ = await _run(host, _turn("check it"), config)

        payload = await pending_interrupt(graph, config)
        assert "Check the 2023 lease." in payload["prompt"]

        await graph.ainvoke(Resume({"accepted": True}), config)
        assert model.calls[0][1].content == "Check the 2023 lease."

    async def test_flag_without_an_enhancer_goes_straight_to_the_agent(self):
        model = ScriptedChatModel(responses=[AIMessage(content="ok")])
        graph, _, _ = await _run(
            make_host(model), _turn("check it"), _config(features={"prompt_enhancer": True})
        )

        assert await pending_interrupt(graph, _config()) is None
        assert len(model.calls) == 1


class _Memory:
    def __init__(self, saved: bool):
        self.saved = saved
        self.absorbed: list = []

    async def absorb(self, configurable, store, dropped, subgraph_research):
        self.absorbed.append(dropped)
        return self.saved


class TestCompaction:
    @pytest.mark.parametrize("saved", [True, False])
    async def test_messages_only_drop_once_memory_has_them(self, saved):
        memory = _Memory(saved)
        host = make_host(ScriptedChatModel(responses=[]), memory=memory)
        messages = [HumanMessage(content=f"m{i}", id=f"h{i}") for i in range(4)]
        with patch("agentruntime.nodes.compact.find_cut_point", return_value=2):
            result = await compact_messages(
                {"messages": messages, "retrieved_context": {"items": []}},
                _config(),
                host=host,
                store=None,
            )

        assert memory.absorbed == [messages[:2]]
        removed = [m.id for m in result["messages"]]
        assert removed == (["h0", "h1"] if saved else [])


class TestRunContext:
    def test_builds_engine_keys_beside_host_keys(self):
        configurable = RunContext(thread_id="t", run_id="r", effort="fast").configurable(
            case_id="c"
        )

        assert configurable["thread_id"] == "t"
        assert configurable["effort"] == "fast"
        assert configurable["case_id"] == "c"
        assert "model" not in configurable
        assert "run_started_at" not in configurable
        assert RunContext(thread_id="t", run_started_at=5.0).configurable()["run_started_at"] == 5.0
        assert "max_run_usd" not in configurable
        assert RunContext(thread_id="t", max_run_usd=0.5).configurable()["max_run_usd"] == 0.5

    def test_host_keys_may_not_shadow_engine_keys(self):
        with pytest.raises(ValueError, match="run_id"):
            RunContext(thread_id="t").configurable(run_id="other")
        with pytest.raises(ValueError, match="run_started_at"):
            RunContext(thread_id="t", run_started_at=5.0).configurable(run_started_at=1.0)


class TestToolPolicyDefaults:
    def test_default_policy_assumes_no_tool_names(self):
        assert not any(getattr(ToolPolicy(), f) for f in ToolPolicy.__dataclass_fields__)
