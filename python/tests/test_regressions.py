"""One test per bug found in the engine review, each failing on the code before its fix."""

import time
from typing import Any
from unittest.mock import patch

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool

from agentruntime.citations import CitationFormat, SourceCollector, finalize_inline_citations
from agentruntime.compaction import turn_start
from agentruntime.graph import create_agent_runtime
from agentruntime.host import ToolPolicy
from agentruntime.message_sanitize import _find_orphans, sanitize_tool_pairs
from agentruntime.nodes.compact import compact_messages
from agentruntime.testing import RecordingRunStore, ScriptedChatModel, make_host, tool_call
from agentruntime.threads import MemoryThreadStore
from agentruntime.tools.calc import create_calc_tool
from agentruntime.url_canonical import canonicalize


def _config(**configurable):
    return {"configurable": {"thread_id": "t", **configurable}, "recursion_limit": 25}


class _QueueOnAnswer(ScriptedChatModel):
    """Sends ``entry`` to the thread's inbox during its first reply, like a user typing
    mid-answer."""

    threads: Any
    entry: dict

    async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
        if not self.calls:
            assert await self.threads.enqueue("t", self.entry)
        return self._generate(messages, stop, run_manager, **kwargs)


class TestMidTurnQueue:
    async def test_message_during_the_answer_is_delivered_without_a_run_id(self):
        threads = MemoryThreadStore()
        model = _QueueOnAnswer(
            responses=[AIMessage(content="first"), AIMessage(content="second")],
            threads=threads,
            entry={"message": "and the 2023 one?"},
        )
        graph = create_agent_runtime(threads, host=make_host(model))
        values = await graph.ainvoke({"messages": [HumanMessage(content="hi")]}, _config())

        assert len(model.calls) == 2
        assert model.calls[1][-1].content == "and the 2023 one?"
        assert values["messages"][-1].content == "second"

    async def test_a_blank_queued_entry_does_not_make_the_agent_answer_itself(self):
        threads = MemoryThreadStore()
        model = _QueueOnAnswer(
            responses=[AIMessage(content="only answer")], threads=threads, entry={"message": "  "}
        )
        graph = create_agent_runtime(threads, host=make_host(model))
        values = await graph.ainvoke(
            {"messages": [HumanMessage(content="hi")]}, _config(run_id="r1")
        )

        assert len(model.calls) == 1
        assert values["messages"][-1].content == "only answer"


class TestCompactionKeepsTheQuestion:
    def _turn(self):
        return [
            HumanMessage(content="old", id="h0"),
            AIMessage(content="old answer", id="a0"),
            HumanMessage(content="the question", id="h1"),
            AIMessage(content="", id="a1", tool_calls=[{"name": "x", "args": {}, "id": "c1"}]),
            ToolMessage(content="r1", tool_call_id="c1", id="t1"),
            AIMessage(content="", id="a2", tool_calls=[{"name": "x", "args": {}, "id": "c2"}]),
            ToolMessage(content="r2", tool_call_id="c2", id="t2"),
        ]

    def test_turn_start(self):
        messages = self._turn()

        assert turn_start(messages, 5) == 2
        assert turn_start(messages, 2) is None
        assert turn_start(messages, 0) is None
        assert turn_start(messages[3:], 2) is None

    async def test_a_mid_turn_cut_keeps_the_question(self):
        absorbed: list = []

        class Memory:
            async def absorb(self, configurable, store, dropped, research):
                absorbed.extend(dropped)
                return True

        messages = self._turn()
        host = make_host(ScriptedChatModel(responses=[]), memory=Memory())
        with patch("agentruntime.nodes.compact.find_cut_point", return_value=5):
            result = await compact_messages({"messages": messages}, {}, host=host, store=None)

        assert [m.id for m in result["messages"]] == ["h0", "a0", "a1", "t1"]
        assert [m.id for m in absorbed] == ["h0", "a0", "a1", "t1"]


class TestInvalidToolCalls:
    def _invalid(self, call_id="c9"):
        return AIMessage(
            content="",
            invalid_tool_calls=[
                {
                    "name": "lookup",
                    "args": '{"q": ',
                    "id": call_id,
                    "error": "bad json",
                    "type": "invalid_tool_call",
                }
            ],
        )

    async def test_the_model_gets_an_error_and_the_turn_continues(self):
        model = ScriptedChatModel(responses=[self._invalid(), AIMessage(content="fixed it")])
        graph = create_agent_runtime(MemoryThreadStore(), host=make_host(model))
        values = await graph.ainvoke({"messages": [HumanMessage(content="go")]}, _config())

        reply = [m for m in model.calls[1] if isinstance(m, ToolMessage)][0]
        assert reply.tool_call_id == "c9"
        assert "not valid JSON" in reply.content
        assert values["messages"][-1].content == "fixed it"

    async def test_an_id_less_invalid_call_gets_an_id(self):
        model = ScriptedChatModel(responses=[self._invalid(call_id=None), AIMessage(content="ok")])
        graph = create_agent_runtime(MemoryThreadStore(), host=make_host(model))
        await graph.ainvoke({"messages": [HumanMessage(content="go")]}, _config())

        reply = [m for m in model.calls[1] if isinstance(m, ToolMessage)][0]
        assert reply.tool_call_id.startswith("synth_")

    def test_pairing_layers_see_invalid_calls(self):
        history = [HumanMessage(content="go"), self._invalid(), HumanMessage(content="next")]

        assert _find_orphans(history) == [("c9", "lookup")]
        sanitized = sanitize_tool_pairs(history)
        assert isinstance(sanitized[2], ToolMessage) and sanitized[2].tool_call_id == "c9"


class TestToolSteps:
    async def test_a_failing_tracked_tool_marks_its_step_failed(self):
        @tool
        def flaky() -> str:
            """Fails."""
            raise RuntimeError("nope")

        runs = RecordingRunStore()
        model = ScriptedChatModel(responses=[tool_call("flaky", "f1"), AIMessage(content="ok")])
        graph = create_agent_runtime(MemoryThreadStore(), host=make_host(model, [flaky], runs=runs))
        await graph.ainvoke({"messages": [HumanMessage(content="go")]}, _config(run_id="r1"))

        assert [s["status"] for s in runs.tool_steps] == ["failed"]
        assert "Error executing flaky" in model.calls[1][-1].content

    async def test_pausing_tools_never_get_a_step_row(self):
        from agentruntime.runtime import interrupt

        @tool
        def approve() -> str:
            """Asks first."""
            return str(interrupt({"type": "input_request", "prompt": "ok?"}))

        runs = RecordingRunStore()
        policy = ToolPolicy(pausing=frozenset({"approve"}), untracked=frozenset())
        model = ScriptedChatModel(responses=[tool_call("approve", "a1")])
        graph = create_agent_runtime(
            MemoryThreadStore(), host=make_host(model, [approve], runs=runs, policy=policy)
        )
        await graph.ainvoke({"messages": [HumanMessage(content="go")]}, _config(run_id="r1"))

        assert runs.tool_steps == []


class TestCitationFixes:
    def test_markdown_links_survive(self):
        sources = [
            {
                "document_id": None,
                "pages": [],
                "url": "https://a.com/x",
                "title": None,
                "snippet": None,
                "position": 0,
            }
        ]
        rewritten, _, _ = finalize_inline_citations("See [the docs](https://a.com/x).", sources)

        assert rewritten == "See [the docs](https://a.com/x)."

    def test_string_ids_and_pages_from_the_model_are_kept(self):
        collector = SourceCollector(known_documents={5}, fmt=CitationFormat("Exhibit"))
        collector.add_explicit_sources([{"document_id": "5", "page_numbers": ["2", 3, "x", True]}])

        assert collector.get_document_sources() == [{"document_id": 5, "page_numbers": [2, 3]}]

    async def test_reasoning_owner_comes_from_the_policy(self):
        runs = RecordingRunStore()
        narrated = AIMessage(
            content="Planning.", tool_calls=[{"name": "make_plan", "args": {}, "id": "p"}]
        )
        model = ScriptedChatModel(responses=[narrated])
        host = make_host(
            model, runs=runs, policy=ToolPolicy(reasoning_owners=frozenset({"make_plan"}))
        )
        from agentruntime.nodes.agent import agent_node

        await agent_node(
            {"messages": [HumanMessage(content="go")]},
            {"configurable": {"assistant_message_id": "m"}},
            host=host,
        )
        assert runs.message_reasoning == {}


class TestCalcBounds:
    @pytest.mark.parametrize(
        "expression, formatted",
        [
            ("inf", "inf"),
            ("-inf", "-inf"),
            ("inf-inf", "nan"),
            ("sum([1, 2, 3])", "6"),
            ("max((4, 9))", "9"),
        ],
    )
    def test_results(self, expression, formatted):
        assert create_calc_tool().invoke({"expression": expression})["formatted"] == formatted

    @pytest.mark.parametrize(
        "expression, error",
        [
            ("[0]*10**9", "not allowed: List"),
            ("(1, 2)", "not allowed: Tuple"),
            ("-[1]", "not allowed: List"),
            ("sum([[1]])", "not allowed: List"),
            ("7**7**8", "result too large"),
            ("True + 1", "arithmetic needs numbers"),
            ("10**4000 * 10**4000", "evaluation failed"),
        ],
    )
    def test_refused_quickly(self, expression, error):
        start = time.perf_counter()
        result = create_calc_tool().invoke({"expression": expression})

        assert error in result["error"]
        assert time.perf_counter() - start < 0.5


class TestCanonicalize:
    @pytest.mark.parametrize(
        "url, expected",
        [
            ("http://a.com:abc/x", "http://a.com:abc/x"),
            ("http://[::1]:8080/x/", "http://[::1]:8080/x"),
            ("https://[2001:db8::1]/", "https://[2001:db8::1]/"),
            ("HTTPS://Ex.com:443/a?utm_x=1&b=2#frag", "https://ex.com/a?b=2"),
            ("http://ex.com:8080", "http://ex.com:8080/"),
        ],
    )
    def test_shapes(self, url, expected):
        assert canonicalize(url) == expected


class TestMoreGraphPaths:
    async def test_two_gated_calls_share_one_confirmation(self):
        confirmations = []

        class Guard:
            def exposure(self, *args, **kwargs):
                class E:
                    tainted = True

                return E()

            def gated(self, name):
                return True

            def gate(self, name, args, exposure, *, outbound):
                return (f"{name}?", f"run {name}", f"{name} declined.")

            async def confirm(self, tool_call_id, title, prompt):
                confirmations.append((tool_call_id, title, prompt))
                return False, ""

            def wrap(self, name, result, **kwargs):
                return result

            def is_content_tool(self, name):
                return False

        @tool
        def a() -> str:
            """A."""
            return "a"

        @tool
        def b() -> str:
            """B."""
            return "b"

        both = AIMessage(
            content="",
            tool_calls=[{"name": "a", "args": {}, "id": "1"}, {"name": "b", "args": {}, "id": "2"}],
        )
        model = ScriptedChatModel(responses=[both, AIMessage(content="ok")])
        graph = create_agent_runtime(
            MemoryThreadStore(), host=make_host(model, [a, b], guard=Guard())
        )
        await graph.ainvoke({"messages": [HumanMessage(content="go")]}, _config())

        assert confirmations == [("1", "Allow these actions?", "1. run a\n\n2. run b")]
        replies = sorted(m.content for m in model.calls[1] if isinstance(m, ToolMessage))
        assert replies == ["a declined.", "b declined."]

    async def test_long_running_turn_wraps_up_with_tools_off(self):
        @tool
        def look() -> str:
            """Look."""
            return "x"

        model = ScriptedChatModel(responses=[AIMessage(content="done")])
        graph = create_agent_runtime(MemoryThreadStore(), host=make_host(model, [look]))
        await graph.ainvoke(
            {"messages": [HumanMessage(content="go")]}, _config(run_started_at=time.time() - 3600)
        )

        assert model.bindings[-1]["tool_choice"] == "none"


async def test_a_compaction_mid_turn_shows_the_new_memory_to_the_next_call():
    """The memory note was frozen for the turn, so what compaction folded away was lost."""
    from langchain_core.messages import AIMessage, HumanMessage
    from langchain_core.tools import tool as make_tool

    from agentruntime.graph import create_agent_runtime
    from agentruntime.host import EngineLimits
    from agentruntime.testing import ScriptedChatModel, StaticPrompts, make_host, tool_call
    from agentruntime.threads import MemoryThreadStore

    @make_tool
    def read(page: int) -> str:
        """Read a page."""
        return "Page text. " * 400

    prompts = StaticPrompts()

    class Notes:
        async def absorb(self, configurable, store, dropped, subgraph_research) -> bool:
            prompts.memory = f"Folded {len(dropped)} messages."
            return True

    model = ScriptedChatModel(
        responses=[tool_call("read", f"r{n}", page=n) for n in range(4)] + [AIMessage("Done.")]
    )
    host = make_host(
        model,
        [read],
        prompts=prompts,
        memory=Notes(),
        limits=EngineLimits(compact_threshold_tokens=2_500, keep_tokens=1_000),
    )

    await create_agent_runtime(MemoryThreadStore(), host=host).ainvoke(
        {"messages": [HumanMessage("Read it all.")]}, {"configurable": {"thread_id": "t"}}
    )

    assert "Folded" in model.calls[-1][-1].content
