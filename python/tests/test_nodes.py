"""Compaction, consume_pending, routing, the prompt-enhancer nodes and ask_user."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from agentruntime.nodes.compact import compact_messages
from agentruntime.nodes.consume_pending import consume_pending
from agentruntime.nodes.prompt_enhancer import (
    _recent_message_snippets,
    prompt_enhancer_ask,
    prompt_enhancer_propose,
)
from agentruntime.routing import resolve_effort, route_after_consume_pending
from agentruntime.testing import ScriptedChatModel, captured_into, make_host
from agentruntime.threads import RUNNING, MemoryThreadStore, RunInfo
from agentruntime.tools.ask_user import create_ask_user_tool


class _Memory:
    async def absorb(self, configurable, store, dropped, subgraph_research):
        return True


def _host():
    return make_host(ScriptedChatModel(responses=[]), memory=_Memory())


async def _compact(messages, retrieved, cut):
    events: list[dict] = []
    with (
        patch("agentruntime.nodes.compact.find_cut_point", return_value=cut),
        captured_into(events),
    ):
        result = await compact_messages(
            {"messages": messages, "retrieved_context": retrieved, "subgraph_research": [{"x": 1}]},
            {},
            host=_host(),
            store=None,
        )
    return result, events


class TestCompaction:
    async def test_no_safe_cut_changes_nothing_and_shows_no_chip(self):
        result, events = await _compact([HumanMessage(content="hi", id="h0")], {}, cut=0)

        assert result == {"messages": []}
        assert events == []

    async def test_index_keeps_only_distinctive_labels_still_in_view(self):
        label_kept = "[Document 49, Page 6]"
        label_gone = "[Document 50, Page 1]"
        retrieved = {
            "items": [
                {"key": "k1", "kind": "page", "label": label_kept, "refs": [], "turn": 1},
                {"key": "k2", "kind": "page", "label": label_gone, "refs": [], "turn": 1},
                {"key": "k3", "kind": "page", "label": "timeline facts", "refs": [], "turn": 1},
            ]
        }
        messages = [
            HumanMessage(content="old", id="h0"),
            AIMessage(content=f"old answer {label_gone}", id="a0"),
            HumanMessage(content=[{"type": "text", "text": f"still see {label_kept}"}], id="h1"),
            AIMessage(content="timeline facts", id="a1"),
            AIMessage(content=[{"type": "image_url"}, "raw"], id="a2"),
        ]
        result, events = await _compact(messages, retrieved, cut=2)

        assert [m.id for m in result["messages"]] == ["h0", "a0"]
        assert [i["label"] for i in result["retrieved_context"]["items"]] == [label_kept]
        assert result["subgraph_research"] == []
        assert [e["type"] for e in events] == ["live_progress", "live_progress_done"]

    async def test_a_raising_memory_backs_off_instead_of_failing_the_turn(self):
        class Broken:
            async def absorb(self, *args):
                raise RuntimeError("store down")

        events: list[dict] = []
        host = make_host(ScriptedChatModel(responses=[]), memory=Broken())
        with (
            patch("agentruntime.nodes.compact.find_cut_point", return_value=1),
            captured_into(events),
        ):
            result = await compact_messages(
                {"messages": [HumanMessage(content="a", id="h0"), HumanMessage(content="b")]},
                {},
                host=host,
                store=None,
            )
        assert result == {"messages": [], "compact_retry_at": 8, "compact_failures": 1}
        assert events[-1] == {"type": "live_progress_done"}

    async def test_giving_up_keeps_the_summary_made_and_numbers_each_batch(self):
        from agentruntime.results import MemoryResultStore

        class Broken:
            async def absorb(self, *args):
                return False

        class Summarizer:
            heading = "Earlier"

            async def summarize(self, prior, dropped, configurable):
                return "The lease runs three years."

        results = MemoryResultStore()
        host = make_host(ScriptedChatModel(responses=[]), memory=Broken(), summarizer=Summarizer())
        state = {
            "messages": [HumanMessage(content="a", id="h0"), HumanMessage(content="b", id="h1")],
            "summary": "older",
            "compact_failures": 2,
            "compacted_kept": 1,
        }
        with patch("agentruntime.nodes.compact.find_cut_point", return_value=1), captured_into([]):
            result = await compact_messages(
                state,
                {"configurable": {"thread_id": "t"}},
                host=host,
                store=None,
                results=results,
            )

        assert result["summary"] == (
            "The lease runs three years.\n\n"
            '[1 earlier messages were put away: recall_result(ref="compacted-2") '
            "gives them word for word.]"
        )
        assert result["compacted_kept"] == 2
        assert await results.get("t", "compacted-2") is not None
        assert [m.id for m in result["messages"]] == ["h0"]

    def test_routing_near_the_window_does_not_wait_out_the_backoff(self):
        from agentruntime.host import EngineLimits
        from agentruntime.routing import should_compact

        messages = [HumanMessage(content="word " * 400) for _ in range(5)]
        state = {"messages": messages, "compact_retry_at": 8}
        far = EngineLimits(compact_threshold_tokens=100, keep_tokens=50)
        near = EngineLimits(compact_threshold_tokens=100, keep_tokens=50, compact_now_tokens=1000)
        assert should_compact(state, far) == "agent"
        assert should_compact(state, near) == "compact"

    def test_routing_waits_out_the_backoff(self):
        from agentruntime.routing import should_compact

        messages = [HumanMessage(content="x")] * 5
        with patch("agentruntime.routing._over_budget", return_value=(True, 2)) as over:
            assert should_compact({"messages": messages, "compact_retry_at": 8}) == "agent"
            over.assert_not_called()
            assert should_compact({"messages": messages, "compact_retry_at": 5}) == "compact"


async def _inbox(*entries) -> MemoryThreadStore:
    threads = MemoryThreadStore()
    await threads.claim("t", RunInfo(id="r1", owner="me", state=RUNNING, started_at=0.0))
    for entry in entries:
        await threads.enqueue("t", entry)
    return threads


class TestConsumePending:
    async def test_blank_and_non_text_entries_are_skipped(self):
        inbox = await _inbox({"message": "  "}, {"message": None}, {"id": "i1", "message": "real"})
        result = await consume_pending(
            {"messages": [AIMessage(content="working")]},
            {"configurable": {"run_id": "r1", "thread_id": "t"}},
            host=_host(),
            inbox=inbox,
        )

        assert [m.content for m in result["messages"]] == ["real"]
        assert "tool_calls" not in result
        assert await inbox.take("t") == []

    async def test_only_blank_entries_deliver_nothing(self):
        result = await consume_pending(
            {"messages": []},
            {"configurable": {"run_id": "r1", "thread_id": "t"}},
            host=_host(),
            inbox=await _inbox({"message": ""}),
        )

        assert result == {"effort": "thinking"}

    async def test_new_turn_resets_per_turn_caches(self):
        result = await consume_pending(
            {"messages": [HumanMessage(content="hi")]},
            {"configurable": {"effort": "FAST "}},
            host=_host(),
        )

        assert result == {
            "effort": "fast",
            "turn": 1,
            "tool_calls": [],
            "system_prompt_stable": None,
            "memory_context_stable": None,
            "scratchpad_stable": None,
            "context_line_stable": None,
            "prompt_enhancement": {},
            "cold_fold": False,
            "routed_effort": None,
            "turn_idle_seconds": None,
            "turn_evicted": 0,
        }


class TestRouting:
    @pytest.mark.parametrize(
        "configurable, expected",
        [
            ({}, "thinking"),
            ({"effort": "fast"}, "fast"),
            ({"reasoning_mode": "fast"}, "thinking"),
            ({"effort": 3}, "thinking"),
            ({"effort": "deep"}, "thinking"),
        ],
    )
    def test_resolve_effort(self, configurable, expected):
        assert resolve_effort(configurable) == expected

    def test_enhancer_needs_both_the_flag_and_an_enhancer(self):
        state = {"messages": [HumanMessage(content="hi")]}
        on = {"configurable": {"features": {"prompt_enhancer": True}}}

        assert route_after_consume_pending(state, on, can_enhance=True) == "enhance"
        assert route_after_consume_pending(state, on, can_enhance=False) == "agent"
        assert route_after_consume_pending(state, None, can_enhance=True) == "agent"


class _Result(SimpleNamespace):
    pass


class _Enhancer:
    def __init__(self, result):
        self.result = result
        self.calls: list[tuple] = []

    async def propose(self, original, recent, configurable):
        self.calls.append((original, recent))
        return self.result


ON = {"configurable": {"features": {"prompt_enhancer": True}, "run_id": "r1"}}


def _proposal(text="Check the 2023 lease.", needs=True, rationale="named it"):
    return _Result(needs_enhancement=needs, enhanced_prompt=text, rationale=rationale)


class TestEnhancerPropose:
    async def test_proposal_is_stashed_against_the_message(self):
        message = HumanMessage(content="check it", id="u1")
        enhancer = _Enhancer(_proposal())
        result = await prompt_enhancer_propose(
            {"messages": [AIMessage(content="earlier"), message]}, ON, enhancer=enhancer
        )

        assert result["prompt_enhancement"] == {
            "proposal": "Check the 2023 lease.",
            "rationale": "named it",
            "original": "check it",
            "target_id": "u1",
            "status": "pending",
        }
        assert enhancer.calls == [("check it", ["ai: earlier"])]

    @pytest.mark.parametrize(
        "result",
        [None, _proposal(needs=False), _proposal(text="  "), _proposal(text="check it")],
    )
    async def test_no_usable_proposal_resolves_without_a_pause(self, result):
        out = await prompt_enhancer_propose(
            {"messages": [HumanMessage(content="check it")]}, ON, enhancer=_Enhancer(result)
        )

        assert out["prompt_enhancement"]["status"] == "resolved"
        assert out["prompt_enhancement"]["original"] == "check it"

    @pytest.mark.parametrize(
        "state",
        [
            {"messages": []},
            {"messages": [AIMessage(content="not a user turn")]},
            {"messages": [HumanMessage(content=[{"type": "text", "text": "multimodal"}])]},
            {"messages": [HumanMessage(content="   ")]},
            {
                "messages": [HumanMessage(content="hi")],
                "prompt_enhancement": {"status": "resolved"},
            },
        ],
    )
    async def test_skipped_without_calling_the_enhancer(self, state):
        enhancer = _Enhancer(_proposal())
        assert await prompt_enhancer_propose(state, ON, enhancer=enhancer) == {}
        assert enhancer.calls == []


def _pending(**extra):
    return {
        "messages": [HumanMessage(content="check it", id="u1")],
        "prompt_enhancement": {
            "proposal": "Check the 2023 lease.",
            "rationale": "named it",
            "original": "check it",
            "target_id": "u1",
            "status": "pending",
            **extra,
        },
    }


async def _ask(state, answer):
    with patch("agentruntime.nodes.prompt_enhancer.interrupt", return_value=answer) as interrupt:
        result = await prompt_enhancer_ask(state, ON)
    return result, interrupt


class TestEnhancerAsk:
    @pytest.mark.parametrize(
        "answer, expected",
        [
            ({"accepted": True}, "Check the 2023 lease."),
            ({"accepted": False, "response": "Check the 2021 lease."}, "Check the 2021 lease."),
            ("Check the 2022 lease.", "Check the 2022 lease."),
        ],
    )
    async def test_answer_rewrites_the_message_in_place(self, answer, expected):
        result, interrupt = await _ask(_pending(), answer)

        payload = interrupt.call_args.args[0]
        assert payload["inputRequest"]["defaultText"] == "Check the 2023 lease."
        assert "named it" in payload["prompt"]
        assert result["messages"][0].content == expected
        assert result["messages"][0].id == "u1"
        assert result["prompt_enhancement"]["status"] == "resolved"

    @pytest.mark.parametrize("answer", [{"accepted": False}, {"accepted": "false"}, 42])
    async def test_dismissed_or_unreadable_answers_keep_the_original(self, answer):
        result, _ = await _ask(_pending(), answer)

        assert "messages" not in result
        assert result["prompt_enhancement"]["status"] == "resolved"

    async def test_a_newer_message_is_never_overwritten(self):
        state = _pending()
        state["messages"] = [HumanMessage(content="something newer", id="u2")]
        result, _ = await _ask(state, {"accepted": True})

        assert "messages" not in result

    async def test_nothing_pending_is_a_pass_through(self):
        assert await prompt_enhancer_ask({"messages": []}, ON) == {}

    async def test_empty_proposal_resolves_without_a_pause(self):
        result, interrupt = await _ask(_pending(proposal=""), {"accepted": True})

        interrupt.assert_not_called()
        assert result["prompt_enhancement"]["status"] == "resolved"


def test_recent_snippets_skip_blank_and_non_text_messages():
    messages = [
        HumanMessage(content="first"),
        AIMessage(content=""),
        AIMessage(content=[{"type": "text", "text": "blocks"}]),
        AIMessage(content="x" * 500),
        HumanMessage(content="current"),
    ]

    assert _recent_message_snippets(messages) == ["human: first", "ai: " + "x" * 400]
    assert _recent_message_snippets([]) == []


class TestAskUser:
    @pytest.mark.parametrize(
        "answer, expected",
        [
            ({"response": " the 2023 one "}, "the 2023 one"),
            ({"notes": "notes win when alone"}, "notes win when alone"),
            ({"other": "x"}, ""),
            ("  plain text ", "plain text"),
            (None, ""),
        ],
    )
    def test_answer_shapes(self, answer, expected):
        tool = create_ask_user_tool()
        with patch("agentruntime.tools.ask_user.interrupt", return_value=answer) as interrupt:
            result = tool.invoke(
                {
                    "name": "ask_user",
                    "args": {"question": "  "},
                    "id": "q1",
                    "type": "tool_call",
                }
            )

        assert result.content == expected
        assert interrupt.call_args.args[0]["prompt"] == "Please clarify."
        assert interrupt.call_args.args[0]["tool_call_id"] == "q1"


def test_a_summary_part_leaves_room_for_the_summary_it_folds_into():
    from agentruntime.compaction import _count_text
    from agentruntime.nodes.compact import part_budget

    summary = "word " * 3000
    assert part_budget(None, summary) is None
    assert part_budget(32_768, "") == 16_384
    assert part_budget(32_768, summary) == 16_384 - _count_text(summary)
    assert part_budget(32_768, summary * 10) == 4_096


async def test_each_summary_part_leaves_room_for_the_summary_the_last_one_returned():
    from agentruntime.compaction import _count_text
    from agentruntime.nodes.compact import part_budget
    from agentruntime.summary import transcript
    from agentruntime.testing import StaticModels

    window = 8_000
    calls: list[tuple[str, list]] = []

    class Summarizer:
        heading = "Earlier"

        async def summarize(self, prior, dropped, configurable):
            calls.append((prior, dropped))
            return "fact " * 2_500

    class Windowed(StaticModels):
        def context_window(self, model_id):
            return window

    model = ScriptedChatModel(responses=[])
    host = make_host(model, memory=_Memory(), summarizer=Summarizer(), models=Windowed(model))
    messages = [HumanMessage(content="word " * 900, id=f"h{k}") for k in range(8)]
    with patch("agentruntime.nodes.compact.find_cut_point", return_value=7), captured_into([]):
        await compact_messages({"messages": messages}, {}, host=host, store=None)

    assert len(calls) > 2
    for prior, part in calls:
        assert len(part) == 1 or _count_text(transcript(part)) <= part_budget(window, prior)
    assert sum(len(part) for _, part in calls) == 7


async def test_giving_up_partway_keeps_the_parts_already_summarized():
    from agentruntime.results import MemoryResultStore
    from agentruntime.testing import StaticModels

    calls = 0

    class Summarizer:
        heading = "Earlier"

        async def summarize(self, prior, dropped, configurable):
            nonlocal calls
            calls += 1
            if calls == 1:
                return "The lease runs three years."
            raise TimeoutError("timed out")

    class Windowed(StaticModels):
        def context_window(self, model_id):
            return 8_000

    model = ScriptedChatModel(responses=[])
    host = make_host(model, memory=_Memory(), summarizer=Summarizer(), models=Windowed(model))
    messages = [HumanMessage(content="word " * 900, id=f"h{k}") for k in range(8)]
    with patch("agentruntime.nodes.compact.find_cut_point", return_value=7), captured_into([]):
        result = await compact_messages(
            {"messages": messages, "summary": "older"},
            {"configurable": {"thread_id": "t"}},
            host=host,
            store=None,
            results=MemoryResultStore(),
        )

    assert calls == 2
    assert result["summary"].startswith(
        "The lease runs three years.\n\n[7 earlier messages were put away"
    )
