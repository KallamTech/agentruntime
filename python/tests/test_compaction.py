"""Tests for token-based compaction with tool-pair safety."""

from __future__ import annotations

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from agentruntime.compaction import (
    COMPACT_TOKEN_THRESHOLD,
    find_cut_point,
    message_tokens,
    should_compact,
    total_tokens,
)


def _human(text: str) -> HumanMessage:
    return HumanMessage(content=text)


def _ai(content: str = "", tool_calls: list | None = None) -> AIMessage:
    return AIMessage(content=content, tool_calls=tool_calls or [])


def _tool(name: str, content: str, call_id: str = "x") -> ToolMessage:
    return ToolMessage(content=content, name=name, tool_call_id=call_id)


def _filler(approx_tokens: int) -> str:
    """Generate text whose token count is roughly approx_tokens.

    cl100k_base averages ~4 chars/token for English; for testing the
    cut-point logic exactness doesn't matter, only relative size.
    """
    return ("word " * approx_tokens).strip()


class TestMessageTokens:
    def test_empty_message_has_only_overhead(self):
        assert message_tokens(_human("")) == 4  # _PER_MESSAGE_OVERHEAD only

    def test_text_content_is_counted(self):
        n = message_tokens(_human("hello world"))
        assert n > 4

    def test_special_token_text_is_counted_as_plain_text(self):
        assert message_tokens(_human("what does <|endoftext|> mean?")) > 8
        long_text = "word " * 4000 + "<|endoftext|>"
        assert message_tokens(_human(long_text)) > 4000

    def test_tool_calls_add_to_count(self):
        no_calls = message_tokens(_ai("thinking"))
        with_calls = message_tokens(
            _ai(
                "thinking",
                tool_calls=[{"id": "1", "name": "case_search", "args": {"query": "x"}}],
            )
        )
        assert with_calls > no_calls

    def test_repeated_text_hits_cache(self):
        """Repeated calls on the same content must reuse the LRU cache
        so a 200-message window doesn't pay 200 encode roundtrips per
        turn — only the new turn's worth gets encoded."""
        from agentruntime.compaction import _ENCODER_NAME, _count_text_cached

        _count_text_cached.cache_clear()
        text = "the quick brown fox jumps over the lazy dog " * 10
        first = _count_text_cached(_ENCODER_NAME, text)
        info_before = _count_text_cached.cache_info()
        second = _count_text_cached(_ENCODER_NAME, text)
        info_after = _count_text_cached.cache_info()
        assert first == second
        assert info_after.hits == info_before.hits + 1

    def test_long_text_bypasses_cache(self):
        """Long strings (>32k chars) skip the cache to avoid resident
        memory cost — at maxsize=4096 a worst-case 100kB tool result
        per entry would hold ~400MB. Long results are also typically
        unique per call (one-shot dumps) so cache hit rate is poor."""
        from agentruntime.compaction import (
            _CACHE_LENGTH_LIMIT,
            _count_text,
            _count_text_cached,
        )

        _count_text_cached.cache_clear()
        long_text = "x" * (_CACHE_LENGTH_LIMIT + 1000)
        # First call — would normally fill the cache.
        _count_text(long_text)
        info_after = _count_text_cached.cache_info()
        # Cache untouched: the bypass took the direct-encode path.
        assert info_after.currsize == 0
        assert info_after.misses == 0


class TestShouldCompactLogsWhenNoSafeCut:
    def test_logs_when_over_threshold_with_no_cut(self, caplog):
        """Stuck-growing case (window > threshold but only one
        HumanMessage at idx 0) must be observable in logs — silent
        unbounded growth is the harder failure mode to catch."""
        from agentruntime.compaction import COMPACT_TOKEN_THRESHOLD

        msgs = [
            _human("kick off"),
            _ai(
                "",
                tool_calls=[{"id": "t1", "name": "case_search", "args": {}}],
            ),
            _tool("case_search", _filler(COMPACT_TOKEN_THRESHOLD + 5000), call_id="t1"),
            _ai("response"),
        ]
        with caplog.at_level("WARNING", logger="agentruntime.compaction"):
            do_compact, cut = should_compact(msgs)
        assert do_compact is False
        assert cut == 0
        # The warning must mention the trigger reason concretely so
        # an operator can see "compaction is wedged" rather than
        # "compaction never fires."
        assert any("no safe boundary" in rec.message for rec in caplog.records)


class TestFindCutPoint:
    def test_empty_messages_returns_zero(self):
        assert find_cut_point([]) == 0

    def test_under_budget_returns_zero(self):
        msgs = [_human("hi"), _ai("hello")]
        # Budget is huge relative to content → can't satisfy → cut=0.
        assert find_cut_point(msgs, keep_token_budget=10_000) == 0

    def test_cuts_at_human_boundary(self):
        # Two-turn conversation with enough tokens after the second
        # HumanMessage to satisfy a small budget. The cut should land
        # at the second HumanMessage's index, not earlier.
        msgs = [
            _human("first"),  # 0
            _ai(_filler(50)),  # 1
            _human("second"),  # 2 — cut should land here
            _ai(_filler(100)),  # 3
        ]
        cut = find_cut_point(msgs, keep_token_budget=80)
        assert cut == 2
        # Everything from cut onwards is what we keep.
        kept = msgs[cut:]
        assert isinstance(kept[0], HumanMessage)

    def test_cut_never_splits_a_tool_pair(self):
        """An AIMessage with tool_calls and its matching ToolMessage
        must end up on the same side of the cut. Because cuts always
        snap to a HumanMessage boundary, the tool exchange after a
        HumanMessage stays intact."""
        msgs = [
            _human("turn 1"),
            _ai(_filler(50)),
            _human("turn 2"),
            _ai("", tool_calls=[{"id": "t1", "name": "case_search", "args": {}}]),
            _tool("case_search", _filler(200), call_id="t1"),
            _ai("the answer"),
        ]
        cut = find_cut_point(msgs, keep_token_budget=100)
        # Cut should land at index 2 (the second HumanMessage), keeping
        # the entire tool exchange after it. Critically, the cut is
        # NOT between the AIMessage(tool_calls) at idx 3 and the
        # ToolMessage at idx 4.
        assert cut == 2
        kept = msgs[cut:]
        # The kept window opens with the HumanMessage that began the
        # tool exchange; nothing orphaned.
        assert isinstance(kept[0], HumanMessage)
        names_after_human = [type(m).__name__ for m in kept[1:]]
        # The AI(tool_calls) is followed by its ToolMessage, intact.
        assert "AIMessage" in names_after_human
        assert "ToolMessage" in names_after_human

    def test_no_human_boundary_satisfies_budget_returns_zero(self):
        """Single huge tool exchange that itself exceeds the budget:
        we can't safely cut anywhere, so we don't cut at all."""
        msgs = [
            _human("kick off"),
            _ai("", tool_calls=[{"id": "t1", "name": "case_search", "args": {}}]),
            _tool("case_search", _filler(50), call_id="t1"),
            _ai("response"),
        ]
        # Budget exceeds total → cut=0 (find_cut_point bails).
        assert find_cut_point(msgs, keep_token_budget=10_000) == 0

    def test_cuts_at_ai_after_tool_in_long_sequence(self):
        """When there's no HumanMessage mid-sequence, we can still cut
        at an AIMessage that follows a ToolMessage (completed tool pair)."""
        msgs = [
            _human("start"),  # 0
            _ai("", tool_calls=[{"id": "t1", "name": "search", "args": {}}]),  # 1
            _tool("search", _filler(100), call_id="t1"),  # 2
            _ai("", tool_calls=[{"id": "t2", "name": "search", "args": {}}]),  # 3 — safe cut
            _tool("search", _filler(100), call_id="t2"),  # 4
            _ai("", tool_calls=[{"id": "t3", "name": "search", "args": {}}]),  # 5 — safe cut
            _tool("search", _filler(100), call_id="t3"),  # 6
            _ai("final"),  # 7 — safe cut
        ]
        # With budget=150, we need at least ~150 tokens in tail.
        # Messages 5-7 have ~100+ tokens, so cut should land at idx 5.
        cut = find_cut_point(msgs, keep_token_budget=150)
        assert cut in (3, 5, 7)  # any AIMessage after ToolMessage is valid
        # Verify it's an AIMessage following a ToolMessage
        from langchain_core.messages import AIMessage, ToolMessage

        assert isinstance(msgs[cut], AIMessage)
        assert isinstance(msgs[cut - 1], ToolMessage)


class TestShouldCompact:
    def test_under_threshold_returns_false(self):
        msgs = [_human("hi"), _ai("hi back")]
        do_compact, cut = should_compact(msgs)
        assert do_compact is False
        assert cut == 0

    def test_over_threshold_with_safe_cut_returns_true(self):
        # Build a window that exceeds COMPACT_TOKEN_THRESHOLD and has
        # a safe cut point — two distinct turns, second one large.
        msgs = [
            _human("turn 1 question"),
            _ai(_filler(COMPACT_TOKEN_THRESHOLD // 2)),
            _human("turn 2 question"),
            _ai(_filler(COMPACT_TOKEN_THRESHOLD // 2 + 1000)),
        ]
        assert total_tokens(msgs) > COMPACT_TOKEN_THRESHOLD
        do_compact, cut = should_compact(msgs)
        assert do_compact is True
        assert cut > 0

    def test_over_threshold_but_one_huge_exchange_returns_false(self):
        """If everything is in a single tool exchange we can't safely
        cut, so even though we're over the threshold we don't compact."""
        msgs = [
            _human("kick off"),
            _ai(
                "",
                tool_calls=[{"id": "t1", "name": "case_search", "args": {}}],
            ),
            _tool("case_search", _filler(COMPACT_TOKEN_THRESHOLD + 5000), call_id="t1"),
            _ai("response"),
        ]
        assert total_tokens(msgs) > COMPACT_TOKEN_THRESHOLD
        # The only HumanMessage is at index 0 → cut would be 0 →
        # should_compact returns False (nothing to drop).
        do_compact, cut = should_compact(msgs)
        assert do_compact is False
        assert cut == 0
