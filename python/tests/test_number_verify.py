"""Unit tests for the post-answer number verifier."""

from __future__ import annotations

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from agentruntime.number_verify import (
    _canonical_number,
    _extract_number_tokens,
    verify_answer_numbers,
    verify_response,
)


class TestCanonicalNumber:
    def test_european_thousands_and_decimal(self):
        assert _canonical_number("2.535.826,53") == "2535826.53"

    def test_us_thousands_and_decimal(self):
        assert _canonical_number("2,535,826.53") == "2535826.53"

    def test_plain_decimal_comma(self):
        assert _canonical_number("12,50") == "12.5"

    def test_plain_decimal_dot(self):
        assert _canonical_number("12.50") == "12.5"

    def test_thousands_only_comma(self):
        assert _canonical_number("1,000") == "1000"

    def test_thousands_only_dot(self):
        assert _canonical_number("1.000") == "1000"

    def test_percent_stripped(self):
        assert _canonical_number("10,96%") == "10.96"

    def test_negative(self):
        assert _canonical_number("-8.076,26") == "-8076.26"

    def test_european_and_us_match(self):
        assert _canonical_number("2.535.826,53") == _canonical_number("2,535,826.53")


class TestExtractNumberTokens:
    def test_finds_money_and_percent(self):
        text = "Total is 2.535.826,53 € with a variance of -10,96% on Abbruch (-8.076,26)."
        tokens = _extract_number_tokens(text)
        assert "2.535.826,53" in tokens
        assert "-10,96%" in tokens or "10,96%" in tokens
        assert "-8.076,26" in tokens or "8.076,26" in tokens

    def test_skips_small_integers_without_decimals(self):
        # "section 1" — the "1" is a narrative index, not a data
        # value; token regex requires >=4 digits OR a decimal separator.
        tokens = _extract_number_tokens("See section 1 for the details.")
        assert tokens == []

    def test_captures_bare_large_ints(self):
        assert "12345" in _extract_number_tokens("cell holds 12345")


class TestVerifyAnswerNumbers:
    def _tool(self, content: str) -> ToolMessage:
        return ToolMessage(content=content, tool_call_id="tc_1", name="query_table")

    def test_all_grounded_returns_empty(self):
        haystack = "Prognose brutto 2.535.826,53. Abbruch -8.076,26. Variance -10,96%."
        answer = "The Prognose is 2.535.826,53 € and Abbruch variance is -10,96%."
        assert verify_answer_numbers(answer, [self._tool(haystack)]) == []

    def test_flags_single_cent_flip(self):
        # Model typed ,52 while tool returned ,53 — the classic error.
        haystack = "Prognose brutto 2.535.826,53"
        answer = "The Prognose brutto is 2.535.826,52 €."
        unverified = verify_answer_numbers(answer, [self._tool(haystack)])
        assert len(unverified) == 1
        assert unverified[0]["token"] == "2.535.826,52"

    def test_year_not_flagged_as_unverified(self):
        haystack = "cost was 100.000 €"
        answer = "In 2024 the cost was 100.000 €."
        assert verify_answer_numbers(answer, [self._tool(haystack)]) == []

    def test_us_answer_against_european_tool_output(self):
        haystack = "2.535.826,53"
        answer = "The value is 2,535,826.53."
        assert verify_answer_numbers(answer, [self._tool(haystack)]) == []

    def test_no_haystack_no_check(self):
        assert verify_answer_numbers("Some 12.345,67 value.", []) == []
        assert verify_answer_numbers("Some 12.345,67 value.", [HumanMessage(content="hi")]) == []


class TestVerifyResponse:
    def test_skips_tool_call_response(self):
        # Mid-turn AIMessage that's calling a tool — no user-visible
        # prose to check.
        response = AIMessage(
            content="",
            tool_calls=[{"id": "x", "name": "query_table", "args": {}}],
        )
        assert verify_response(response, []) == []

    def test_final_answer_gets_verified(self):
        haystack = ToolMessage(content="Prognose 2.535.826,53", tool_call_id="tc1", name="q")
        response = AIMessage(content="Prognose is 2.535.826,52 €.")
        unverified = verify_response(response, [haystack])
        assert len(unverified) == 1
        assert unverified[0]["token"] == "2.535.826,52"


def test_answers_made_of_text_blocks_are_checked():
    from langchain_core.messages import AIMessage, ToolMessage

    from agentruntime.number_verify import verify_response

    answer = AIMessage(content=[{"type": "text", "text": "Total 4,321.50 EUR"}, {"type": "image"}])
    tools = [ToolMessage(content=[{"type": "text", "text": "nothing"}], tool_call_id="t")]

    assert [u["token"] for u in verify_response(answer, tools)] == ["4,321.50"]
