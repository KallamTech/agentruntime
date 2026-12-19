"""Tests for agentruntime/tool_result_stubs.py."""

from functools import partial

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from agentruntime import tool_result_stubs
from agentruntime.citations import CitationFormat
from agentruntime.retrieved_context import RetrievedContext

_policy = {
    "trimmable": frozenset({"case_search", "read_pages_content", "read_spreadsheet"}),
    "fmt": CitationFormat(label="Exhibit"),
}
trim_consumed_tool_results = partial(tool_result_stubs.trim_consumed_tool_results, **_policy)
trimmed_indexes = partial(tool_result_stubs.trimmed_indexes, **_policy)
trimmed_page_headers = partial(tool_result_stubs.trimmed_page_headers, **_policy)

BIG_SEARCH = "\n\n---\n\n".join(
    f"[Exhibit 36, Page {p}]\n" + "clause text " * 400 for p in (1, 3, 4)
)
BIG_SHEET = "### Sheet: KOSTENKONTROLLE (9000 cells)\n" + "A1: 2391291.2\n" * 2000


def _call(name, call_id, **args):
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id}])


def _result(name, call_id, content):
    return ToolMessage(content=content, name=name, tool_call_id=call_id, id=f"msg-{call_id}")


def _history(later_turns: int):
    """A big search result followed by ``later_turns`` small agent turns."""
    messages = [
        HumanMessage(content="What did the cold room cost?"),
        _call("case_search", "c1", query="cold room"),
        _result("case_search", "c1", BIG_SEARCH),
    ]
    for n in range(later_turns):
        messages += [_call("calc", f"k{n}", expressions=["1+1"]), _result("calc", f"k{n}", "2")]
    return messages


class TestWhichResultsAreTrimmed:
    def test_a_fresh_result_is_left_alone(self):
        assert trimmed_indexes(_history(later_turns=0)) == []
        assert trimmed_indexes(_history(later_turns=1)) == []

    def test_trimmed_once_the_agent_has_moved_two_turns_past_it(self):
        assert trimmed_indexes(_history(later_turns=2)) == [2]

    def test_small_results_and_other_tools_are_never_trimmed(self):
        messages = _history(later_turns=3)
        messages[2] = _result("case_search", "c1", "[Exhibit 36, Page 1]\nshort")
        assert trimmed_indexes(messages) == []

        messages = _history(later_turns=3)
        messages[1] = _call("edit_document", "c1", operation="replace")
        messages[2] = _result("edit_document", "c1", "x" * 50_000)
        assert trimmed_indexes(messages) == []

    def test_a_reread_of_trimmed_pages_is_never_trimmed(self):
        """Session 198: reading the same bundle pages again and again until the
        turn ran out of steps, because every re-read was trimmed in turn."""
        reread = "\n\n---\n\n".join(
            f"[Exhibit 36, Page {p}]\n" + "clause text " * 400 for p in (3, 9)
        )
        other = "\n\n---\n\n".join(
            f"[Exhibit 40, Page {p}]\n" + "other text " * 700 for p in (1, 2)
        )
        messages = _history(later_turns=2) + [
            _call("read_pages_content", "r1", document_id=36, pages=[3, 9]),
            _result("read_pages_content", "r1", reread),
            _call("read_pages_content", "r2", document_id=40, pages=[1, 2]),
            _result("read_pages_content", "r2", other),
        ]
        for n in range(5):
            messages += [_call("calc", f"z{n}", expressions=["1"]), _result("calc", f"z{n}", "1")]

        assert trimmed_indexes(messages) == [2, 10]

    def test_decisions_do_not_change_as_the_turn_grows(self):
        reread = "[Exhibit 36, Page 1]\n" + "clause text " * 1200
        messages = _history(later_turns=2) + [
            _call("case_search", "s2", query="cold room again"),
            _result("case_search", "s2", reread),
        ]
        seen = []
        for n in range(4):
            messages += [_call("calc", f"q{n}", expressions=["1"]), _result("calc", f"q{n}", "1")]
            seen.append(trimmed_indexes(messages))
        assert seen == [[2], [2], [2], [2]]


class TestTheReference:
    def test_keeps_pairing_ids_and_tells_how_to_get_the_text_back(self):
        messages = _history(later_turns=2)
        view = trim_consumed_tool_results(messages)

        trimmed = view[2]
        assert (trimmed.id, trimmed.tool_call_id, trimmed.name) == ("msg-c1", "c1", "case_search")
        assert len(trimmed.content) < 1_500
        assert (
            "It covered: [Exhibit 36, Page 1], [Exhibit 36, Page 3], [Exhibit 36, Page 4]."
            in trimmed.content
        )
        assert "repeat the call: case_search(query='cold room')" in trimmed.content
        # everything else is the same object, untouched
        assert all(a is b for i, (a, b) in enumerate(zip(view, messages, strict=True)) if i != 2)

    def test_state_messages_are_not_mutated(self):
        messages = _history(later_turns=2)
        trim_consumed_tool_results(messages)
        assert messages[2].content == BIG_SEARCH

    def test_spreadsheet_reference_names_the_sheet(self):
        messages = [
            HumanMessage(content="totals?"),
            _call("read_spreadsheet", "s1", document_id=36, sheet="KOSTENKONTROLLE "),
            _result("read_spreadsheet", "s1", BIG_SHEET),
            *_history(later_turns=2)[3:],
        ]
        content = trim_consumed_tool_results(messages)[2].content
        assert "read_spreadsheet(document_id=36, sheet='KOSTENKONTROLLE ')" in content

    def test_same_input_always_trims_to_the_same_bytes(self):
        # The provider cache is a prefix cache: a reference that changed between
        # calls would throw the cache away on every turn.
        first = trim_consumed_tool_results(_history(later_turns=2))[2].content
        later = trim_consumed_tool_results(_history(later_turns=9))[2].content
        assert first == later


class TestRefetchingATrimmedPage:
    def test_trimmed_pages_are_forgotten_so_a_repeat_search_returns_them(self):
        ctx = RetrievedContext()
        for page in (1, 3, 4):
            ctx.register(
                RetrievedContext.chunk_key(36, page),
                kind="search",
                label=f"[Exhibit 36, Page {page}]",
            )

        assert ctx.forget_labels(trimmed_page_headers(_history(later_turns=2))) == 3
        assert not ctx.seen(RetrievedContext.chunk_key(36, 1))

    def test_a_page_still_visible_in_a_newer_result_is_not_forgotten(self):
        messages = _history(later_turns=2) + [
            _call("read_pages_content", "p1", document_id=36, page_numbers=[3]),
            _result("read_pages_content", "p1", "[Exhibit 36, Page 3]\nthe page again"),
        ]
        assert trimmed_page_headers(messages) == {"[Exhibit 36, Page 1]", "[Exhibit 36, Page 4]"}

    def test_an_already_retrieved_pointer_does_not_count_as_visible(self):
        messages = _history(later_turns=2) + [
            _call("case_search", "c2", query="cold room again"),
            _result(
                "case_search",
                "c2",
                "[Exhibit 36, Page 3]\n(already retrieved earlier this session; its content is "
                "in the conversation above)",
            ),
        ]
        assert "[Exhibit 36, Page 3]" in trimmed_page_headers(messages)

    def test_nothing_is_forgotten_while_nothing_is_trimmed(self):
        assert trimmed_page_headers(_history(later_turns=1)) == set()


class TestLabelsGone:
    def test_a_label_only_in_removed_text_is_gone(self):
        from agentruntime.tool_result_stubs import labels_gone

        labels = {"**lease.pdf** (Exhibit 3)", "**other.pdf** (Exhibit 4)", "**x.pdf** (Exhibit 5)"}
        gone = ["**lease.pdf** (Exhibit 3)\nHighlights: rent", "**x.pdf** (Exhibit 5)\n..."]
        visible = ["**x.pdf** (Exhibit 5)\nstill here"]

        assert labels_gone(labels, gone, visible) == {"**lease.pdf** (Exhibit 3)"}
