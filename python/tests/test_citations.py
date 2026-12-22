"""Tests for the SourceCollector."""

from functools import partial

from agentruntime import citations
from agentruntime.citations import CitationFormat, SourceCollector

EXHIBIT_CITATIONS = CitationFormat(label="Exhibit")

finalize_inline_citations = partial(citations.finalize_inline_citations, fmt=EXHIBIT_CITATIONS)
render_sources_markdown = partial(citations.render_sources_markdown, fmt=EXHIBIT_CITATIONS)


class TestAddDocumentSource:
    """Tests for add_document_source."""

    def test_adds_document_with_pages(self):
        collector = SourceCollector(fmt=EXHIBIT_CITATIONS)
        collector.add_document_source(1, [3, 5])
        assert collector.get_document_sources() == [{"document_id": 1, "page_numbers": [3, 5]}]

    def test_deduplicates_same_exhibit_and_pages(self):
        collector = SourceCollector(fmt=EXHIBIT_CITATIONS)
        collector.add_document_source(1, [3])
        collector.add_document_source(1, [3])
        assert len(collector.get_document_sources()) == 1

    def test_allows_same_exhibit_different_pages(self):
        collector = SourceCollector(fmt=EXHIBIT_CITATIONS)
        collector.add_document_source(1, [3])
        collector.add_document_source(1, [5])
        assert len(collector.get_document_sources()) == 2

    def test_defaults_to_empty_page_list(self):
        collector = SourceCollector(fmt=EXHIBIT_CITATIONS)
        collector.add_document_source(1)
        assert collector.get_document_sources() == [{"document_id": 1, "page_numbers": []}]


class TestAddWebSource:
    """Tests for add_web_source."""

    def test_adds_web_source(self):
        collector = SourceCollector(fmt=EXHIBIT_CITATIONS)
        collector.add_web_source("https://example.com", "Example")
        # Stored in canonical form (empty path → "/") so downstream
        # dedup collapses http/https/tracking-param variants of the
        # same page.
        assert collector.get_web_sources() == [{"url": "https://example.com/", "title": "Example"}]

    def test_deduplicates_by_url(self):
        collector = SourceCollector(fmt=EXHIBIT_CITATIONS)
        collector.add_web_source("https://example.com", "First")
        collector.add_web_source("https://example.com", "Second")
        sources = collector.get_web_sources()
        assert len(sources) == 1
        assert sources[0]["title"] == "First"

    def test_allows_different_urls(self):
        collector = SourceCollector(fmt=EXHIBIT_CITATIONS)
        collector.add_web_source("https://a.com")
        collector.add_web_source("https://b.com")
        assert len(collector.get_web_sources()) == 2


class TestExtractDocumentSources:
    """Tests for ``extract_document_sources`` from tool output.

    Covers the three surface forms the backend has to parse:
      - ``[Exhibit N, Page M]`` / ``[Exhibit N, Pages M, …]`` —
        documents with explicit page anchors (the common case)
      - ``[Exhibit N, Page M, M+1, …]`` — ``case_search``'s singular
        ``Page`` with a comma-separated tail
      - ``[Exhibit N]`` — bare, no page clause; needed for documents
        that have no page numbers at all (e.g. By-Laws)
    """

    def test_extracts_exhibit_page_pattern(self):
        collector = SourceCollector(fmt=EXHIBIT_CITATIONS)
        collector.extract_document_sources("Found in [Exhibit 3, Page 7] and [Exhibit 5, Page 12]")
        sources = collector.get_document_sources()
        assert len(sources) == 2
        assert sources[0] == {"document_id": 3, "page_numbers": [7]}
        assert sources[1] == {"document_id": 5, "page_numbers": [12]}

    def test_handles_no_matches(self):
        collector = SourceCollector(fmt=EXHIBIT_CITATIONS)
        collector.extract_document_sources("No citations here")
        assert collector.get_document_sources() == []

    def test_handles_comma_variation(self):
        """Pattern allows optional comma: [Exhibit 3 Page 7]."""
        collector = SourceCollector(fmt=EXHIBIT_CITATIONS)
        collector.extract_document_sources("[Exhibit 3 Page 7]")
        assert collector.get_document_sources() == [{"document_id": 3, "page_numbers": [7]}]

    def test_extracts_multi_page_citation(self):
        """``case_search`` emits ``[Exhibit 3, Page 1, 2, 3]`` for
        multi-page hits — stored as a single row with the full page
        array. Distinct chip numbers per cited page are produced
        downstream by ``finalize_inline_citations`` (see
        :class:`TestFinalizeInlineCitations.test_distinct_pages_get_distinct_numbers_within_one_row`).
        """
        collector = SourceCollector(fmt=EXHIBIT_CITATIONS)
        collector.extract_document_sources("See [Exhibit 3, Page 1, 2, 3]")
        assert collector.get_document_sources() == [
            {"document_id": 3, "page_numbers": [1, 2, 3]},
        ]

    def test_extracts_plural_pages_form(self):
        collector = SourceCollector(fmt=EXHIBIT_CITATIONS)
        collector.extract_document_sources("[Exhibit 5, Pages 4, 5]")
        assert collector.get_document_sources() == [
            {"document_id": 5, "page_numbers": [4, 5]},
        ]

    def test_extracts_bare_exhibit_without_pages(self):
        """``[Exhibit 35]`` with no page clause — needed for documents
        like By-Laws that have no page references. Without this the
        source row never lands in ``sources`` and
        ``finalize_inline_citations`` leaves the marker as raw text."""
        collector = SourceCollector(fmt=EXHIBIT_CITATIONS)
        collector.extract_document_sources("See the By-Laws [Exhibit 35] for details.")
        assert collector.get_document_sources() == [
            {"document_id": 35, "page_numbers": []},
        ]

    def test_bare_exhibit_not_double_extracted_with_pages_form(self):
        """``[Exhibit 3, Page 7]`` must not also match the bare pattern —
        the negative lookahead keeps it to a single row."""
        collector = SourceCollector(fmt=EXHIBIT_CITATIONS)
        collector.extract_document_sources("Cite [Exhibit 3, Page 7] only.")
        assert collector.get_document_sources() == [
            {"document_id": 3, "page_numbers": [7]},
        ]

    def test_case_membership_filter_drops_out_of_case_exhibits(self):
        """Regression for the 2026-09-17 Apple-By-Laws contamination:
        ``load_context('citations_pinning')`` returned example text with
        ``[Exhibit 35, Page 24]`` etc., and those got scanned into the
        source panel as phantom "Also referenced" rows.

        With ``known_case_exhibits`` provided at construction, the
        collector MUST drop citations for exhibits outside the case."""
        collector = SourceCollector(fmt=EXHIBIT_CITATIONS, known_documents={37, 38})
        collector.extract_document_sources(
            "Real: [Exhibit 37, Page 1] and [Exhibit 38, Page 7]. "
            "Example from load_context: [Exhibit 35, Page 24]."
        )
        sources = collector.get_document_sources()
        assert {s["document_id"] for s in sources} == {
            37,
            38,
        }, f"expected only in-case exhibits, got {sources!r}"

    def test_case_membership_filter_also_drops_bare_and_explicit(self):
        """The filter runs at ``add_document_source`` so it covers
        ``extract_document_sources`` (with and without pages) AND
        ``add_explicit_sources`` (the ``cite_sources`` path). A model
        that cites exhibit 35 through any surface must be filtered."""
        collector = SourceCollector(fmt=EXHIBIT_CITATIONS, known_documents={38})
        collector.extract_document_sources("Bare [Exhibit 35] and paged [Exhibit 35, Page 24]")
        collector.add_explicit_sources([{"document_id": 35, "page_numbers": [26]}])
        assert collector.get_document_sources() == []

    def test_case_membership_filter_disabled_when_none(self):
        """Default construction (no ``known_case_exhibits``) stays
        lenient — matches every pre-existing caller."""
        collector = SourceCollector(fmt=EXHIBIT_CITATIONS)
        collector.extract_document_sources("[Exhibit 99, Page 1]")
        assert collector.get_document_sources() == [{"document_id": 99, "page_numbers": [1]}]

    def test_add_explicit_sources_trusted_bypasses_filter(self):
        """``trusted=True`` (rehydration path) must NOT drop an
        exhibit that has since been deleted from the case."""
        collector = SourceCollector(fmt=EXHIBIT_CITATIONS, known_documents={38})
        collector.add_explicit_sources(
            [{"document_id": 35, "pages": [3]}],
            trusted=True,
        )
        assert collector.get_document_sources() == [{"document_id": 35, "page_numbers": [3]}]

    def test_add_explicit_sources_untrusted_still_filters(self):
        """Default (``cite_sources`` tool path) still applies the
        case-membership check on hallucinated exhibit ids."""
        collector = SourceCollector(fmt=EXHIBIT_CITATIONS, known_documents={38})
        collector.add_explicit_sources([{"document_id": 35, "pages": [3]}])
        assert collector.get_document_sources() == []


class TestExtractWebSources:
    """Tests for extract_web_sources from tool output."""

    def test_extracts_urls(self):
        collector = SourceCollector(fmt=EXHIBIT_CITATIONS)
        collector.extract_web_sources("See https://example.com/page and http://other.com/doc")
        sources = collector.get_web_sources()
        assert len(sources) == 2

    def test_handles_no_urls(self):
        collector = SourceCollector(fmt=EXHIBIT_CITATIONS)
        collector.extract_web_sources("No links here")
        assert collector.get_web_sources() == []


class TestAddExplicitSources:
    """Tests for add_explicit_sources from citation tool."""

    def test_adds_document_sources(self):
        collector = SourceCollector(fmt=EXHIBIT_CITATIONS)
        collector.add_explicit_sources([{"document_id": 1, "page_numbers": [2, 3]}])
        assert collector.get_document_sources() == [{"document_id": 1, "page_numbers": [2, 3]}]

    def test_accepts_kitchen_sink_pages_key(self):
        """A state-restoration call hands rows back in the kitchen-sink
        shape (``pages``, not ``page_numbers``). The collector must
        accept either so a replan keeps its page information instead of
        collapsing rows to an empty-pages variant."""
        collector = SourceCollector(fmt=EXHIBIT_CITATIONS)
        collector.add_explicit_sources([{"document_id": 1, "pages": [2, 3]}])
        assert collector.get_document_sources() == [{"document_id": 1, "page_numbers": [2, 3]}]

    def test_adds_web_sources(self):
        collector = SourceCollector(fmt=EXHIBIT_CITATIONS)
        collector.add_explicit_sources([{"url": "https://example.com", "title": "Test"}])
        assert collector.get_web_sources() == [{"url": "https://example.com/", "title": "Test"}]

    def test_ignores_legacy_page_number_singular(self):
        """``page_number`` (singular) was a legacy alias that's been
        dropped. Sources sent in that shape are recorded with no pages
        and the model is expected to use ``page_numbers``."""
        collector = SourceCollector(fmt=EXHIBIT_CITATIONS)
        collector.add_explicit_sources([{"document_id": 1, "page_number": 5}])
        sources = collector.get_document_sources()
        assert sources[0]["page_numbers"] == []

    def test_handles_mixed_sources(self):
        collector = SourceCollector(fmt=EXHIBIT_CITATIONS)
        collector.add_explicit_sources(
            [
                {"document_id": 1, "page_numbers": [1]},
                {"url": "https://example.com"},
            ]
        )
        assert len(collector.get_document_sources()) == 1
        assert len(collector.get_web_sources()) == 1

    def test_ignores_ghost_row_with_null_exhibit_and_url(self):
        """Regression: a rehydrated kitchen-sink row carries both keys
        with ``None`` values. A key-presence guard would send it into
        the exhibit branch as ``add_document_source(None, [])`` and
        self-seed a ghost that ``get_all`` re-emits every turn."""
        collector = SourceCollector(fmt=EXHIBIT_CITATIONS)
        collector.add_explicit_sources(
            [
                {
                    "document_id": None,
                    "pages": [],
                    "url": None,
                    "title": None,
                    "snippet": None,
                    "position": 0,
                }
            ]
        )
        assert collector.get_document_sources() == []
        assert collector.get_web_sources() == []
        assert collector.get_all() == []

    def test_rehydrate_round_trip_does_not_grow(self):
        """Feeding ``get_all()`` back into ``add_explicit_sources`` must
        be idempotent — this is the exact loop that runs every agent-node
        entry (see nodes/agent.py). Any drift here compounds
        across turns."""
        first = SourceCollector(fmt=EXHIBIT_CITATIONS)
        first.add_document_source(7, [3, 4])
        first.add_web_source("https://example.com", "Test")
        state_sources = first.get_all()

        second = SourceCollector(fmt=EXHIBIT_CITATIONS)
        second.add_explicit_sources(state_sources)

        assert second.get_all() == state_sources


class TestGetAll:
    """``get_all`` returns the unified DB/SSE shape after source-unification:
    one flat row per citation with a nullable ``document_id``/``url`` pair
    (XOR enforced at the DB), an explicit ``pages`` array, and a
    zero-based ``position`` index."""

    def test_document_source_row_has_pages_and_null_web_fields(self):
        collector = SourceCollector(fmt=EXHIBIT_CITATIONS)
        collector.add_document_source(1, [2, 3])
        row = collector.get_all()[0]
        assert row == {
            "document_id": 1,
            "pages": [2, 3],
            "url": None,
            "title": None,
            "snippet": None,
            "position": 0,
        }

    def test_web_source_row_has_url_and_null_exhibit_fields(self):
        collector = SourceCollector(fmt=EXHIBIT_CITATIONS)
        collector.add_web_source("https://example.com", "Test")
        row = collector.get_all()[0]
        assert row == {
            "document_id": None,
            "pages": [],
            "url": "https://example.com/",
            "title": "Test",
            "snippet": None,
            "position": 0,
        }

    def test_position_increments_in_insertion_order(self):
        collector = SourceCollector(fmt=EXHIBIT_CITATIONS)
        collector.add_document_source(1, [2])
        collector.add_document_source(2, [3])
        collector.add_web_source("https://example.com", "Test")
        positions = [row["position"] for row in collector.get_all()]
        assert positions == [0, 1, 2]

    def test_legacy_fields_dropped(self):
        """``source_type`` was the discriminator before unification — the
        DB column is gone and a stale key would fail the insert."""
        collector = SourceCollector(fmt=EXHIBIT_CITATIONS)
        collector.add_document_source(1, [2])
        collector.add_web_source("https://example.com")
        for row in collector.get_all():
            assert "source_type" not in row
            assert "page_number" not in row  # renamed to `pages`

    def test_keeps_empty_and_populated_rows_separate(self):
        """The collector itself stores rows as the tool calls landed
        them — one row per ``(exhibit, page-set)`` key. Dedup of an
        empty-pages row against a populated one is left to the host, so
        ``state["sources"]`` can faithfully carry whatever shape was
        cited across replan rebuilds without losing information."""
        collector = SourceCollector(fmt=EXHIBIT_CITATIONS)
        collector.add_document_source(5, [])
        collector.add_document_source(5, [3])
        rows = collector.get_all()
        assert len(rows) == 2

    def test_empty_collector_returns_empty_list(self):
        collector = SourceCollector(fmt=EXHIBIT_CITATIONS)
        assert collector.get_all() == []


def _doc_row(document_id, pages, position=0):
    return {
        "document_id": document_id,
        "pages": list(pages),
        "url": None,
        "title": None,
        "snippet": None,
        "position": position,
    }


def _url_row(url, title=None, position=0):
    return {
        "document_id": None,
        "pages": [],
        "url": url,
        "title": title,
        "snippet": None,
        "position": position,
    }


class TestFinalizeInlineCitations:
    """Tests for ``finalize_inline_citations`` — the post-generation
    rewriter that turns verbose ``[Exhibit X, Page Y]`` / URL markers
    into ``[N]`` chips, looking up rows in the existing kitchen-sink
    sources list (never creating new rows)."""

    def test_replaces_doc_bracket_with_number(self):
        text = "The contract was signed in 2023 [Exhibit 3, Page 7]."
        sources = [_doc_row(3, [7])]
        rewritten, ordered, _ = finalize_inline_citations(text, sources)
        assert rewritten == "The contract was signed in 2023 [1]."
        assert ordered == [_doc_row(3, [7], position=0)]

    def test_replaces_url_with_number(self):
        text = "See https://example.com/page for details."
        sources = [_url_row("https://example.com/page", "Example")]
        rewritten, ordered, _ = finalize_inline_citations(text, sources)
        assert rewritten == "See [1] for details."
        assert ordered[0]["url"] == "https://example.com/page"
        assert ordered[0]["position"] == 0

    def test_dedups_same_exhibit_same_pages(self):
        """Two mentions of the same (exhibit, page) re-use the same [N]."""
        text = "First [Exhibit 3, Page 7] and again [Exhibit 3, Page 7]."
        sources = [_doc_row(3, [7])]
        rewritten, ordered, _ = finalize_inline_citations(text, sources)
        assert rewritten == "First [1] and again [1]."
        assert len(ordered) == 1

    def test_distinct_pages_get_distinct_numbers(self):
        """Two specific pages of *different* source rows get distinct
        chip numbers (one per row, ordered by first appearance)."""
        text = "Page seven [Exhibit 3, Page 7] vs page twelve [Exhibit 5, Page 12]."
        sources = [_doc_row(3, [7]), _doc_row(5, [12])]
        rewritten, ordered, citations = finalize_inline_citations(text, sources)
        assert rewritten == "Page seven [1] vs page twelve [2]."
        assert ordered[0]["document_id"] == 3
        assert ordered[1]["document_id"] == 5
        assert citations == [
            {"source_position": 0, "page": 7, "pages": [7]},
            {"source_position": 1, "page": 12, "pages": [12]},
        ]

    def test_distinct_pages_within_one_row_get_distinct_numbers(self):
        """The whole point of the chip-per-(row,page) design: a single
        source row with pages [1, 3, 23] backs three distinct chips
        when the prose cites each page separately."""
        text = "First [Exhibit 3, Page 1], then (Exhibit 3, Page 3), and [Exhibit 3, Page 23]."
        sources = [_doc_row(3, [1, 3, 23])]
        rewritten, ordered, citations = finalize_inline_citations(text, sources)
        assert rewritten == "First [1], then [2], and [3]."
        # Source list stays as one row — the array shape is intact.
        assert len(ordered) == 1
        assert ordered[0]["pages"] == [1, 3, 23]
        # Chip-indexed lookup so the frontend can click-through to the
        # specific page.
        assert citations == [
            {"source_position": 0, "page": 1, "pages": [1]},
            {"source_position": 0, "page": 3, "pages": [3]},
            {"source_position": 0, "page": 23, "pages": [23]},
        ]

    def test_multi_page_bracket_loose_match(self):
        """``[Exhibit 3, Pages 7, 8]`` matches a row with ``pages: [7, 8, 9]``
        (bracket pages ⊆ row pages)."""
        text = "Found in [Exhibit 3, Pages 7, 8]."
        sources = [_doc_row(3, [7, 8, 9])]
        rewritten, ordered, _ = finalize_inline_citations(text, sources)
        assert rewritten == "Found in [1]."
        assert ordered[0]["pages"] == [7, 8, 9]

    def test_appearance_order_across_docs_and_urls(self):
        text = (
            "Web first https://a.com then doc [Exhibit 3, Page 7] then another web https://b.com."
        )
        sources = [
            _doc_row(3, [7]),
            _url_row("https://a.com"),
            _url_row("https://b.com"),
        ]
        rewritten, ordered, _ = finalize_inline_citations(text, sources)
        assert rewritten == ("Web first [1] then doc [2] then another web [3].")
        # Cited-first reorder: URLs got [1] and [3] by appearance,
        # doc got [2]. ordered should reflect appearance order.
        assert ordered[0]["url"] == "https://a.com"
        assert ordered[1]["document_id"] == 3
        assert ordered[2]["url"] == "https://b.com"
        assert [r["position"] for r in ordered] == [0, 1, 2]

    def test_orphan_rows_appended_after_cited(self):
        """Sources never mentioned inline still appear in the output
        list, after cited rows."""
        text = "Only this [Exhibit 3, Page 7] is cited."
        sources = [
            _doc_row(5, [1]),  # orphan
            _doc_row(3, [7]),  # cited
            _url_row("https://orphan.com"),  # orphan
        ]
        rewritten, ordered, _ = finalize_inline_citations(text, sources)
        assert rewritten == "Only this [1] is cited."
        # Cited row first; orphans preserve their relative order.
        assert ordered[0]["document_id"] == 3
        assert ordered[1]["document_id"] == 5
        assert ordered[2]["url"] == "https://orphan.com"
        assert [r["position"] for r in ordered] == [0, 1, 2]

    def test_unmatched_bracket_auto_registered(self, caplog):
        """Unmatched exhibit bracket — auto-register and convert to chip."""
        text = "Real cite [Exhibit 3, Page 7] vs fake [Exhibit 99, Page 1]."
        sources = [_doc_row(3, [7])]
        with caplog.at_level("INFO"):
            rewritten, ordered, _ = finalize_inline_citations(text, sources)
        assert rewritten == "Real cite [1] vs fake [2]."
        assert len(ordered) == 2
        assert ordered[1]["document_id"] == 99
        assert ordered[1]["pages"] == [1]
        assert any("Auto-registering unmatched document" in r.message for r in caplog.records)

    def test_handles_no_citations(self):
        text = "Plain prose with no citations at all."
        sources = [_doc_row(3, [7])]
        rewritten, ordered, _ = finalize_inline_citations(text, sources)
        assert rewritten == text
        # Source persists as an orphan with position 0.
        assert ordered == [_doc_row(3, [7], position=0)]

    def test_handles_empty_text(self):
        rewritten, ordered, _ = finalize_inline_citations("", [_doc_row(3, [7])])
        assert rewritten == ""
        assert ordered == [_doc_row(3, [7], position=0)]

    def test_replaces_doc_parens_with_number(self):
        """Models naturally write ``(Exhibit 3, Page 7)`` in legal prose;
        the parens variant must rewrite just like the bracketed form."""
        text = "Removal of directors (Exhibit 3, Page 7)."
        sources = [_doc_row(3, [7])]
        rewritten, ordered, _ = finalize_inline_citations(text, sources)
        assert rewritten == "Removal of directors [1]."
        assert ordered[0]["pages"] == [7]

    def test_parens_no_pages_resolve_to_any_row(self):
        """``(Exhibit 3)`` with no pages — first matching row wins, same
        as the bracketed ``[Exhibit 3]`` form."""
        text = "See (Exhibit 3) for context."
        sources = [_doc_row(3, [1])]
        rewritten, _, _ = finalize_inline_citations(text, sources)
        assert rewritten == "See [1] for context."

    def test_replaces_wrapped_url_bracket_with_number(self):
        """``[URL: https://...]`` wrapper is consumed whole — the [URL: ]
        chrome must not survive."""
        text = "Per [URL: https://example.com/x]."
        sources = [_url_row("https://example.com/x")]
        rewritten, _, _ = finalize_inline_citations(text, sources)
        assert rewritten == "Per [1]."

    def test_handles_empty_sources(self):
        """Text with brackets but no source rows — auto-register the
        exhibit and convert to chip."""
        text = "Cite [Exhibit 3, Page 7]."
        rewritten, ordered, _ = finalize_inline_citations(text, [])
        assert rewritten == "Cite [1]."
        assert len(ordered) == 1
        assert ordered[0]["document_id"] == 3
        assert ordered[0]["pages"] == [7]

    def test_position_field_matches_index(self):
        text = "[Exhibit 3, Page 7] then [Exhibit 5, Page 1]."
        sources = [_doc_row(5, [1]), _doc_row(3, [7])]  # reverse order
        _, ordered, _ = finalize_inline_citations(text, sources)
        for idx, row in enumerate(ordered):
            assert row["position"] == idx

    def test_no_pages_bracket_matches_any_row_for_exhibit(self):
        """``[Exhibit 5]`` (no pages) — empty bracket pages are a
        subset of any row's pages, so first matching row wins. Click
        defaults to page 1 as a frontend convention."""
        text = "See [Exhibit 5] for context."
        sources = [_doc_row(5, [7])]  # row has page 7, no page 1
        rewritten, ordered, _ = finalize_inline_citations(text, sources)
        assert rewritten == "See [1] for context."
        assert ordered[0]["document_id"] == 5

    def test_no_pages_bracket_matches_row_with_empty_pages(self):
        """A row registered via cite_sources without pages still
        links — empty ⊆ empty."""
        text = "See [Exhibit 5]."
        sources = [_doc_row(5, [])]
        rewritten, ordered, _ = finalize_inline_citations(text, sources)
        assert rewritten == "See [1]."
        assert ordered[0]["pages"] == []

    def test_no_pages_bracket_auto_registered_when_exhibit_absent(self):
        """Bare exhibit not in sources — auto-register with empty pages."""
        text = "Fake [Exhibit 99]."
        sources = [_doc_row(5, [7])]
        rewritten, ordered, _ = finalize_inline_citations(text, sources)
        assert rewritten == "Fake [1]."
        assert len(ordered) == 2
        assert ordered[0]["document_id"] == 99  # cited first
        assert ordered[0]["pages"] == []
        assert ordered[1]["document_id"] == 5  # orphan appended

    def test_auto_register_dropped_when_exhibit_not_in_case(self):
        """[Exhibit 999, Page 2] where 999 is not a case exhibit → dropped
        with warning, bracket left raw. Blocks hallucinated FK violations."""
        text = "Per [Exhibit 999, Page 2]."
        sources = [_doc_row(5, [7])]
        rewritten, ordered, _ = finalize_inline_citations(text, sources, known_documents={5, 12})
        assert "[Exhibit 999" in rewritten  # left verbatim
        assert all(s["document_id"] != 999 for s in ordered)

    def test_auto_register_allowed_when_exhibit_in_case(self):
        """[Exhibit 12, Page 3] with 12 in case but not yet in sources →
        auto-registers (populated tool that omitted the header path)."""
        text = "Per [Exhibit 12, Page 3]."
        sources = [_doc_row(5, [7])]
        rewritten, ordered, _ = finalize_inline_citations(text, sources, known_documents={5, 12})
        assert rewritten == "Per [1]."
        assert ordered[0]["document_id"] == 12
        assert ordered[0]["pages"] == [3]

    def test_auto_register_lenient_when_known_case_is_none(self):
        """No known_case_exhibits (edit_document path) → pre-guard behavior."""
        text = "Per [Exhibit 999, Page 2]."
        sources = [_doc_row(5, [7])]
        rewritten, ordered, _ = finalize_inline_citations(text, sources)
        assert rewritten == "Per [1]."
        assert ordered[0]["document_id"] == 999

    def test_bare_numeric_bracket_maps_to_exhibit(self):
        """Bare [N] is looked up as document_id N against ``sources``.
        Unknown bare [N] is left verbatim (never auto-registered — the
        number is too ambiguous to trust as an exhibit id, and inventing
        a row risks a 23503 FK violation at persist)."""
        text = "Currency risk [12]; fees [13]."
        sources = [_doc_row(12, [5])]
        rewritten, ordered, _ = finalize_inline_citations(text, sources)
        assert rewritten == "Currency risk [1]; fees [13]."
        assert len(ordered) == 1
        assert ordered[0]["document_id"] == 12

    def test_bare_numeric_bracket_not_auto_registered_when_no_sources(self):
        """Bare [N] with empty sources — no auto-register; bracket stays raw."""
        text = "Issues: [14]."
        rewritten, ordered, _ = finalize_inline_citations(text, [])
        assert rewritten == "Issues: [14]."
        assert ordered == []


class TestRenderSourcesMarkdown:
    """Numbered markdown list appended to full-document draft replaces."""

    def test_empty_sources_returns_empty_string(self):
        assert render_sources_markdown([]) == ""

    def test_document_source_with_single_page(self):
        out = render_sources_markdown(
            [
                {
                    "document_id": 35,
                    "pages": [3],
                    "url": None,
                    "title": "By-Laws",
                    "position": 0,
                }
            ]
        )
        assert out.startswith("## Sources")
        assert "- [1] Exhibit 35: By-Laws (Page 3)" in out

    def test_document_source_with_multiple_pages(self):
        out = render_sources_markdown(
            [
                {
                    "document_id": 12,
                    "pages": [4, 5],
                    "url": None,
                    "title": None,
                    "position": 0,
                }
            ]
        )
        assert "- [1] Exhibit 12 (Pages 4, 5)" in out

    def test_document_source_without_pages(self):
        out = render_sources_markdown(
            [
                {
                    "document_id": 7,
                    "pages": [],
                    "url": None,
                    "title": None,
                    "position": 0,
                }
            ]
        )
        assert "- [1] Exhibit 7" in out
        assert "Page" not in out

    def test_web_source_with_title_renders_as_link(self):
        out = render_sources_markdown(
            [
                {
                    "document_id": None,
                    "pages": [],
                    "url": "https://example.com/",
                    "title": "Example",
                    "position": 0,
                }
            ]
        )
        assert "- [1] [Example](https://example.com/)" in out

    def test_web_source_without_title(self):
        out = render_sources_markdown(
            [
                {
                    "document_id": None,
                    "pages": [],
                    "url": "https://example.com/",
                    "title": None,
                    "position": 0,
                }
            ]
        )
        assert "- [1] https://example.com/" in out

    def test_web_source_title_with_brackets_is_escaped(self):
        """A title like ``"Foo [2024]"`` must not close the markdown link
        span at the first ``]`` — else the rendered chip clips at
        ``[Foo [2024`` and the tail leaks as literal text."""
        out = render_sources_markdown(
            [
                {
                    "document_id": None,
                    "pages": [],
                    "url": "https://example.com/",
                    "title": "Foo [2024]",
                    "position": 0,
                }
            ]
        )
        assert r"[Foo \[2024\]](https://example.com/)" in out

    def test_web_source_url_with_parens_is_escaped(self):
        """A stray ``)`` in a URL would prematurely close the markdown
        link span; escape both parens so the URL stays intact."""
        out = render_sources_markdown(
            [
                {
                    "document_id": None,
                    "pages": [],
                    "url": "https://en.wikipedia.org/wiki/Foo_(bar)",
                    "title": "Wiki",
                    "position": 0,
                }
            ]
        )
        assert r"[Wiki](https://en.wikipedia.org/wiki/Foo_\(bar\))" in out


class TestLongNumbers:
    LONG = "1" * 5000

    def test_a_number_too_long_for_an_id_names_no_document(self):
        collector = SourceCollector(fmt=EXHIBIT_CITATIONS)
        collector.extract_document_sources(
            f"[Exhibit {self.LONG}] [Exhibit {self.LONG}, Page 1] [Exhibit 7, Pages 2, {self.LONG}]"
        )
        assert collector.get_document_sources() == [{"document_id": 7, "page_numbers": [2]}]

    def test_an_explicit_source_with_such_a_number_is_dropped(self):
        collector = SourceCollector(fmt=EXHIBIT_CITATIONS)
        collector.add_explicit_sources([{"exhibit_id": self.LONG}, {"exhibit_id": "²"}])
        assert collector.get_all() == []

    def test_an_answer_keeps_such_a_marker_as_written(self):
        for marker in (
            f"[Exhibit {self.LONG}]",
            f"(Exhibit {self.LONG}, Page 2)",
            f"[{self.LONG}]",
        ):
            assert finalize_inline_citations(marker, []) == (marker, [], [])
