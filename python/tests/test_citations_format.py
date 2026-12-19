"""Citations under the engine's default "Document" label, plus rendering and URL handling."""

import pytest

from agentruntime.citations import (
    DEFAULT_FORMAT,
    CitationFormat,
    SourceCollector,
    finalize_inline_citations,
    register_inline_urls,
    render_inline_citations_tail,
    render_sources_markdown,
)


def _doc(doc_id, pages=(), title=None):
    return {
        "document_id": doc_id,
        "pages": list(pages),
        "url": None,
        "title": title,
        "snippet": None,
        "position": 0,
    }


def _url(url, title=None):
    return {
        "document_id": None,
        "pages": [],
        "url": url,
        "title": title,
        "snippet": None,
        "position": 0,
    }


class TestDefaultLabel:
    def test_document_is_the_default_word(self):
        assert DEFAULT_FORMAT.label == "Document"
        collector = SourceCollector()
        collector.extract_document_sources(
            "[Document 3, Page 2] and [Exhibit 9, Page 1] and [Document 4]"
        )

        assert [(s["document_id"], s["pages"]) for s in collector.get_all()] == [(3, [2]), (4, [])]

    def test_labels_with_regex_characters_are_matched_literally(self):
        fmt = CitationFormat(label="Doc.")
        collector = SourceCollector(fmt=fmt)
        collector.extract_document_sources("[Doc. 1, Page 2] [DocX 5, Page 1]")

        assert [s["document_id"] for s in collector.get_all()] == [1]

    @pytest.mark.parametrize(
        "text, expected",
        [
            ('See (Document 3 - "Lease") here.', "See [1] here."),
            ('See [Document 3 - "Lease"] here.', "See [1] here."),
            ("See (Document 3) here.", "See [1] here."),
            ("See [3] here.", "See [1] here."),
        ],
    )
    def test_title_parens_and_bare_number_forms(self, text, expected):
        rewritten, ordered, citations = finalize_inline_citations(text, [_doc(3, [1])])

        assert rewritten == expected
        assert citations == [{"source_position": 0, "page": None, "pages": []}]

    def test_bare_number_never_auto_registers(self):
        sources = [_doc(3, [1])]
        rewritten, ordered, _ = finalize_inline_citations("Footnote [7].", sources)

        assert rewritten == "Footnote [7]."
        assert len(ordered) == 1

    def test_unknown_document_is_left_as_text_when_strict(self):
        rewritten, ordered, _ = finalize_inline_citations(
            "[Document 8, Page 1]", [], known_documents=set()
        )

        assert rewritten == "[Document 8, Page 1]"
        assert ordered == []

    def test_unmatched_url_stays_verbose(self):
        rewritten, _, citations = finalize_inline_citations("[URL: https://x.example/a]", [])

        assert rewritten == "[URL: https://x.example/a]"
        assert citations == []

    def test_bare_url_keeps_its_trailing_punctuation(self):
        sources = [_url("https://example.com/a")]
        rewritten, _, _ = finalize_inline_citations("Read https://example.com/a.", sources)

        assert rewritten == "Read [1]."

    def test_page_less_row_takes_the_cited_page(self):
        sources = [_doc(3)]
        _, ordered, citations = finalize_inline_citations("[Document 3, Page 5]", sources)

        assert ordered[0]["pages"] == [5]
        assert citations[0]["page"] == 5

    def test_empty_text_still_orders_sources(self):
        rewritten, ordered, citations = finalize_inline_citations(
            "", [_doc(1), _url("https://a.example")]
        )

        assert rewritten == ""
        assert [s["position"] for s in ordered] == [0, 1]
        assert citations == []


class TestCollector:
    def test_web_sources_dedupe_by_canonical_url_and_ignore_blanks(self):
        collector = SourceCollector()
        collector.add_web_source("")
        collector.add_web_source("https://Example.com/foo/?utm_source=x", "Foo")
        collector.add_web_source("https://example.com/foo")
        collector.add_web_source("http://example.com/foo")

        assert collector.get_web_sources() == [
            {"url": "https://example.com/foo", "title": "Foo"},
            {"url": "http://example.com/foo", "title": None},
        ]

    def test_explicit_sources_accept_both_page_keys_and_scalars(self):
        collector = SourceCollector()
        collector.add_explicit_sources(
            [
                {"document_id": 1, "pages": [3]},
                {"document_id": 2, "page_numbers": 4},
                {"document_id": 5},
                {"document_id": None, "url": None},
                "junk",
            ]
        )

        assert collector.get_document_sources() == [
            {"document_id": 1, "page_numbers": [3]},
            {"document_id": 2, "page_numbers": [4]},
            {"document_id": 5, "page_numbers": []},
        ]

    def test_the_model_names_a_document_id_after_the_label(self):
        from agentruntime.tools.cite_sources import create_sources_tool

        collector = SourceCollector(fmt=CitationFormat(label="Exhibit"))
        tool = create_sources_tool(collector)
        tool.invoke({"sources": [{"exhibit_id": 7, "page_numbers": [2]}, {"document_id": 8}]})

        assert "exhibit_id" in tool.description and "document_id" not in tool.description
        assert [row["document_id"] for row in collector.get_all()] == [7, 8]


class TestRegisterInlineUrls:
    def test_adds_new_urls_once_and_skips_known_ones(self):
        sources = [_url("https://known.example/a")]
        out = register_inline_urls(
            sources,
            "See https://known.example/a, [URL: https://new.example/b] and https://new.example/b.",
        )

        assert [s["url"] for s in out] == ["https://known.example/a", "https://new.example/b"]
        assert out[1]["position"] == 1
        assert sources == [_url("https://known.example/a")]

    def test_empty_content_returns_a_copy(self):
        sources = [_url("https://a.example")]
        out = register_inline_urls(sources, "")

        assert out == sources and out is not sources


class TestRendering:
    def test_tail_lists_one_line_per_chip(self):
        ordered = [
            _doc(3, [4, 5], title="Lease"),
            _doc(7),
            _url("https://e.example/a(1)", "A [x]"),
            _url("https://b.example"),
        ]
        citations = [
            {"source_position": 0, "page": 4, "pages": [4, 5]},
            {"source_position": 0, "page": 9, "pages": []},
            {"source_position": 1, "page": None, "pages": []},
            {"source_position": 2, "page": None, "pages": []},
            {"source_position": 3, "page": None, "pages": []},
            {"source_position": 9, "page": None, "pages": []},
        ]

        assert render_inline_citations_tail(
            citations, ordered, fmt=CitationFormat("Exhibit")
        ) == "\n".join(
            [
                "## Sources",
                "",
                "- [1] Lease (Pages 4, 5)",
                "- [2] Lease (Page 9)",
                "- [3] Exhibit 7",
                "- [4] [A \\[x\\]](https://e.example/a\\(1\\))",
                "- [5] https://b.example",
            ]
        )
        assert render_inline_citations_tail([], ordered) == ""

    def test_tail_falls_back_to_the_row_pages(self):
        tail = render_inline_citations_tail([{"source_position": 0}], [_doc(2, [8])])

        assert tail.endswith("- [1] Document 2 (Page 8)")

    def test_sources_markdown(self):
        rows = [
            _doc(1, [2], title="Deed"),
            {"document_id": None, "url": None},
            _url("https://a.example", "A"),
            _url("https://b.example"),
        ]

        assert render_sources_markdown(rows) == "\n".join(
            [
                "## Sources",
                "",
                "- [1] Document 1: Deed (Page 2)",
                "- [2] [A](https://a.example)",
                "- [3] https://b.example",
            ]
        )
        assert render_sources_markdown([]) == ""
