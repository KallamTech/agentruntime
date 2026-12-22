import { describe, expect, it } from "vitest";

import {
  CitationFormat,
  DEFAULT_FORMAT,
  finalizeInlineCitations as finalizeWith,
  registerInlineUrls,
  renderInlineCitationsTail,
  renderSourcesMarkdown as renderWith,
  SourceCollector,
  type SourceRow,
} from "../src/citations.js";
import { createSourcesTool } from "../src/tools/cite-sources.js";

const EXHIBIT = new CitationFormat("Exhibit");

const exhibits = (known: Set<number> | null = null) => new SourceCollector(known, EXHIBIT);

const finalize = (text: string, sources: SourceRow[], known: Set<number> | null = null) =>
  finalizeWith(text, sources, known, { fmt: EXHIBIT });

const renderSources = (rows: Partial<SourceRow>[]) => renderWith(rows as SourceRow[], { fmt: EXHIBIT });

function docRow(documentId: number, pages: number[], position = 0, title: string | null = null): SourceRow {
  return { document_id: documentId, pages: [...pages], url: null, title, snippet: null, position };
}

function urlRow(url: string, title: string | null = null, position = 0): SourceRow {
  return { document_id: null, pages: [], url, title, snippet: null, position };
}

describe("SourceCollector.addDocumentSource", () => {
  it("adds a document with pages", () => {
    const c = exhibits();
    c.addDocumentSource(1, [3, 5]);
    expect(c.getDocumentSources()).toEqual([{ document_id: 1, page_numbers: [3, 5] }]);
  });

  it("dedupes the same exhibit and pages", () => {
    const c = exhibits();
    c.addDocumentSource(1, [3]);
    c.addDocumentSource(1, [3]);
    expect(c.getDocumentSources().length).toBe(1);
  });

  it("allows the same exhibit with different pages", () => {
    const c = exhibits();
    c.addDocumentSource(1, [3]);
    c.addDocumentSource(1, [5]);
    expect(c.getDocumentSources().length).toBe(2);
  });

  it("defaults to an empty page list", () => {
    const c = exhibits();
    c.addDocumentSource(1);
    expect(c.getDocumentSources()).toEqual([{ document_id: 1, page_numbers: [] }]);
  });
});

describe("SourceCollector.addWebSource", () => {
  it("adds a web source in canonical form", () => {
    const c = exhibits();
    c.addWebSource("https://example.com", "Example");
    expect(c.getWebSources()).toEqual([{ url: "https://example.com/", title: "Example" }]);
  });

  it("dedupes by url", () => {
    const c = exhibits();
    c.addWebSource("https://example.com", "First");
    c.addWebSource("https://example.com", "Second");
    const sources = c.getWebSources();
    expect(sources.length).toBe(1);
    expect(sources[0]!.title).toBe("First");
  });

  it("allows different urls", () => {
    const c = exhibits();
    c.addWebSource("https://a.com");
    c.addWebSource("https://b.com");
    expect(c.getWebSources().length).toBe(2);
  });
});

describe("SourceCollector.extractDocumentSources", () => {
  it("extracts the exhibit page pattern", () => {
    const c = exhibits();
    c.extractDocumentSources("Found in [Exhibit 3, Page 7] and [Exhibit 5, Page 12]");
    const sources = c.getDocumentSources();
    expect(sources.length).toBe(2);
    expect(sources[0]).toEqual({ document_id: 3, page_numbers: [7] });
    expect(sources[1]).toEqual({ document_id: 5, page_numbers: [12] });
  });

  it("handles no matches", () => {
    const c = exhibits();
    c.extractDocumentSources("No citations here");
    expect(c.getDocumentSources()).toEqual([]);
  });

  it("handles the comma variation", () => {
    const c = exhibits();
    c.extractDocumentSources("[Exhibit 3 Page 7]");
    expect(c.getDocumentSources()).toEqual([{ document_id: 3, page_numbers: [7] }]);
  });

  it("extracts a multi-page citation", () => {
    const c = exhibits();
    c.extractDocumentSources("See [Exhibit 3, Page 1, 2, 3]");
    expect(c.getDocumentSources()).toEqual([{ document_id: 3, page_numbers: [1, 2, 3] }]);
  });

  it("extracts the plural pages form", () => {
    const c = exhibits();
    c.extractDocumentSources("[Exhibit 5, Pages 4, 5]");
    expect(c.getDocumentSources()).toEqual([{ document_id: 5, page_numbers: [4, 5] }]);
  });

  it("extracts a bare exhibit without pages", () => {
    const c = exhibits();
    c.extractDocumentSources("See the By-Laws [Exhibit 35] for details.");
    expect(c.getDocumentSources()).toEqual([{ document_id: 35, page_numbers: [] }]);
  });

  it("does not double-extract a bare exhibit with the pages form", () => {
    const c = exhibits();
    c.extractDocumentSources("Cite [Exhibit 3, Page 7] only.");
    expect(c.getDocumentSources()).toEqual([{ document_id: 3, page_numbers: [7] }]);
  });

  it("drops out-of-case exhibits", () => {
    const c = exhibits(new Set([37, 38]));
    c.extractDocumentSources(
      "Real: [Exhibit 37, Page 1] and [Exhibit 38, Page 7]. Example from load_context: [Exhibit 35, Page 24].",
    );
    expect(new Set(c.getDocumentSources().map((s) => s.document_id))).toEqual(new Set([37, 38]));
  });

  it("the case filter also drops bare and explicit citations", () => {
    const c = exhibits(new Set([38]));
    c.extractDocumentSources("Bare [Exhibit 35] and paged [Exhibit 35, Page 24]");
    c.addExplicitSources([{ document_id: 35, page_numbers: [26] }]);
    expect(c.getDocumentSources()).toEqual([]);
  });

  it("the case filter is disabled when none", () => {
    const c = exhibits();
    c.extractDocumentSources("[Exhibit 99, Page 1]");
    expect(c.getDocumentSources()).toEqual([{ document_id: 99, page_numbers: [1] }]);
  });

  it("trusted explicit sources bypass the filter", () => {
    const c = exhibits(new Set([38]));
    c.addExplicitSources([{ document_id: 35, pages: [3] }], { trusted: true });
    expect(c.getDocumentSources()).toEqual([{ document_id: 35, page_numbers: [3] }]);
  });

  it("untrusted explicit sources still filter", () => {
    const c = exhibits(new Set([38]));
    c.addExplicitSources([{ document_id: 35, pages: [3] }]);
    expect(c.getDocumentSources()).toEqual([]);
  });
});

describe("SourceCollector.extractWebSources", () => {
  it("extracts urls", () => {
    const c = exhibits();
    c.extractWebSources("See https://example.com/page and http://other.com/doc");
    expect(c.getWebSources().length).toBe(2);
  });

  it("handles no urls", () => {
    const c = exhibits();
    c.extractWebSources("No links here");
    expect(c.getWebSources()).toEqual([]);
  });
});

describe("SourceCollector.addExplicitSources", () => {
  it("adds document sources", () => {
    const c = exhibits();
    c.addExplicitSources([{ document_id: 1, page_numbers: [2, 3] }]);
    expect(c.getDocumentSources()).toEqual([{ document_id: 1, page_numbers: [2, 3] }]);
  });

  it("accepts the kitchen-sink pages key", () => {
    const c = exhibits();
    c.addExplicitSources([{ document_id: 1, pages: [2, 3] }]);
    expect(c.getDocumentSources()).toEqual([{ document_id: 1, page_numbers: [2, 3] }]);
  });

  it("adds web sources", () => {
    const c = exhibits();
    c.addExplicitSources([{ url: "https://example.com", title: "Test" }]);
    expect(c.getWebSources()).toEqual([{ url: "https://example.com/", title: "Test" }]);
  });

  it("ignores the legacy singular page_number", () => {
    const c = exhibits();
    c.addExplicitSources([{ document_id: 1, page_number: 5 }]);
    expect(c.getDocumentSources()[0]!.page_numbers).toEqual([]);
  });

  it("handles mixed sources", () => {
    const c = exhibits();
    c.addExplicitSources([{ document_id: 1, page_numbers: [1] }, { url: "https://example.com" }]);
    expect(c.getDocumentSources().length).toBe(1);
    expect(c.getWebSources().length).toBe(1);
  });

  it("ignores a ghost row with null exhibit and url", () => {
    const c = exhibits();
    c.addExplicitSources([{ document_id: null, pages: [], url: null, title: null, snippet: null, position: 0 }]);
    expect(c.getDocumentSources()).toEqual([]);
    expect(c.getWebSources()).toEqual([]);
    expect(c.getAll()).toEqual([]);
  });

  it("a rehydrate round trip does not grow", () => {
    const first = exhibits();
    first.addDocumentSource(7, [3, 4]);
    first.addWebSource("https://example.com", "Test");
    const stateSources = first.getAll();
    const second = exhibits();
    second.addExplicitSources(stateSources as unknown as unknown[]);
    expect(second.getAll()).toEqual(stateSources);
  });
});

describe("SourceCollector.getAll", () => {
  it("a document row has pages and null web fields", () => {
    const c = exhibits();
    c.addDocumentSource(1, [2, 3]);
    expect(c.getAll()[0]).toEqual({
      document_id: 1,
      pages: [2, 3],
      url: null,
      title: null,
      snippet: null,
      position: 0,
    });
  });

  it("a web row has a url and null exhibit fields", () => {
    const c = exhibits();
    c.addWebSource("https://example.com", "Test");
    expect(c.getAll()[0]).toEqual({
      document_id: null,
      pages: [],
      url: "https://example.com/",
      title: "Test",
      snippet: null,
      position: 0,
    });
  });

  it("position increments in insertion order", () => {
    const c = exhibits();
    c.addDocumentSource(1, [2]);
    c.addDocumentSource(2, [3]);
    c.addWebSource("https://example.com", "Test");
    expect(c.getAll().map((r) => r.position)).toEqual([0, 1, 2]);
  });

  it("legacy fields are dropped", () => {
    const c = exhibits();
    c.addDocumentSource(1, [2]);
    c.addWebSource("https://example.com");
    for (const row of c.getAll()) {
      expect(row).not.toHaveProperty("source_type");
      expect(row).not.toHaveProperty("page_number");
    }
  });

  it("keeps empty and populated rows separate", () => {
    const c = exhibits();
    c.addDocumentSource(5, []);
    c.addDocumentSource(5, [3]);
    expect(c.getAll().length).toBe(2);
  });

  it("an empty collector returns an empty list", () => {
    expect(exhibits().getAll()).toEqual([]);
  });
});

describe("finalizeInlineCitations", () => {
  it("replaces a doc bracket with a number", () => {
    const [rewritten, ordered] = finalize("The contract was signed in 2023 [Exhibit 3, Page 7].", [docRow(3, [7])]);
    expect(rewritten).toBe("The contract was signed in 2023 [1].");
    expect(ordered).toEqual([docRow(3, [7], 0)]);
  });

  it("replaces a url with a number", () => {
    const [rewritten, ordered] = finalize("See https://example.com/page for details.", [
      urlRow("https://example.com/page", "Example"),
    ]);
    expect(rewritten).toBe("See [1] for details.");
    expect(ordered[0]!.url).toBe("https://example.com/page");
    expect(ordered[0]!.position).toBe(0);
  });

  it("dedupes the same exhibit and pages", () => {
    const [rewritten, ordered] = finalize("First [Exhibit 3, Page 7] and again [Exhibit 3, Page 7].", [docRow(3, [7])]);
    expect(rewritten).toBe("First [1] and again [1].");
    expect(ordered.length).toBe(1);
  });

  it("distinct pages get distinct numbers", () => {
    const [rewritten, ordered, citations] = finalize(
      "Page seven [Exhibit 3, Page 7] vs page twelve [Exhibit 5, Page 12].",
      [docRow(3, [7]), docRow(5, [12])],
    );
    expect(rewritten).toBe("Page seven [1] vs page twelve [2].");
    expect(ordered[0]!.document_id).toBe(3);
    expect(ordered[1]!.document_id).toBe(5);
    expect(citations).toEqual([
      { source_position: 0, page: 7, pages: [7] },
      { source_position: 1, page: 12, pages: [12] },
    ]);
  });

  it("distinct pages within one row get distinct numbers", () => {
    const [rewritten, ordered, citations] = finalize(
      "First [Exhibit 3, Page 1], then (Exhibit 3, Page 3), and [Exhibit 3, Page 23].",
      [docRow(3, [1, 3, 23])],
    );
    expect(rewritten).toBe("First [1], then [2], and [3].");
    expect(ordered.length).toBe(1);
    expect(ordered[0]!.pages).toEqual([1, 3, 23]);
    expect(citations).toEqual([
      { source_position: 0, page: 1, pages: [1] },
      { source_position: 0, page: 3, pages: [3] },
      { source_position: 0, page: 23, pages: [23] },
    ]);
  });

  it("a multi-page bracket matches loosely", () => {
    const [rewritten, ordered] = finalize("Found in [Exhibit 3, Pages 7, 8].", [docRow(3, [7, 8, 9])]);
    expect(rewritten).toBe("Found in [1].");
    expect(ordered[0]!.pages).toEqual([7, 8, 9]);
  });

  it("orders by appearance across docs and urls", () => {
    const [rewritten, ordered] = finalize(
      "Web first https://a.com then doc [Exhibit 3, Page 7] then another web https://b.com.",
      [docRow(3, [7]), urlRow("https://a.com"), urlRow("https://b.com")],
    );
    expect(rewritten).toBe("Web first [1] then doc [2] then another web [3].");
    expect(ordered[0]!.url).toBe("https://a.com");
    expect(ordered[1]!.document_id).toBe(3);
    expect(ordered[2]!.url).toBe("https://b.com");
    expect(ordered.map((r) => r.position)).toEqual([0, 1, 2]);
  });

  it("appends orphan rows after cited ones", () => {
    const [rewritten, ordered] = finalize("Only this [Exhibit 3, Page 7] is cited.", [
      docRow(5, [1]),
      docRow(3, [7]),
      urlRow("https://orphan.com"),
    ]);
    expect(rewritten).toBe("Only this [1] is cited.");
    expect(ordered[0]!.document_id).toBe(3);
    expect(ordered[1]!.document_id).toBe(5);
    expect(ordered[2]!.url).toBe("https://orphan.com");
    expect(ordered.map((r) => r.position)).toEqual([0, 1, 2]);
  });

  it("auto-registers an unmatched bracket", () => {
    const [rewritten, ordered] = finalize("Real cite [Exhibit 3, Page 7] vs fake [Exhibit 99, Page 1].", [
      docRow(3, [7]),
    ]);
    expect(rewritten).toBe("Real cite [1] vs fake [2].");
    expect(ordered.length).toBe(2);
    expect(ordered[1]!.document_id).toBe(99);
    expect(ordered[1]!.pages).toEqual([1]);
  });

  it("handles no citations", () => {
    const text = "Plain prose with no citations at all.";
    const [rewritten, ordered] = finalize(text, [docRow(3, [7])]);
    expect(rewritten).toBe(text);
    expect(ordered).toEqual([docRow(3, [7], 0)]);
  });

  it("handles empty text", () => {
    const [rewritten, ordered] = finalize("", [docRow(3, [7])]);
    expect(rewritten).toBe("");
    expect(ordered).toEqual([docRow(3, [7], 0)]);
  });

  it("replaces doc parens with a number", () => {
    const [rewritten, ordered] = finalize("Removal of directors (Exhibit 3, Page 7).", [docRow(3, [7])]);
    expect(rewritten).toBe("Removal of directors [1].");
    expect(ordered[0]!.pages).toEqual([7]);
  });

  it("parens with no pages resolve to any row", () => {
    const [rewritten] = finalize("See (Exhibit 3) for context.", [docRow(3, [1])]);
    expect(rewritten).toBe("See [1] for context.");
  });

  it("replaces a wrapped url bracket with a number", () => {
    const [rewritten] = finalize("Per [URL: https://example.com/x].", [urlRow("https://example.com/x")]);
    expect(rewritten).toBe("Per [1].");
  });

  it("handles empty sources", () => {
    const [rewritten, ordered] = finalize("Cite [Exhibit 3, Page 7].", []);
    expect(rewritten).toBe("Cite [1].");
    expect(ordered.length).toBe(1);
    expect(ordered[0]!.document_id).toBe(3);
    expect(ordered[0]!.pages).toEqual([7]);
  });

  it("position matches the index", () => {
    const [, ordered] = finalize("[Exhibit 3, Page 7] then [Exhibit 5, Page 1].", [docRow(5, [1]), docRow(3, [7])]);
    ordered.forEach((row, idx) => expect(row.position).toBe(idx));
  });

  it("a no-pages bracket matches any row for the exhibit", () => {
    const [rewritten, ordered] = finalize("See [Exhibit 5] for context.", [docRow(5, [7])]);
    expect(rewritten).toBe("See [1] for context.");
    expect(ordered[0]!.document_id).toBe(5);
  });

  it("a no-pages bracket matches a row with empty pages", () => {
    const [rewritten, ordered] = finalize("See [Exhibit 5].", [docRow(5, [])]);
    expect(rewritten).toBe("See [1].");
    expect(ordered[0]!.pages).toEqual([]);
  });

  it("a no-pages bracket is auto-registered when the exhibit is absent", () => {
    const [rewritten, ordered] = finalize("Fake [Exhibit 99].", [docRow(5, [7])]);
    expect(rewritten).toBe("Fake [1].");
    expect(ordered.length).toBe(2);
    expect(ordered[0]!.document_id).toBe(99);
    expect(ordered[0]!.pages).toEqual([]);
    expect(ordered[1]!.document_id).toBe(5);
  });

  it("auto-register is dropped when the exhibit is not in the case", () => {
    const [rewritten, ordered] = finalize("Per [Exhibit 999, Page 2].", [docRow(5, [7])], new Set([5, 12]));
    expect(rewritten).toContain("[Exhibit 999");
    expect(ordered.every((s) => s.document_id !== 999)).toBe(true);
  });

  it("auto-register is allowed when the exhibit is in the case", () => {
    const [rewritten, ordered] = finalize("Per [Exhibit 12, Page 3].", [docRow(5, [7])], new Set([5, 12]));
    expect(rewritten).toBe("Per [1].");
    expect(ordered[0]!.document_id).toBe(12);
    expect(ordered[0]!.pages).toEqual([3]);
  });

  it("auto-register is lenient when known documents is none", () => {
    const [rewritten, ordered] = finalize("Per [Exhibit 999, Page 2].", [docRow(5, [7])]);
    expect(rewritten).toBe("Per [1].");
    expect(ordered[0]!.document_id).toBe(999);
  });

  it("a bare numeric bracket maps to an exhibit", () => {
    const [rewritten, ordered] = finalize("Currency risk [12]; fees [13].", [docRow(12, [5])]);
    expect(rewritten).toBe("Currency risk [1]; fees [13].");
    expect(ordered.length).toBe(1);
    expect(ordered[0]!.document_id).toBe(12);
  });

  it("a bare numeric bracket is not auto-registered without sources", () => {
    const [rewritten, ordered] = finalize("Issues: [14].", []);
    expect(rewritten).toBe("Issues: [14].");
    expect(ordered).toEqual([]);
  });
});

describe("renderSourcesMarkdown (Exhibit)", () => {
  it("empty sources return an empty string", () => {
    expect(renderSources([])).toBe("");
  });

  it("a document source with a single page", () => {
    const out = renderSources([{ document_id: 35, pages: [3], url: null, title: "By-Laws", position: 0 }]);
    expect(out.startsWith("## Sources")).toBe(true);
    expect(out).toContain("- [1] Exhibit 35: By-Laws (Page 3)");
  });

  it("a document source with multiple pages", () => {
    const out = renderSources([{ document_id: 12, pages: [4, 5], url: null, title: null, position: 0 }]);
    expect(out).toContain("- [1] Exhibit 12 (Pages 4, 5)");
  });

  it("a document source without pages", () => {
    const out = renderSources([{ document_id: 7, pages: [], url: null, title: null, position: 0 }]);
    expect(out).toContain("- [1] Exhibit 7");
    expect(out).not.toContain("Page");
  });

  it("a web source with a title renders as a link", () => {
    const out = renderSources([
      { document_id: null, pages: [], url: "https://example.com/", title: "Example", position: 0 },
    ]);
    expect(out).toContain("- [1] [Example](https://example.com/)");
  });

  it("a web source without a title", () => {
    const out = renderSources([
      { document_id: null, pages: [], url: "https://example.com/", title: null, position: 0 },
    ]);
    expect(out).toContain("- [1] https://example.com/");
  });

  it("escapes brackets in a web source title", () => {
    const out = renderSources([
      { document_id: null, pages: [], url: "https://example.com/", title: "Foo [2024]", position: 0 },
    ]);
    expect(out).toContain(String.raw`[Foo \[2024\]](https://example.com/)`);
  });

  it("escapes parens in a web source url", () => {
    const out = renderSources([
      { document_id: null, pages: [], url: "https://en.wikipedia.org/wiki/Foo_(bar)", title: "Wiki", position: 0 },
    ]);
    expect(out).toContain(String.raw`[Wiki](https://en.wikipedia.org/wiki/Foo_\(bar\))`);
  });
});

const doc = (id: number, pages: number[] = [], title: string | null = null) => docRow(id, pages, 0, title);
const url = (u: string, title: string | null = null) => urlRow(u, title);

describe("default Document label", () => {
  it("Document is the default word", () => {
    expect(DEFAULT_FORMAT.label).toBe("Document");
    const c = new SourceCollector();
    c.extractDocumentSources("[Document 3, Page 2] and [Exhibit 9, Page 1] and [Document 4]");
    expect(c.getAll().map((s) => [s.document_id, s.pages])).toEqual([
      [3, [2]],
      [4, []],
    ]);
  });

  it("labels with regex characters are matched literally", () => {
    const c = new SourceCollector(null, new CitationFormat("Doc."));
    c.extractDocumentSources("[Doc. 1, Page 2] [DocX 5, Page 1]");
    expect(c.getAll().map((s) => s.document_id)).toEqual([1]);
  });

  it.each([
    ['See (Document 3 - "Lease") here.', "See [1] here."],
    ['See [Document 3 - "Lease"] here.', "See [1] here."],
    ["See (Document 3) here.", "See [1] here."],
    ["See [3] here.", "See [1] here."],
  ])("title, parens and bare number forms: %s", (text, expected) => {
    const [rewritten, , citations] = finalizeWith(text, [doc(3, [1])]);
    expect(rewritten).toBe(expected);
    expect(citations).toEqual([{ source_position: 0, page: null, pages: [] }]);
  });

  it("a bare number never auto-registers", () => {
    const [rewritten, ordered] = finalizeWith("Footnote [7].", [doc(3, [1])]);
    expect(rewritten).toBe("Footnote [7].");
    expect(ordered.length).toBe(1);
  });

  it("an unknown document is left as text when strict", () => {
    const [rewritten, ordered] = finalizeWith("[Document 8, Page 1]", [], new Set());
    expect(rewritten).toBe("[Document 8, Page 1]");
    expect(ordered).toEqual([]);
  });

  it("an unmatched url stays verbose", () => {
    const [rewritten, , citations] = finalizeWith("[URL: https://x.example/a]", []);
    expect(rewritten).toBe("[URL: https://x.example/a]");
    expect(citations).toEqual([]);
  });

  it("a bare url keeps its trailing punctuation", () => {
    const [rewritten] = finalizeWith("Read https://example.com/a.", [url("https://example.com/a")]);
    expect(rewritten).toBe("Read [1].");
  });

  it("a page-less row takes the cited page", () => {
    const [, ordered, citations] = finalizeWith("[Document 3, Page 5]", [doc(3)]);
    expect(ordered[0]!.pages).toEqual([5]);
    expect(citations[0]!.page).toBe(5);
  });

  it("empty text still orders sources", () => {
    const [rewritten, ordered, citations] = finalizeWith("", [doc(1), url("https://a.example")]);
    expect(rewritten).toBe("");
    expect(ordered.map((s) => s.position)).toEqual([0, 1]);
    expect(citations).toEqual([]);
  });
});

describe("collector (Document label)", () => {
  it("web sources dedupe by canonical url and ignore blanks", () => {
    const c = new SourceCollector();
    c.addWebSource("");
    c.addWebSource("https://Example.com/foo/?utm_source=x", "Foo");
    c.addWebSource("https://example.com/foo");
    c.addWebSource("http://example.com/foo");
    expect(c.getWebSources()).toEqual([
      { url: "https://example.com/foo", title: "Foo" },
      { url: "http://example.com/foo", title: null },
    ]);
  });

  it("explicit sources accept both page keys and scalars", () => {
    const c = new SourceCollector();
    c.addExplicitSources([
      { document_id: 1, pages: [3] },
      { document_id: 2, page_numbers: 4 },
      { document_id: 5 },
      { document_id: null, url: null },
      "junk",
    ]);
    expect(c.getDocumentSources()).toEqual([
      { document_id: 1, page_numbers: [3] },
      { document_id: 2, page_numbers: [4] },
      { document_id: 5, page_numbers: [] },
    ]);
  });

  it("the model names a document id after the label", async () => {
    const c = new SourceCollector(null, new CitationFormat("Exhibit"));
    const tool = createSourcesTool(c);
    await tool.invoke({ sources: [{ exhibit_id: 7, page_numbers: [2] }, { document_id: 8 }] });
    expect(tool.description).toContain("exhibit_id");
    expect(tool.description).not.toContain("document_id");
    expect(c.getAll().map((row) => row.document_id)).toEqual([7, 8]);
  });
});

describe("registerInlineUrls", () => {
  it("adds new urls once and skips known ones", () => {
    const sources = [url("https://known.example/a")];
    const out = registerInlineUrls(
      sources,
      "See https://known.example/a, [URL: https://new.example/b] and https://new.example/b.",
    );
    expect(out.map((s) => s.url)).toEqual(["https://known.example/a", "https://new.example/b"]);
    expect(out[1]!.position).toBe(1);
    expect(sources).toEqual([url("https://known.example/a")]);
  });

  it("empty content returns a copy", () => {
    const sources = [url("https://a.example")];
    const out = registerInlineUrls(sources, "");
    expect(out).toEqual(sources);
    expect(out).not.toBe(sources);
  });
});

describe("rendering", () => {
  it("the tail lists one line per chip", () => {
    const ordered = [doc(3, [4, 5], "Lease"), doc(7), url("https://e.example/a(1)", "A [x]"), url("https://b.example")];
    const citations = [
      { source_position: 0, page: 4, pages: [4, 5] },
      { source_position: 0, page: 9, pages: [] },
      { source_position: 1, page: null, pages: [] },
      { source_position: 2, page: null, pages: [] },
      { source_position: 3, page: null, pages: [] },
      { source_position: 9, page: null, pages: [] },
    ];
    expect(renderInlineCitationsTail(citations, ordered, { fmt: new CitationFormat("Exhibit") })).toBe(
      [
        "## Sources",
        "",
        "- [1] Lease (Pages 4, 5)",
        "- [2] Lease (Page 9)",
        "- [3] Exhibit 7",
        "- [4] [A \\[x\\]](https://e.example/a\\(1\\))",
        "- [5] https://b.example",
      ].join("\n"),
    );
    expect(renderInlineCitationsTail([], ordered)).toBe("");
  });

  it("the tail falls back to the row pages", () => {
    const tail = renderInlineCitationsTail([{ source_position: 0 } as never], [doc(2, [8])]);
    expect(tail.endsWith("- [1] Document 2 (Page 8)")).toBe(true);
  });

  it("sources markdown", () => {
    const rows = [
      doc(1, [2], "Deed"),
      { document_id: null, url: null } as SourceRow,
      url("https://a.example", "A"),
      url("https://b.example"),
    ];
    expect(renderWith(rows)).toBe(
      [
        "## Sources",
        "",
        "- [1] Document 1: Deed (Page 2)",
        "- [2] [A](https://a.example)",
        "- [3] https://b.example",
      ].join("\n"),
    );
    expect(renderWith([])).toBe("");
  });
});

describe("long numbers", () => {
  const LONG = "1".repeat(5000);

  it("a number too long for an id names no document", () => {
    const collector = exhibits();
    collector.extractDocumentSources(`[Exhibit ${LONG}] [Exhibit ${LONG}, Page 1] [Exhibit 7, Pages 2, ${LONG}]`);
    expect(collector.getAll().map((row) => [row.document_id, row.pages])).toEqual([[7, [2]]]);
  });

  it("an explicit source with such a number is dropped", () => {
    const collector = exhibits();
    collector.addExplicitSources([{ exhibit_id: LONG }, { exhibit_id: "²" }]);
    expect(collector.getAll()).toEqual([]);
  });

  it("an answer keeps such a marker as written", () => {
    for (const marker of [`[Exhibit ${LONG}]`, `(Exhibit ${LONG}, Page 2)`, `[${LONG}]`]) {
      expect(finalize(marker, [])).toEqual([marker, [], []]);
    }
  });
});
