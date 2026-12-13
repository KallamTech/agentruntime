import { log } from "./log.js";
import { canonicalize, stripTrailingPunct } from "./url-canonical.js";

function escapeRegExp(text: string): string {
  return text.replace(/[.*+?^${}()|[\]\\/-]/g, "\\$&").replace(/\s/g, (c) => `\\${c}`);
}

/**
 * How tool output and answers name a document: `[<label> N, Page M]`. `label` is the host's
 * word for a document ("Exhibit", "Document", …); source rows use `document_id` / `pages`.
 */
export class CitationFormat {
  readonly label: string;
  /** What the model calls a document's id (`exhibit_id` for "Exhibit"). */
  readonly idKey: string;
  readonly withPages: RegExp;
  readonly bare: RegExp;
  readonly header: RegExp;
  /** A header whose body is not an "(already retrieved …)" pointer; group 1 is the header. */
  readonly headerWithContent: RegExp;
  /** Every citation form an answer may use, one capture group per form (see the Python docs). */
  readonly inline: RegExp;

  constructor(label = "Document") {
    this.label = label;
    this.idKey = `${label.toLowerCase().replace(/ /g, "_")}_id`;
    const w = escapeRegExp(label);
    this.withPages = new RegExp(String.raw`\[${w}\s+(\d+),?\s*Pages?\s+([\d,\s]+?)\]`, "g");
    this.bare = new RegExp(String.raw`\[${w}\s+(\d+)\s*\](?!\s*,?\s*Pages?)`, "g");
    this.header = new RegExp(String.raw`^\[${w} \d[^\]\n]*\]`, "gm");
    this.headerWithContent = new RegExp(String.raw`^(\[${w} \d[^\]\n]*\])(?!\n\(already )`, "gm");
    this.inline = new RegExp(
      String.raw`\[${w}\s+(\d+),?\s*Pages?\s+([\d,\s]+?)\]` +
        "|" +
        String.raw`\(${w}\s+(\d+),?\s*Pages?\s+([\d,\s]+?)\)` +
        "|" +
        String.raw`\[${w}\s+(\d+)\s*\]` +
        "|" +
        String.raw`\(${w}\s+(\d+)\s*\)` +
        "|" +
        String.raw`\[${w}\s+(\d+)\s*-\s*"[^"]*"\s*\]` +
        "|" +
        String.raw`\(${w}\s+(\d+)\s*-\s*"[^"]*"\s*\)` +
        "|" +
        String.raw`\[URL:\s*(https?:\/\/[^\s\)\]"']+)\s*\]` +
        "|" +
        String.raw`(?<!\]\()(https?:\/\/[^\s\)\]"']+)` +
        "|" +
        String.raw`\[(\d+)\]`,
      "g",
    );
  }

  name(documentId: number): string {
    return `${this.label} ${documentId}`;
  }

  /** `header.findall(text)`: every header, in order. */
  headers(text: string): string[] {
    return [...text.matchAll(this.header)].map((m) => m[0]);
  }

  /** `header_with_content.findall(text)`. */
  headersWithContent(text: string): string[] {
    return [...text.matchAll(this.headerWithContent)].map((m) => m[1]!);
  }
}

export const DEFAULT_FORMAT = new CitationFormat();

/** A source row: exactly one of `document_id` and `url` is set. */
export interface SourceRow {
  document_id: number | null;
  pages: number[];
  url: string | null;
  title: string | null;
  snippet: string | null;
  position: number;
}

function asInt(value: unknown): number | null {
  if (typeof value === "boolean") return null;
  if (typeof value === "number" && Number.isInteger(value)) return value;
  if (typeof value === "string" && /^\d+$/.test(value.trim())) return parseInt(value.trim(), 10);
  return null;
}

/** Tracks document and web sources across tool invocations. */
export class SourceCollector {
  readonly fmt: CitationFormat;
  private documentSources: { document_id: number; page_numbers: number[] }[] = [];
  private webSources: { url: string; title: string | null }[] = [];
  private docIndexByKey = new Map<string, number>();
  private seenWebUrls = new Set<string>();
  private readonly knownDocuments: Set<number> | null;

  constructor(knownDocuments: Set<number> | null = null, fmt: CitationFormat = DEFAULT_FORMAT) {
    this.fmt = fmt;
    this.knownDocuments = knownDocuments;
  }

  private acceptsDocument(documentId: number): boolean {
    return this.knownDocuments === null || this.knownDocuments.has(documentId);
  }

  addDocumentSource(documentId: number, pageNumbers: number[] = []): void {
    if (!this.acceptsDocument(documentId)) return;
    this.appendDocumentSource(documentId, pageNumbers);
  }

  private appendDocumentSource(documentId: number, pageNumbers: number[] = []): void {
    const sorted = [...new Set(pageNumbers.filter((p) => Number.isInteger(p)))].sort((a, b) => a - b);
    const key = `${documentId}:${sorted.join(",")}`;
    if (this.docIndexByKey.has(key)) return;
    this.docIndexByKey.set(key, this.documentSources.length);
    this.documentSources.push({ document_id: documentId, page_numbers: sorted });
  }

  addWebSource(url: string, title: string | null = null): void {
    if (!url) return;
    const key = canonicalize(url) || url;
    if (this.seenWebUrls.has(key)) return;
    this.seenWebUrls.add(key);
    this.webSources.push({ url: key, title });
  }

  /** `[Document X, Page Y]`, `[Document X, Pages Y, Z]` and bare `[Document X]` markers. */
  extractDocumentSources(toolOutput: string): void {
    for (const match of toolOutput.matchAll(this.fmt.withPages)) {
      const documentId = parseInt(match[1]!, 10);
      const pages = match[2]!
        .split(",")
        .map((p) => p.trim())
        .filter((p) => /^\d+$/.test(p))
        .map((p) => parseInt(p, 10));
      if (pages.length) this.addDocumentSource(documentId, pages);
    }
    for (const match of toolOutput.matchAll(this.fmt.bare)) {
      this.addDocumentSource(parseInt(match[1]!, 10), []);
    }
  }

  extractWebSources(toolOutput: string): void {
    for (const match of toolOutput.matchAll(/https?:\/\/[^\s)\]"']+/g)) this.addWebSource(match[0]);
  }

  /** Sources from the explicit citation tool or a saved row; `trusted` skips the known-documents check. */
  addExplicitSources(sources: unknown[], options: { trusted?: boolean } = {}): void {
    for (const source of sources) {
      if (!source || typeof source !== "object" || Array.isArray(source)) continue;
      const s = source as Record<string, unknown>;
      const documentId = asInt("document_id" in s ? s.document_id : s[this.fmt.idKey]);
      const url = s.url;
      if (documentId !== null) {
        let rawPages: unknown = s.page_numbers;
        if (rawPages === null || rawPages === undefined) rawPages = s.pages;
        let pages: unknown[];
        if (rawPages === null || rawPages === undefined) pages = [];
        else if (!Array.isArray(rawPages)) pages = [rawPages];
        else pages = rawPages;
        const normalized = pages.map(asInt).filter((p): p is number => p !== null);
        if (options.trusted) this.appendDocumentSource(documentId, normalized);
        else this.addDocumentSource(documentId, normalized);
      } else if (url) {
        this.addWebSource(String(url), (s.title as string | null | undefined) ?? null);
      }
    }
  }

  /** Every source, documents first, in the order each was added (`position` counts from 0). */
  getAll(): SourceRow[] {
    const rows: SourceRow[] = [];
    for (const doc of this.documentSources) {
      rows.push({
        document_id: doc.document_id,
        pages: doc.page_numbers ?? [],
        url: null,
        title: null,
        snippet: null,
        position: rows.length,
      });
    }
    for (const web of this.webSources) {
      rows.push({ document_id: null, pages: [], url: web.url, title: web.title, snippet: null, position: rows.length });
    }
    return rows;
  }

  getDocumentSources(): { document_id: number; page_numbers: number[] }[] {
    return [...this.documentSources];
  }

  getWebSources(): { url: string; title: string | null }[] {
    return [...this.webSources];
  }
}

export interface InlineCitation {
  source_position: number;
  page: number | null;
  pages: number[];
}

function findDocRow(sources: SourceRow[], documentId: number, bracketPages: Set<number>): number | null {
  for (let idx = 0; idx < sources.length; idx++) {
    const row = sources[idx]!;
    if (row.document_id !== documentId) continue;
    const rowPages = new Set(row.pages ?? []);
    if (!bracketPages.size) return idx;
    if (!rowPages.size) {
      row.pages = [...bracketPages].sort((a, b) => a - b);
      return idx;
    }
    for (const p of bracketPages) if (rowPages.has(p)) return idx;
  }
  return null;
}

function findUrlRow(sources: SourceRow[], url: string): number | null {
  const wanted = canonicalize(url) || stripTrailingPunct(url);
  for (let idx = 0; idx < sources.length; idx++) {
    const rowUrl = sources[idx]!.url ?? "";
    if ((canonicalize(rowUrl) || stripTrailingPunct(rowUrl)) === wanted) return idx;
  }
  return null;
}

function reposition(citedOrder: number[], count: number, sources: SourceRow[]): SourceRow[] {
  const cited = new Set(citedOrder);
  const order = [...citedOrder, ...[...Array(count).keys()].filter((i) => !cited.has(i))];
  return order.map((sourceIndex, position) => ({ ...sources[sourceIndex]!, position }));
}

/**
 * Rewrite citation markers in `text` to numbered `[N]` chips. Returns the rewritten text, the
 * rows cited-first, and one `{source_position, page, pages}` per chip.
 */
export function finalizeInlineCitations(
  text: string,
  sources: SourceRow[],
  knownDocuments: Set<number> | null = null,
  options: { fmt?: CitationFormat } = {},
): [string, SourceRow[], InlineCitation[]] {
  const fmt = options.fmt ?? DEFAULT_FORMAT;
  if (!text) return [text || "", reposition([], sources.length, sources), []];
  const citedRows: number[] = [];
  const chipByKey = new Map<string, number>();
  const inline: InlineCitation[] = [];
  const parts: string[] = [];
  let cursor = 0;
  for (const match of text.matchAll(fmt.inline)) {
    parts.push(text.slice(cursor, match.index));
    cursor = match.index! + match[0].length;
    let trailing = "";
    let bracketPages = new Set<number>();
    let documentId: number | null = null;
    let allowAutoRegister = false;
    let rowIdx: number | null;
    const g = (i: number) => match[i];
    if (g(1) !== undefined || g(3) !== undefined) {
      documentId = parseInt((g(1) ?? g(3))!, 10);
      const raw = g(2) ?? g(4) ?? "";
      bracketPages = new Set(
        raw
          .split(",")
          .map((p) => p.trim())
          .filter((p) => /^\d+$/.test(p))
          .map((p) => parseInt(p, 10)),
      );
      rowIdx = findDocRow(sources, documentId, bracketPages);
      allowAutoRegister = true;
    } else if (g(5) !== undefined || g(6) !== undefined) {
      documentId = parseInt((g(5) ?? g(6))!, 10);
      rowIdx = findDocRow(sources, documentId, new Set());
      allowAutoRegister = true;
    } else if (g(7) !== undefined || g(8) !== undefined) {
      documentId = parseInt((g(7) ?? g(8))!, 10);
      rowIdx = findDocRow(sources, documentId, new Set());
      allowAutoRegister = true;
    } else if (g(9) !== undefined) {
      rowIdx = findUrlRow(sources, stripTrailingPunct(g(9)!));
    } else if (g(10) !== undefined) {
      const raw = g(10)!;
      const url = stripTrailingPunct(raw);
      trailing = raw.slice(url.length);
      rowIdx = findUrlRow(sources, url);
    } else if (g(11) !== undefined) {
      documentId = parseInt(g(11)!, 10);
      rowIdx = findDocRow(sources, documentId, new Set());
    } else {
      parts.push(match[0]);
      continue;
    }
    if (rowIdx === null && documentId !== null && allowAutoRegister) {
      if (knownDocuments !== null && !knownDocuments.has(documentId)) {
        parts.push(match[0]);
        continue;
      }
      log.info(`Auto-registering unmatched document citation: document_id=${documentId}`);
      rowIdx = sources.length;
      sources.push({
        document_id: documentId,
        pages: [...bracketPages].sort((a, b) => a - b),
        url: null,
        title: null,
        snippet: null,
        position: rowIdx,
      });
    }
    if (rowIdx === null) {
      parts.push(match[0]);
      continue;
    }
    const pageKey = [...bracketPages].sort((a, b) => a - b);
    const citeKey = `${rowIdx}:${pageKey.join(",")}`;
    let chip = chipByKey.get(citeKey);
    if (chip === undefined) {
      if (!citedRows.includes(rowIdx)) citedRows.push(rowIdx);
      chip = inline.length + 1;
      chipByKey.set(citeKey, chip);
      inline.push({ source_position: citedRows.indexOf(rowIdx), page: pageKey[0] ?? null, pages: pageKey });
    }
    parts.push(`[${chip}]${trailing}`);
  }
  parts.push(text.slice(cursor));
  return [parts.join(""), reposition(citedRows, sources.length, sources), inline];
}

/** Source rows for every URL `content` mentions inline that `sources` lacks. */
export function registerInlineUrls(sources: SourceRow[], content: string): SourceRow[] {
  if (!content) return [...sources];
  const existing = new Set(sources.filter((s) => s.url).map((s) => canonicalize(s.url!) || stripTrailingPunct(s.url!)));
  const appended = [...sources];
  const seen = new Set<string>();
  for (const match of content.matchAll(/\[URL:\s*(https?:\/\/[^\s)\]"']+)\s*\]|(https?:\/\/[^\s)\]"']+)/g)) {
    const raw = match[1] ?? match[2];
    if (!raw) continue;
    const url = canonicalize(raw) || stripTrailingPunct(raw);
    if (!url || existing.has(url) || seen.has(url)) continue;
    seen.add(url);
    appended.push({ document_id: null, pages: [], url, title: null, snippet: null, position: appended.length });
  }
  return appended;
}

function escapeLinkText(text: string): string {
  return text.replace(/\\/g, "\\\\").replace(/\[/g, "\\[").replace(/\]/g, "\\]");
}

function escapeLinkUrl(url: string): string {
  return url.replace(/\\/g, "\\\\").replace(/\(/g, "\\(").replace(/\)/g, "\\)");
}

/** A draft's `## Sources` tail, one line per chip. */
export function renderInlineCitationsTail(
  inline: InlineCitation[],
  ordered: SourceRow[],
  options: { fmt?: CitationFormat } = {},
): string {
  const fmt = options.fmt ?? DEFAULT_FORMAT;
  if (!inline.length) return "";
  const lines = ["## Sources", ""];
  inline.forEach((entry, i) => {
    const chip = i + 1;
    const pos = entry.source_position;
    if (pos === null || pos === undefined || pos < 0 || pos >= ordered.length) return;
    const src = ordered[pos]!;
    let cited = entry.pages?.length ? entry.pages : [];
    if (!cited.length && entry.page !== null && entry.page !== undefined) cited = [entry.page];
    if (!cited.length) cited = [...(src.pages ?? [])];
    if (src.document_id !== null && src.document_id !== undefined) {
      let label = src.title ? src.title : fmt.name(src.document_id);
      if (cited.length) label = `${label} (Page${cited.length > 1 ? "s" : ""} ${cited.join(", ")})`;
      lines.push(`- [${chip}] ${label}`);
    } else if (src.url) {
      lines.push(
        src.title ? `- [${chip}] [${escapeLinkText(src.title)}](${escapeLinkUrl(src.url)})` : `- [${chip}] ${src.url}`,
      );
    }
  });
  return lines.join("\n");
}

/** A bullet list of sources for the tail of a draft. */
export function renderSourcesMarkdown(sources: SourceRow[], options: { fmt?: CitationFormat } = {}): string {
  const fmt = options.fmt ?? DEFAULT_FORMAT;
  if (!sources.length) return "";
  const lines = ["## Sources", ""];
  let idx = 0;
  for (const src of sources) {
    const pages = src.pages ?? [];
    if (src.document_id !== null && src.document_id !== undefined) {
      let label = fmt.name(src.document_id);
      if (src.title) label = `${label}: ${src.title}`;
      if (pages.length) label = `${label} (Page${pages.length > 1 ? "s" : ""} ${pages.join(", ")})`;
      idx += 1;
      lines.push(`- [${idx}] ${label}`);
    } else if (src.url) {
      idx += 1;
      lines.push(
        src.title ? `- [${idx}] [${escapeLinkText(src.title)}](${escapeLinkUrl(src.url)})` : `- [${idx}] ${src.url}`,
      );
    }
  }
  return lines.join("\n");
}

/** Rows with neither a document id nor a URL can't be saved or cited. */
function dropGhostSources(sources: SourceRow[]): SourceRow[] {
  const kept = sources.filter((s) => (s.document_id !== null && s.document_id !== undefined) || s.url);
  if (kept.length !== sources.length) {
    log.warn(`finalize_answer: dropped ${sources.length - kept.length} source row(s) with no document or URL`);
  }
  return kept;
}

/** A document row with no pages goes when a row of the same document has pages. */
function suppressEmptyDocDuplicates(sources: SourceRow[]): SourceRow[] {
  const paged = new Set(
    sources
      .filter((s) => s.document_id !== null && s.document_id !== undefined && s.pages?.length)
      .map((s) => s.document_id),
  );
  return sources.filter(
    (s) => s.document_id === null || s.document_id === undefined || s.pages?.length || !paged.has(s.document_id),
  );
}

/** Where a host's citations come from: the label and the documents a citation may name. */
export interface CitationsLike {
  format: CitationFormat;
  knownDocuments(configurable: Record<string, unknown>): Set<number> | null;
}

/** The final answer with numbered `[N]` markers, its source rows and inline citations. */
export function finalizeAnswer(
  text: string,
  sources: SourceRow[],
  options: { citations: CitationsLike; configurable: Record<string, unknown> },
): [string, SourceRow[], InlineCitation[]] {
  let known: Set<number> | null;
  try {
    known = options.citations.knownDocuments(options.configurable);
  } catch (error) {
    log.error("finalize_answer: loading the known documents failed; allowing any", error);
    known = null;
  }
  let rows = suppressEmptyDocDuplicates(dropGhostSources([...(sources ?? [])]));
  if (known !== null)
    rows = rows.filter((s) => s.document_id === null || s.document_id === undefined || known.has(s.document_id));
  rows = registerInlineUrls(
    rows.map((s, i) => ({ ...s, position: i })),
    text || "",
  );
  return finalizeInlineCitations(text, rows, known, { fmt: options.citations.format });
}

export interface CachedDocumentsFields {
  load: (configurable: Record<string, unknown>) => Iterable<number> | null | undefined;
  ttl?: number;
  format?: CitationFormat;
  key?: (configurable: Record<string, unknown>) => string;
}

/** `Citations` whose known documents come from `load(configurable)`, cached for `ttl` seconds. */
export class CachedDocuments implements CitationsLike {
  readonly load: CachedDocumentsFields["load"];
  readonly ttl: number;
  readonly format: CitationFormat;
  readonly key: (configurable: Record<string, unknown>) => string;
  private readonly cache = new Map<string, [number, Set<number> | null]>();

  constructor(fields: CachedDocumentsFields) {
    this.load = fields.load;
    this.ttl = fields.ttl ?? 60;
    this.format = fields.format ?? DEFAULT_FORMAT;
    this.key = fields.key ?? ((configurable) => String(configurable.thread_id ?? ""));
  }

  knownDocuments(configurable: Record<string, unknown>): Set<number> | null {
    const key = this.key(configurable);
    const now = performance.now() / 1000;
    const entry = this.cache.get(key);
    if (entry && now - entry[0] < this.ttl) return entry[1];
    let loaded: Iterable<number> | null | undefined;
    try {
      loaded = this.load(configurable);
    } catch (error) {
      log.error("CachedDocuments: loading failed; allowing any document", error);
      return null;
    }
    const ids = loaded === null || loaded === undefined ? null : new Set([...loaded].map((i) => Math.trunc(Number(i))));
    this.cache.set(key, [now, ids]);
    return ids;
  }
}
