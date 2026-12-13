// Reading attached files: PDF, Word, Excel, CSV and text to text; scanned PDFs to page images.
// Needs the optional peers `unpdf` + `@napi-rs/canvas` (PDF) and `fflate` (docx, xlsx). Reading
// runs in a worker thread with a deadline and a heap cap unless `limits.isolate` is off.

import { log } from "../log.js";
import { pyStrip } from "../py.js";
import { matches, sniff } from "./detect.js";
import { FileError, FileTooLarge, ImageOnlyPdf, UnsupportedFile } from "./errors.js";
import { type Workbook, readCellsHere } from "./cells.js";
import { decodePages, decodeSheets, decodeWorkbook, run } from "./isolate.js";
import { type Limits, limitsOf } from "./limits.js";
import { FILE_TEXT_KINDS, type Parsed, parseHere } from "./parse.js";
import { renderPdf } from "./pdf.js";
import { readSheetsHere, type Sheet } from "./sheets.js";
import { capText } from "./text.js";

export { type Cell, type CellSheet, type Workbook } from "./cells.js";
export { detectKind, matches, sniff } from "./detect.js";
export {
  EmptyFile,
  FileError,
  FileTooLarge,
  ImageOnlyPdf,
  LockedFile,
  MissingDependency,
  UnsupportedFile,
} from "./errors.js";
export {
  type FolderChanges,
  type FolderFile,
  type FolderScan,
  folderChanges,
  type ScanOptions,
  scanFolder,
} from "./folder.js";
export { MAX_CHILDREN, useWorkerSource } from "./isolate.js";
export { DEFAULT_LIMITS, type Limits, limitsOf } from "./limits.js";
export { FILE_TEXT_KINDS, type Parsed } from "./parse.js";
export {
  buildSheet,
  type CellValue,
  type ColumnFormula,
  columnFormulas,
  detectHeader,
  formatCell,
  pyFixed,
  renderSheet,
  type Sheet,
  sniffDelimiter,
  splitCsv,
  Duration,
  TimeOfDay,
} from "./sheets.js";
export { decode } from "./text.js";
export type { DefinedName } from "./xlsx.js";

/**
 * `{kind, parsed_text, truncated}`, plus `pages` and `failed_pages` for a PDF. Runs in a worker
 * unless `limits.isolate` is off.
 */
export async function parseFile(data: Uint8Array, kind: string, limits: Partial<Limits> = {}): Promise<Parsed> {
  const full = limitsOf(limits);
  if (!FILE_TEXT_KINDS.includes(kind)) throw new UnsupportedFile(`not a text kind: '${kind}'`);
  if (data.length > full.maxBytes) throw new FileTooLarge(`${kind} file is too large`);
  if (!full.isolate) return parseHere(data, kind, full);
  const found = (await run("parse", data, full, { kind })) as Parsed | null;
  if (!found || typeof found !== "object" || typeof found.parsed_text !== "string") {
    throw new FileError(`unreadable ${kind}`);
  }
  return found;
}

/** The sheets of an `xlsx` or `csv` file, in a worker unless `limits.isolate` is off. */
export async function readSheets(data: Uint8Array, kind: string, limits: Partial<Limits> = {}): Promise<Sheet[]> {
  const full = limitsOf(limits);
  if (kind !== "xlsx" && kind !== "csv") throw new FileError(`not a spreadsheet kind: '${kind}'`);
  if (!full.isolate) return readSheetsHere(data, kind, full);
  if (data.length > full.maxBytes) throw new FileTooLarge(`${kind} file is too large`);
  return decodeSheets(await run("sheets", data, full, { kind }));
}

/** An xlsx workbook cell by cell, in a worker unless `limits.isolate` is off. */
export async function readCells(
  data: Uint8Array,
  limits: Partial<Limits> = {},
  options: { serials?: boolean } = {},
): Promise<Workbook> {
  const full = limitsOf(limits);
  const serials = options.serials ?? false;
  if (!full.isolate) return readCellsHere(data, full, serials);
  if (data.length > full.maxBytes) throw new FileTooLarge("xlsx file is too large");
  return decodeWorkbook(await run("cells", data, full, { serials }));
}

/**
 * PNGs of a PDF's pages from `firstPage` (1, the first) and its page count, within
 * `limits.renderBytes`. `maxPages` and `dpi` default to `limits.renderPages` and `limits.dpi`.
 */
export async function renderPdfPages(
  data: Uint8Array,
  maxPages?: number | null,
  dpi?: number | null,
  limits: Partial<Limits> = {},
  firstPage = 1,
): Promise<[Uint8Array[], number]> {
  const full = limitsOf(limits);
  if (data.length > full.maxBytes) throw new FileTooLarge("pdf file is too large");
  const args = {
    maxPages: maxPages ?? full.renderPages,
    dpi: dpi ?? full.dpi,
    maxBytes: full.renderBytes,
    firstPage,
  };
  if (!full.isolate) return renderPdf(data, args.maxPages, args.dpi, args.maxBytes, full.seconds, firstPage);
  return decodePages(await run("render", data, full, args));
}

type Att = Record<string, unknown>;
type Payload = Record<string, unknown>;
export type Fetch = (att: Att) => Promise<Uint8Array | null | undefined>;
export type ParsedText = (att: Att) => Promise<string | null | undefined>;

function base64(data: Uint8Array): string {
  return Buffer.from(data.buffer, data.byteOffset, data.byteLength).toString("base64");
}

/**
 * A `load(attachment, vision)` for `Attachments` from `fetch(attachment) -> bytes`.
 * `parsed(attachment)` returns text the host already has (null to parse the bytes).
 */
export function fileLoader(
  fetch: Fetch,
  options: { parsed?: ParsedText; limits?: Partial<Limits> } = {},
): (att: Att, vision: boolean) => Promise<Payload | null> {
  const limits = limitsOf(options.limits);
  const parsed = options.parsed;

  const scanned = async (att: Att, vision: boolean, data: Uint8Array | null | undefined): Promise<Payload> => {
    if (!vision) return { kind: "pdf_scanned", unavailable: true };
    try {
      if (data === null || data === undefined) data = await fetch(att);
    } catch (err) {
      log.error(`attachment ${String(att.id)} could not be fetched`, err);
      return { kind: "pdf_scanned", unavailable: true, retry: true };
    }
    if (!data || !data.length) return { kind: "pdf_scanned", unavailable: true };
    let pages: Uint8Array[];
    let total: number;
    try {
      [pages, total] = await renderPdfPages(data, null, null, limits);
    } catch (err) {
      if (err instanceof FileError) {
        log.info(`scanned pdf ${String(att.id)} could not be rendered: ${err.message}`);
        return { kind: "pdf_scanned", unavailable: true };
      }
      log.error(`scanned pdf ${String(att.id)} could not be rendered`, err);
      return { kind: "pdf_scanned", unavailable: true, retry: true };
    }
    if (!pages.length) return { kind: "pdf_scanned", unavailable: true };
    return {
      kind: "pdf_scanned",
      images: pages.map((png) => ({ b64: base64(png), media_type: "image/png" })),
      total_pages: total,
    };
  };

  return async (att, vision) => {
    const kind = String(att.kind ?? "").toLowerCase();
    if (FILE_TEXT_KINDS.includes(kind)) {
      let text: string | null | undefined;
      let data: Uint8Array | null | undefined = null;
      try {
        text = parsed ? await parsed(att) : null;
        if (text === null || text === undefined) data = await fetch(att);
      } catch (err) {
        log.error(`attachment ${String(att.id)} could not be fetched`, err);
        return { kind, parsed_text: "", retry: true };
      }
      if (text === null || text === undefined) {
        if (!data || !data.length) return { kind, parsed_text: "" };
        try {
          text = (await parseFile(data, kind, limits)).parsed_text;
        } catch (err) {
          if (err instanceof ImageOnlyPdf) return scanned(att, vision, data);
          if (err instanceof FileError) {
            log.info(`attachment ${String(att.id)} could not be parsed: ${err.message}`);
            return { kind, parsed_text: "" };
          }
          throw err;
        }
      }
      if (kind === "pdf" && !pyStrip(text)) return scanned(att, vision, data);
      return { kind, parsed_text: capText(text, limits)[0] };
    }
    if (kind === "image") {
      if (!vision) return { kind: "image", unavailable: true };
      let data: Uint8Array | null | undefined;
      try {
        data = await fetch(att);
      } catch (err) {
        log.error(`attachment ${String(att.id)} could not be fetched`, err);
        return { kind: "image", unavailable: true, retry: true };
      }
      if (!data || !data.length || !matches(data, "image") || data.length > limits.maxBytes) {
        return { kind: "image", unavailable: true };
      }
      return { kind: "image", b64: base64(data), media_type: sniff(data) };
    }
    return null;
  };
}
