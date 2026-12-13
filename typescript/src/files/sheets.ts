// Spreadsheets (xlsx, csv) as sheets of header + rows, and as text for a model.

import { pyCollapse, pyIsSpace, pyLen, pySlice, pyStrip, rstripChars } from "../py.js";
import { Duration, TimeOfDay } from "./dates.js";
import { asFileError, EmptyFile, FileError, FileTooLarge } from "./errors.js";
import { type Limits, truncatedNote } from "./limits.js";
import { capText, decode } from "./text.js";
import { type CellValue, MAX_FORMAT_CHARS, type RawRow, readWorkbook } from "./xlsx.js";

export type { CellValue } from "./xlsx.js";
export { Duration, TimeOfDay } from "./dates.js";

export interface Sheet {
  name: string;
  index: number;
  header: string[];
  rows: CellValue[][];
  preamble: string[];
  display: string[][];
  columnFormulas: ColumnFormula[] | null;
  firstDataRow: number;
  /** The columns kept, as indexes into the rows read. */
  columns: number[];
}

export interface ColumnFormula {
  role: "empty" | "value" | "formula" | "mixed";
  formula_preview: string | null;
  depends_on_columns: string[];
}

export const SHEET_MARKER = "# Sheet: ";
const CELL_SEP = "\t";
export const EXCEL_ERRORS = new Set(["#DIV/0!", "#N/A", "#REF!", "#VALUE!", "#NAME?", "#NUM!", "#NULL!"]);
const DELIMITERS = [",", ";", "\t", "|"];
const PY_SPACE = "\\t\\n\\v\\f\\r\\x1c-\\x1f \\x85\\xa0\\u1680\\u2000-\\u200a\\u2028\\u2029\\u202f\\u205f\\u3000";
const NUMERIC_STR = new RegExp(`^[-+]?\\p{Nd}[\\p{Nd}.,:\\-${PY_SPACE}]*%?$`, "u");
const FMT_DECIMALS = /0\.(0+)/;
const HEADER_SCAN_ROWS = 15;
const SYNTH_COL = /^col_\p{Nd}+$/u;
const PUNCT_ONLY = /^[^\p{L}\p{N}]+$/u;
const COL_REF = /\$?([A-Z]{1,3})\$?\d+/g;
const SNIFF_CHARS = 8192;
const MAX_DECIMALS = 30;

/** `f"{x:.{decimals}f}"`: exact, ties to even, never exponential. */
export function pyFixed(x: number, decimals: number): string {
  if (Number.isNaN(x)) return "nan";
  if (!Number.isFinite(x)) return x > 0 ? "inf" : "-inf";
  const view = new DataView(new ArrayBuffer(8));
  view.setFloat64(0, x);
  const bits = view.getBigUint64(0);
  const negative = bits >> 63n === 1n;
  const biased = Number((bits >> 52n) & 0x7ffn);
  const fraction = bits & ((1n << 52n) - 1n);
  const mantissa = biased === 0 ? fraction : fraction | (1n << 52n);
  const exponent = (biased === 0 ? 1 : biased) - 1075;
  const scale = 10n ** BigInt(decimals);
  let digits: bigint;
  if (exponent >= 0) {
    digits = (mantissa << BigInt(exponent)) * scale;
  } else {
    const den = 1n << BigInt(-exponent);
    const num = mantissa * scale;
    digits = num / den;
    const twice = (num % den) * 2n;
    if (twice > den || (twice === den && digits % 2n === 1n)) digits += 1n;
  }
  let text = digits.toString();
  if (decimals > 0) {
    text = text.padStart(decimals + 1, "0");
    text = `${text.slice(0, -decimals)}.${text.slice(-decimals)}`;
  }
  return negative ? `-${text}` : text;
}

function trimNumber(text: string): string {
  return text.includes(".") ? text.replace(/0+$/, "").replace(/\.$/, "") : text;
}

function two(n: number): string {
  return String(n).padStart(2, "0");
}

function isoDate(d: Date): string {
  return `${String(d.getUTCFullYear()).padStart(4, "0")}-${two(d.getUTCMonth() + 1)}-${two(d.getUTCDate())}`;
}

/** A cell as text: whitespace collapsed, errors blank, dates ISO, numbers by their format. */
export function formatCell(value: CellValue | undefined, numberFormat?: string | null): string {
  if (value === null || value === undefined) return "";
  if (typeof value === "boolean") return value ? "true" : "false";
  if (typeof value === "string") {
    const cleaned = pyCollapse(value);
    return EXCEL_ERRORS.has(cleaned) ? "" : cleaned;
  }
  if (value instanceof Date) {
    const midnight =
      !value.getUTCHours() && !value.getUTCMinutes() && !value.getUTCSeconds() && !value.getUTCMilliseconds();
    return midnight ? isoDate(value) : `${isoDate(value)} ${two(value.getUTCHours())}:${two(value.getUTCMinutes())}`;
  }
  if (value instanceof TimeOfDay) return `${two(value.hours)}:${two(value.minutes)}:${two(value.seconds)}`;
  if (value instanceof Duration) {
    const seconds = Math.floor(Math.abs(value.ms) / 1000);
    const sign = value.ms < 0 ? "-" : "";
    return `${sign}${Math.floor(seconds / 3600)}:${two(Math.floor(seconds / 60) % 60)}:${two(seconds % 60)}`;
  }
  let fmt = numberFormat ?? "";
  if (pyLen(fmt) > MAX_FORMAT_CHARS) fmt = "";
  const match = FMT_DECIMALS.exec(fmt);
  const fmtDecimals = match ? Math.min(match[1]!.length, MAX_DECIMALS) : null;
  if (fmt.includes("%")) return `${trimNumber(pyFixed(value * 100, fmtDecimals ?? 2))} %`;
  if (Number.isInteger(value) && Math.abs(value) < 1e15) return String(value === 0 ? 0 : value);
  const decimals = fmtDecimals ?? (Math.abs(value) >= 1 ? 2 : 4);
  return trimNumber(pyFixed(value, decimals));
}

type Kind = "empty" | "number" | "text";

function cellKind(value: CellValue | undefined): Kind {
  if (value === null || value === undefined) return "empty";
  if (typeof value !== "string") return "number";
  const text = pyStrip(value);
  if (!text || EXCEL_ERRORS.has(text) || PUNCT_ONLY.test(text)) return "empty";
  return NUMERIC_STR.test(text) ? "number" : "text";
}

function textScore(row: CellValue[]): number {
  return row.filter((c) => cellKind(c) === "text").length;
}

function hasNumber(row: CellValue[]): boolean {
  return row.some((c) => cellKind(c) === "number");
}

function trimTrailingEmpty(row: CellValue[]): CellValue[] {
  const out = [...row];
  while (out.length && cellKind(out[out.length - 1]) === "empty") out.pop();
  return out;
}

function nameCell(value: CellValue | undefined): string {
  return cellKind(value) === "text" ? formatCell(value) : "";
}

function forwardFill(row: CellValue[], width: number): string[] {
  const out: string[] = [];
  let last = "";
  for (let i = 0; i < width; i++) {
    const cell = i < row.length ? nameCell(row[i]) : "";
    if (cell) last = cell;
    out.push(last);
  }
  return out;
}

function dedupeNames(names: string[]): string[] {
  const seen = new Map<string, number>();
  return names.map((name) => {
    const count = (seen.get(name) ?? 0) + 1;
    seen.set(name, count);
    return count === 1 ? name : `${name} (${count})`;
  });
}

/** `[header, preamble, firstDataRow]` for a sheet's rows. */
export function detectHeader(rows: CellValue[][]): [string[], string[], number] {
  const candidates = rows.slice(0, HEADER_SCAN_ROWS);
  const scores = candidates.map(textScore);
  const best = Math.max(0, ...scores);
  if (best === 0) {
    const width = rows.length ? trimTrailingEmpty(rows[0]!).length : 0;
    return [Array.from({ length: width }, (_, i) => `col_${i}`), [], 0];
  }
  const threshold = Math.max(1, 0.6 * best);
  const headerIdx = scores.findIndex((s) => s >= threshold);
  const headerScore = scores[headerIdx]!;

  let aboveIdx: number | null = null;
  if (headerIdx > 0) {
    const above = candidates[headerIdx - 1]!;
    const score = scores[headerIdx - 1]!;
    if (!hasNumber(above) && score >= 3 && score < headerScore && score >= 0.2 * headerScore) aboveIdx = headerIdx - 1;
  }
  let belowIdx: number | null = null;
  const numericRows = candidates.filter(hasNumber).length;
  if (headerIdx + 1 < candidates.length && numericRows >= 0.5 * candidates.length) {
    const below = candidates[headerIdx + 1]!;
    const score = scores[headerIdx + 1]!;
    if (!hasNumber(below) && score >= 2 && score < headerScore) belowIdx = headerIdx + 1;
  }

  const block = [aboveIdx, headerIdx, belowIdx].filter((i): i is number => i !== null).map((i) => candidates[i]!);
  const width = Math.max(...block.map((r) => trimTrailingEmpty(r).length));
  const main = candidates[headerIdx]!.slice(0, width).map(nameCell);
  while (main.length < width) main.push("");
  const aboveCells = aboveIdx !== null ? forwardFill(candidates[aboveIdx]!, width) : Array<string>(width).fill("");
  const belowCells = belowIdx !== null ? candidates[belowIdx]!.slice(0, width).map(nameCell) : [];
  while (belowCells.length < width) belowCells.push("");

  const names: string[] = [];
  for (let i = 0; i < width; i++) {
    const parts: string[] = [];
    for (const part of [aboveCells[i]!, main[i]!, belowCells[i]!]) {
      if (part && (!parts.length || parts[parts.length - 1] !== part)) parts.push(part);
    }
    names.push(parts.join(" / ") || `col_${i}`);
  }
  const preambleEnd = aboveIdx ?? headerIdx;
  const preamble = candidates.slice(0, preambleEnd).map((r) =>
    r
      .map((c) => formatCell(c))
      .filter((cell) => cell && !PUNCT_ONLY.test(cell))
      .join(" | "),
  );
  return [dedupeNames(names), preamble, (belowIdx ?? headerIdx) + 1];
}

function fitWidth<T>(row: T[], width: number, pad: T): T[] {
  return row.length < width ? [...row, ...Array<T>(width - row.length).fill(pad)] : row.slice(0, width);
}

function casefold(text: string): string {
  return text.toUpperCase().toLowerCase().replace(/ß/g, "ss");
}

function repeatsHeader(names: Set<string>[], cells: string[]): boolean {
  const filled: [number, string][] = [];
  cells.forEach((c, i) => {
    if (c) filled.push([i, c]);
  });
  if (filled.length < 3) return false;
  const hits = filled.filter(([i, c]) => names[i]!.has(casefold(c))).length;
  return hits >= 0.8 * filled.length;
}

function columnsToKeep(header: string[], display: string[][]): number[] {
  const keep = header
    .map((name, i) => [name, i] as const)
    .filter(([name, i]) => !(SYNTH_COL.test(name) && new Set(display.map((row) => row[i])).size <= 1))
    .map(([, i]) => i);
  return keep.length ? keep : header.map((_, i) => i);
}

/** Cells a read may still lay out, once rows are padded to their sheet's width. */
class Budget {
  constructor(private cells: number) {}

  take(n: number): void {
    this.cells -= n;
    if (this.cells < 0) throw new FileTooLarge("spreadsheet has too many cells");
  }
}

function shower(): (value: CellValue, fmt: string | null) => string {
  const seen = new Map<string, string>();
  return (value, fmt) => {
    if (typeof value === "string") {
      let out = seen.get(value);
      if (out === undefined) seen.set(value, (out = formatCell(value)));
      return out;
    }
    return formatCell(value, fmt);
  };
}

/** A sheet from its non-empty rows (and their number formats), or null when there are none. */
export function buildSheet(
  name: string,
  index: number,
  rows: CellValue[][],
  formats?: (string | null)[][] | null,
): Sheet | null {
  return build(name, index, rows, formats ?? null, null, new Budget(Number.MAX_SAFE_INTEGER))[0];
}

function build(
  name: string,
  index: number,
  rows: CellValue[][],
  formats: (string | null)[][] | null,
  maxRows: number | null,
  budget: Budget,
): [Sheet | null, boolean] {
  if (!rows.length) return [null, false];
  const [names, preamble, firstData] = detectHeader(rows);
  let header = names;
  const width = header.length;
  const folded = header.map((h) => new Set(casefold(h).split(" / ")));
  const show = shower();
  let dataRows: CellValue[][] = [];
  let display: string[][] = [];
  let more = false;
  for (let i = firstData; i < rows.length; i++) {
    let raw = fitWidth<CellValue>([...rows[i]!], width, null);
    const fmts = formats ? fitWidth<string | null>([...formats[i]!], width, null) : Array<null>(width).fill(null);
    raw = raw.map((c) => (typeof c === "string" && EXCEL_ERRORS.has(pyStrip(c)) ? null : c));
    const shown = raw.map((c, j) => show(c, fmts[j] ?? null));
    if (repeatsHeader(folded, shown)) continue;
    if (maxRows !== null && dataRows.length >= maxRows) {
      more = true;
      break;
    }
    budget.take(width);
    dataRows.push(raw);
    display.push(shown);
  }
  const keep = columnsToKeep(header, display);
  if (keep.length < width) {
    header = keep.map((i) => header[i]!);
    dataRows = dataRows.map((row) => keep.map((i) => row[i]!));
    display = display.map((row) => keep.map((i) => row[i]!));
  }
  const sheet: Sheet = {
    name,
    index,
    header,
    rows: dataRows,
    preamble,
    display,
    columnFormulas: null,
    firstDataRow: firstData,
    columns: keep,
  };
  return [sheet, more];
}

/** Marker, preamble, tab-separated header, a blank line, then one line per row. */
export function renderSheet(sheet: Sheet, maxRows?: number | null): string {
  const lines = [`${SHEET_MARKER}${sheet.name}`, ...sheet.preamble.filter(Boolean), sheet.header.join(CELL_SEP), ""];
  const shown = maxRows === null || maxRows === undefined ? sheet.display : sheet.display.slice(0, maxRows);
  for (const cells of shown) {
    const rendered = rstripChars(cells.join(CELL_SEP), CELL_SEP);
    if (rendered) lines.push(rendered);
  }
  return lines.join("\n");
}

/** Per column of the data rows: role, first formula, the columns it reads. */
export function columnFormulas(rows: CellValue[][], width: number): ColumnFormula[] {
  const stats: ColumnFormula[] = Array.from({ length: width }, () => ({
    role: "empty",
    formula_preview: null,
    depends_on_columns: [],
  }));
  for (const row of rows) {
    row.slice(0, width).forEach((value, i) => {
      if (value === null || (typeof value === "string" && !pyStrip(value))) return;
      const entry = stats[i]!;
      if (typeof value === "string" && value.startsWith("=")) {
        if (entry.role === "empty") entry.role = "formula";
        else if (entry.role === "value") entry.role = "mixed";
        if (entry.formula_preview === null) {
          entry.formula_preview = pySlice(value, 0, 120);
          entry.depends_on_columns = [...new Set([...value.matchAll(COL_REF)].map((m) => m[1]!))].sort();
        }
      } else if (entry.role === "empty") entry.role = "value";
      else if (entry.role === "formula") entry.role = "mixed";
    });
  }
  return stats;
}

type RawSheetRows = [string, RawRow[], RawRow[]];

async function rawXlsx(data: Uint8Array, limits: Limits): Promise<RawSheetRows[]> {
  return (await readWorkbook(data, limits.cells)).map((raw) => [
    raw.name,
    raw.rows,
    raw.rows.filter((row) => row.values.some((v) => cellKind(v) !== "empty")),
  ]);
}

async function readXlsx(data: Uint8Array, limits: Limits): Promise<Sheet[]> {
  const sheets: Sheet[] = [];
  const budget = new Budget(limits.cells);
  (await rawXlsx(data, limits)).forEach(([name, allRows, filled], i) => {
    const [sheet] = build(
      name,
      i + 1,
      filled.map((row) => row.values),
      filled.map((row) => row.formats),
      null,
      budget,
    );
    if (!sheet) return;
    const start = filled[sheet.firstDataRow]?.number;
    const rows =
      start === undefined
        ? []
        : allRows.filter((row) => row.number >= start).map((row) => row.values.map((v, c) => row.formulas[c] ?? v));
    const stats = columnFormulas(rows, Math.max(-1, ...sheet.columns) + 1);
    sheet.columnFormulas = sheet.columns.map((c) => stats[c]!);
    sheets.push(sheet);
  });
  if (!sheets.length) throw new EmptyFile("xlsx has no readable cell data");
  return sheets;
}

function specials(delimiter: string): Set<number> {
  return new Set(['"', "\r", "\n", delimiter].map((c) => c.charCodeAt(0)));
}

/** Rows of `text`: `"` quotes a field and doubles inside one; CR, LF and CRLF end a row. */
export function* csvRows(text: string, delimiter: string): Generator<string[]> {
  const special = specials(delimiter);
  const n = text.length;
  let row: string[] = [];
  let cell: string[] = [];
  let filled = false;
  let i = 0;
  while (i < n) {
    let j = i;
    while (j < n && !special.has(text.charCodeAt(j))) j++;
    if (j > i) {
      const chunk = text.slice(i, j);
      cell.push(chunk);
      filled ||= !pyIsSpace(chunk);
    }
    if (j >= n) break;
    const ch = text[j]!;
    i = j + 1;
    if (ch === '"') {
      if (filled) {
        cell.push('"');
        continue;
      }
      cell = [];
      for (;;) {
        const end = text.indexOf('"', i);
        if (end < 0) {
          const chunk = text.slice(i);
          if (chunk) {
            cell.push(chunk);
            filled ||= !pyIsSpace(chunk);
          }
          i = n;
          break;
        }
        if (end > i) {
          const chunk = text.slice(i, end);
          cell.push(chunk);
          filled ||= !pyIsSpace(chunk);
        }
        if (end + 1 < n && text[end + 1] === '"') {
          cell.push('"');
          filled = true;
          i = end + 2;
          continue;
        }
        i = end + 1;
        break;
      }
    } else if (ch === delimiter) {
      row.push(cell.join(""));
      cell = [];
      filled = false;
    } else {
      row.push(cell.join(""));
      yield row;
      row = [];
      cell = [];
      filled = false;
      if (ch === "\r" && i < n && text[i] === "\n") i++;
    }
  }
  if (cell.length || row.length) {
    row.push(cell.join(""));
    yield row;
  }
}

/** Rows of `text`: `"` quotes a field and doubles inside one; CR, LF and CRLF end a row. */
export function splitCsv(text: string, delimiter: string): string[][] {
  return [...csvRows(text, delimiter)];
}

/** The delimiter that splits the most sample rows into the same number (>1) of fields. */
export function sniffDelimiter(text: string): string {
  let sample = pySlice(text, 0, SNIFF_CHARS);
  const cut = Math.max(sample.lastIndexOf("\n"), sample.lastIndexOf("\r"));
  if (cut > 0 && cut < sample.length - 1 && pyLen(text) > SNIFF_CHARS) sample = sample.slice(0, cut);
  let best = ",";
  let bestScore = 0;
  for (const delimiter of DELIMITERS) {
    const counts = new Map<number, number>();
    for (const row of csvRows(sample, delimiter)) {
      if (row.some((c) => pyStrip(c))) counts.set(row.length, (counts.get(row.length) ?? 0) + 1);
    }
    let score = 0;
    for (const [width, count] of counts) if (width > 1 && count > score) score = count;
    if (score > bestScore) {
      best = delimiter;
      bestScore = score;
    }
  }
  return best;
}

function readCsv(data: Uint8Array, limits: Limits): Sheet[] {
  const text = decode(data);
  if (text === null) throw new FileError("unreadable csv: not decodable text");
  const rows: CellValue[][] = [];
  let cells = 0;
  for (const row of csvRows(text, sniffDelimiter(text))) {
    const stripped = row.map((c) => pyStrip(c));
    if (!stripped.some(Boolean)) continue;
    cells += stripped.length;
    if (cells > limits.cells) throw new FileTooLarge("spreadsheet has too many cells");
    rows.push(stripped);
  }
  const [sheet] = build("data", 1, rows, null, null, new Budget(limits.cells));
  if (!sheet) throw new EmptyFile("csv has no readable rows");
  return [sheet];
}

/** The sheets of an `xlsx` or `csv` file, read in this thread. */
export async function readSheetsHere(data: Uint8Array, kind: string, limits: Limits): Promise<Sheet[]> {
  if (kind !== "xlsx" && kind !== "csv") throw new FileError(`not a spreadsheet kind: '${kind}'`);
  if (data.length > limits.maxBytes) throw new FileTooLarge(`${kind} file is too large`);
  try {
    return kind === "xlsx" ? await readXlsx(data, limits) : readCsv(data, limits);
  } catch (err) {
    throw asFileError(err, kind);
  }
}

function rowText(cells: string[], budget: number): string {
  let last = cells.length;
  while (last && !cells[last - 1]) last--;
  const taken: string[] = [];
  let size = -1;
  for (let i = 0; i < last; i++) {
    taken.push(cells[i]!);
    size += pyLen(cells[i]!) + 1;
    if (size > budget) break;
  }
  return taken.join(CELL_SEP);
}

/** Lines joined by `\n`, stopping once past `limit` characters. */
class Out {
  private readonly lines: string[] = [];
  private size = -1;

  constructor(private readonly limit: number) {}

  get full(): boolean {
    return this.size > this.limit;
  }

  room(): number {
    return Math.max(this.limit - this.size, 0);
  }

  add(line: string): void {
    if (this.full) return;
    const piece = pySlice(line, 0, this.room() + 1);
    this.lines.push(piece);
    this.size += pyLen(piece) + 1;
  }

  text(): string {
    return this.lines.join("\n");
  }
}

/** Every sheet as text, `limits.rows` data rows at most across them. */
export async function parseXlsx(data: Uint8Array, limits: Limits): Promise<[string, boolean]> {
  const out = new Out(limits.textChars);
  let remaining = limits.rows;
  let truncated = false;
  const budget = new Budget(limits.cells);
  let first = true;
  for (const [name, , filled] of await rawXlsx(data, limits)) {
    const [sheet, more] = build(
      name,
      0,
      filled.map((row) => row.values),
      filled.map((row) => row.formats),
      remaining,
      budget,
    );
    if (!sheet) continue;
    if (more) {
      truncated = true;
      if (remaining <= 0) break;
    }
    if (!first) out.add("");
    first = false;
    out.add(`${SHEET_MARKER}${sheet.name}`);
    for (const line of sheet.preamble) if (line) out.add(line);
    out.add(rowText(sheet.header, out.room()));
    out.add("");
    for (const cells of sheet.display) {
      if (out.full) break;
      const rendered = rowText(cells, out.room());
      if (rendered) out.add(rendered);
    }
    remaining -= sheet.rows.length;
  }
  if (first) throw new EmptyFile("xlsx has no readable cell data");
  const [body, cut] = capText(out.text(), limits);
  if (truncated) {
    return [`⚠️ Truncated to first ${limits.rows} rows across all sheets (${truncatedNote(limits)}).\n\n${body}`, true];
  }
  return [body, cut];
}
