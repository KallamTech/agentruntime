// Draft kinds (SPEC §36): tables, spreadsheets and code beside §33's markdown documents. Checking
// each kind's content, its edits, how read_draft shows it and the file it exports to.

import type * as Fflate from "fflate";

import type { Cell as WorkbookCell, Workbook } from "./files/cells.js";
import { BUILTIN_FORMATS } from "./files/dates.js";
import { requires } from "./files/errors.js";
import { formatCell } from "./files/sheets.js";
import { pyCollapse, pyFloatRepr, pyLen, pyStrip } from "./py.js";

export const DOCUMENT = "document";
export const CODE = "code";
export const TABLE = "table";
export const SPREADSHEET = "spreadsheet";
export const KINDS = [DOCUMENT, CODE, TABLE, SPREADSHEET] as const;
export type DraftKind = (typeof KINDS)[number];
export const TEXT_KINDS: readonly string[] = [DOCUMENT, CODE];
export const GRID_OPERATIONS = ["replace", "append_rows", "set_cells"] as const;
export const SPREADSHEET_OPERATIONS = [...GRID_OPERATIONS, "format"] as const;

export const MAX_COLUMNS = 256;
export const MAX_SHEETS = 32;
export const MAX_SHEET_COLUMNS = 16384;
export const MAX_SHEET_ROWS = 1048576;
export const MAX_CELLS = 100000;
export const MAX_DATA_CHARS = 1000000;
export const MAX_CELL_CHARS = 32767;
export const MAX_FORMULA_CHARS = 8192;
export const MAX_SHEET_NAME_CHARS = 31;
export const READ_ROWS = 200;
export const MAX_FORMATS = 1000;
export const MAX_FORMAT_CELLS = 100_000;
export const MAX_NUMBER_FORMAT_CHARS = 255;
export const MAX_NAMES = 256;
export const MAX_NAME_CHARS = 255;
export const MAX_NAME_REF_CHARS = 8192;
export const ALIGNS = ["left", "center", "right"] as const;
export const FORMAT_KEYS = ["cells", "number", "bold", "align", "fill"] as const;

export const XLSX_TYPE = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet";
export const EXTENSIONS: Readonly<Record<string, string>> = { python: "py", typescript: "ts", javascript: "js" };

const LANGUAGE = /^[a-z0-9][a-z0-9+#._-]{0,31}$/;
const SHEET_FORBIDDEN = ":\\/?*[]";
// eslint-disable-next-line no-control-regex
const CONTROL = /[\x00-\x08\x0b\x0c\x0e-\x1f]/;
// eslint-disable-next-line no-control-regex
const CONTROL_ALL = /[\x00-\x08\x0b\x0c\x0e-\x1f]/g;
const A1 = /^([A-Za-z]{1,3})([1-9][0-9]{0,6})$/;
const COLUMN = /^[A-Za-z]{1,3}$/;
const FILL = /^#[0-9A-Fa-f]{6}$/;
const NAME = /^[A-Za-z_\\][A-Za-z0-9_.]*$/;
const R1C1 = /^(?:[Rr][0-9]*(?:[Cc][0-9]*)?|[Cc][0-9]*)$/;
// eslint-disable-next-line no-control-regex
const ANY_CONTROL = /[\x00-\x1f]/;
const BREAK = /\r\n|\r|\n/g;
const CSV_RISKY = ["=", "+", "-", "@", "\t", "\r"];
const SAFE_INT = 2 ** 53;

export const unknownKind = (kind: unknown) => `Unknown kind ${String(kind)}: use document, code, table or spreadsheet.`;

export class DraftError extends Error {
  override name = "DraftError";
}

export type Cell = string | number | boolean | null;

export interface TableContent {
  columns: string[];
  rows: Cell[][];
}

export interface CellFormat {
  /** A cell or a range, such as `B2:B9`. */
  cells: string;
  number?: string;
  bold?: boolean;
  align?: (typeof ALIGNS)[number];
  fill?: string;
}

export interface Sheet {
  name: string;
  /** Rows of cells from column A; text that starts with `=` is a formula. */
  rows: Cell[][];
  formats?: CellFormat[];
  /** Column letters to widths. */
  widths?: Record<string, number>;
  /** The cell the panes freeze above and left of. */
  freeze?: string;
}

export interface RangeName {
  name: string;
  ref: string;
}

export interface SpreadsheetContent {
  sheets: Sheet[];
  names?: RangeName[];
}

/** Markdown or source text, a table or a spreadsheet. */
export type DraftContent = string | TableContent | SpreadsheetContent;

/** A cell to set: `{row, column}` in a table, `{cell}` (such as `B4`) in a spreadsheet. */
export interface CellPatch {
  row?: number | null;
  column?: string | null;
  cell?: string | null;
  value: Cell;
}

export interface GridEdit {
  operation: string;
  columns?: unknown[] | null;
  rows?: unknown[] | null;
  sheets?: unknown[] | null;
  sheet?: string | null;
  cells?: CellPatch[] | null;
  /** For format: added to the sheet's formats. */
  formats?: unknown[] | null;
  /** For format: column letters to widths; a null width removes one. */
  widths?: Record<string, unknown> | null;
  /** For format: the cell the panes freeze above and left of; A1 unfreezes. */
  freeze?: string | null;
  /** For replace, the workbook's names; for format, names set (a null ref removes one). */
  names?: unknown[] | null;
}

/** A version as a file: its bytes, their media type and the file extension. */
export interface DraftExport {
  data: Uint8Array;
  mediaType: string;
  extension: string;
}

const asciiLower = (text: string) => text.replace(/[A-Z]/g, (c) => c.toLowerCase());
const many = (n: number, noun: string) => (n === 1 ? `${n} ${noun}` : `${n} ${noun}s`);

export function checkLanguage(language: unknown): string {
  const text = typeof language === "string" ? asciiLower(pyStrip(language)) : "";
  if (!LANGUAGE.test(text)) throw new DraftError("A code draft needs a language, such as python.");
  return text;
}

/** A cell as kept: null, a boolean, a number or text. */
export function checkCell(value: unknown, spreadsheet = false): Cell {
  if (value === null || value === undefined) return null;
  if (typeof value === "boolean") return value;
  if (typeof value === "number") {
    if (!Number.isFinite(value)) throw new DraftError("A number in a cell must be finite.");
    return value === 0 ? 0 : value;
  }
  if (typeof value !== "string") throw new DraftError("A cell holds text, a number, true, false or null.");
  if (pyLen(value) > MAX_CELL_CHARS) throw new DraftError(`A cell is limited to ${MAX_CELL_CHARS} characters.`);
  if (spreadsheet) {
    if (CONTROL.test(value)) {
      throw new DraftError("A spreadsheet cell can't hold control characters other than tab and line breaks.");
    }
    if (value.startsWith("=")) {
      if (!pyStrip(value.slice(1))) throw new DraftError("A formula needs something after =.");
      if (pyLen(value) - 1 > MAX_FORMULA_CHARS)
        throw new DraftError(`A formula is limited to ${MAX_FORMULA_CHARS} characters.`);
    }
  }
  return value;
}

function rowsOf(rows: unknown, where: string): unknown[][] {
  if (rows === null || rows === undefined) return [];
  if (!Array.isArray(rows)) throw new DraftError(`The rows of ${where} are a list of rows.`);
  rows.forEach((row, i) => {
    if (!Array.isArray(row)) throw new DraftError(`Row ${i + 1} of ${where} is not a list of cells.`);
  });
  return rows as unknown[][];
}

const textChars = (values: readonly unknown[]) =>
  values.reduce<number>((n, v) => n + (typeof v === "string" ? pyLen(v) : 0), 0);

function sized(kind: string, cells: number, chars: number): void {
  if (cells > MAX_CELLS)
    throw new DraftError(`A ${kind} is limited to ${MAX_CELLS} cells; this one would have ${cells}.`);
  if (chars > MAX_DATA_CHARS) {
    throw new DraftError(`A ${kind} is limited to ${MAX_DATA_CHARS} characters of text; this one would have ${chars}.`);
  }
}

/** `{columns, rows}` as kept: names collapsed, rows padded to the columns. */
export function checkTable(columns: unknown, rows: unknown): TableContent {
  if (!Array.isArray(columns) || !columns.length) throw new DraftError("A table needs columns.");
  if (columns.length > MAX_COLUMNS) throw new DraftError(`A table is limited to ${MAX_COLUMNS} columns.`);
  const names: string[] = [];
  columns.forEach((name, i) => {
    const clean = typeof name === "string" ? pyCollapse(name) : "";
    if (!clean) throw new DraftError(`Column ${i + 1} needs a name.`);
    if (names.includes(clean)) throw new DraftError(`Column ${clean} is named twice.`);
    names.push(clean);
  });
  const width = names.length;
  const kept = rowsOf(rows, "the table").map((row, i) => {
    if (row.length > width) {
      throw new DraftError(`Row ${i + 1} has ${row.length} cells; the table has ${many(width, "column")}.`);
    }
    return [...row.map((v) => checkCell(v)), ...Array<Cell>(width - row.length).fill(null)];
  });
  sized(TABLE, width * kept.length, textChars(names) + kept.reduce((n, r) => n + textChars(r), 0));
  return { columns: names, rows: kept };
}

function sheetName(name: unknown): string {
  const text = typeof name === "string" ? pyStrip(name) : "";
  if (
    !text ||
    pyLen(text) > MAX_SHEET_NAME_CHARS ||
    [...text].some((c) => SHEET_FORBIDDEN.includes(c)) ||
    text.startsWith("'") ||
    text.endsWith("'") ||
    CONTROL.test(text)
  ) {
    throw new DraftError(
      `"${text}" can't name a sheet: use 1 to 31 characters, none of : \\ / ? * [ ], not starting or ending with '.`,
    );
  }
  return text;
}

function place(ref: string): [number, number] | null {
  const found = A1.exec(ref);
  if (!found) return null;
  const column = columnNumber(found[1]!);
  const row = Number(found[2]);
  return column <= MAX_SHEET_COLUMNS && row <= MAX_SHEET_ROWS ? [row, column] : null;
}

/** A kept range's top row, left column, bottom row and right column. */
export function corners(ref: string): [number, number, number, number] {
  const places = ref
    .split(":")
    .map(place)
    .filter((p): p is [number, number] => p !== null);
  const rows = places.map((p) => p[0]);
  const columns = places.map((p) => p[1]);
  return [Math.min(...rows), Math.min(...columns), Math.max(...rows), Math.max(...columns)];
}

function range(text: string): [string, number] {
  const given = pyStrip(text);
  const parts = given.split(":");
  if (parts.length <= 2 && parts.every((c) => place(c) !== null)) {
    const [top, left, bottom, right] = corners(given);
    const first = `${columnLetters(left)}${top}`;
    const last = `${columnLetters(right)}${bottom}`;
    return [first === last ? first : `${first}:${last}`, (bottom - top + 1) * (right - left + 1)];
  }
  throw new DraftError(`${given} is not a cell or range such as B2:B9.`);
}

const isObject = (value: unknown): value is Record<string, unknown> =>
  value !== null && typeof value === "object" && !Array.isArray(value);
const absent = (value: unknown) => value === null || value === undefined;

function checkFormat(entry: unknown): [CellFormat, number] {
  if (!isObject(entry) || Object.keys(entry).some((k) => !(FORMAT_KEYS as readonly string[]).includes(k))) {
    throw new DraftError("A format is {cells, number, bold, align, fill}.");
  }
  if (typeof entry.cells !== "string") throw new DraftError("A format needs cells, such as B2:B9.");
  const [ref, area] = range(entry.cells);
  const kept: CellFormat = { cells: ref };
  const { number, bold, align, fill } = entry;
  if (!absent(number)) {
    if (
      typeof number !== "string" ||
      !pyStrip(number) ||
      pyLen(number) > MAX_NUMBER_FORMAT_CHARS ||
      ANY_CONTROL.test(number)
    ) {
      throw new DraftError(`A number format is 1 to ${MAX_NUMBER_FORMAT_CHARS} characters, such as #,##0.00.`);
    }
    kept.number = number;
  }
  if (!absent(bold)) {
    if (typeof bold !== "boolean") throw new DraftError("bold is true or false.");
    kept.bold = bold;
  }
  if (!absent(align)) {
    if (typeof align !== "string" || !(ALIGNS as readonly string[]).includes(align)) {
      throw new DraftError("align is left, center or right.");
    }
    kept.align = align as CellFormat["align"];
  }
  if (!absent(fill)) {
    if (typeof fill !== "string" || !FILL.test(pyStrip(fill))) throw new DraftError("fill is a color such as #FFEE88.");
    kept.fill = pyStrip(fill).toUpperCase();
  }
  if (Object.keys(kept).length === 1) throw new DraftError("A format needs number, bold, align or fill.");
  return [kept, area];
}

function checkWidths(widths: unknown, name: string): Record<string, number> {
  if (absent(widths)) return {};
  if (!isObject(widths)) throw new DraftError(`The widths of sheet "${name}" map columns, such as B, to widths.`);
  const found = new Map<string, number>();
  for (const [key, width] of Object.entries(widths)) {
    let letters = pyStrip(key);
    if (!COLUMN.test(letters) || columnNumber(letters) > MAX_SHEET_COLUMNS) {
      throw new DraftError(`${letters} is not a column such as B.`);
    }
    letters = letters.toUpperCase();
    if (found.has(letters)) throw new DraftError(`Column ${letters} is given two widths.`);
    if (typeof width !== "number" || !Number.isFinite(width) || width < 1 || width > 255) {
      throw new DraftError("A column width is a number from 1 to 255.");
    }
    found.set(letters, checkCell(width) as number);
  }
  return Object.fromEntries([...found].sort((a, b) => columnNumber(a[0]) - columnNumber(b[0])));
}

function checkFreeze(freeze: unknown): string | null {
  if (absent(freeze)) return null;
  const [row, column] = parseCellRef(freeze);
  return row === 1 && column === 1 ? null : `${columnLetters(column)}${row}`;
}

/**
 * Whether Excel takes `name` for a range: a letter, _ or a backslash first, then letters, digits,
 * _ and ., and not like a cell (B4, R1C1).
 */
export function goodName(name: string): boolean {
  return NAME.test(name) && pyLen(name) <= MAX_NAME_CHARS && place(name) === null && !R1C1.test(name);
}

/** A name's reference as kept (without a leading =), or null when it can't be one. */
export function nameRef(ref: unknown): string | null {
  let text = typeof ref === "string" ? pyStrip(ref) : "";
  if (text.startsWith("=")) text = pyStrip(text.slice(1));
  if (!text || pyLen(text) > MAX_NAME_REF_CHARS || ANY_CONTROL.test(text)) return null;
  return text;
}

function checkNames(names: unknown): RangeName[] {
  if (absent(names)) return [];
  if (!Array.isArray(names)) throw new DraftError("names is a list of {name, ref}.");
  if (names.length > MAX_NAMES) throw new DraftError(`A spreadsheet is limited to ${MAX_NAMES} names.`);
  const kept: RangeName[] = [];
  const seen = new Set<string>();
  for (const entry of names as unknown[]) {
    if (!isObject(entry) || Object.keys(entry).some((k) => k !== "name" && k !== "ref")) {
      throw new DraftError("A name is {name, ref}.");
    }
    const name = typeof entry.name === "string" ? pyStrip(entry.name) : "";
    if (!goodName(name)) {
      throw new DraftError(
        `"${name}" can't name a range: start with a letter or _, then letters, digits, _ or ., at most ${MAX_NAME_CHARS} characters, not like a cell such as B4.`,
      );
    }
    if (seen.has(asciiLower(name))) throw new DraftError(`The name ${name} is given twice.`);
    seen.add(asciiLower(name));
    const ref = nameRef(entry.ref);
    if (ref === null) throw new DraftError(`The name ${name} needs a reference such as Sheet1!$B$2.`);
    kept.push({ name, ref });
  }
  return kept;
}

/** `{sheets: [{name, rows, formats?, widths?, freeze?}], names?}` as kept. */
export function checkSpreadsheet(sheets: unknown, names: unknown = null): SpreadsheetContent {
  if (!Array.isArray(sheets) || !sheets.length) throw new DraftError("A spreadsheet needs a sheet.");
  if (sheets.length > MAX_SHEETS) throw new DraftError(`A spreadsheet is limited to ${MAX_SHEETS} sheets.`);
  const kept: Sheet[] = [];
  const seen = new Set<string>();
  let cells = 0;
  let chars = 0;
  let covered = 0;
  for (const sheet of sheets as unknown[]) {
    if (!isObject(sheet)) throw new DraftError("A sheet is {name, rows}.");
    const name = sheetName(sheet.name);
    if (seen.has(asciiLower(name))) throw new DraftError(`Two sheets are named "${name}".`);
    seen.add(asciiLower(name));
    const rows = rowsOf(sheet.rows, `sheet "${name}"`);
    if (rows.length > MAX_SHEET_ROWS) throw new DraftError(`Sheet "${name}" is limited to ${MAX_SHEET_ROWS} rows.`);
    const out: Cell[][] = [];
    for (const row of rows) {
      if (row.length > MAX_SHEET_COLUMNS) {
        throw new DraftError(`Sheet "${name}" is limited to ${MAX_SHEET_COLUMNS} columns.`);
      }
      const checked = row.map((v) => checkCell(v, true));
      out.push(checked);
      cells += Math.max(row.length, 1);
      chars += textChars(checked);
    }
    chars += pyLen(name);
    const done: Sheet = { name, rows: out };
    if (!absent(sheet.formats)) {
      if (!Array.isArray(sheet.formats)) throw new DraftError(`The formats of sheet "${name}" are a list.`);
      if (sheet.formats.length > MAX_FORMATS) {
        throw new DraftError(`Sheet "${name}" is limited to ${MAX_FORMATS} formats.`);
      }
      const formats: CellFormat[] = [];
      for (const entry of sheet.formats as unknown[]) {
        const [found, area] = checkFormat(entry);
        formats.push(found);
        covered += area;
        chars += textChars(Object.values(found));
      }
      if (formats.length) done.formats = formats;
    }
    const widths = checkWidths(sheet.widths, name);
    if (Object.keys(widths).length) done.widths = widths;
    const freeze = checkFreeze(sheet.freeze);
    if (freeze !== null) done.freeze = freeze;
    kept.push(done);
  }
  if (covered > MAX_FORMAT_CELLS) {
    throw new DraftError(`Formats are limited to ${MAX_FORMAT_CELLS} cells; these would cover ${covered}.`);
  }
  const named = checkNames(names);
  chars += named.reduce((n, r) => n + pyLen(r.name) + pyLen(r.ref), 0);
  sized(SPREADSHEET, cells, chars);
  return named.length ? { sheets: kept, names: named } : { sheets: kept };
}

/** Grid content as kept; text kinds are checked by the store. */
export function checkContent(kind: string, content: unknown): TableContent | SpreadsheetContent {
  const given = content && typeof content === "object" ? (content as Record<string, unknown>) : null;
  if (kind === TABLE) {
    if (!given) throw new DraftError("A table needs columns.");
    return checkTable(given.columns, given.rows);
  }
  if (kind === SPREADSHEET) {
    if (!given) throw new DraftError("A spreadsheet needs a sheet.");
    return checkSpreadsheet(given.sheets, given.names);
  }
  throw new DraftError(unknownKind(kind));
}

function need<T>(items: T[] | null | undefined, operation: string, what: string): T[] {
  if (!Array.isArray(items) || !items.length) throw new DraftError(`${operation} needs ${what}.`);
  return items;
}

const LOOK = ["formats", "widths", "freeze"] as const;

/**
 * A replace's sheets: one that sets none of formats, widths and freeze keeps those of the sheet it
 * replaces, the one with its name; format changes them.
 */
function keepingLook(given: unknown, content: unknown): unknown {
  if (!Array.isArray(given) || !content || typeof content !== "object" || !("sheets" in content)) return given;
  const before = new Map((content as SpreadsheetContent).sheets.map((s) => [asciiLower(s.name), s] as const));
  return given.map((sheet: unknown) => {
    if (!sheet || typeof sheet !== "object") return sheet;
    const record = sheet as Record<string, unknown>;
    if (typeof record.name !== "string" || LOOK.some((key) => record[key] !== null && record[key] !== undefined))
      return sheet;
    const old = before.get(asciiLower(pyStrip(record.name))) as Record<string, unknown> | undefined;
    if (!old) return sheet;
    return { ...record, ...Object.fromEntries(LOOK.filter((key) => key in old).map((key) => [key, old[key]])) };
  });
}

function sheetIndex(content: SpreadsheetContent, sheet: unknown): number {
  if (sheet === null || sheet === undefined || !pyStrip(String(sheet))) return 0;
  const wanted = asciiLower(pyStrip(String(sheet)));
  const found = content.sheets.findIndex((s) => asciiLower(s.name) === wanted);
  if (found >= 0) return found;
  const names = content.sheets.map((s) => `"${s.name}"`).join(", ");
  throw new DraftError(`No sheet "${pyStrip(String(sheet))}"; the sheets are ${names}.`);
}

export function columnNumber(letters: string): number {
  let n = 0;
  for (const c of letters.toUpperCase()) n = n * 26 + c.charCodeAt(0) - 64;
  return n;
}

export function columnLetters(n: number): string {
  let out = "";
  while (n) {
    const r = (n - 1) % 26;
    n = Math.floor((n - 1) / 26);
    out = String.fromCharCode(65 + r) + out;
  }
  return out;
}

/** `B4` as [row, column], both from 1. */
export function parseCellRef(ref: unknown): [number, number] {
  if (typeof ref !== "string") throw new DraftError("A spreadsheet cell is given by its reference, such as B4.");
  const text = pyStrip(ref);
  const found = place(text);
  if (found) return found;
  throw new DraftError(`${text} is not a cell reference such as B4.`);
}

/** The content a table or spreadsheet edit makes; throws a DraftError when it can't apply. */
export function applyGridEdit(
  kind: string,
  content: TableContent | SpreadsheetContent,
  edit: GridEdit,
): TableContent | SpreadsheetContent {
  const { operation } = edit;
  if (kind === TABLE && !(GRID_OPERATIONS as readonly string[]).includes(operation)) {
    throw new DraftError(`Unknown operation ${String(operation)}: use replace, append_rows or set_cells.`);
  }
  if (kind !== TABLE && !(SPREADSHEET_OPERATIONS as readonly string[]).includes(operation)) {
    throw new DraftError(`Unknown operation ${String(operation)}: use replace, append_rows, set_cells or format.`);
  }
  if (kind === TABLE) {
    if (operation === "replace") return checkTable(edit.columns, edit.rows);
    const table = content as TableContent;
    const rows: unknown[][] = table.rows.map((r) => [...r]);
    if (operation === "append_rows") {
      rows.push(...rowsOf(need(edit.rows, "append_rows", "rows"), "the new rows"));
      return checkTable(table.columns, rows);
    }
    for (const given of need(edit.cells, "set_cells", "cells")) {
      const spec = (given && typeof given === "object" ? given : {}) as Partial<CellPatch>;
      const { row, column } = spec;
      if (typeof row !== "number" || !Number.isInteger(row) || typeof column !== "string") {
        throw new DraftError("A table cell is given by its row (a number from 1) and column.");
      }
      if (row < 1 || row > rows.length) {
        throw new DraftError(`Row ${row} is not in the table, which has ${many(rows.length, "row")}.`);
      }
      const name = pyCollapse(column);
      const at = table.columns.indexOf(name);
      if (at < 0) throw new DraftError(`No column ${name}; the columns are ${table.columns.join(", ")}.`);
      rows[row - 1]![at] = checkCell(spec.value);
    }
    return checkTable(table.columns, rows);
  }
  if (operation === "replace") return checkSpreadsheet(keepingLook(edit.sheets, content), edit.names);
  const book = content as SpreadsheetContent;
  const sheets: (Omit<Sheet, "rows"> & { rows: unknown[][] } & Record<string, unknown>)[] = book.sheets.map((s) => ({
    ...s,
    rows: s.rows.map((r) => [...r]),
  }));
  const names = book.names ?? null;
  const target = sheets[sheetIndex(book, edit.sheet)]!;
  if (operation === "append_rows") {
    target.rows.push(...rowsOf(need(edit.rows, "append_rows", "rows"), "the new rows"));
    return checkSpreadsheet(sheets, names);
  }
  if (operation === "format") return checkSpreadsheet(sheets, formatted(target, names, edit));
  for (const given of need(edit.cells, "set_cells", "cells")) {
    const spec = (given && typeof given === "object" ? given : {}) as Partial<CellPatch>;
    const [row, column] = parseCellRef(spec.cell);
    while (target.rows.length < row) target.rows.push([]);
    const cells = target.rows[row - 1]!;
    while (cells.length < column) cells.push(null);
    cells[column - 1] = checkCell(spec.value, true);
  }
  return checkSpreadsheet(sheets, names);
}

/** Applies a format edit to the sheet `target`; the workbook's names after it. */
function formatted(target: Record<string, unknown>, names: unknown, edit: GridEdit): unknown {
  const { formats, widths, freeze, names: given } = edit;
  if (absent(formats) && absent(widths) && absent(freeze) && absent(given)) {
    throw new DraftError("format needs formats, widths, freeze or names.");
  }
  if (!absent(formats)) {
    if (!Array.isArray(formats)) throw new DraftError(`The formats of sheet "${String(target.name)}" are a list.`);
    target.formats = [...((target.formats as unknown[] | undefined) ?? []), ...formats];
  }
  if (!absent(widths)) {
    if (!isObject(widths)) {
      throw new DraftError(`The widths of sheet "${String(target.name)}" map columns, such as B, to widths.`);
    }
    const merged: Record<string, unknown> = { ...((target.widths as Record<string, unknown> | undefined) ?? {}) };
    for (const [key, width] of Object.entries(widths)) {
      const letters = pyStrip(key).toUpperCase();
      if (absent(width)) delete merged[letters];
      else merged[letters] = width;
    }
    target.widths = merged;
  }
  if (!absent(freeze)) target.freeze = freeze;
  if (absent(given)) return names;
  if (!Array.isArray(given)) throw new DraftError("names is a list of {name, ref}.");
  const merged = ((names as Record<string, unknown>[] | null) ?? []).map((n) => ({ ...n }));
  for (const entry of given as unknown[]) {
    if (!isObject(entry)) throw new DraftError("A name is {name, ref}.");
    const key = typeof entry.name === "string" ? asciiLower(pyStrip(entry.name)) : null;
    const at = merged.findIndex((n) => asciiLower(String(n.name)) === key);
    const ref = entry.ref;
    if (absent(ref) || (typeof ref === "string" && !pyStrip(ref))) {
      if (at >= 0) merged.splice(at, 1);
    } else if (at >= 0) merged[at] = entry;
    else merged.push(entry);
  }
  return merged;
}

/** A cell as text: empty for null, TRUE or FALSE, whole numbers below 2^53 as digits, others as Python's repr. */
export function showCell(value: Cell): string {
  if (value === null) return "";
  if (typeof value === "boolean") return value ? "TRUE" : "FALSE";
  if (typeof value === "number") {
    return Number.isInteger(value) && Math.abs(value) < SAFE_INT ? String(value) : pyFloatRepr(value);
  }
  return value;
}

const mdCell = (value: Cell) => showCell(value).replace(BREAK, " ").replaceAll("|", "\\|");
const mdRow = (cells: string[]) => `| ${cells.join(" | ")} |`;

function mdGrid(header: string[], rows: string[][]): string {
  const lines = [mdRow(header), mdRow(header.map(() => "---")), ...rows.slice(0, READ_ROWS).map(mdRow)];
  if (rows.length > READ_ROWS) lines.push(`(${rows.length - READ_ROWS} more rows not shown)`);
  return lines.join("\n");
}

export function formatTable(content: TableContent): string {
  return mdGrid(
    ["#", ...content.columns.map(mdCell)],
    content.rows.map((row, i) => [String(i + 1), ...row.map(mdCell)]),
  );
}

function formatText(entry: CellFormat): string {
  const parts: string[] = [];
  if (entry.number !== undefined) parts.push(`number ${entry.number}`);
  if (entry.bold !== undefined) parts.push(entry.bold ? "bold" : "not bold");
  if (entry.align !== undefined) parts.push(`align ${entry.align}`);
  if (entry.fill !== undefined) parts.push(`fill ${entry.fill}`);
  return `- ${entry.cells}: ${parts.join(", ")}`;
}

export function formatSpreadsheet(content: SpreadsheetContent): string {
  const parts = content.sheets.map((sheet) => {
    const width = sheet.rows.reduce((n, r) => Math.max(n, r.length), 0);
    const lines: string[] = [];
    if (!width) lines.push(`Sheet "${sheet.name}": empty.`);
    else {
      const header = ["", ...Array.from({ length: width }, (_, i) => columnLetters(i + 1))];
      const grid = sheet.rows.map((row, i) => [
        String(i + 1),
        ...row.map(mdCell),
        ...Array<string>(width - row.length).fill(""),
      ]);
      lines.push(`Sheet "${sheet.name}":\n${mdGrid(header, grid)}`);
    }
    if (sheet.formats?.length) lines.push("Formats:", ...sheet.formats.map(formatText));
    if (sheet.widths && Object.keys(sheet.widths).length) {
      lines.push(
        "Widths: " +
          Object.entries(sheet.widths)
            .map(([k, w]) => `${k} ${showCell(w)}`)
            .join(", "),
      );
    }
    if (sheet.freeze) lines.push(`Freeze: ${sheet.freeze}`);
    return lines.join("\n");
  });
  if (content.names?.length) parts.push(["Names:", ...content.names.map((n) => `- ${n.name} = ${n.ref}`)].join("\n"));
  return parts.join("\n\n");
}

function imported(cell: WorkbookCell): Cell {
  if (cell.formula !== null) return cell.formula;
  const value = cell.value;
  if (value === null || typeof value === "boolean") return value;
  if (typeof value === "number") return Number.isFinite(value) ? value : "#NUM!";
  if (typeof value === "string") {
    const text = value.replace(CONTROL_ALL, "");
    return text.startsWith("=") || text.startsWith("'") ? `'${text}` : text;
  }
  return formatCell(value);
}

/**
 * A workbook read by `readCells` (with `serials`) as spreadsheet content: formulas kept, values,
 * number formats by runs down each column, and the names Excel's rules take. Not checked.
 */
export function workbookContent(book: Workbook): SpreadsheetContent {
  const sheets = book.sheets.map((sheet): Sheet => {
    const rows: Cell[][] = [];
    const runs = new Map<number, [string, number, number]>();
    const formats: [number, number, CellFormat][] = [];
    const close = (column: number) => {
      const run = runs.get(column);
      if (!run) return;
      runs.delete(column);
      const [number, top, bottom] = run;
      let cells = `${columnLetters(column)}${top}`;
      if (bottom !== top) cells += `:${columnLetters(column)}${bottom}`;
      formats.push([column, top, { cells, number }]);
    };
    for (const cell of sheet.cells) {
      const [row, column] = place(cell.ref) ?? [0, 0];
      while (rows.length < row) rows.push([]);
      const cells = rows[row - 1]!;
      while (cells.length < column) cells.push(null);
      cells[column - 1] = imported(cell);
      let run = runs.get(column);
      if (run && (run[0] !== cell.format || run[2] !== row - 1)) {
        close(column);
        run = undefined;
      }
      if (cell.format === null) continue;
      if (!run) runs.set(column, [cell.format, row, row]);
      else run[2] = row;
    }
    for (const column of [...runs.keys()]) close(column);
    formats.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
    const done: Sheet = { name: sheet.name, rows };
    if (formats.length) done.formats = formats.slice(0, MAX_FORMATS).map((f) => f[2]);
    return done;
  });
  const names: RangeName[] = [];
  const seen = new Set<string>();
  for (const defined of book.names) {
    const ref = nameRef(defined.ref);
    if (goodName(defined.name) && ref !== null && !seen.has(asciiLower(defined.name))) {
      seen.add(asciiLower(defined.name));
      names.push({ name: defined.name, ref });
    }
  }
  return names.length ? { sheets, names: names.slice(0, MAX_NAMES) } : { sheets };
}

/** How a list or a read names a draft's kind: `table`, `python code`. */
export function kindLabel(kind: string, language: string | null | undefined): string {
  return kind === CODE ? `${language} code` : kind;
}

const encoder = new TextEncoder();

function csvField(value: Cell): string {
  let text = showCell(value);
  if (typeof value === "string" && CSV_RISKY.some((c) => text.startsWith(c))) text = "'" + text;
  if (/[,"\r\n]/.test(text)) text = `"${text.replaceAll('"', '""')}"`;
  return text;
}

/** A table as CSV: UTF-8 with a byte order mark, CRLF line ends. */
export function toCsv(content: TableContent): Uint8Array {
  const lines: Cell[][] = [content.columns, ...content.rows];
  return encoder.encode("﻿" + lines.map((line) => line.map(csvField).join(",") + "\r\n").join(""));
}

const xml = (text: string) => text.replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;");
const attr = (text: string) => xml(text).replaceAll('"', "&quot;");
const HEAD = '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n';
const MAIN = "http://schemas.openxmlformats.org/spreadsheetml/2006/main";
const REL = "http://schemas.openxmlformats.org/officeDocument/2006/relationships";
const PACKAGE_REL = "http://schemas.openxmlformats.org/package/2006/relationships";
interface Style {
  number?: string;
  bold?: boolean;
  align?: string;
  fill?: string;
}

/** Each formatted cell's `row,column` and what its formats, applied in order, give it. */
export function cellStyles(sheet: Sheet): Map<string, Style> {
  const found = new Map<string, Style>();
  for (const entry of sheet.formats ?? []) {
    const [top, left, bottom, right] = corners(entry.cells);
    const { cells: _, ...given } = entry;
    for (let r = top; r <= bottom; r++) {
      for (let c = left; c <= right; c++) {
        const key = `${r},${c}`;
        found.set(key, { ...(found.get(key) ?? {}), ...given });
      }
    }
  }
  return found;
}

const BUILTIN_IDS = new Map(Object.entries(BUILTIN_FORMATS).map(([id, code]) => [code, Number(id)]));

class Styles {
  private readonly numbers = new Map<string, number>();
  private readonly fills = new Map<string, number>();
  private readonly xfs = new Map<string, number>([["0,0,0,", 0]]);
  private readonly xfXml: string[] = ['<xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/>'];

  index(style: Style): number {
    let numFmt = 0;
    if (style.number !== undefined) {
      numFmt = BUILTIN_IDS.get(style.number) ?? this.numbers.get(style.number) ?? 164 + this.numbers.size;
      if (!BUILTIN_IDS.has(style.number)) this.numbers.set(style.number, numFmt);
    }
    const font = style.bold ? 1 : 0;
    let fill = 0;
    if (style.fill !== undefined) {
      fill = this.fills.get(style.fill) ?? 2 + this.fills.size;
      this.fills.set(style.fill, fill);
    }
    const align = style.align ?? "";
    const key = `${numFmt},${font},${fill},${align}`;
    let at = this.xfs.get(key);
    if (at === undefined) {
      at = this.xfXml.length;
      this.xfs.set(key, at);
      const applied =
        (numFmt ? ' applyNumberFormat="1"' : "") +
        (font ? ' applyFont="1"' : "") +
        (fill ? ' applyFill="1"' : "") +
        (align ? ' applyAlignment="1"' : "");
      const body = align ? `><alignment horizontal="${align}"/></xf>` : "/>";
      this.xfXml.push(
        `<xf numFmtId="${numFmt}" fontId="${font}" fillId="${fill}" borderId="0" xfId="0"${applied}${body}`,
      );
    }
    return at;
  }

  xml(): string {
    const numFmts = this.numbers.size
      ? `<numFmts count="${this.numbers.size}">` +
        [...this.numbers].map(([code, id]) => `<numFmt numFmtId="${id}" formatCode="${attr(code)}"/>`).join("") +
        "</numFmts>"
      : "";
    const fills = [...this.fills.keys()]
      .map(
        (fill) =>
          `<fill><patternFill patternType="solid"><fgColor rgb="FF${fill.slice(1)}"/><bgColor indexed="64"/></patternFill></fill>`,
      )
      .join("");
    return (
      `<styleSheet xmlns="${MAIN}">${numFmts}` +
      '<fonts count="2"><font><sz val="11"/><name val="Calibri"/></font><font><b/><sz val="11"/><name val="Calibri"/></font></fonts>' +
      `<fills count="${2 + this.fills.size}"><fill><patternFill patternType="none"/></fill><fill><patternFill patternType="gray125"/></fill>${fills}</fills>` +
      '<borders count="1"><border><left/><right/><top/><bottom/><diagonal/></border></borders>' +
      '<cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs>' +
      `<cellXfs count="${this.xfXml.length}">${this.xfXml.join("")}</cellXfs>` +
      '<cellStyles count="1"><cellStyle name="Normal" xfId="0" builtinId="0"/></cellStyles></styleSheet>'
    );
  }
}

function xlsxCell(ref: string, value: Cell, style: number): string {
  const s = style ? ` s="${style}"` : "";
  if (value === null) return style ? `<c r="${ref}"${s}/>` : "";
  if (typeof value === "boolean") return `<c r="${ref}"${s} t="b"><v>${value ? 1 : 0}</v></c>`;
  if (typeof value === "number") return `<c r="${ref}"${s}><v>${String(value)}</v></c>`;
  if (value.startsWith("=")) return `<c r="${ref}"${s}><f>${xml(value.slice(1))}</f></c>`;
  const text = value.startsWith("'") ? value.slice(1) : value;
  return `<c r="${ref}"${s} t="inlineStr"><is><t xml:space="preserve">${xml(text)}</t></is></c>`;
}

function pane(freeze: string): string {
  const [row, column] = parseCellRef(freeze);
  const x = column - 1;
  const y = row - 1;
  const active = x && y ? "bottomRight" : y ? "bottomLeft" : "topRight";
  return (
    '<sheetViews><sheetView workbookViewId="0"><pane' +
    (x ? ` xSplit="${x}"` : "") +
    (y ? ` ySplit="${y}"` : "") +
    ` topLeftCell="${freeze}" activePane="${active}" state="frozen"/></sheetView></sheetViews>`
  );
}

function worksheet(sheet: Sheet, styles: Styles): string {
  const grid = new Map<number, Map<number, [Cell, number]>>();
  const at = (r: number) => {
    let row = grid.get(r);
    if (!row) grid.set(r, (row = new Map()));
    return row;
  };
  sheet.rows.forEach((row, r) => row.forEach((v, c) => at(r + 1).set(c + 1, [v, 0])));
  for (const [key, style] of cellStyles(sheet)) {
    const [r, c] = key.split(",").map(Number) as [number, number];
    const row = at(r);
    row.set(c, [row.get(c)?.[0] ?? null, styles.index(style)]);
  }
  const rows = [...grid.keys()]
    .sort((a, b) => a - b)
    .map((r) => {
      const cells = [...grid.get(r)!]
        .sort((a, b) => a[0] - b[0])
        .map(([c, [v, s]]) => xlsxCell(`${columnLetters(c)}${r}`, v, s))
        .join("");
      return cells ? `<row r="${r}">${cells}</row>` : "";
    })
    .join("");
  const views = sheet.freeze ? pane(sheet.freeze) : "";
  const widths = Object.entries(sheet.widths ?? {});
  const cols = widths.length
    ? "<cols>" +
      widths
        .map(([letters, width]) => {
          const n = columnNumber(letters);
          return `<col min="${n}" max="${n}" width="${String(width)}" customWidth="1"/>`;
        })
        .join("") +
      "</cols>"
    : "";
  return `${HEAD}<worksheet xmlns="${MAIN}">${views}${cols}<sheetData>${rows}</sheetData></worksheet>`;
}

/** A spreadsheet as an Excel workbook with live formulas (needs the optional peer fflate). */
export async function toXlsx(content: SpreadsheetContent): Promise<Uint8Array> {
  const fflate: typeof Fflate = await requires("fflate", () => import("fflate"));
  const n = content.sheets.length;
  const styles = new Styles();
  const sheets = content.sheets.map((sheet) => worksheet(sheet, styles));
  const names = content.names?.length
    ? "<definedNames>" +
      content.names.map((r) => `<definedName name="${attr(r.name)}">${xml(r.ref)}</definedName>`).join("") +
      "</definedNames>"
    : "";
  const parts: Record<string, string> = {
    "[Content_Types].xml":
      `${HEAD}<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">` +
      '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>' +
      '<Default Extension="xml" ContentType="application/xml"/>' +
      '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>' +
      '<Override PartName="/xl/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>' +
      content.sheets
        .map(
          (_, i) =>
            `<Override PartName="/xl/worksheets/sheet${i + 1}.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>`,
        )
        .join("") +
      "</Types>",
    "_rels/.rels":
      `${HEAD}<Relationships xmlns="${PACKAGE_REL}">` +
      `<Relationship Id="rId1" Type="${REL}/officeDocument" Target="xl/workbook.xml"/></Relationships>`,
    "xl/workbook.xml":
      `${HEAD}<workbook xmlns="${MAIN}" xmlns:r="${REL}"><sheets>` +
      content.sheets.map((s, i) => `<sheet name="${attr(s.name)}" sheetId="${i + 1}" r:id="rId${i + 1}"/>`).join("") +
      `</sheets>${names}<calcPr calcId="191029" fullCalcOnLoad="1"/></workbook>`,
    "xl/_rels/workbook.xml.rels":
      `${HEAD}<Relationships xmlns="${PACKAGE_REL}">` +
      content.sheets
        .map((_, i) => `<Relationship Id="rId${i + 1}" Type="${REL}/worksheet" Target="worksheets/sheet${i + 1}.xml"/>`)
        .join("") +
      `<Relationship Id="rId${n + 1}" Type="${REL}/styles" Target="styles.xml"/></Relationships>`,
    "xl/styles.xml": HEAD + styles.xml(),
  };
  sheets.forEach((xmlText, i) => (parts[`xl/worksheets/sheet${i + 1}.xml`] = xmlText));
  return fflate.zipSync(Object.fromEntries(Object.entries(parts).map(([name, text]) => [name, encoder.encode(text)])));
}

interface Exportable {
  kind?: string;
  language?: string | null;
  content: DraftContent;
}

/** A version as the file a host offers for download. */
export async function exportDraft(version: Exportable): Promise<DraftExport> {
  const kind = version.kind ?? DOCUMENT;
  if (kind === TABLE) {
    return { data: toCsv(version.content as TableContent), mediaType: "text/csv; charset=utf-8", extension: "csv" };
  }
  if (kind === SPREADSHEET) {
    return { data: await toXlsx(version.content as SpreadsheetContent), mediaType: XLSX_TYPE, extension: "xlsx" };
  }
  const data = encoder.encode(version.content as string);
  if (kind === CODE) {
    const extension = Object.hasOwn(EXTENSIONS, version.language ?? "") ? EXTENSIONS[version.language!]! : "txt";
    return { data, mediaType: "text/plain; charset=utf-8", extension };
  }
  return { data, mediaType: "text/markdown; charset=utf-8", extension: "md" };
}
