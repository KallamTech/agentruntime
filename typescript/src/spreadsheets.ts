// Spreadsheets as SQL tables (SPEC §34): each sheet of a host's xlsx and CSV files in an in-memory
// SQLite table with typed columns, read-only queries over the tables a run may read, and tools.

import type { DatabaseSync, SQLInputValue, StatementSync } from "node:sqlite";

import { tool } from "@langchain/core/tools";
import { z } from "zod";

import type { Configurable } from "./context.js";
import type { Cell, CellSheet, Workbook } from "./files/cells.js";
import { cellReferences, columnNumber, isAggregate } from "./files/formulas.js";
import { DEFAULT_LIMITS, type Limits } from "./files/limits.js";
import { type CellValue, formatCell, type Sheet } from "./files/sheets.js";
import { type EngineTool, ToolPolicy } from "./host.js";
import { ToolModule } from "./modules.js";
import { pyCollapse, pyFloatRepr, pyIsSpace, pyLen, pySlice, pyStrip } from "./py.js";
import { openSqlite, transaction } from "./search.js";

export const SPREADSHEETS_MODULE = "spreadsheets";
export const LIST_TABLES_TOOL = "list_spreadsheet_tables";
export const QUERY_TOOL = "query_spreadsheets";
export const READ_TOOL = "read_spreadsheet";
export const QUERY_LIMIT = 200;
export const MAX_QUERY_LIMIT = 2000;
export const CELL_CHARS = 1000;
export const SAMPLE_CHARS = 40;
export const SAMPLES = 3;
export const MAX_COLUMNS = 2000;
export const OVERVIEW_CELLS = 400;
export const SHEET_CELLS = 5000;
export const MAX_TOTALS = 40;
export const MAX_SECTIONS = 40;
export const MAX_NAMES_SHOWN = 100;
export const VALUE_CHARS = 200;
export const SECTION_CHARS = 120;

export const SPREADSHEET_GUIDANCE =
  "Spreadsheets can be queried with SQL. Call list_spreadsheet_tables first, then query_spreadsheets " +
  "against the table aliases it gives, quoting column names in double quotes exactly as listed. Let SQL " +
  "do the arithmetic (SUM, AVG, COUNT, GROUP BY) instead of reading rows and adding them up yourself. " +
  "A formula column holds the sheet's own results: use them rather than recomputing them. A sheet's own " +
  "total and subtotal rows are rows too: leave them out of sums. To see how an Excel sheet works out its " +
  "numbers (its formulas, its own totals, its named ranges), read it with read_spreadsheet, and quote a " +
  "total the file computes, by its cell, rather than recomputing it. Quote numbers exactly as the results " +
  "give them.";

const LIST_DESCRIPTION =
  "List the spreadsheet tables you can query: each sheet is a table, with its alias, its row count and " +
  "its columns (name, type, sample values and, for Excel, whether the column is a formula). Call this " +
  `before ${QUERY_TOOL}.`;

const QUERY_DESCRIPTION =
  "Run one read-only SQL query (SQLite: a SELECT or WITH statement) over the spreadsheet tables, " +
  `using the aliases ${LIST_TABLES_TOOL} gives and column names in double quotes exactly as listed. ` +
  `Returns the rows tab-separated, at most \`limit\` of them (default ${QUERY_LIMIT}, at most ${MAX_QUERY_LIMIT}).`;

const READ_DESCRIPTION =
  "Read an Excel workbook cell by cell: formulas with their results, number formats, named ranges, " +
  "and first each sheet's own totals (SUM, SUBTOTAL…). source: a file's id or a table alias from " +
  `${LIST_TABLES_TOOL}. sheet: one sheet in full; without it, an overview of every sheet.`;

const NUMBER_TEXT = /^[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?$|^[-+]?\.\d+$/;
const DATE_TEXT = /^\d{4}-\d{2}-\d{2}(?:[ T]\d{2}:\d{2}(?::\d{2})?)?$/;
const SQL_TYPES = { number: "REAL", boolean: "INTEGER", date: "TEXT", text: "TEXT", mixed: "TEXT" } as const;

export type ColumnType = "number" | "text" | "date" | "boolean" | "mixed";

/** A host's spreadsheet file. */
export interface SheetSource {
  id: string;
  title: string;
  kind: "xlsx" | "csv";
  data: () => Promise<Uint8Array> | Uint8Array;
}

export interface TableColumn {
  name: string;
  type: ColumnType;
  /** For an xlsx: `formula`, `value`, `mixed` or `empty` (§23); null for a CSV. */
  role: string | null;
  formula: string | null;
  samples: string[];
}

export interface TableInfo {
  alias: string;
  source: string;
  title: string;
  sheet: string;
  preamble: string[];
  columns: TableColumn[];
  rows: number;
  /** Rows past `limits.rows` were left out. */
  truncated: boolean;
}

export interface QueryResult {
  columns: string[];
  rows: unknown[][];
  truncated: boolean;
}

export interface QueryOptions {
  sources?: Iterable<string> | null;
  limit?: number;
}

export class SpreadsheetQueryError extends Error {
  override name = "SpreadsheetQueryError";
}

type Kind = "blank" | "number" | "date" | "boolean" | "text";
type Stored = number | string | null;

function classify(raw: CellValue | undefined, shown: string): [Kind, Stored] {
  if (raw === null || raw === undefined) return ["blank", null];
  if (typeof raw === "boolean") return ["boolean", raw ? 1 : 0];
  if (typeof raw === "number") return ["number", raw];
  if (raw instanceof Date) return ["date", shown];
  if (typeof raw === "string") {
    const text = pyStrip(raw);
    if (!text) return ["blank", null];
    if (NUMBER_TEXT.test(text)) return ["number", Number(text.replaceAll(",", ""))];
    if (DATE_TEXT.test(text)) return ["date", text];
  }
  return ["text", shown];
}

function asciiLower(text: string): string {
  return text.replace(/[A-Z]/g, (c) => c.toLowerCase());
}

/** Header names made distinct the way SQLite compares identifiers (ASCII letters folded). */
export function columnNames(header: readonly string[]): string[] {
  const seen = new Set<string>();
  return header.map((name) => {
    let candidate = name;
    for (let n = 2; seen.has(asciiLower(candidate)); n++) candidate = `${name} (${n})`;
    seen.add(asciiLower(candidate));
    return candidate;
  });
}

export function quoteName(name: string): string {
  return `"${name.replaceAll('"', '""')}"`;
}

/** `t_<id>_<sheet index>`, the id's ASCII letters lower-cased and every other character but digits and `_` made `_`. */
export function tableAlias(source: string, index: number): string {
  return `t_${asciiLower(source).replace(/[^a-z0-9_]/gu, "_")}_${index}`;
}

function cut(text: string, limit: number): string {
  return pyLen(text) > limit ? `${pySlice(text, 0, limit)}…` : text;
}

/** A value as the tools show it: whole numbers below 10¹⁶ plainly, other numbers as Python's `repr`. */
export function showValue(value: unknown): string {
  if (value === null || value === undefined) return "";
  if (typeof value === "bigint") return value.toString();
  if (typeof value === "number") {
    return Number.isInteger(value) && Math.abs(value) < 1e16 ? String(value) : pyFloatRepr(value);
  }
  if (value instanceof Uint8Array) return `<${value.length} bytes>`;
  return String(value);
}

interface Built {
  info: TableInfo;
  sqlTypes: string[];
  rows: Stored[][];
}

function buildTable(source: SheetSource, sheet: Sheet, maxRows: number): Built | null {
  const width = Math.min(sheet.header.length, MAX_COLUMNS);
  if (!width) return null;
  const names = columnNames(sheet.header.slice(0, width));
  const kept = sheet.rows.slice(0, maxRows);
  const cells = kept.map((row, r) => names.map((_, c) => classify(row[c], sheet.display[r]?.[c] ?? "")));
  const types = names.map((_, c): ColumnType => {
    const kinds = new Set(cells.map((row) => row[c]![0]).filter((k) => k !== "blank"));
    if (kinds.size > 1) return "mixed";
    return kinds.size ? ([...kinds][0] as ColumnType) : "text";
  });
  const rows = cells.map((row, r) =>
    row.map(([kind, value], c) => {
      if (kind === "blank") return null;
      return types[c] === "mixed" ? (sheet.display[r]?.[c] ?? "") : value;
    }),
  );
  const columns = names.map((name, c): TableColumn => {
    const formula = sheet.columnFormulas?.[c];
    const samples: string[] = [];
    for (const row of rows) {
      if (samples.length >= SAMPLES) break;
      const value = row[c];
      if (value === null || value === undefined) continue;
      const shown = cut(showValue(value), SAMPLE_CHARS);
      if (!samples.includes(shown)) samples.push(shown);
    }
    return {
      name,
      type: types[c]!,
      role: formula?.role ?? null,
      formula: formula?.formula_preview ?? null,
      samples,
    };
  });
  return {
    info: {
      alias: tableAlias(source.id, sheet.index),
      source: source.id,
      title: source.title,
      sheet: sheet.name,
      preamble: sheet.preamble.filter(Boolean),
      columns,
      rows: rows.length,
      truncated: sheet.rows.length > maxRows,
    },
    sqlTypes: types.map((t) => SQL_TYPES[t]),
    rows,
  };
}

function tablesNote(allowed: readonly TableInfo[]): string {
  return allowed.length ? `Tables: ${allowed.map((t) => t.alias).join(", ")}.` : "No tables are available.";
}

const ONE_STATEMENT = "Run one statement at a time.";
const READ_ONLY = "Only SELECT or WITH queries can be run.";

/**
 * The statement up to its `;`. Refuses a blank query, a second statement and any but SELECT and WITH;
 * comments, strings and quoted names are skipped.
 */
export function checkStatement(sql: string): string {
  const text = pyStrip(sql);
  let first: string | null = null;
  let end: number | null = null;
  let i = 0;
  while (i < text.length) {
    const c = text[i]!;
    if (text.startsWith("--", i)) {
      const stop = text.indexOf("\n", i);
      i = stop < 0 ? text.length : stop + 1;
      continue;
    }
    if (text.startsWith("/*", i)) {
      const stop = text.indexOf("*/", i + 2);
      i = stop < 0 ? text.length : stop + 2;
      continue;
    }
    if (pyIsSpace(c)) {
      i++;
      continue;
    }
    if (c === ";") {
      end ??= i;
      i++;
      continue;
    }
    if (end !== null) throw new SpreadsheetQueryError(ONE_STATEMENT);
    if (c === "'" || c === '"' || c === "`" || c === "[") {
      const close = c === "[" ? "]" : c;
      let j = i + 1;
      for (;;) {
        const stop = text.indexOf(close, j);
        if (stop < 0) {
          j = text.length;
          break;
        }
        j = stop + 1;
        if (close === "]" || text[j] !== close) break;
        j++;
      }
      first ??= "";
      i = j;
    } else if (/[A-Za-z_]/.test(c)) {
      let j = i + 1;
      while (j < text.length && /[A-Za-z0-9_$]/.test(text[j]!)) j++;
      first ??= text.slice(i, j);
      i = j;
    } else {
      first ??= "";
      i++;
    }
  }
  if (first === null) throw new SpreadsheetQueryError("Write a query.");
  if (!["select", "with"].includes(asciiLower(first))) throw new SpreadsheetQueryError(READ_ONLY);
  return end === null ? text : pyStrip(text.slice(0, end));
}

function sqlMessage(error: unknown, allowed: readonly TableInfo[]): string {
  const message = (error instanceof Error ? error.message : String(error))
    .split(" - should this be")[0]!
    // SQLite quotes the name in newer versions only; one text in every version.
    .replace(/^no such column: "(.*)"$/, "no such column: $1");
  return message.startsWith("no such table") ? `${message}. ${tablesNote(allowed)}` : message;
}

function plain(value: unknown): unknown {
  if (typeof value !== "bigint") return value;
  return value >= BigInt(Number.MIN_SAFE_INTEGER) && value <= BigInt(Number.MAX_SAFE_INTEGER)
    ? Number(value)
    : value.toString();
}

/** A host's spreadsheets as tables of an in-memory SQLite database, one per sheet. */
export class SheetTables {
  private readonly db: DatabaseSync;
  private readonly limits: Partial<Limits>;
  private readonly loaded = new Map<string, TableInfo[]>();
  private readonly kept = new Map<string, SheetSource>();

  constructor(options: { limits?: Partial<Limits> } = {}) {
    this.limits = options.limits ?? {};
    this.db = openSqlite(":memory:");
    this.db.exec("PRAGMA query_only = ON");
  }

  /** The §23 limits the tables read their files with. */
  get fileLimits(): Partial<Limits> {
    return this.limits;
  }

  private get maxRows(): number {
    return this.limits.rows ?? DEFAULT_LIMITS.rows;
  }

  /** Reads the source and (re)places its tables. Fails, keeping what was there, when it can't be read. */
  async load(source: SheetSource): Promise<TableInfo[]> {
    const { readSheets } = await import("./files/index.js");
    const data = await source.data();
    const sheets = await readSheets(data, source.kind, this.limits);
    const built = sheets.map((s) => buildTable(source, s, this.maxRows)).filter((b): b is Built => b !== null);
    for (const [id, infos] of this.loaded) {
      if (id === source.id) continue;
      const clash = infos.find((t) => built.some((b) => b.info.alias === t.alias));
      if (clash) throw new Error(`source "${source.id}" would share table names with source "${id}"`);
    }
    this.writing(() =>
      transaction(this.db, () => {
        this.drop(source.id);
        for (const { info, sqlTypes, rows } of built) {
          const columns = info.columns.map((c, i) => `${quoteName(c.name)} ${sqlTypes[i]}`);
          this.db.exec(`CREATE TABLE ${quoteName(info.alias)} (${columns.join(", ")})`);
          const insert = this.db.prepare(
            `INSERT INTO ${quoteName(info.alias)} VALUES (${info.columns.map(() => "?").join(", ")})`,
          );
          for (const row of rows) insert.run(...(row as SQLInputValue[]));
        }
      }),
    );
    this.loaded.delete(source.id);
    this.kept.delete(source.id);
    const infos = built.map((b) => b.info);
    this.loaded.set(source.id, infos);
    this.kept.set(source.id, source);
    return infos;
  }

  has(id: string): boolean {
    return this.loaded.has(id);
  }

  /** The loaded sources among `ids` (all for null), in load order. */
  sources(ids: Iterable<string> | null = null): SheetSource[] {
    const allowed = ids === null ? null : new Set(ids);
    return [...this.kept].filter(([id]) => allowed === null || allowed.has(id)).map(([, source]) => source);
  }

  remove(id: string): void {
    if (!this.loaded.has(id)) return;
    this.writing(() => transaction(this.db, () => this.drop(id)));
    this.loaded.delete(id);
    this.kept.delete(id);
  }

  /** The tables of the allowed sources (all for none), in the order the sources were loaded. */
  tables(options: { sources?: Iterable<string> | null } = {}): TableInfo[] {
    const allowed = options.sources == null ? null : new Set(options.sources);
    return [...this.loaded].filter(([id]) => !allowed || allowed.has(id)).flatMap(([, infos]) => infos);
  }

  /** Runs one read-only query over the allowed sources' tables. Refusals and SQL errors are `SpreadsheetQueryError`s. */
  query(sql: string, options: QueryOptions = {}): QueryResult {
    const limit = Math.min(Math.max(Math.trunc(options.limit ?? QUERY_LIMIT), 1), MAX_QUERY_LIMIT);
    const text = checkStatement(sql);
    const allowed = this.tables({ sources: options.sources });
    try {
      const plan = this.db.prepare(`EXPLAIN QUERY PLAN ${text}`).all() as { detail: string }[];
      if (plan.some((row) => row.detail === "RECURSIVE STEP")) {
        throw new SpreadsheetQueryError("Recursive queries can't be run.");
      }
      this.checkReads(text, allowed);
      const statement = this.db.prepare(text);
      statement.setReadBigInts(true);
      // Node before 22.16 has neither; rows then come as objects, and repeated column names merge.
      const older = statement as Partial<StatementSync>;
      const arrays = typeof older.setReturnArrays === "function" && typeof older.columns === "function";
      if (arrays) statement.setReturnArrays(true);
      const rows: unknown[][] = [];
      let columns = arrays ? statement.columns().map((c) => c.name) : null;
      for (const row of statement.iterate()) {
        if (rows.length > limit) break;
        if (arrays) rows.push((row as unknown as unknown[]).map(plain));
        else {
          columns ??= Object.keys(row);
          rows.push(Object.values(row).map(plain));
        }
      }
      const truncated = rows.length > limit;
      return { columns: columns ?? [], rows: rows.slice(0, limit), truncated };
    } catch (error) {
      if (error instanceof SpreadsheetQueryError) throw error;
      throw new SpreadsheetQueryError(sqlMessage(error, allowed));
    }
  }

  close(): void {
    this.db.close();
  }

  private checkReads(text: string, allowed: readonly TableInfo[]): void {
    const names = new Map(
      (
        this.db.prepare("SELECT name, rootpage FROM sqlite_schema WHERE type = 'table'").all() as Record<
          string,
          unknown
        >[]
      ).map((r) => [Number(r.rootpage), String(r.name)]),
    );
    names.set(1, "sqlite_schema");
    const ok = new Set(allowed.map((t) => t.alias));
    const ops = this.db.prepare(`EXPLAIN ${text}`).all() as { opcode: string; p2: number; p3: number }[];
    for (const op of ops) {
      if (op.opcode === "OpenWrite") throw new SpreadsheetQueryError(READ_ONLY);
      if (op.opcode === "VOpen") throw new SpreadsheetQueryError("Table-valued functions can't be used here.");
      if (op.opcode === "OpenRead") {
        const name = names.get(Number(op.p2));
        if (Number(op.p3) !== 0 || name === undefined || !ok.has(name)) {
          throw new SpreadsheetQueryError(`The table ${name ?? "read"} isn't available. ${tablesNote(allowed)}`);
        }
      }
    }
  }

  private drop(id: string): void {
    for (const info of this.loaded.get(id) ?? []) this.db.exec(`DROP TABLE IF EXISTS ${quoteName(info.alias)}`);
  }

  private writing(work: () => void): void {
    this.db.exec("PRAGMA query_only = OFF");
    try {
      work();
    } finally {
      this.db.exec("PRAGMA query_only = ON");
    }
  }
}

/** The tables as `list_spreadsheet_tables` shows them, then the sources that could not be read. */
export function formatTables(tables: readonly TableInfo[], failed: readonly [string, string][] = []): string {
  const parts = tables.map((t) => {
    const more = t.truncated ? ` (the first ${t.rows}; the sheet has more)` : "";
    const lines = [`${t.alias}: sheet "${t.sheet}" of "${t.title}", ${t.rows} rows${more}`];
    if (t.preamble.length) lines.push(`Above the table: ${t.preamble.map((p) => cut(p, 200)).join(" | ")}`);
    for (const c of t.columns) {
      let line = `- ${quoteName(c.name)} ${c.type}`;
      if (c.formula && (c.role === "formula" || c.role === "mixed")) {
        line += `, formula ${c.formula}${c.role === "mixed" ? " in some rows" : ""}`;
      }
      if (c.samples.length) line += `: ${c.samples.join(" | ")}`;
      lines.push(line);
    }
    return lines.join("\n");
  });
  for (const [title, message] of failed) parts.push(`"${title}" could not be read: ${message}`);
  return parts.length ? parts.join("\n\n") : "No spreadsheets are available.";
}

function cell(value: unknown): string {
  return cut(showValue(value).replace(/[\t\r\n]/g, " "), CELL_CHARS);
}

/** A result as `query_spreadsheets` shows it: tab-separated, header first. */
export function formatResult(result: QueryResult, limit: number): string {
  const lines = [result.columns.map(cell).join("\t"), ...result.rows.map((row) => row.map(cell).join("\t"))];
  if (!result.rows.length) lines.push("(no rows)");
  if (result.truncated) {
    lines.push(`(only the first ${limit} rows are shown; aggregate or narrow the query to see the rest)`);
  }
  return lines.join("\n");
}

// eslint-disable-next-line no-control-regex
const BREAKS = /\r\n|[\x00-\x1f\x7f]/g;
const REF = /^([A-Z]+)([0-9]+)$/;

/** A cell's value as `read_spreadsheet` shows it. */
export function cellText(value: CellValue): string {
  if (value === null || value === undefined) return "";
  if (typeof value === "boolean") return value ? "TRUE" : "FALSE";
  if (typeof value === "number") return showValue(value);
  if (typeof value === "string") {
    const text = cut(value.replace(BREAKS, " "), VALUE_CHARS);
    return text.startsWith("=") || text.startsWith("'") ? `'${text}` : text;
  }
  return formatCell(value);
}

function place(ref: string): [number, number] {
  const m = REF.exec(ref)!;
  return [Number(m[2]), columnNumber(m[1]!)];
}

function shown(cell: Cell): string {
  if (cell.formula === null) return `${cell.ref} ${cellText(cell.value)}`;
  const cached = cell.value === null ? "" : ` [${cellText(cell.value)}]`;
  return `${cell.ref} ${cut(cell.formula, VALUE_CHARS)}${cached}`;
}

export type TotalHint = "grand total" | "column subtotal" | "row total" | null;
const RANK: Record<string, number> = { "grand total": 0, "column subtotal": 1, "row total": 2, null: 3 };

/**
 * The cells whose formula aggregates, with a hint from the shape of what they read: grand totals
 * first, then column subtotals, row totals and the rest, each by row and column.
 */
export function sheetTotals(cells: readonly Cell[]): [Cell, TotalHint][] {
  if (!cells.length) return [];
  const last = cells.reduce((n, c) => Math.max(n, place(c.ref)[0]), 0);
  const found: [number, number, number, Cell, TotalHint][] = [];
  for (const cell of cells) {
    if (!cell.formula || !isAggregate(cell.formula)) continue;
    const refs = cellReferences(cell.formula);
    const rows = new Set(refs.map(([r]) => r));
    const columns = new Set(refs.map(([, c]) => c));
    const [row, column] = place(cell.ref);
    let hint: TotalHint = null;
    if (refs.length >= 2 && columns.size === 1 && rows.size > 1)
      hint = row === last ? "grand total" : "column subtotal";
    else if (refs.length >= 2 && rows.size === 1 && columns.size > 1) hint = "row total";
    found.push([RANK[String(hint)]!, row, column, cell, hint]);
  }
  found.sort((a, b) => a[0] - b[0] || a[1] - b[1] || a[2] - b[2]);
  return found.map((f) => [f[3], f[4]]);
}

/**
 * Text cells in column A alone on their row, with column A empty for the next three rows and some
 * other cell in them: the headings of blocks of rows.
 */
export function sheetSections(cells: readonly Cell[]): [string, string][] {
  const filled = new Map<number, number>();
  const inA = new Set<number>();
  const beside = new Set<number>();
  for (const cell of cells) {
    const [row, column] = place(cell.ref);
    filled.set(row, (filled.get(row) ?? 0) + 1);
    (column === 1 ? inA : beside).add(row);
  }
  const found: [string, string][] = [];
  for (const cell of cells) {
    const [row, column] = place(cell.ref);
    if (column !== 1 || cell.formula !== null || typeof cell.value !== "string") continue;
    const text = pyCollapse(cell.value);
    if (!text || filled.get(row)! > 1) continue;
    const below = [row + 1, row + 2, row + 3];
    if (below.some((r) => inA.has(r)) || !below.some((r) => beside.has(r))) continue;
    found.push([cell.ref, cut(text, SECTION_CHARS)]);
  }
  return found;
}

const count = (n: number, noun: string) => (n === 1 ? `${n} ${noun}` : `${n} ${noun}s`);

/**
 * A workbook as `read_spreadsheet` shows it: every sheet within a shared cell budget, or the sheet
 * `focus` in full.
 */
export function formatWorkbook(
  title: string,
  book: Workbook,
  focus: CellSheet | null = null,
  aliases: ReadonlyMap<number, string> = new Map(),
): string {
  let budget = focus === null ? OVERVIEW_CELLS : SHEET_CELLS;
  const parts = [`"${title}": ${count(book.sheets.length, "sheet")}.`];
  for (const sheet of focus === null ? book.sheets : [focus]) {
    const alias = aliases.get(sheet.index);
    const head = `Sheet "${sheet.name}"` + (alias ? ` (table ${alias})` : "");
    if (!sheet.cells.length) {
      parts.push(`${head}: no cells.`);
      continue;
    }
    const lines = [`${head}, ${count(sheet.cells.length, "cell")}.`];
    const totals = sheetTotals(sheet.cells);
    if (totals.length) {
      lines.push("Totals:");
      for (const [cell, hint] of totals.slice(0, MAX_TOTALS))
        lines.push(`- ${shown(cell)}` + (hint ? `: ${hint}` : ""));
      if (totals.length > MAX_TOTALS) lines.push(`(${totals.length - MAX_TOTALS} more totals)`);
    }
    const sections = sheetSections(sheet.cells);
    if (sections.length) {
      const listed = sections.slice(0, MAX_SECTIONS).map(([ref, text]) => `${ref} ${text}`);
      if (sections.length > MAX_SECTIONS) listed.push(`(${sections.length - MAX_SECTIONS} more)`);
      lines.push("Sections: " + listed.join(" | "));
    }
    const take = Math.min(budget, sheet.cells.length);
    budget -= take;
    const formats = new Map(sheet.cells.map((c) => [place(c.ref).join(","), c.format]));
    const rows: string[][] = [];
    let lastRow: number | null = null;
    for (const cell of sheet.cells.slice(0, take)) {
      const [row, column] = place(cell.ref);
      let text = shown(cell);
      if (cell.format !== null && formats.get(`${row - 1},${column}`) !== cell.format) text += ` (${cell.format})`;
      if (row !== lastRow) {
        rows.push([]);
        lastRow = row;
      }
      rows[rows.length - 1]!.push(text);
    }
    if (rows.length) lines.push("Cells:", ...rows.map((r) => r.join(" | ")));
    const rest = sheet.cells.length - take;
    if (rest && focus === null) lines.push(`(${rest} cells not shown: read_spreadsheet with sheet "${sheet.name}")`);
    else if (rest) lines.push(`(${rest} cells not shown${alias ? `; query ${alias} for the rest` : ""})`);
    parts.push(lines.join("\n"));
  }
  if (book.names.length) {
    const lines = ["Names:"];
    for (const n of book.names.slice(0, MAX_NAMES_SHOWN)) {
      const local = n.sheet !== null ? ` (sheet "${n.sheet}")` : "";
      lines.push(`- ${n.name}${local} = ${cut(n.ref, VALUE_CHARS)}`);
    }
    if (book.names.length > MAX_NAMES_SHOWN) lines.push(`(${book.names.length - MAX_NAMES_SHOWN} more names)`);
    parts.push(lines.join("\n"));
  }
  return parts.join("\n\n");
}

/**
 * The source `given` names, by its id or a table alias (`t_<id>_<n>`), and the sheet index an
 * alias names.
 */
export function findSource(sources: readonly SheetSource[], given: string): [SheetSource, number | null] | null {
  const text = pyStrip(given);
  const byId = sources.find((s) => s.id === text);
  if (byId) return [byId, null];
  const lower = asciiLower(text);
  for (const source of sources) {
    const prefix = tableAlias(source.id, 0).slice(0, -1);
    const rest = lower.slice(prefix.length);
    if (lower.startsWith(prefix) && /^[0-9]{1,9}$/.test(rest)) return [source, Number(rest)];
  }
  return null;
}

type Sources = readonly SheetSource[] | null | undefined;

export interface SpreadsheetModuleOptions {
  /** The sources a run may read; when it gives null: the listed ones, or all without `list`. */
  sources?: (configurable: Configurable) => Iterable<string> | null | undefined;
  /** The run's sources (none: no list), loaded before a call when they aren't yet. */
  list?: (configurable: Configurable) => Sources | Promise<Sources>;
}

function argText(args: unknown, key: string): string {
  const value = args && typeof args === "object" ? (args as Record<string, unknown>)[key] : undefined;
  return pySlice(String(value ?? ""), 0, 80);
}

/** The `spreadsheets` module: `list_spreadsheet_tables`, `query_spreadsheets` and `read_spreadsheet`. */
export function spreadsheetModule(tables: SheetTables, options: SpreadsheetModuleOptions = {}): ToolModule {
  let queue: Promise<unknown> = Promise.resolve();

  const prepare = async (
    configurable: Configurable,
  ): Promise<{ allowed: string[] | null; failed: [string, string][] }> => {
    const listed = (await options.list?.(configurable)) ?? null;
    const failed: [string, string][] = [];
    if (listed) {
      const loading = queue.then(async () => {
        for (const source of listed) {
          if (tables.has(source.id)) continue;
          try {
            await tables.load(source);
          } catch (error) {
            failed.push([source.title, error instanceof Error ? error.message : String(error)]);
          }
        }
      });
      queue = loading.catch(() => undefined);
      await loading;
    }
    const given = options.sources?.(configurable);
    const allowed = given != null ? [...given] : listed ? listed.map((s) => s.id) : null;
    return { allowed, failed };
  };

  const listTool = (configurable: Configurable): EngineTool =>
    tool(
      async () => {
        const { allowed, failed } = await prepare(configurable);
        return formatTables(tables.tables({ sources: allowed }), failed);
      },
      { name: LIST_TABLES_TOOL, description: LIST_DESCRIPTION, schema: z.object({}) },
    ) as unknown as EngineTool;

  const queryTool = (configurable: Configurable): EngineTool =>
    tool(
      async ({ sql, limit }: { sql: string; limit?: number | null }) => {
        const { allowed } = await prepare(configurable);
        const rows = Math.min(Math.max(Math.trunc(limit ?? QUERY_LIMIT), 1), MAX_QUERY_LIMIT);
        try {
          return formatResult(tables.query(sql, { sources: allowed, limit: rows }), rows);
        } catch (error) {
          if (error instanceof SpreadsheetQueryError) return `The query failed: ${error.message}`;
          throw error;
        }
      },
      {
        name: QUERY_TOOL,
        description: QUERY_DESCRIPTION,
        schema: z.object({
          sql: z.string().describe("One SQLite SELECT or WITH statement."),
          limit: z
            .number()
            .int()
            .nullish()
            .describe(`The most rows to return (default ${QUERY_LIMIT}, at most ${MAX_QUERY_LIMIT}).`),
        }),
      },
    ) as unknown as EngineTool;

  const readTool = (configurable: Configurable): EngineTool =>
    tool(
      async ({ source, sheet }: { source: string; sheet?: string | null }) => {
        const { readCells, FileError } = await import("./files/index.js");
        const { allowed } = await prepare(configurable);
        const visible = tables.tables({ sources: allowed });
        const found = findSource(tables.sources(allowed), source);
        if (!found) return `No spreadsheet "${pyStrip(source)}". ${tablesNote(visible)}`;
        const [chosen, index] = found;
        const own = visible.filter((t) => t.source === chosen.id);
        if (chosen.kind !== "xlsx") {
          const query = own.length ? `Query ${own[0]!.alias}` : "Query it";
          return `"${chosen.title}" is a CSV file, so it has no formulas. ${query} with ${QUERY_TOOL}.`;
        }
        let book: Workbook;
        try {
          book = await readCells(await chosen.data(), tables.fileLimits);
        } catch (error) {
          if (error instanceof FileError) return `"${chosen.title}" could not be read: ${error.message}`;
          throw error;
        }
        const aliases = new Set(own.map((t) => t.alias));
        const named = new Map(
          book.sheets
            .filter((s) => aliases.has(tableAlias(chosen.id, s.index)))
            .map((s) => [s.index, tableAlias(chosen.id, s.index)]),
        );
        let focus: CellSheet | null = null;
        const wanted = pyStrip(sheet ?? "");
        if (wanted) {
          const key = asciiLower(wanted);
          focus = book.sheets.find((s) => asciiLower(s.name) === key) ?? null;
          if (!focus) {
            const names = book.sheets.map((s) => `"${s.name}"`).join(", ");
            return `No sheet "${wanted}" in "${chosen.title}"; the sheets are ${names}.`;
          }
        } else if (index !== null) focus = book.sheets.find((s) => s.index === index) ?? null;
        return formatWorkbook(chosen.title, book, focus, named);
      },
      {
        name: READ_TOOL,
        description: READ_DESCRIPTION,
        schema: z.object({
          source: z.string().describe("A file's id, or a table alias."),
          sheet: z.string().nullish().describe("A sheet's name, to see it in full."),
        }),
      },
    ) as unknown as EngineTool;

  const all = [LIST_TABLES_TOOL, QUERY_TOOL, READ_TOOL];
  return new ToolModule({
    name: SPREADSHEETS_MODULE,
    build: (request) => [
      listTool(request.configurable),
      queryTool(request.configurable),
      readTool(request.configurable),
    ],
    policy: new ToolPolicy({ repeatFree: all, concurrent: all }),
    labels: {
      [LIST_TABLES_TOOL]: () => "Listing spreadsheet tables",
      [QUERY_TOOL]: () => "Querying spreadsheets",
      [READ_TOOL]: (args) => `Reading spreadsheet ${argText(args, "source")}`,
    },
  });
}
