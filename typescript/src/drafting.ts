// Drafting (SPEC §33, §36): long documents, tables, spreadsheets and programs the agent writes as
// versioned drafts instead of in the chat, and edits the user accepts or rejects while a document or
// program is open.

import type { DatabaseSync, SQLInputValue } from "node:sqlite";

import { tool } from "@langchain/core/tools";
import { z } from "zod";

import { checked, type CodeLimits, DEFAULT_LIMITS, formatResult, LANGUAGES, type Sandbox } from "./code/core.js";
import type { Configurable } from "./context.js";
import {
  applyGridEdit,
  type CellPatch,
  checkContent,
  checkLanguage,
  CODE,
  DOCUMENT,
  type DraftContent,
  DraftError,
  formatSpreadsheet,
  formatTable,
  type GridEdit,
  KINDS,
  kindLabel,
  type Sheet,
  SPREADSHEET,
  type SpreadsheetContent,
  TABLE,
  type TableContent,
  TEXT_KINDS,
  unknownKind,
  workbookContent,
} from "./draft-kinds.js";
import { scope } from "./engine-context.js";
import type { Limits } from "./files/limits.js";
import { type EngineTool, ToolPolicy } from "./host.js";
import { ToolModule } from "./modules.js";
import { inTransaction, type PgClient, type PgPool, pgText, query, setupTables } from "./pg.js";
import { pyCollapse, pyLen, pySlice, pyStrip } from "./py.js";
import { openSqlite, transaction } from "./search.js";
import { findSource, type SheetSource } from "./spreadsheets.js";

export { DraftError } from "./draft-kinds.js";

export const MAX_DRAFT_CHARS = 200000;
export const MAX_TITLE_CHARS = 200;
export const MAX_DESCRIPTION_CHARS = 300;
export const LIST_LIMIT = 50;
export const DRAFTS_TABLE = "kare_drafts";
export const VERSIONS_TABLE = "kare_draft_versions";
export const PROPOSALS_TABLE = "kare_draft_proposals";
export const DRAFTING_MODULE = "drafting";
export const WRITE_DRAFT = "write_draft";
export const EDIT_DRAFT = "edit_draft";
export const READ_DRAFT = "read_draft";
export const LIST_DRAFTS = "list_drafts";
export const RUN_DRAFT = "run_draft";
export const OPERATIONS = ["replace", "append", "replace_selection"] as const;
export const ALL_OPERATIONS = ["replace", "append", "replace_selection", "append_rows", "set_cells", "format"] as const;

export type Operation = (typeof OPERATIONS)[number];
export type Position = "start" | "end";

export const DRAFTING_GUIDANCE =
  "Write long documents (memos, letters, contracts, reports) as drafts: create one with " +
  "write_draft and change it with edit_draft, never in the chat. Your chat reply stays brief, a " +
  "sentence or two on what you wrote or changed, and never contains the draft's body or a " +
  "section-by-section outline of it. Draft content is markdown: each heading, paragraph and list " +
  "on its own lines, blocks separated by a blank line. Use replace with the full document to " +
  "rewrite it and append to add to its start or end. When the user has a draft open, your edits " +
  "to it are proposals the user accepts or rejects, and replace_selection replaces the text they " +
  "selected. The draft content you are shown is its current state: an earlier edit that isn't in " +
  "it was rejected or lost, so propose it again rather than telling the user to look for a " +
  "pending change. A question about the open draft is answered in the chat, without editing it." +
  " Tables, spreadsheets and programs are drafts too: write_draft with kind table (columns and" +
  " rows), spreadsheet (sheets of rows of cells; a cell that starts with = is a formula such as" +
  " =SUM(B2:B9), which stays live in the workbook the user downloads) or code (the source and its" +
  " language). Change a table or spreadsheet with set_cells or append_rows, or replace it whole;" +
  " those edits apply at once. A spreadsheet's look (number formats, bold, alignment, fill, column" +
  " widths, frozen panes) and its named ranges are set with format.";

export const WRITE_DESCRIPTION =
  "Create a draft the user reads beside the chat: a long document (memo, letter, contract, " +
  "report), a table, a spreadsheet or a program. kind: document (the default; content is the " +
  "whole document in markdown), table (columns and rows), spreadsheet (sheets, each a name and " +
  "rows of cells; a cell that starts with = is a formula; formats, widths and freeze set its look) " +
  "or code (content is the source, language its language). Don't repeat the content in your reply.";

export const FROM_FILE =
  " from_file starts a spreadsheet from an Excel file (its id or a table alias): its formulas, values," +
  " number formats and named ranges.";

export const EDIT_DESCRIPTION =
  "Change a draft. A document or code: replace (content is the whole new text), append " +
  "(content is added at position start or end) or replace_selection (content replaces the text " +
  "the user selected in the open draft); edits to the draft the user has open are proposed to " +
  "them to accept or reject, others apply at once. A table or spreadsheet: replace (columns and " +
  "rows, or sheets), append_rows (rows added at the end of the table, or of sheet) or set_cells " +
  "(cells: in a table by row number and column name, in a spreadsheet by reference such as B4 " +
  "on sheet, the first when absent) or format (formats, widths, freeze on sheet, and names); these " +
  "apply at once. Give a short description of the change.";

export const READ_DESCRIPTION =
  "Read a draft: its latest version, or an earlier one by number. A table or spreadsheet comes " +
  "as a grid with row numbers (and a spreadsheet's column letters), formulas as written.";

export const LIST_DESCRIPTION = "List the drafts: id, title, kind and latest version, most recently changed first.";

export const RUN_DESCRIPTION =
  "Run a code draft in the sandbox and get back what it printed: its latest version, or an " +
  "earlier one by number. It runs sealed off: no files, no network.";

export interface Selection {
  /** Code points into the base version's content. */
  start: number;
  end: number;
}

export interface ComposeSelection extends Selection {
  /** The selected text, as the user saw it. */
  text: string;
}

/** The draft the user has open, and what they selected in it. */
export interface Compose {
  draft: string;
  selection?: ComposeSelection | null;
}

export interface Edit {
  operation: Operation;
  content: string;
  /** For append; default end. */
  position?: Position | null;
  /** For replace_selection. */
  selection?: Selection | null;
}

export interface DraftEdit extends Omit<Edit, "operation" | "content"> {
  operation: string;
  /** A document's or code's; empty for the other kinds. */
  content?: string;
  description?: string;
  /** A table's, for replace. */
  columns?: unknown[] | null;
  /** A table's for replace; the rows append_rows adds. */
  rows?: unknown[] | null;
  /** A spreadsheet's, for replace: `[{name, rows}]`. */
  sheets?: unknown[] | null;
  /** The sheet append_rows and set_cells change; the first when absent. */
  sheet?: string | null;
  /** For set_cells. */
  cells?: CellPatch[] | null;
  /** For format: `{cells, number?, bold?, align?, fill?}` added to the sheet's formats. */
  formats?: unknown[] | null;
  /** For format: column letters to widths; a null width removes one. */
  widths?: Record<string, unknown> | null;
  /** For format: the cell the sheet's panes freeze above and left of; A1 unfreezes. */
  freeze?: string | null;
  /** For replace, the workbook's `{name, ref}`; for format, names set (a null ref removes one). */
  names?: unknown[] | null;
}

export interface DraftVersion {
  draft: string;
  version: number;
  title: string;
  /** Markdown or source text; `{columns, rows}` for a table, `{sheets}` for a spreadsheet. */
  content: DraftContent;
  description: string;
  by: string;
  /** ISO 8601, UTC, milliseconds. */
  at: string;
  kind: string;
  /** A code draft's; null for the other kinds. */
  language: string | null;
}

export interface DraftInfo {
  id: string;
  title: string;
  version: number;
  updated: string;
  by: string;
  kind: string;
  language: string | null;
}

export interface CreateOptions {
  /** document (default), code, table or spreadsheet. */
  kind?: string;
  /** A code draft's language. */
  language?: string | null;
}

export interface VersionInfo {
  version: number;
  description: string;
  by: string;
  at: string;
}

export interface Proposal {
  id: string;
  draft: string;
  /** The version it was proposed on. */
  base: number;
  operation: Operation;
  position: Position | null;
  selection: Selection | null;
  content: string;
  description: string;
  by: string;
  at: string;
}

function cleanTitle(title: string): string {
  const clean = pyCollapse(title);
  if (!clean) throw new DraftError("A draft needs a title.");
  if (pyLen(clean) > MAX_TITLE_CHARS) throw new DraftError(`A title is limited to ${MAX_TITLE_CHARS} characters.`);
  return clean;
}

function cleanDescription(description: string | null | undefined): string {
  return pyStrip(pySlice(pyCollapse(description ?? ""), 0, MAX_DESCRIPTION_CHARS));
}

function cleanBy(by: string): string {
  const who = pyStrip(by);
  if (!who) throw new DraftError("An edit needs someone who made it.");
  return who;
}

function checkText(content: string): string {
  if (!pyStrip(content)) throw new DraftError("The draft would be empty.");
  const n = pyLen(content);
  if (n > MAX_DRAFT_CHARS)
    throw new DraftError(`A draft is limited to ${MAX_DRAFT_CHARS} characters; this one would have ${n}.`);
  return content;
}

const trimBreaksEnd = (text: string) => text.replace(/[\r\n]+$/, "");
const trimBreaksStart = (text: string) => text.replace(/^[\r\n]+/, "");

/** The content `edit` makes of `content`; throws a DraftError when it can't apply. */
export function applyEdit(content: string, edit: Edit): string;
export function applyEdit(content: DraftContent, edit: DraftEdit, kind?: string): DraftContent;
export function applyEdit(content: DraftContent, edit: DraftEdit, kind: string = DOCUMENT): DraftContent {
  if (!TEXT_KINDS.includes(kind)) {
    return applyGridEdit(kind, content as TableContent | SpreadsheetContent, edit as GridEdit);
  }
  return applyTextEdit(content as string, { ...edit, content: edit.content ?? "" } as Edit);
}

function applyTextEdit(content: string, edit: Edit): string {
  const { operation } = edit;
  if (!(OPERATIONS as readonly string[]).includes(operation)) {
    throw new DraftError(`Unknown operation ${String(operation)}: use replace, append or replace_selection.`);
  }
  if (operation === "replace_selection") {
    const selection = edit.selection;
    if (!selection) throw new DraftError("replace_selection needs a selection.");
    const { start, end } = selection;
    const n = pyLen(content);
    if (!Number.isInteger(start) || !Number.isInteger(end) || start < 0 || start > end || end > n) {
      throw new DraftError(`The selection ${start} to ${end} is outside the draft, which has ${n} characters.`);
    }
    return checkText(pySlice(content, 0, start) + edit.content + pySlice(content, end));
  }
  if (!pyStrip(edit.content)) throw new DraftError("The content is empty.");
  if (operation === "replace") return checkText(edit.content);
  const position = edit.position ?? "end";
  if (position !== "start" && position !== "end") throw new DraftError("position is start or end.");
  if (!pyStrip(content)) return checkText(edit.content);
  const [first, second] = position === "end" ? [content, edit.content] : [edit.content, content];
  return checkText(`${trimBreaksEnd(first)}\n\n${trimBreaksStart(second)}`);
}

/** `at` as stored: ISO 8601 in UTC with milliseconds. */
export function isoTime(at: Date): string {
  return at.toISOString();
}

type Row = Record<string, SQLInputValue>;

const ID = /^[0-9]+$/;

function rowId(id: string): number | null {
  const text = pyStrip(String(id));
  return ID.test(text) && Number.isSafeInteger(Number(text)) ? Number(text) : null;
}

export interface DraftStoreOptions {
  /** The time each version and proposal is stamped with; default the system clock. */
  clock?: () => Date;
}

export interface DraftListOptions {
  /** The drafts that may be listed; all when null or absent. */
  drafts?: Iterable<string> | null;
}

type Awaitable<T> = T | Promise<T>;

/**
 * Where drafts are kept (SPEC §33.1): `SqliteDraftStore`, `PostgresDraftStore` or a host's own. Each
 * method may return its value or a promise of it.
 */
export interface DraftStore {
  create(
    title: string,
    content: unknown,
    by: string,
    description?: string,
    options?: CreateOptions,
  ): Awaitable<DraftVersion>;
  list(options?: DraftListOptions): Awaitable<DraftInfo[]>;
  get(id: string, version?: number | null): Awaitable<DraftVersion | null>;
  versions(id: string): Awaitable<VersionInfo[]>;
  apply(id: string, edit: DraftEdit, by: string): Awaitable<DraftVersion>;
  propose(id: string, edit: DraftEdit, by: string): Awaitable<Proposal>;
  pending(id: string): Awaitable<Proposal[]>;
  decide(proposalId: string, accept: boolean, by: string): Awaitable<DraftVersion | null>;
  rename(id: string, title: string): Awaitable<void>;
  remove(id: string): Awaitable<boolean>;
}

interface NewDraft {
  title: string;
  content: DraftContent;
  by: string;
  description: string;
  kind: string;
  language: string | null;
}

function newDraft(title: string, content: unknown, by: string, description: string, options: CreateOptions): NewDraft {
  const kind = options.kind ?? DOCUMENT;
  if (!(KINDS as readonly string[]).includes(kind)) throw new DraftError(unknownKind(kind));
  const clean = cleanTitle(title);
  const who = cleanBy(by);
  let kept: DraftContent;
  if (TEXT_KINDS.includes(kind)) {
    if (typeof content !== "string" || !pyStrip(content)) throw new DraftError("The content is empty.");
    kept = checkText(content);
  } else kept = checkContent(kind, content);
  const language = kind === CODE ? checkLanguage(options.language) : null;
  return { title: clean, content: kept, by: who, description: cleanDescription(description), kind, language };
}

function proposed(
  base: DraftVersion,
  edit: DraftEdit,
): { position: Position | null; selection: Selection | null; description: string } {
  if (!TEXT_KINDS.includes(base.kind)) {
    throw new DraftError(`Edits to a ${base.kind} apply at once; they aren't proposed.`);
  }
  applyEdit(base.content, edit);
  return {
    position: edit.operation === "append" ? (edit.position ?? "end") : null,
    selection:
      edit.operation === "replace_selection" && edit.selection
        ? { start: edit.selection.start, end: edit.selection.end }
        : null,
    description: cleanDescription(edit.description),
  };
}

function moved(proposal: Proposal, current: DraftVersion): boolean {
  return proposal.selection !== null && proposal.base !== current.version;
}

function checkSelection(proposal: Proposal, before: DraftVersion | null, current: DraftVersion): void {
  const { start, end } = proposal.selection ?? { start: 0, end: 0 };
  if (!before || pySlice(before.content as string, start, end) !== pySlice(current.content as string, start, end)) {
    throw new DraftError(
      `Draft ${proposal.draft} changed since proposal ${proposal.id} and the selected text is no longer where it was. Propose the edit again.`,
    );
  }
}

type Fields = Record<string, unknown>;

function versionOf(draft: string, row: Fields): DraftVersion {
  const kind = row.kind as string;
  return {
    draft,
    version: Number(row.version),
    title: row.title as string,
    content: TEXT_KINDS.includes(kind)
      ? (row.content as string)
      : (JSON.parse(row.content as string) as TableContent | SpreadsheetContent),
    description: row.description as string,
    by: row.by as string,
    at: row.at as string,
    kind,
    language: (row.language as string | null) ?? null,
  };
}

function infoOf(r: Fields): DraftInfo {
  return {
    id: String(r.id),
    title: r.title as string,
    version: Number(r.version),
    updated: r.at as string,
    by: r.by as string,
    kind: r.kind as string,
    language: (r.language as string | null) ?? null,
  };
}

function proposalOf(row: Fields): Proposal {
  return {
    id: String(row.id),
    draft: String(row.draft),
    base: Number(row.base),
    operation: row.operation as Operation,
    position: (row.position as Position | null) ?? null,
    selection: row.sel_start === null ? null : { start: Number(row.sel_start), end: Number(row.sel_end) },
    content: row.content as string,
    description: row.description as string,
    by: row.by as string,
    at: row.at as string,
  };
}

function noDraft(id: string): DraftError {
  return new DraftError(`No draft ${pyStrip(String(id))}.`);
}

/** Drafts, their versions and the edits proposed to them, in a SQLite file. */
export class SqliteDraftStore implements DraftStore {
  private readonly db: DatabaseSync;
  private readonly clock: () => Date;

  constructor(path: string, options: DraftStoreOptions = {}) {
    this.clock = options.clock ?? (() => new Date());
    this.db = openSqlite(path);
    this.db.exec(`
      CREATE TABLE IF NOT EXISTS ${DRAFTS_TABLE} (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        title TEXT NOT NULL,
        version INTEGER NOT NULL,
        kind TEXT NOT NULL DEFAULT 'document',
        language TEXT
      );
      CREATE TABLE IF NOT EXISTS ${VERSIONS_TABLE} (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        draft INTEGER NOT NULL,
        version INTEGER NOT NULL,
        content TEXT NOT NULL,
        description TEXT NOT NULL,
        by TEXT NOT NULL,
        at TEXT NOT NULL,
        UNIQUE (draft, version)
      );
      CREATE TABLE IF NOT EXISTS ${PROPOSALS_TABLE} (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        draft INTEGER NOT NULL,
        base INTEGER NOT NULL,
        operation TEXT NOT NULL,
        position TEXT,
        sel_start INTEGER,
        sel_end INTEGER,
        content TEXT NOT NULL,
        description TEXT NOT NULL,
        by TEXT NOT NULL,
        at TEXT NOT NULL
      );
      CREATE INDEX IF NOT EXISTS ${PROPOSALS_TABLE}_draft ON ${PROPOSALS_TABLE} (draft);
    `);
    const have = (this.db.prepare(`PRAGMA table_info(${DRAFTS_TABLE})`).all() as Row[]).map((r) => r.name);
    if (!have.includes("kind")) {
      this.db.exec(`
        ALTER TABLE ${DRAFTS_TABLE} ADD COLUMN kind TEXT NOT NULL DEFAULT 'document';
        ALTER TABLE ${DRAFTS_TABLE} ADD COLUMN language TEXT;
      `);
    }
  }

  private now(): string {
    return isoTime(this.clock());
  }

  /** A new draft at version 1. */
  create(title: string, content: unknown, by: string, description = "", options: CreateOptions = {}): DraftVersion {
    const {
      title: clean,
      content: kept,
      by: who,
      description: note,
      kind,
      language,
    } = newDraft(title, content, by, description, options);
    const at = this.now();
    return transaction(this.db, () => {
      const id = Number(
        this.db
          .prepare(`INSERT INTO ${DRAFTS_TABLE} (title, version, kind, language) VALUES (?, 1, ?, ?)`)
          .run(clean, kind, language).lastInsertRowid,
      );
      this.db
        .prepare(
          `INSERT INTO ${VERSIONS_TABLE} (draft, version, content, description, by, at) VALUES (?, 1, ?, ?, ?, ?)`,
        )
        .run(id, stored(kind, kept), note, who, at);
      return {
        draft: String(id),
        version: 1,
        title: clean,
        content: kept,
        description: note,
        by: who,
        at,
        kind,
        language,
      };
    });
  }

  /** The drafts, most recently changed first. */
  list(options: DraftListOptions = {}): DraftInfo[] {
    const ids =
      options.drafts == null ? null : JSON.stringify([...options.drafts].map(rowId).filter((i) => i !== null));
    const rows = this.db
      .prepare(
        `SELECT d.id, d.title, d.version, d.kind, d.language, v.at, v.by FROM ${DRAFTS_TABLE} d
         JOIN ${VERSIONS_TABLE} v ON v.draft = d.id AND v.version = d.version
         WHERE (? IS NULL OR d.id IN (SELECT value FROM json_each(?)))
         ORDER BY v.id DESC`,
      )
      .all(ids, ids) as Row[];
    return rows.map(infoOf);
  }

  /** A version of the draft, its latest when `version` is absent; null when there is none. */
  get(id: string, version?: number | null): DraftVersion | null {
    const key = rowId(id);
    if (key === null) return null;
    const row = this.db
      .prepare(
        `SELECT d.title, d.kind, d.language, v.version, v.content, v.description, v.by, v.at FROM ${DRAFTS_TABLE} d
         JOIN ${VERSIONS_TABLE} v ON v.draft = d.id AND v.version = COALESCE(?, d.version)
         WHERE d.id = ?`,
      )
      .get(version ?? null, key) as Row | undefined;
    return row ? versionOf(String(key), row) : null;
  }

  /** The draft's versions, oldest first; none for an unknown draft. */
  versions(id: string): VersionInfo[] {
    const key = rowId(id);
    if (key === null) return [];
    return (
      this.db
        .prepare(`SELECT version, description, by, at FROM ${VERSIONS_TABLE} WHERE draft = ? ORDER BY version`)
        .all(key) as Row[]
    ).map((r) => ({
      version: Number(r.version),
      description: r.description as string,
      by: r.by as string,
      at: r.at as string,
    }));
  }

  private current(id: string): DraftVersion {
    const found = this.get(id);
    if (!found) throw noDraft(id);
    return found;
  }

  private write(base: DraftVersion, content: DraftContent, description: string, by: string): DraftVersion {
    const version = base.version + 1;
    const at = this.now();
    this.db
      .prepare(`INSERT INTO ${VERSIONS_TABLE} (draft, version, content, description, by, at) VALUES (?, ?, ?, ?, ?, ?)`)
      .run(Number(base.draft), version, stored(base.kind, content), description, by, at);
    this.db.prepare(`UPDATE ${DRAFTS_TABLE} SET version = ? WHERE id = ?`).run(version, Number(base.draft));
    return {
      draft: base.draft,
      version,
      title: base.title,
      content,
      description,
      by,
      at,
      kind: base.kind,
      language: base.language,
    };
  }

  /** Applies the edit to the latest version, making the next one. */
  apply(id: string, edit: DraftEdit, by: string): DraftVersion {
    const who = cleanBy(by);
    return transaction(this.db, () => {
      const base = this.current(id);
      return this.write(base, applyEdit(base.content, edit, base.kind), cleanDescription(edit.description), who);
    });
  }

  /** Keeps the edit, checked against the latest version, for the user to accept or reject. */
  propose(id: string, edit: DraftEdit, by: string): Proposal {
    const who = cleanBy(by);
    return transaction(this.db, () => {
      const base = this.current(id);
      const { position, selection, description } = proposed(base, edit);
      const at = this.now();
      const pid = Number(
        this.db
          .prepare(
            `INSERT INTO ${PROPOSALS_TABLE} (draft, base, operation, position, sel_start, sel_end, content, description, by, at)
             VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`,
          )
          .run(
            Number(base.draft),
            base.version,
            edit.operation,
            position,
            selection?.start ?? null,
            selection?.end ?? null,
            edit.content ?? "",
            description,
            who,
            at,
          ).lastInsertRowid,
      );
      return {
        id: String(pid),
        draft: base.draft,
        base: base.version,
        operation: edit.operation as Operation,
        position,
        selection,
        content: edit.content ?? "",
        description,
        by: who,
        at,
      };
    });
  }

  /** The draft's proposals waiting for a decision, oldest first. */
  pending(id: string): Proposal[] {
    const key = rowId(id);
    if (key === null) return [];
    return (this.db.prepare(`SELECT * FROM ${PROPOSALS_TABLE} WHERE draft = ? ORDER BY id`).all(key) as Row[]).map(
      proposalOf,
    );
  }

  /** Accepts (the new version) or rejects (null) a pending proposal; either way it is no longer pending. */
  decide(proposalId: string, accept: boolean, by: string): DraftVersion | null {
    const who = cleanBy(by);
    const key = rowId(proposalId);
    return transaction(this.db, () => {
      const row =
        key === null
          ? undefined
          : (this.db.prepare(`SELECT * FROM ${PROPOSALS_TABLE} WHERE id = ?`).get(key) as Row | undefined);
      if (!row) throw new DraftError(`No pending proposal ${pyStrip(String(proposalId))}.`);
      const p = proposalOf(row);
      if (accept) {
        const current = this.current(p.draft);
        if (moved(p, current)) checkSelection(p, this.get(p.draft, p.base), current);
        const content = applyEdit(current.content as string, p);
        this.db.prepare(`DELETE FROM ${PROPOSALS_TABLE} WHERE id = ?`).run(key);
        return this.write(current, content, p.description, who);
      }
      this.db.prepare(`DELETE FROM ${PROPOSALS_TABLE} WHERE id = ?`).run(key);
      return null;
    });
  }

  rename(id: string, title: string): void {
    const clean = cleanTitle(title);
    const key = rowId(id);
    const changes =
      key === null
        ? 0
        : Number(this.db.prepare(`UPDATE ${DRAFTS_TABLE} SET title = ? WHERE id = ?`).run(clean, key).changes);
    if (!changes) throw noDraft(id);
  }

  /** Deletes the draft, its versions and its proposals; whether it existed. */
  remove(id: string): boolean {
    const key = rowId(id);
    if (key === null) return false;
    return transaction(this.db, () => {
      this.db.prepare(`DELETE FROM ${VERSIONS_TABLE} WHERE draft = ?`).run(key);
      this.db.prepare(`DELETE FROM ${PROPOSALS_TABLE} WHERE draft = ?`).run(key);
      return Number(this.db.prepare(`DELETE FROM ${DRAFTS_TABLE} WHERE id = ?`).run(key).changes) > 0;
    });
  }

  close(): void {
    this.db.close();
  }
}

const PG_VERSION = `SELECT d.title, d.kind, d.language, v.version, v.content, v.description, v."by", v.at
  FROM ${DRAFTS_TABLE} d
  JOIN ${VERSIONS_TABLE} v ON v.draft = d.id AND v.version = COALESCE(%(version)s::bigint, d.version)
  WHERE d.id = %(id)s`;

function pgEdit(edit: DraftEdit): DraftEdit {
  return { ...edit, content: pgText(edit.content), description: pgText(edit.description) };
}

/**
 * Drafts in Postgres, in the same tables as `SqliteDraftStore` (SPEC §33.1). `pool` is a `pg.Pool`;
 * `setup()` creates the tables. Postgres text can't hold U+0000, so it is dropped from what the store
 * keeps.
 */
export class PostgresDraftStore implements DraftStore {
  private readonly clock: () => Date;

  constructor(
    private readonly pool: PgPool,
    options: DraftStoreOptions = {},
  ) {
    this.clock = options.clock ?? (() => new Date());
  }

  async setup(): Promise<void> {
    await setupTables(this.pool, [
      `CREATE TABLE IF NOT EXISTS ${DRAFTS_TABLE} (
        id bigint GENERATED BY DEFAULT AS IDENTITY PRIMARY KEY,
        title text NOT NULL,
        version integer NOT NULL,
        kind text NOT NULL DEFAULT 'document',
        language text
      )`,
      `CREATE TABLE IF NOT EXISTS ${VERSIONS_TABLE} (
        id bigint GENERATED BY DEFAULT AS IDENTITY PRIMARY KEY,
        draft bigint NOT NULL,
        version integer NOT NULL,
        content text NOT NULL,
        description text NOT NULL,
        "by" text NOT NULL,
        at text NOT NULL,
        UNIQUE (draft, version)
      )`,
      `CREATE TABLE IF NOT EXISTS ${PROPOSALS_TABLE} (
        id bigint GENERATED BY DEFAULT AS IDENTITY PRIMARY KEY,
        draft bigint NOT NULL,
        base integer NOT NULL,
        operation text NOT NULL,
        position text,
        sel_start bigint,
        sel_end bigint,
        content text NOT NULL,
        description text NOT NULL,
        "by" text NOT NULL,
        at text NOT NULL
      )`,
      `CREATE INDEX IF NOT EXISTS ${PROPOSALS_TABLE}_draft ON ${PROPOSALS_TABLE} (draft)`,
    ]);
  }

  private now(): string {
    return isoTime(this.clock());
  }

  async create(
    title: string,
    content: unknown,
    by: string,
    description = "",
    options: CreateOptions = {},
  ): Promise<DraftVersion> {
    const made = newDraft(pgText(title), pgText(content), pgText(by), pgText(description), options);
    const at = this.now();
    const id = await inTransaction(this.pool, async (client) => {
      const [row] = await query(
        client,
        `INSERT INTO ${DRAFTS_TABLE} (title, version, kind, language) VALUES (%(title)s, 1, %(kind)s, %(language)s)
         RETURNING id`,
        { title: made.title, kind: made.kind, language: made.language },
      );
      await query(
        client,
        `INSERT INTO ${VERSIONS_TABLE} (draft, version, content, description, "by", at)
         VALUES (%(draft)s, 1, %(content)s, %(description)s, %(by)s, %(at)s)`,
        {
          draft: row!.id,
          content: stored(made.kind, made.content),
          description: made.description,
          by: made.by,
          at,
        },
      );
      return String(row!.id);
    });
    return {
      draft: id,
      version: 1,
      title: made.title,
      content: made.content,
      description: made.description,
      by: made.by,
      at,
      kind: made.kind,
      language: made.language,
    };
  }

  async list(options: DraftListOptions = {}): Promise<DraftInfo[]> {
    const ids = options.drafts == null ? null : [...options.drafts].map(rowId).filter((i) => i !== null);
    const rows = await query(
      this.pool,
      `SELECT d.id, d.title, d.version, d.kind, d.language, v.at, v."by" FROM ${DRAFTS_TABLE} d
       JOIN ${VERSIONS_TABLE} v ON v.draft = d.id AND v.version = d.version
       WHERE (%(ids)s::bigint[] IS NULL OR d.id = ANY(%(ids)s::bigint[]))
       ORDER BY v.id DESC`,
      { ids },
    );
    return rows.map(infoOf);
  }

  private async version(client: PgPool | PgClient, id: string, version?: number | null): Promise<DraftVersion | null> {
    const key = rowId(id);
    if (key === null) return null;
    const [row] = await query(client, PG_VERSION, { version: version ?? null, id: key });
    return row ? versionOf(String(key), row) : null;
  }

  async get(id: string, version?: number | null): Promise<DraftVersion | null> {
    return await this.version(this.pool, id, version);
  }

  async versions(id: string): Promise<VersionInfo[]> {
    const key = rowId(id);
    if (key === null) return [];
    const rows = await query(
      this.pool,
      `SELECT version, description, "by", at FROM ${VERSIONS_TABLE} WHERE draft = %(id)s ORDER BY version`,
      { id: key },
    );
    return rows.map((r) => ({
      version: Number(r.version),
      description: r.description as string,
      by: r.by as string,
      at: r.at as string,
    }));
  }

  private async current(client: PgClient, id: string): Promise<DraftVersion> {
    const key = rowId(id);
    if (key !== null) await query(client, `SELECT 1 FROM ${DRAFTS_TABLE} WHERE id = %(id)s FOR UPDATE`, { id: key });
    const found = await this.version(client, id);
    if (!found) throw noDraft(id);
    return found;
  }

  private async write(
    client: PgClient,
    base: DraftVersion,
    content: DraftContent,
    description: string,
    by: string,
  ): Promise<DraftVersion> {
    const version = base.version + 1;
    const at = this.now();
    await query(
      client,
      `INSERT INTO ${VERSIONS_TABLE} (draft, version, content, description, "by", at)
       VALUES (%(draft)s, %(version)s, %(content)s, %(description)s, %(by)s, %(at)s)`,
      { draft: Number(base.draft), version, content: stored(base.kind, content), description, by, at },
    );
    await query(client, `UPDATE ${DRAFTS_TABLE} SET version = %(version)s WHERE id = %(id)s`, {
      version,
      id: Number(base.draft),
    });
    return {
      draft: base.draft,
      version,
      title: base.title,
      content,
      description,
      by,
      at,
      kind: base.kind,
      language: base.language,
    };
  }

  async apply(id: string, edit: DraftEdit, by: string): Promise<DraftVersion> {
    const who = cleanBy(pgText(by));
    const change = pgEdit(edit);
    return await inTransaction(this.pool, async (client) => {
      const base = await this.current(client, id);
      return await this.write(
        client,
        base,
        applyEdit(base.content, change, base.kind),
        cleanDescription(change.description),
        who,
      );
    });
  }

  async propose(id: string, edit: DraftEdit, by: string): Promise<Proposal> {
    const who = cleanBy(pgText(by));
    const change = pgEdit(edit);
    return await inTransaction(this.pool, async (client) => {
      const base = await this.current(client, id);
      const { position, selection, description } = proposed(base, change);
      const at = this.now();
      const content = change.content ?? "";
      const [row] = await query(
        client,
        `INSERT INTO ${PROPOSALS_TABLE} (draft, base, operation, position, sel_start, sel_end, content, description, "by", at)
         VALUES (%(draft)s, %(base)s, %(operation)s, %(position)s, %(start)s, %(end)s, %(content)s, %(description)s, %(by)s, %(at)s)
         RETURNING id`,
        {
          draft: Number(base.draft),
          base: base.version,
          operation: change.operation,
          position,
          start: selection?.start ?? null,
          end: selection?.end ?? null,
          content,
          description,
          by: who,
          at,
        },
      );
      return {
        id: String(row!.id),
        draft: base.draft,
        base: base.version,
        operation: change.operation as Operation,
        position,
        selection,
        content,
        description,
        by: who,
        at,
      };
    });
  }

  async pending(id: string): Promise<Proposal[]> {
    const key = rowId(id);
    if (key === null) return [];
    const rows = await query(this.pool, `SELECT * FROM ${PROPOSALS_TABLE} WHERE draft = %(id)s ORDER BY id`, {
      id: key,
    });
    return rows.map(proposalOf);
  }

  async decide(proposalId: string, accept: boolean, by: string): Promise<DraftVersion | null> {
    const who = cleanBy(pgText(by));
    const key = rowId(proposalId);
    return await inTransaction(this.pool, async (client) => {
      const [row] =
        key === null
          ? []
          : await query(client, `SELECT * FROM ${PROPOSALS_TABLE} WHERE id = %(id)s FOR UPDATE`, { id: key });
      if (!row) throw new DraftError(`No pending proposal ${pyStrip(String(proposalId))}.`);
      const p = proposalOf(row);
      if (!accept) {
        await query(client, `DELETE FROM ${PROPOSALS_TABLE} WHERE id = %(id)s`, { id: key });
        return null;
      }
      const current = await this.current(client, p.draft);
      if (moved(p, current)) checkSelection(p, await this.version(client, p.draft, p.base), current);
      const content = applyEdit(current.content as string, p);
      await query(client, `DELETE FROM ${PROPOSALS_TABLE} WHERE id = %(id)s`, { id: key });
      return await this.write(client, current, content, p.description, who);
    });
  }

  async rename(id: string, title: string): Promise<void> {
    const clean = cleanTitle(pgText(title));
    const key = rowId(id);
    const changed =
      key === null
        ? []
        : await query(this.pool, `UPDATE ${DRAFTS_TABLE} SET title = %(title)s WHERE id = %(id)s RETURNING id`, {
            title: clean,
            id: key,
          });
    if (!changed.length) throw noDraft(id);
  }

  async remove(id: string): Promise<boolean> {
    const key = rowId(id);
    if (key === null) return false;
    return await inTransaction(this.pool, async (client) => {
      await query(client, `SELECT 1 FROM ${DRAFTS_TABLE} WHERE id = %(id)s FOR UPDATE`, { id: key });
      await query(client, `DELETE FROM ${VERSIONS_TABLE} WHERE draft = %(id)s`, { id: key });
      await query(client, `DELETE FROM ${PROPOSALS_TABLE} WHERE draft = %(id)s`, { id: key });
      const gone = await query(client, `DELETE FROM ${DRAFTS_TABLE} WHERE id = %(id)s RETURNING id`, { id: key });
      return gone.length > 0;
    });
  }
}

export const NO_SELECTION =
  "replace_selection works on text the user has selected in the open draft, and there is none. " +
  "Use replace or append, or ask the user to select the passage.";

const DONE: Record<string, string> = {
  replace: "whole draft replaced",
  start: "added at the start",
  end: "added at the end",
  replace_selection: "selection replaced",
};

function what(edit: DraftEdit): string {
  return DONE[edit.operation === "append" ? (edit.position ?? "end") : edit.operation]!;
}

function stored(kind: string, content: DraftContent): string {
  return TEXT_KINDS.includes(kind) ? (content as string) : JSON.stringify(content);
}

/** A version as `read_draft` shows it. */
export function formatDraft(
  version: Omit<DraftVersion, "kind" | "language"> & Partial<Pick<DraftVersion, "kind" | "language">>,
  latest: number = version.version,
): string {
  const kind = version.kind ?? DOCUMENT;
  const label = kind === DOCUMENT ? "" : `${kindLabel(kind, version.language)}, `;
  const body =
    kind === TABLE
      ? formatTable(version.content as TableContent)
      : kind === SPREADSHEET
        ? formatSpreadsheet(version.content as SpreadsheetContent)
        : (version.content as string);
  return `Draft ${version.draft}: ${version.title} (${label}version ${version.version} of ${latest})\n\n${body}`;
}

const count = (n: number, one: string, many: string) => (n === 1 ? `1 ${one}` : `${n} ${many}`);

function whatGrid(kind: string, edit: DraftEdit): string {
  if (edit.operation === "replace") return `whole ${kind} replaced`;
  if (edit.operation === "format") return "formatting changed";
  if (edit.operation === "append_rows") return count(edit.rows?.length ?? 0, "row added", "rows added");
  return count(edit.cells?.length ?? 0, "cell set", "cells set");
}

export interface DraftingModuleOptions {
  /** The drafts a run may see and edit; all when it gives null. */
  drafts?: (configurable: Configurable) => Iterable<string> | null | undefined;
  /** The draft the user has open: edits to it become proposals. */
  compose?: (configurable: Configurable) => Compose | null | undefined;
  /** Who a run's drafts and edits are by; default `agent`. */
  by?: (configurable: Configurable) => string;
  /** Called with each draft `write_draft` creates. */
  onCreate?: (configurable: Configurable, info: DraftInfo) => void | Promise<void>;
  /** With a sandbox the module also has `run_draft`, which runs code drafts in it. */
  sandbox?: Sandbox | null;
  codeLimits?: CodeLimits;
  /** The Excel files a spreadsheet draft may start from (write_draft's from_file). */
  workbooks?: ((configurable: Configurable) => Workbooks | Promise<Workbooks>) | null;
  /** The §23 limits a workbook is read with. */
  fileLimits?: Partial<Limits>;
}

type Workbooks = readonly SheetSource[] | null | undefined;

async function fromFile(
  workbooks: NonNullable<DraftingModuleOptions["workbooks"]>,
  configurable: Configurable,
  given: string,
  fileLimits: Partial<Limits> | undefined,
): Promise<{ content: unknown; title: string } | string> {
  const { readCells, FileError } = await import("./files/index.js");
  const found = findSource((await workbooks(configurable)) ?? [], given);
  if (!found) return `No spreadsheet "${pyStrip(given)}".`;
  const [source] = found;
  if (source.kind !== "xlsx") return `"${source.title}" is a CSV file; a spreadsheet draft starts from an Excel file.`;
  try {
    const book = await readCells(await source.data(), fileLimits ?? {}, { serials: true });
    return { content: workbookContent(book), title: source.title };
  } catch (error) {
    if (error instanceof FileError) return `"${source.title}" could not be read: ${error.message}`;
    throw error;
  }
}

function argText(args: unknown, key: string): string {
  const value = args && typeof args === "object" ? (args as Record<string, unknown>)[key] : undefined;
  return pySlice(String(value ?? ""), 0, 80);
}

async function soft(work: () => string | Promise<string>): Promise<string> {
  try {
    return await work();
  } catch (error) {
    if (error instanceof DraftError) return error.message;
    throw error;
  }
}

const CELL = z.union([z.string(), z.number(), z.boolean(), z.null()]);
const ROWS = z.array(z.array(CELL));
const FORMATS = z.array(
  z.object({
    cells: z.string().describe("A cell or range, such as B2:B9."),
    number: z.string().nullable().optional().describe("A number format, such as #,##0.00."),
    bold: z.boolean().nullable().optional(),
    align: z.enum(["left", "center", "right"]).nullable().optional(),
    fill: z.string().nullable().optional().describe("A color, such as #FFEE88."),
  }),
);
const NAMES = z.array(
  z.object({
    name: z.string(),
    ref: z.string().nullable().optional().describe("Such as Model!$B$1."),
  }),
);
const SHEETS = z.array(
  z.object({
    name: z.string().describe("The sheet's name, at most 31 characters."),
    rows: ROWS.describe("Its rows, each a list of cells from column A; a cell starting with = is a formula."),
    formats: FORMATS.nullable().optional(),
    widths: z.record(z.string(), z.number()).nullable().optional().describe('Column widths, such as {"A": 24}.'),
    freeze: z.string().nullable().optional().describe("Freeze the rows above and columns left of this cell."),
  }),
);
const SHEET_VALUES = z.array(
  z.object({
    name: z.string().describe("The sheet's name."),
    rows: ROWS.describe("Its rows, from column A; = starts a formula."),
  }),
);
const CELLS = z.array(
  z.object({
    row: z.number().int().nullable().optional().describe("A table's row number, from 1."),
    column: z.string().nullable().optional().describe("A table's column name."),
    cell: z.string().nullable().optional().describe("A spreadsheet's cell, such as B4."),
    value: CELL.describe("The new value: text, a number, true, false or null."),
  }),
);

const WRITE_SCHEMA = z.object({
  title: z.string().describe("The draft's title."),
  kind: z
    .enum(["document", "table", "spreadsheet", "code"])
    .nullable()
    .optional()
    .describe("document (default), table, spreadsheet or code."),
  content: z.string().nullable().optional().describe("A document's markdown, or a program's source."),
  language: z.string().nullable().optional().describe("For code: its language, such as python."),
  columns: z.array(z.string()).nullable().optional().describe("For a table: column names."),
  rows: ROWS.nullable().optional().describe("For a table: its rows, each a list of cells."),
  sheets: SHEETS.nullable().optional().describe("For a spreadsheet."),
  names: NAMES.nullable().optional().describe("For a spreadsheet: named ranges."),
  description: z.string().nullable().optional().describe("What this first version is, in a few words."),
});
const WRITE_FROM_SCHEMA = WRITE_SCHEMA.extend({
  from_file: z.string().nullable().optional().describe("For a spreadsheet: an Excel file to start from."),
});

interface WriteArgs {
  title: string;
  kind?: string | null;
  content?: string | null;
  language?: string | null;
  columns?: string[] | null;
  rows?: unknown[][] | null;
  sheets?: Sheet[] | null;
  names?: unknown[] | null;
  description?: string | null;
  from_file?: string | null;
}

interface EditArgs {
  draft: string;
  operation: string;
  content?: string | null;
  position?: Position | null;
  columns?: string[] | null;
  rows?: unknown[][] | null;
  sheets?: Sheet[] | null;
  sheet?: string | null;
  cells?: CellPatch[] | null;
  formats?: unknown[] | null;
  widths?: Record<string, number | null> | null;
  freeze?: string | null;
  names?: unknown[] | null;
  description?: string | null;
}

/** The `drafting` module: write_draft, edit_draft, read_draft and list_drafts over a store, and run_draft with a sandbox. */
export function draftingModule(store: DraftStore, options: DraftingModuleOptions = {}): ToolModule {
  const limits = options.codeLimits ?? DEFAULT_LIMITS;
  return new ToolModule({
    name: DRAFTING_MODULE,
    build: (request) => {
      const configurable = request.configurable;
      const listed = options.drafts?.(configurable) ?? null;
      const visible = listed === null ? null : new Set([...listed].map(rowId).filter((d) => d !== null));
      const by = options.by?.(configurable) ?? "agent";
      const compose = options.compose?.(configurable) ?? null;
      const sees = (draft: string) => {
        const key = rowId(draft);
        return key !== null && (visible === null || visible.has(key));
      };
      const missing = (draft: string) => `No draft ${pyStrip(String(draft))}.`;

      const write = tool(
        (args: WriteArgs) =>
          soft(async () => {
            const fromFileGiven = args.from_file ?? null;
            const kind = args.kind || (fromFileGiven !== null ? SPREADSHEET : DOCUMENT);
            let given: unknown =
              kind === TABLE
                ? { columns: args.columns ?? null, rows: args.rows ?? null }
                : kind === SPREADSHEET
                  ? { sheets: args.sheets ?? null, names: args.names ?? null }
                  : (args.content ?? "");
            let description = args.description ?? "";
            if (fromFileGiven !== null) {
              if (kind !== SPREADSHEET) return "from_file starts a spreadsheet draft.";
              if (args.sheets !== null && args.sheets !== undefined) return "Give from_file or sheets, not both.";
              const loaded = await fromFile(options.workbooks!, configurable, fromFileGiven, options.fileLimits);
              if (typeof loaded === "string") return loaded;
              given = loaded.content;
              description = description || `From "${loaded.title}"`;
            }
            const made = await store.create(args.title, given, by, description, {
              kind,
              language: args.language,
            });
            visible?.add(Number(made.draft));
            await options.onCreate?.(configurable, {
              id: made.draft,
              title: made.title,
              version: 1,
              updated: made.at,
              by: made.by,
              kind: made.kind,
              language: made.language,
            });
            return `Draft ${made.draft} created: ${made.title} (version 1).`;
          }),
        {
          name: WRITE_DRAFT,
          description: WRITE_DESCRIPTION + (options.workbooks ? FROM_FILE : ""),
          schema: options.workbooks ? WRITE_FROM_SCHEMA : WRITE_SCHEMA,
        },
      );

      const edit = tool(
        (args: EditArgs) =>
          soft(async () => {
            const current = sees(args.draft) ? await store.get(args.draft) : null;
            if (!current) return missing(args.draft);
            if (!TEXT_KINDS.includes(current.kind)) {
              const change: DraftEdit = {
                operation: args.operation,
                description: args.description ?? "",
                columns: args.columns ?? null,
                rows: args.rows ?? null,
                sheets: args.sheets ?? null,
                sheet: args.sheet ?? null,
                cells: args.cells ?? null,
                formats: args.formats ?? null,
                widths: args.widths ?? null,
                freeze: args.freeze ?? null,
                names: args.names ?? null,
              };
              const made = await store.apply(args.draft, change, by);
              return `Draft ${made.draft} updated to version ${made.version} (${whatGrid(current.kind, change)}).`;
            }
            const change: DraftEdit = {
              operation: args.operation,
              content: args.content ?? "",
              position: args.operation === "append" ? (args.position ?? "end") : null,
              description: args.description ?? "",
            };
            const composing = compose !== null && rowId(compose.draft) === rowId(args.draft);
            if (args.operation === "replace_selection") {
              const selection = composing ? compose.selection : null;
              if (!selection || !pyStrip(selection.text)) return NO_SELECTION;
              if (pySlice(current.content as string, selection.start, selection.end) !== selection.text) {
                return `The user's selection no longer matches draft ${current.draft}. Ask them to select the passage again, or use replace.`;
              }
              change.selection = { start: selection.start, end: selection.end };
            }
            if (composing) {
              const proposal = await store.propose(args.draft, change, by);
              return `Proposal ${proposal.id} on draft ${proposal.draft} (${what(change)}) is waiting for the user to accept or reject it.`;
            }
            const made = await store.apply(args.draft, change, by);
            return `Draft ${made.draft} updated to version ${made.version} (${what(change)}).`;
          }),
        {
          name: EDIT_DRAFT,
          description: EDIT_DESCRIPTION,
          schema: z.object({
            draft: z.string().describe("The draft's id."),
            operation: z
              .enum(ALL_OPERATIONS)
              .describe(
                "Documents and code: replace, append or replace_selection. Tables and spreadsheets: replace, append_rows or set_cells; spreadsheets also format.",
              ),
            content: z
              .string()
              .nullable()
              .optional()
              .describe("Documents and code: the whole text, the part to add, or the selection's replacement."),
            position: z.enum(["start", "end"]).nullable().optional().describe("For append: start or end (default)."),
            columns: z.array(z.string()).nullable().optional().describe("replace: a table's columns."),
            rows: ROWS.nullable().optional().describe("replace: a table's rows; append_rows: the rows to add."),
            sheets: SHEET_VALUES.nullable()
              .optional()
              .describe("replace: a spreadsheet's sheets; each keeps the look of the sheet it replaces."),
            sheet: z
              .string()
              .nullable()
              .optional()
              .describe("The spreadsheet's sheet to change; the first when absent."),
            cells: CELLS.nullable().optional().describe("set_cells: the cells."),
            formats: FORMATS.nullable().optional().describe("format: formats added to the sheet."),
            widths: z
              .record(z.string(), z.number().nullable())
              .nullable()
              .optional()
              .describe("format: column widths; null removes one."),
            freeze: z.string().nullable().optional().describe("format: a cell; A1 unfreezes."),
            names: NAMES.nullable()
              .optional()
              .describe("replace: the named ranges; format: names to set, an empty ref removes one."),
            description: z.string().nullable().optional().describe("The change, in a few words."),
          }),
        },
      );

      const versionAt = async (draft: string, version: number | null | undefined): Promise<DraftVersion | string> => {
        const latest = sees(draft) ? await store.get(draft) : null;
        if (!latest) return missing(draft);
        if (version === null || version === undefined) return latest;
        return (
          (await store.get(draft, version)) ??
          `Draft ${latest.draft} has no version ${version}; its latest is ${latest.version}.`
        );
      };
      const versionSchema = z.object({
        draft: z.string().describe("The draft's id."),
        version: z.number().int().nullable().optional().describe("A version number; the latest when absent."),
      });

      const read = tool(
        ({ draft, version }: { draft: string; version?: number | null }) =>
          soft(async () => {
            const found = await versionAt(draft, version);
            if (typeof found === "string") return found;
            return formatDraft(found, (await store.get(draft))?.version ?? found.version);
          }),
        { name: READ_DRAFT, description: READ_DESCRIPTION, schema: versionSchema },
      );

      const list = tool(
        async () => {
          const found = await store.list({ drafts: visible === null ? null : [...visible].map(String) });
          if (!found.length) return "No drafts yet.";
          const lines = found
            .slice(0, LIST_LIMIT)
            .map(
              (d) =>
                `${d.id}: ${d.title} (${d.kind === DOCUMENT ? "" : `${kindLabel(d.kind, d.language)}, `}version ${d.version})`,
            );
          if (found.length > LIST_LIMIT) lines.push(`(${found.length - LIST_LIMIT} more not listed)`);
          return lines.join("\n");
        },
        { name: LIST_DRAFTS, description: LIST_DESCRIPTION, schema: z.object({}) },
      );

      const tools: unknown[] = [write, edit, read, list];
      const sandbox = options.sandbox;
      if (sandbox) {
        tools.push(
          tool(
            async ({ draft, version }: { draft: string; version?: number | null }) => {
              const found = await versionAt(draft, version);
              if (typeof found === "string") return found;
              if (found.kind !== CODE) return `Draft ${found.draft} is a ${found.kind}; run_draft runs code drafts.`;
              const code = found.content as string;
              try {
                checked(found.language ?? "", code, limits, LANGUAGES);
              } catch (error) {
                return (error as Error).message;
              }
              return formatResult(await sandbox.run(found.language!, code, limits, undefined, scope().signal), limits);
            },
            { name: RUN_DRAFT, description: RUN_DESCRIPTION, schema: versionSchema },
          ),
        );
      }
      return tools as EngineTool[];
    },
    policy: new ToolPolicy({ concurrent: [READ_DRAFT, LIST_DRAFTS] }),
    labels: {
      [WRITE_DRAFT]: (args) => `Writing ${argText(args, "title")}`,
      [EDIT_DRAFT]: (args) => `Editing draft ${argText(args, "draft")}`,
      [READ_DRAFT]: (args) => `Reading draft ${argText(args, "draft")}`,
      [LIST_DRAFTS]: () => "Listing drafts",
      [RUN_DRAFT]: (args) => `Running draft ${argText(args, "draft")}`,
    },
  });
}

export {
  CODE,
  DOCUMENT,
  type DraftContent,
  type DraftExport,
  exportDraft,
  KINDS,
  SPREADSHEET,
  TABLE,
  type TableContent,
  type SpreadsheetContent,
  type Cell,
  type CellPatch,
  type Sheet,
  type CellFormat,
  type RangeName,
  workbookContent,
} from "./draft-kinds.js";
