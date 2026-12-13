// Cells of an xlsx workbook, streamed from its XML so both languages read the same values.

import { pyLen, pySlice, pyStrip } from "../py.js";
import { Archive } from "./archive.js";
import {
  BUILTIN_FORMATS,
  type Duration,
  fromExcel,
  isDateFormat,
  isTimedeltaFormat,
  MAC_EPOCH,
  type TimeOfDay,
  WINDOWS_EPOCH,
} from "./dates.js";
import { FileError, FileTooLarge } from "./errors.js";
import { moveFormula } from "./formulas.js";
import { scanXml, type XmlHandler } from "./xml.js";

export type CellValue = null | boolean | number | string | Date | TimeOfDay | Duration;

const M = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}";
const R = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}";
const P = "{http://schemas.openxmlformats.org/package/2006/relationships}";
const MAX_PART_BYTES = 200 * 1024 * 1024;
const MAX_TOTAL_BYTES = 500 * 1024 * 1024;
const MAX_ELEMENTS = 30_000_000;
const MAX_SHEETS = 256;
const MAX_RELATIONSHIPS = 10_000;
const MAX_STYLES = 65_536;
const MAX_STRING_CHARS = 50_000_000;
const MAX_SHEET_CHARS = 100_000_000;
export const MAX_CELL_CHARS = 32_767;
const MAX_FORMULA_CHARS = 8_192;
export const MAX_FORMAT_CHARS = 255;
const MAX_NUMBER_CHARS = 100;
const MAX_COLUMN = 16384;
export const MAX_NAMES = 1000;
const MAX_NAME_CHARS = 255;
const MAX_NAME_REF_CHARS = 8_192;
const REF = /^([A-Z]{1,3})([0-9]+)$/;
const NUMBER = /^[ \t\r\n]*[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?[ \t\r\n]*$/;
const INDEX = /^[ \t\r\n]*[+-]?[0-9]{1,15}[ \t\r\n]*$/;
const ESCAPE = /_x([0-9A-Fa-f]{4})_/g;
const UNSAFE = /[\0\uD800-\uDFFF]/;
const LONE = /[\uD800-\uDBFF](?![\uDC00-\uDFFF])|(?<![\uD800-\uDBFF])[\uDC00-\uDFFF]|\0/g;
const DIGITS = /^[0-9]+$/;
const ISO = /^(\d{4})-(\d{2})-(\d{2})(?:[T ](\d{2}):(\d{2})(?::(\d{2})(?:\.(\d{1,6}))?)?)?(Z|[+-]\d{2}:\d{2})?$/;

interface Style {
  format: string;
  date: boolean;
  duration: boolean;
}

const GENERAL: Style = { format: "General", date: false, duration: false };

export interface RawRow {
  number: number;
  values: CellValue[];
  formats: (string | null)[];
  formulas: (string | null)[];
}

export interface RawSheet {
  name: string;
  rows: RawRow[];
}

export interface DefinedName {
  name: string;
  ref: string;
  /** The sheet the name is local to; null for the workbook. */
  sheet: string | null;
}

export interface RawBook {
  sheets: RawSheet[];
  names: DefinedName[];
}

/** `text` without NULs or unpaired surrogates; an escaped surrogate pair becomes its character. */
export function clean(text: string): string {
  return UNSAFE.test(text) ? text.replace(LONE, "") : text;
}

function unescapeText(text: string): string {
  if (!text.includes("_x")) return text;
  return clean(text.replace(ESCAPE, (_, hex: string) => String.fromCharCode(parseInt(hex, 16))));
}

export function cap(text: string, limit: number): string {
  return text.length <= limit || pyLen(text) <= limit ? text : pySlice(text, 0, limit);
}

function column(letters: string): number {
  let n = 0;
  for (const ch of letters) n = n * 26 + ch.charCodeAt(0) - 64;
  return n;
}

/** `to` resolved against the part `base`; null when it climbs out of the package. */
export function target(base: string, to: string): string | null {
  const slash = base.lastIndexOf("/");
  const path = to.startsWith("/") ? to.slice(1) : `${slash < 0 ? "" : base.slice(0, slash)}/${to}`;
  const parts: string[] = [];
  for (const segment of path.split("/")) {
    if (segment === "" || segment === ".") continue;
    if (segment === "..") {
      if (!parts.length) return null;
      parts.pop();
    } else parts.push(segment);
  }
  return parts.join("/");
}

function int(text: string | undefined): number | null {
  if (text === undefined || !INDEX.test(text)) return null;
  const n = Number(text.trim());
  return n === 0 ? 0 : n;
}

function asciiDigits(text: string | undefined, max: number): number | null {
  return text && text.length <= max && DIGITS.test(text) ? Number(text) : null;
}

abstract class Part implements XmlHandler {
  depth = 0;

  open(tag: string, attrs: Record<string, string>): void {
    this.depth += 1;
    this.enter(tag, attrs, this.depth);
  }

  close(tag: string): void {
    this.leave(tag, this.depth);
    this.depth -= 1;
  }

  text(_text: string): void {}

  abstract enter(tag: string, attrs: Record<string, string>, depth: number): void;

  leave(_tag: string, _depth: number): void {}
}

/** An `si` or `is`: its `t` and its runs' `t` (before each one's first child), not phonetic runs. */
class Item {
  parts: string[] | null = null;
  readonly found: string[] = [];
  private run = false;
  private within: number | null = null;

  constructor(readonly base: number) {}

  enter(tag: string, depth: number): void {
    if (this.within !== null) {
      this.parts = null;
      return;
    }
    if (depth === this.base + 1 && tag === `${M}r`) this.run = true;
    else if (tag === `${M}t` && (depth === this.base + 1 || (this.run && depth === this.base + 2))) {
      this.within = depth;
      this.parts = this.found;
    }
  }

  leave(tag: string, depth: number): void {
    if (depth === this.within) {
      this.within = null;
      this.parts = null;
    } else if (depth === this.base + 1 && tag === `${M}r`) this.run = false;
  }

  text(text: string): void {
    this.found.push(text);
  }

  value(): string {
    return unescapeText(this.found.join(""));
  }
}

class Rels extends Part {
  readonly found: [string, string, string | null][] = [];

  constructor(private readonly part: string) {
    super();
  }

  enter(tag: string, attrs: Record<string, string>, depth: number): void {
    if (depth !== 2 || tag !== `${P}Relationship`) return;
    if (this.found.length >= MAX_RELATIONSHIPS) throw new FileTooLarge("xlsx has too many relationships");
    this.found.push([attrs.Id || "", (attrs.Type || "").split("/").pop()!, target(this.part, attrs.Target || "")]);
  }
}

class Book extends Part {
  date1904 = false;
  readonly sheets: [string, string][] = [];
  private props = false;
  private listed = false;
  private listing = false;
  private named = false;
  private naming = false;
  private readonly names: [Record<string, string>, string[]][] = [];
  private name: [Record<string, string>, string[]] | null = null;
  private nameChars = 0;

  enter(tag: string, attrs: Record<string, string>, depth: number): void {
    if (depth === 2) {
      if (tag === `${M}workbookPr` && !this.props) {
        this.props = true;
        this.date1904 = ["1", "true"].includes((attrs.date1904 || "").toLowerCase());
      } else if (tag === `${M}sheets` && !this.listed) {
        this.listed = this.listing = true;
      } else if (tag === `${M}definedNames` && !this.named) {
        this.named = this.naming = true;
      }
    } else if (depth === 3 && this.listing && tag === `${M}sheet`) {
      if (this.sheets.length >= MAX_SHEETS) throw new FileTooLarge("xlsx has too many sheets");
      this.sheets.push([attrs.name || "", attrs[`${R}id`] || ""]);
    } else if (depth === 3 && this.naming && tag === `${M}definedName`) {
      if (this.names.length < MAX_NAMES) {
        this.name = [attrs, []];
        this.nameChars = 0;
      }
    }
  }

  override leave(_tag: string, depth: number): void {
    if (depth === 2) this.listing = this.naming = false;
    else if (depth === 3 && this.name) {
      this.names.push(this.name);
      this.name = null;
    }
  }

  override text(text: string): void {
    if (this.name && this.depth === 3 && this.nameChars <= MAX_NAME_REF_CHARS) {
      this.name[1].push(text);
      this.nameChars += pyLen(text);
    }
  }

  /** The names a reader shows: not hidden, not Excel's own, with a reference. */
  defined(): DefinedName[] {
    const out: DefinedName[] = [];
    for (const [attrs, parts] of this.names) {
      const name = clean(attrs.name || "");
      const ref = pyStrip(clean(parts.join("")));
      if (
        !name ||
        pyLen(name) > MAX_NAME_CHARS ||
        ["1", "true"].includes((attrs.hidden || "").toLowerCase()) ||
        name.slice(0, 6).toLowerCase() === "_xlnm." ||
        !ref ||
        pyLen(ref) > MAX_NAME_REF_CHARS
      ) {
        continue;
      }
      let sheet: string | null = null;
      const local = attrs.localSheetId;
      if (local !== undefined) {
        const index = asciiDigits(local, 9) ?? -1;
        if (index < 0 || index >= this.sheets.length) continue;
        sheet = cap(this.sheets[index]![0], MAX_CELL_CHARS);
      }
      out.push({ name, ref, sheet });
    }
    return out;
  }
}

class Strings extends Part {
  readonly items: string[] = [];
  private item: Item | null = null;
  private chars = 0;

  constructor(private readonly cells: number) {
    super();
  }

  enter(tag: string, _attrs: Record<string, string>, depth: number): void {
    if (this.item) this.item.enter(tag, depth);
    else if (depth === 2 && tag === `${M}si`) this.item = new Item(depth);
  }

  override leave(tag: string, depth: number): void {
    if (!this.item) return;
    if (depth === this.item.base) {
      if (this.items.length >= this.cells) throw new FileTooLarge("xlsx has too many strings");
      this.items.push(cap(this.item.value(), MAX_CELL_CHARS));
      this.item = null;
    } else this.item.leave(tag, depth);
  }

  override text(text: string): void {
    if (this.item?.parts) {
      this.chars += pyLen(text);
      if (this.chars > MAX_STRING_CHARS) throw new FileTooLarge("xlsx has too much text");
      this.item.text(text);
    }
  }
}

class Styles extends Part {
  private readonly custom = new Map<number, string>();
  private readonly ids: number[] = [];
  private section = "";
  private readonly seen = new Set<string>();

  enter(tag: string, attrs: Record<string, string>, depth: number): void {
    if (depth === 2) {
      if ((tag === `${M}numFmts` || tag === `${M}cellXfs`) && !this.seen.has(tag)) {
        this.seen.add(tag);
        this.section = tag;
      }
    } else if (depth === 3 && this.section === `${M}numFmts` && tag === `${M}numFmt`) {
      const id = int(attrs.numFmtId || "");
      if (id !== null && (this.custom.has(id) || this.custom.size < MAX_STYLES)) {
        this.custom.set(id, attrs.formatCode || "");
      }
    } else if (depth === 3 && this.section === `${M}cellXfs` && tag === `${M}xf`) {
      if (this.ids.length < MAX_STYLES) this.ids.push(int(attrs.numFmtId || "0") ?? 0);
    }
  }

  override leave(_tag: string, depth: number): void {
    if (depth === 2) this.section = "";
  }

  styles(): Style[] {
    const made = new Map<number, Style>();
    return this.ids.map((id) => {
      let style = made.get(id);
      if (!style) {
        let code = this.custom.get(id) || BUILTIN_FORMATS[id] || "General";
        if (pyLen(code) > MAX_FORMAT_CHARS) code = "General";
        style = { format: code, date: isDateFormat(code), duration: isTimedeltaFormat(code) };
        made.set(id, style);
      }
      return style;
    });
  }
}

function number(text: string): number {
  if (text.length > MAX_NUMBER_CHARS || !NUMBER.test(text)) {
    throw new FileError("unreadable xlsx: a number cell is not a number");
  }
  return Number(text.trim());
}

function iso(text: string): CellValue {
  if (pyLen(text) > 64) return cap(text, MAX_CELL_CHARS);
  const m = ISO.exec(pyStrip(text));
  if (!m) return text;
  const [, y, mo, d, h, mi, s, frac, zone] = m;
  const micro = frac ? Number(frac.padEnd(6, "0")) : 0;
  let ms = Date.UTC(Number(y), Number(mo) - 1, Number(d), Number(h ?? 0), Number(mi ?? 0), Number(s ?? 0));
  ms += Math.floor(micro / 1000);
  if (zone && zone !== "Z") {
    const sign = zone[0] === "-" ? -1 : 1;
    ms -= sign * (Number(zone.slice(1, 3)) * 60 + Number(zone.slice(4, 6))) * 60_000;
  }
  const date = new Date(ms);
  return Number.isNaN(date.getTime()) ? text : date;
}

class SheetPart extends Part {
  private readonly rows = new Map<number, Map<number, [CellValue, string, string | null]>>();
  private readonly shared = new Map<string, string>();
  private readonly masters = new Map<string, [string, number, number]>();
  private row = 0;
  private col = 0;
  private stored = 0;
  private cell: Record<string, string> | null = null;
  private base = 0;
  private v: string[] | null = null;
  private f: [Record<string, string>, string[]] | null = null;
  private inline: Item | null = null;
  private inlineDone = false;
  private textInto: string[] | null = null;
  private textAt = 0;

  constructor(
    private readonly reader: Reader,
    private readonly strings: string[],
    private readonly styles: Style[],
    private readonly epoch: number,
    private readonly budget: number,
    private readonly translate = false,
    private readonly serials = false,
  ) {
    super();
  }

  enter(tag: string, attrs: Record<string, string>, depth: number): void {
    this.textInto = null;
    if (this.cell === null) {
      if (tag === `${M}row`) {
        this.row = asciiDigits(attrs.r, 10) ?? this.row + 1;
        this.col = 0;
      } else if (tag === `${M}c`) {
        this.cell = attrs;
        this.base = depth;
        this.v = this.f = this.inline = null;
        this.inlineDone = false;
      }
      return;
    }
    if (tag === `${M}c`) throw new FileError("unreadable xlsx: a cell inside a cell");
    if (this.inline && !this.inlineDone && depth > this.inline.base) {
      this.inline.enter(tag, depth);
      return;
    }
    if (depth !== this.base + 1) return;
    if (tag === `${M}v` && this.v === null) {
      this.v = [];
      this.textInto = this.v;
      this.textAt = depth;
    } else if (tag === `${M}f` && this.f === null) {
      this.f = [attrs, []];
      this.textInto = this.f[1];
      this.textAt = depth;
    } else if (tag === `${M}is` && this.inline === null) {
      this.inline = new Item(depth);
    }
  }

  override leave(tag: string, depth: number): void {
    if (depth === this.textAt) {
      this.textInto = null;
      this.textAt = 0;
    }
    if (this.cell === null) return;
    if (depth === this.base) {
      this.store();
      this.cell = null;
    } else if (this.inline && !this.inlineDone) {
      if (depth === this.inline.base) this.inlineDone = true;
      else this.inline.leave(tag, depth);
    }
  }

  override text(text: string): void {
    if (this.textInto) this.textInto.push(text);
    else if (this.inline && !this.inlineDone && this.inline.parts) this.inline.text(text);
  }

  private store(): void {
    const attrs = this.cell ?? {};
    const match = attrs.r ? REF.exec(attrs.r) : null;
    this.col = match ? column(match[1]!) : this.col + 1;
    if (this.col > MAX_COLUMN) throw new FileError("unreadable xlsx: column out of range");
    const index = asciiDigits(attrs.s, 9) ?? 0;
    const style = this.styles[index] ?? GENERAL;
    const value = this.value(attrs.t || "n", style);
    let formula: string | null = null;
    if (this.f) {
      const [fAttrs, parts] = this.f;
      const text = cap(parts.join(""), MAX_FORMULA_CHARS);
      const si = fAttrs.si;
      if (fAttrs.t === "shared" && si !== undefined && this.translate) {
        const master = this.masters.get(si);
        if (text) {
          this.masters.set(si, [text, this.row, this.col]);
          formula = `=${text}`;
        } else if (master) {
          formula = `=${cap(moveFormula(master[0], this.row - master[1], this.col - master[2]), MAX_FORMULA_CHARS)}`;
        } else formula = "=";
      } else if (fAttrs.t === "shared" && si !== undefined) {
        if (text) this.shared.set(si, `=${text}`);
        formula = this.shared.get(si) ?? "=";
      } else formula = `=${text}`;
    }
    if (value === null && formula === null) return;
    let row = this.rows.get(this.row);
    if (!row) this.rows.set(this.row, (row = new Map()));
    row.set(this.col, [value, style.format, formula]);
    this.stored += 1;
    if (this.stored > this.budget) throw new FileTooLarge("xlsx has too many cells");
    this.reader.chars -= (typeof value === "string" ? pyLen(value) : 0) + (formula === null ? 0 : pyLen(formula));
    if (this.reader.chars < 0) throw new FileTooLarge("xlsx has too much text");
  }

  private value(kind: string, style: Style): CellValue {
    if (kind === "inlineStr") return this.inline ? cap(this.inline.value(), MAX_CELL_CHARS) : null;
    const text = this.v ? this.v.join("") : null;
    if (!text) return null;
    if (kind === "s") {
      const index = int(text);
      const found = index === null ? undefined : this.strings[index];
      if (index === null || index < 0 || found === undefined) {
        throw new FileError("unreadable xlsx: a shared string is missing");
      }
      return found;
    }
    if (kind === "b") return ["1", "true"].includes(pyStrip(text));
    if (kind === "e" || kind === "str") return cap(text, MAX_CELL_CHARS);
    if (kind === "d") return iso(text);
    const n = number(text);
    if (!style.date || this.serials) return n;
    return fromExcel(n, this.epoch, style.duration);
  }

  result(): RawRow[] {
    let dense = 0;
    for (const found of this.rows.values()) dense += maxKey(found);
    if (dense > this.budget) throw new FileTooLarge("xlsx has too many cells");
    const out: RawRow[] = [];
    for (const n of [...this.rows.keys()].sort((a, b) => a - b)) {
      const found = this.rows.get(n)!;
      this.rows.delete(n);
      const width = maxKey(found);
      const row: RawRow = {
        number: n,
        values: Array<CellValue>(width).fill(null),
        formats: Array<string | null>(width).fill(null),
        formulas: Array<string | null>(width).fill(null),
      };
      for (const [c, [v, fmt, formula]] of found) {
        row.values[c - 1] = v;
        row.formats[c - 1] = fmt;
        row.formulas[c - 1] = formula;
      }
      out.push(row);
    }
    return out;
  }
}

function maxKey(found: Map<number, unknown>): number {
  let max = 0;
  for (const key of found.keys()) if (key > max) max = key;
  return max;
}

class Reader {
  readonly archive: Archive;
  left = MAX_ELEMENTS;
  chars = MAX_SHEET_CHARS;

  constructor(data: Uint8Array) {
    this.archive = new Archive(data, "xlsx", MAX_TOTAL_BYTES);
  }

  async scan<T extends XmlHandler>(part: string, handler: T): Promise<T> {
    this.left -= scanXml(await this.archive.read(part, MAX_PART_BYTES), handler, "xlsx", this.left);
    return handler;
  }

  async rels(part: string): Promise<[string, string, string | null][]> {
    const slash = part.lastIndexOf("/");
    const path = slash < 0 ? `_rels/${part}.rels` : `${part.slice(0, slash)}/_rels/${part.slice(slash + 1)}.rels`;
    return this.archive.has(path) ? (await this.scan(path, new Rels(part))).found : [];
  }
}

/** Every worksheet's rows that hold a value or a formula, in sheet order. */
export async function readWorkbook(data: Uint8Array, cells: number): Promise<RawSheet[]> {
  return (await readBook(data, cells)).sheets;
}

/**
 * The worksheets and the defined names. `translate` moves a shared formula's references to each
 * cell of the group; `serials` keeps numbers under date formats as numbers.
 */
export async function readBook(
  data: Uint8Array,
  cells: number,
  options: { translate?: boolean; serials?: boolean } = {},
): Promise<RawBook> {
  const reader = new Reader(data);
  const archive = reader.archive;
  let bookPart = "xl/workbook.xml";
  for (const [, kind, to] of await reader.rels("")) if (kind === "officeDocument" && to !== null) bookPart = to;
  if (!archive.has(bookPart)) throw new FileError("unreadable xlsx: no workbook");
  const book = await reader.scan(bookPart, new Book());
  const epoch = book.date1904 ? MAC_EPOCH : WINDOWS_EPOCH;
  const relations = await reader.rels(bookPart);
  const targets = new Map(relations.map(([id, kind, to]) => [id, [kind, to] as const]));

  let strings: string[] = [];
  let styles: Style[] = [];
  for (const [, kind, to] of relations) {
    if (to === null || !archive.has(to)) continue;
    if (kind === "sharedStrings") strings = (await reader.scan(to, new Strings(cells))).items;
    else if (kind === "styles") styles = (await reader.scan(to, new Styles())).styles();
  }

  const sheets: RawSheet[] = [];
  const read = new Set<string>();
  let stored = 0;
  for (const [name, id] of book.sheets) {
    const [kind, to] = targets.get(id) ?? ["", null];
    if (kind !== "worksheet" || to === null || read.has(to) || !archive.has(to)) continue;
    read.add(to);
    const part = await reader.scan(
      to,
      new SheetPart(reader, strings, styles, epoch, cells - stored, options.translate, options.serials),
    );
    const rows = part.result();
    for (const row of rows) stored += row.values.length;
    sheets.push({ name: cap(name, MAX_CELL_CHARS), rows });
  }
  return { sheets, names: book.defined() };
}
