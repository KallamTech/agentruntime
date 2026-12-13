// Word text from `word/document.xml`, streamed in document order: the same text the Python reader
// gives.

import { pyLen, pyStrip } from "../py.js";
import { Archive } from "./archive.js";
import { FileError, FileTooLarge } from "./errors.js";
import { scanXml, type XmlHandler } from "./xml.js";

const W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}";
const MC = "{http://schemas.openxmlformats.org/markup-compatibility/2006}";
export const MAX_XML_BYTES = 50 * 1024 * 1024;
const MAX_ELEMENTS = 5_000_000;
const MAX_TEXT_CHARS = 20_000_000;
const MAX_DEPTH = 64;
const MAX_SPAN = 64;

const SKIP = new Set([`${W}del`, `${W}moveFrom`, `${W}txbxContent`, `${MC}Fallback`, `${W}rPr`, `${W}pPr`]);
const WRAPPERS = new Set([`${W}sdt`, `${W}sdtContent`, `${W}customXml`]);
const SPAN = /^[ \t\r\n]*([+-]?)([0-9]+)[ \t\r\n]*$/;

enum Mode {
  Root,
  Ignore,
  Block,
  Table,
  Row,
  Cell,
  Props,
  Para,
  Leaf,
  Text,
}

class Done extends Error {}

class Frame {
  cells: [string, number][] = [];
  span = 1;
  continues = false;
  props = false;
  spanned = false;
  merged = false;

  constructor(
    readonly mode: Mode,
    readonly lines: string[] | null = null,
    public parts: string[] | null = null,
  ) {}
}

function gridSpan(value: string | undefined): number {
  const match = SPAN.exec(value ?? "");
  if (!match || match[1] === "-") return 1;
  const digits = match[2]!.replace(/^0+/, "");
  return digits.length > 4 ? MAX_SPAN : Math.min(MAX_SPAN, Math.max(1, Number(digits || "0")));
}

/** One frame per open element; a frame's mode says what its children are. */
class Reader implements XmlHandler {
  readonly lines: string[] = [];
  done = false;
  private left = MAX_TEXT_CHARS;
  private size = -1;
  private body = false;
  private readonly stack: Frame[] = [];

  constructor(private readonly stop: number) {}

  private charge(n: number): void {
    this.left -= n;
    if (this.left < 0) throw new FileTooLarge("docx text is too large");
  }

  private emit(lines: string[], line: string): void {
    lines.push(line);
    if (lines === this.lines) {
      this.size += pyLen(line) + 1;
      if (this.size > this.stop) {
        this.done = true;
        throw new Done();
      }
    }
  }

  open(tag: string, attrs: Record<string, string>): void {
    const stack = this.stack;
    if (!stack.length) {
      stack.push(new Frame(Mode.Root));
      return;
    }
    const frame = this.child(stack[stack.length - 1]!, tag, attrs);
    if (frame.mode !== Mode.Ignore && stack.length - 1 > MAX_DEPTH) {
      throw new FileError("unreadable docx: nested too deeply");
    }
    stack.push(frame);
  }

  private child(parent: Frame, tag: string, attrs: Record<string, string>): Frame {
    switch (parent.mode) {
      case Mode.Root:
        if (tag === `${W}body` && !this.body) {
          this.body = true;
          return new Frame(Mode.Block, this.lines);
        }
        return new Frame(Mode.Ignore);
      case Mode.Block:
      case Mode.Cell:
        if (parent.mode === Mode.Cell && tag === `${W}tcPr` && !parent.props) {
          parent.props = true;
          return new Frame(Mode.Props);
        }
        if (tag === `${W}p`) return new Frame(Mode.Para, parent.lines, []);
        if (tag === `${W}tbl`) return new Frame(Mode.Table, parent.lines);
        if (WRAPPERS.has(tag) || tag === `${W}ins`) return new Frame(Mode.Block, parent.lines);
        return new Frame(Mode.Ignore);
      case Mode.Table:
        if (tag === `${W}tr`) return new Frame(Mode.Row, parent.lines);
        return WRAPPERS.has(tag) ? new Frame(Mode.Table, parent.lines) : new Frame(Mode.Ignore);
      case Mode.Row: {
        if (tag !== `${W}tc` && !WRAPPERS.has(tag)) return new Frame(Mode.Ignore);
        const frame = tag === `${W}tc` ? new Frame(Mode.Cell, []) : new Frame(Mode.Row, parent.lines);
        frame.cells = parent.cells;
        return frame;
      }
      case Mode.Props: {
        const cell = this.stack[this.stack.length - 2]!;
        if (tag === `${W}gridSpan` && !parent.spanned) {
          parent.spanned = true;
          cell.span = gridSpan(attrs[`${W}val`]);
        } else if (tag === `${W}vMerge` && !parent.merged) {
          parent.merged = true;
          cell.continues = attrs[`${W}val`] !== "restart";
        }
        return new Frame(Mode.Ignore);
      }
      case Mode.Para: {
        if (SKIP.has(tag)) return new Frame(Mode.Ignore);
        const parts = parent.parts!;
        if (tag === `${W}t`) return new Frame(Mode.Text, null, parts);
        if (tag === `${W}tab` || tag === `${W}ptab`) parts.push("\t");
        else if (tag === `${W}br` || tag === `${W}cr`) {
          const type = attrs[`${W}type`];
          if (type !== "page" && type !== "column") parts.push("\n");
        } else if (tag === `${W}noBreakHyphen`) parts.push("-");
        else return new Frame(Mode.Para, parent.lines, parts);
        return new Frame(Mode.Leaf);
      }
      case Mode.Text:
        parent.parts = null;
        return new Frame(Mode.Ignore);
      default:
        return new Frame(Mode.Ignore);
    }
  }

  close(): void {
    const frame = this.stack.pop()!;
    const parent = this.stack[this.stack.length - 1];
    if (frame.mode === Mode.Para && parent && parent.mode !== Mode.Para) {
      const text = (frame.parts ?? []).join("");
      this.charge(pyLen(text));
      if (text) this.emit(frame.lines!, text);
    } else if (frame.mode === Mode.Cell) {
      frame.cells.push([frame.continues ? "" : frame.lines!.join("\n"), frame.span]);
    } else if (frame.mode === Mode.Row && parent?.mode === Mode.Table) {
      let size = -1;
      for (const [text, span] of frame.cells) size += pyLen(text) * span + span;
      this.charge(Math.max(size, 0));
      const cells: string[] = [];
      for (const [text, span] of frame.cells) for (let n = 0; n < span; n++) cells.push(text);
      const line = cells.join("\t");
      if (pyStrip(line)) this.emit(frame.lines!, line);
    }
  }

  text(text: string): void {
    const frame = this.stack[this.stack.length - 1];
    if (frame && frame.mode === Mode.Text && frame.parts) frame.parts.push(text);
  }
}

/** `[text, stopped]`: reading stops once the text passes `maxChars`. */
export async function parseDocx(data: Uint8Array, maxChars: number): Promise<[string, boolean]> {
  const archive = new Archive(data, "docx", MAX_XML_BYTES);
  if (!archive.has("word/document.xml")) throw new FileError("unreadable docx: no word/document.xml");
  const reader = new Reader(maxChars);
  try {
    scanXml(await archive.read("word/document.xml", MAX_XML_BYTES), reader, "docx", MAX_ELEMENTS);
  } catch (err) {
    if (!(err instanceof Done)) throw err;
  }
  return [reader.lines.join("\n"), reader.done];
}
