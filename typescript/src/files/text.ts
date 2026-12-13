// Plain text and CSV attachments.

import { pyLen, pySlice, pyStrip } from "../py.js";
import { EmptyFile, FileError } from "./errors.js";
import { type Limits, truncatedNote } from "./limits.js";

const SEPARATORS = "\\x1c\\x1d\\x1e";
const BREAK = new RegExp(`\\r\\n|[\\n\\r\\v\\f${SEPARATORS}\\x85\\u2028\\u2029]`, "g");

/** `text.splitlines()`, one line at a time. */
export function* lines(text: string): Generator<string> {
  let start = 0;
  for (const found of text.matchAll(BREAK)) {
    yield text.slice(start, found.index);
    start = found.index + found[0].length;
  }
  if (start < text.length) yield text.slice(start);
}

/** `text` cut at `limits.textChars` with a note, and whether it was cut. */
export function capText(text: string, limits: Limits): [string, boolean] {
  if (text.length <= limits.textChars || pyLen(text) <= limits.textChars) return [text, false];
  return [`${pySlice(text, 0, limits.textChars)}\n… (${truncatedNote(limits)})`, true];
}

function strict(data: Uint8Array, encoding: string): string | null {
  try {
    return new TextDecoder(encoding, { fatal: true }).decode(data);
  } catch {
    return null;
  }
}

function latin1(data: Uint8Array): string {
  let out = "";
  for (let i = 0; i < data.length; i += 0x8000) {
    out += String.fromCharCode(...data.subarray(i, i + 0x8000));
  }
  return out;
}

/** Text from bytes: UTF-16 by its BOM, else UTF-8 (BOM dropped), else Latin-1; NULs dropped. */
export function decode(data: Uint8Array): string | null {
  let text: string | null;
  if (data[0] === 0xff && data[1] === 0xfe) text = strict(data, "utf-16le");
  else if (data[0] === 0xfe && data[1] === 0xff) text = strict(data, "utf-16be");
  else text = strict(data, "utf-8") ?? latin1(data);
  return text === null ? null : text.replace(/\0/g, "");
}

/** `[text, truncated]`. */
export function parseText(data: Uint8Array, limits: Limits): [string, boolean] {
  let text = decode(data);
  if (text === null) throw new FileError("unreadable text: not decodable");
  text = pyStrip(text);
  if (!text) throw new EmptyFile("text file is empty");
  return capText(text, limits);
}

/** The CSV as it is, blank lines dropped, capped at `limits.rows` lines. */
export function parseCsv(data: Uint8Array, limits: Limits): [string, boolean] {
  const text = decode(data);
  if (text === null) throw new FileError("unreadable csv: not decodable");
  const kept: string[] = [];
  let size = -1;
  let total = 0;
  for (const line of lines(text)) {
    if (!pyStrip(line)) continue;
    total += 1;
    if (total <= limits.rows && size <= limits.textChars) {
      const piece = pySlice(line, 0, limits.textChars - size);
      kept.push(piece);
      size += pyLen(piece) + 1;
    }
  }
  if (!total) throw new EmptyFile("csv is empty");
  const [body, cut] = capText(kept.join("\n"), limits);
  if (total <= limits.rows) return [body, cut];
  return [`${body}\n… (${total - limits.rows} more rows truncated)`, true];
}
