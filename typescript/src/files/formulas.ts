// References in Excel formulas: moving a shared formula to another cell, finding aggregates.

export const MAX_COLUMN = 16384;
export const MAX_ROW = 1_048_576;

const CELL = /(\$?)([A-Z]{1,3})(\$?)([0-9]{1,7})/y;
const COLS = /(\$?)([A-Z]{1,3}):(\$?)([A-Z]{1,3})/y;
const ROWS = /(\$?)([0-9]{1,7}):(\$?)([0-9]{1,7})/y;
const WORD = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_.";
const BEFORE = WORD + "$";
const AFTER = WORD + "(";
const AFTER_ROWS = AFTER + ":";
const AGGREGATE =
  /(?<![A-Za-z0-9_.])(SUM|SUMIF|SUMIFS|SUBTOTAL|AGGREGATE|SUMPRODUCT|COUNT|COUNTA|AVERAGE|MAX|MIN) *\(/i;

export type TokenKind = "skip" | "cell" | "cols" | "rows" | "char";

export interface Token {
  kind: TokenKind;
  start: number;
  end: number;
  match: RegExpExecArray | null;
}

export function columnNumber(letters: string): number {
  let n = 0;
  for (const ch of letters) n = n * 26 + ch.charCodeAt(0) - 64;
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

function quotedEnd(text: string, i: number): number {
  const quote = text[i];
  let j = i + 1;
  while (j < text.length) {
    if (text[j] === quote) {
      if (text[j + 1] === quote) {
        j += 2;
        continue;
      }
      return j + 1;
    }
    j += 1;
  }
  return text.length;
}

function bracketEnd(text: string, i: number): number {
  let depth = 0;
  for (let j = i; j < text.length; j++) {
    if (text[j] === "[") depth += 1;
    else if (text[j] === "]") {
      depth -= 1;
      if (depth === 0) return j + 1;
    }
  }
  return text.length;
}

function valid(kind: TokenKind, m: RegExpExecArray): boolean {
  if (kind === "cell") return columnNumber(m[2]!) <= MAX_COLUMN && Number(m[4]) >= 1 && Number(m[4]) <= MAX_ROW;
  if (kind === "cols") return columnNumber(m[2]!) <= MAX_COLUMN && columnNumber(m[4]!) <= MAX_COLUMN;
  return Number(m[2]) >= 1 && Number(m[2]) <= MAX_ROW && Number(m[4]) >= 1 && Number(m[4]) <= MAX_ROW;
}

const PATTERNS: [TokenKind, RegExp, string][] = [
  ["cell", CELL, AFTER],
  ["cols", COLS, AFTER],
  ["rows", ROWS, AFTER_ROWS],
];

/**
 * `text` as pieces: `skip` (a string, a quoted name or a bracketed part), `cell`, `cols` and
 * `rows` references, and single `char`s.
 */
export function tokens(text: string): Token[] {
  const out: Token[] = [];
  let i = 0;
  while (i < text.length) {
    const c = text[i]!;
    if (c === '"' || c === "'") {
      const j = quotedEnd(text, i);
      out.push({ kind: "skip", start: i, end: j, match: null });
      i = j;
      continue;
    }
    if (c === "[") {
      const j = bracketEnd(text, i);
      out.push({ kind: "skip", start: i, end: j, match: null });
      i = j;
      continue;
    }
    if (i === 0 || !BEFORE.includes(text[i - 1]!)) {
      let found: Token | null = null;
      for (const [kind, pattern, after] of PATTERNS) {
        pattern.lastIndex = i;
        const m = pattern.exec(text);
        if (m && (m.index + m[0].length === text.length || !after.includes(text[i + m[0].length]!)) && valid(kind, m)) {
          found = { kind, start: i, end: i + m[0].length, match: m };
          break;
        }
      }
      if (found) {
        out.push(found);
        i = found.end;
        continue;
      }
    }
    out.push({ kind: "char", start: i, end: i + 1, match: null });
    i += 1;
  }
  return out;
}

function movedColumn(anchor: string, letters: string, by: number): string | null {
  const n = columnNumber(letters) + (anchor ? 0 : by);
  return n >= 1 && n <= MAX_COLUMN ? anchor + columnLetters(n) : null;
}

function movedRow(anchor: string, digits: string, by: number): string | null {
  const n = Number(digits) + (anchor ? 0 : by);
  return n >= 1 && n <= MAX_ROW ? anchor + String(n) : null;
}

/** `text` with each relative reference moved by `rows` and `columns`; one moved off the sheet becomes `#REF!`. */
export function moveFormula(text: string, rows: number, columns: number): string {
  return tokens(text)
    .map(({ kind, start, end, match: m }) => {
      if (!m) return text.slice(start, end);
      let parts: [string | null, string | null];
      let joiner = ":";
      if (kind === "cell") {
        parts = [movedColumn(m[1]!, m[2]!, columns), movedRow(m[3]!, m[4]!, rows)];
        joiner = "";
      } else if (kind === "cols") {
        parts = [movedColumn(m[1]!, m[2]!, columns), movedColumn(m[3]!, m[4]!, columns)];
      } else {
        parts = [movedRow(m[1]!, m[2]!, rows), movedRow(m[3]!, m[4]!, rows)];
      }
      const [first, second] = parts;
      return first === null || second === null ? "#REF!" : first + joiner + second;
    })
    .join("");
}

/** The cells `text` refers to, as [row, column], in order. */
export function cellReferences(text: string): [number, number][] {
  return tokens(text)
    .filter((t) => t.kind === "cell" && t.match)
    .map((t) => [Number(t.match![4]), columnNumber(t.match![2]!)]);
}

/**
 * Whether `text` calls SUM, SUMIF(S), SUBTOTAL, AGGREGATE, SUMPRODUCT, COUNT(A), AVERAGE, MAX or
 * MIN outside its strings and quoted names.
 */
export function isAggregate(text: string): boolean {
  const masked = tokens(text)
    .map((t) => (t.kind === "skip" ? " ".repeat(t.end - t.start) : text.slice(t.start, t.end)))
    .join("");
  return AGGREGATE.test(masked);
}
