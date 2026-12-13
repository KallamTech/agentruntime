// Condensing large tool results (SPEC §8): long JSON lists and repeated lines shortened, the rest
// kept exactly as written. The result store keeps the whole result; the model gets this.
//
// Deterministic, so every implementation condenses a result to the same text: JSON is scanned,
// never parsed and printed again (kept values keep their own text), and nothing counts characters.

export const MAX_ITEMS = 20;
const HEAD_ITEMS = 10;
const TAIL_ITEMS = 3;
const NOTABLE_ITEMS = 10;

export const MAX_LINES = 100;
const HEAD_LINES = 40;
const TAIL_LINES = 20;
const NOTABLE_LINES = 40;
/** Deeper JSON is read as lines: every implementation stops at the same depth. */
const MAX_DEPTH = 200;

/** Not a Unicode regex, so letters match their ASCII cases only, as Python's ASCII flag does. */
export const NOTABLE = /error|fail|fatal|exception|panic|traceback|warn|denied|refused|timed out/i;
const DIGITS = /[0-9]+/g;
const WS = " \t\n\r";

export const header = (ref: string): string =>
  `[Condensed: long lists and repeated lines shortened. The whole result: recall_result(ref="${ref}").]`;

interface Value {
  start: number;
  end: number;
  kind: "array" | "object" | "scalar";
  children: Value[];
}

class NotJson extends Error {}

/** A strict JSON scanner (RFC 8259) that keeps where each value is in the text. */
class Scanner {
  i = 0;
  constructor(readonly text: string) {}

  space(): void {
    while (this.i < this.text.length && WS.includes(this.text[this.i]!)) this.i++;
  }

  value(depth = 0): Value {
    if (depth > MAX_DEPTH) throw new NotJson();
    this.space();
    if (this.i >= this.text.length) throw new NotJson();
    const c = this.text[this.i];
    if (c === "[") return this.array(depth);
    if (c === "{") return this.object(depth);
    const start = this.i;
    if (c === '"') {
      this.string();
      return { start, end: this.i, kind: "scalar", children: [] };
    }
    for (const word of ["true", "false", "null"]) {
      if (this.text.startsWith(word, this.i)) {
        this.i += word.length;
        return { start, end: this.i, kind: "scalar", children: [] };
      }
    }
    this.number();
    return { start, end: this.i, kind: "scalar", children: [] };
  }

  string(): void {
    const text = this.text;
    this.i++;
    while (this.i < text.length) {
      const c = text[this.i]!;
      if (c === '"') {
        this.i++;
        return;
      }
      if (c === "\\") {
        if (this.i + 1 >= text.length) throw new NotJson();
        const e = text[this.i + 1]!;
        if ('"\\/bfnrt'.includes(e)) this.i += 2;
        else if (e === "u") {
          const hex = text.slice(this.i + 2, this.i + 6);
          if (!/^[0-9a-fA-F]{4}$/.test(hex)) throw new NotJson();
          this.i += 6;
        } else throw new NotJson();
      } else if (c.charCodeAt(0) < 0x20) throw new NotJson();
      else this.i++;
    }
    throw new NotJson();
  }

  number(): void {
    const text = this.text;
    const start = this.i;
    const digit = (at: number) => at < text.length && text[at]! >= "0" && text[at]! <= "9";
    if (text[this.i] === "-") this.i++;
    if (text[this.i] === "0") this.i++;
    else if (digit(this.i) && text[this.i] !== "0") while (digit(this.i)) this.i++;
    else throw new NotJson();
    if (text[this.i] === ".") {
      this.i++;
      if (!digit(this.i)) throw new NotJson();
      while (digit(this.i)) this.i++;
    }
    if (text[this.i] === "e" || text[this.i] === "E") {
      this.i++;
      if (text[this.i] === "+" || text[this.i] === "-") this.i++;
      if (!digit(this.i)) throw new NotJson();
      while (digit(this.i)) this.i++;
    }
    if (this.i === start) throw new NotJson();
  }

  array(depth: number): Value {
    const start = this.i;
    this.i++;
    const items: Value[] = [];
    this.space();
    if (this.text[this.i] === "]") {
      this.i++;
      return { start, end: this.i, kind: "array", children: items };
    }
    for (;;) {
      items.push(this.value(depth + 1));
      this.space();
      if (this.i >= this.text.length) throw new NotJson();
      if (this.text[this.i] === ",") this.i++;
      else if (this.text[this.i] === "]") {
        this.i++;
        return { start, end: this.i, kind: "array", children: items };
      } else throw new NotJson();
    }
  }

  object(depth: number): Value {
    const start = this.i;
    this.i++;
    const values: Value[] = [];
    this.space();
    if (this.text[this.i] === "}") {
      this.i++;
      return { start, end: this.i, kind: "object", children: values };
    }
    for (;;) {
      this.space();
      if (this.text[this.i] !== '"') throw new NotJson();
      this.string();
      this.space();
      if (this.text[this.i] !== ":") throw new NotJson();
      this.i++;
      values.push(this.value(depth + 1));
      this.space();
      if (this.i >= this.text.length) throw new NotJson();
      if (this.text[this.i] === ",") this.i++;
      else if (this.text[this.i] === "}") {
        this.i++;
        return { start, end: this.i, kind: "object", children: values };
      } else throw new NotJson();
    }
  }
}

const leftOut = (n: number, what: string) => `[… ${n} ${what} left out]`;

/** Indices kept: the first `head`, the last `tail`, and up to `most` notable between. */
function kept(count: number, notable: boolean[], head: number, tail: number, most: number): number[] {
  const middle: number[] = [];
  for (let i = head; i < count - tail && middle.length < most; i++) if (notable[i]) middle.push(i);
  const all = new Set<number>(middle);
  for (let i = 0; i < head; i++) all.add(i);
  for (let i = Math.max(0, count - tail); i < count; i++) all.add(i);
  return [...all].sort((a, b) => a - b);
}

function render(text: string, value: Value): string {
  if (value.kind === "scalar") return text.slice(value.start, value.end);
  if (value.kind === "array" && value.children.length > MAX_ITEMS) {
    const items = value.children;
    const notable = items.map((v) => NOTABLE.test(text.slice(v.start, v.end)));
    const parts: string[] = [];
    let last = -1;
    for (const i of kept(items.length, notable, HEAD_ITEMS, TAIL_ITEMS, NOTABLE_ITEMS)) {
      if (i > last + 1) parts.push(`"${leftOut(i - last - 1, "items")}"`);
      parts.push(render(text, items[i]!));
      last = i;
    }
    return `[${parts.join(",")}]`;
  }
  // Its own text, with what changed inside it put in place.
  let out = "";
  let at = value.start;
  for (const child of value.children) {
    out += text.slice(at, child.start) + render(text, child);
    at = child.end;
  }
  return out + text.slice(at, value.end);
}

function json(text: string): string | null {
  const scanner = new Scanner(text);
  let value: Value;
  try {
    value = scanner.value();
    scanner.space();
  } catch (error) {
    if (error instanceof NotJson) return null;
    throw error;
  }
  if (scanner.i !== text.length) return null;
  return text.slice(0, value.start) + render(text, value) + text.slice(value.end);
}

function lines(text: string): string {
  const all = text.split("\n");
  const folded: string[] = [];
  for (let i = 0; i < all.length;) {
    const same = all[i]!.replace(DIGITS, "0");
    let j = i + 1;
    while (j < all.length && all[j]!.replace(DIGITS, "0") === same) j++;
    folded.push(all[i]!);
    if (j - i > 1) folded.push(`[… the line above ${j - i - 1} more times]`);
    i = j;
  }
  if (folded.length <= MAX_LINES) return folded.join("\n");
  const notable = folded.map((line) => NOTABLE.test(line));
  const out: string[] = [];
  let last = -1;
  for (const i of kept(folded.length, notable, HEAD_LINES, TAIL_LINES, NOTABLE_LINES)) {
    if (i > last + 1) out.push(leftOut(i - last - 1, "lines"));
    out.push(folded[i]!);
    last = i;
  }
  return out.join("\n");
}

/** Whitespace trimmed the way JSON reads it: spaces, tabs and line ends only. */
function trimmed(text: string): string {
  let a = 0;
  let b = text.length;
  while (a < b && WS.includes(text[a]!)) a++;
  while (b > a && WS.includes(text[b - 1]!)) b--;
  return text.slice(a, b);
}

/** `text` condensed: as one JSON value when it is one, else line by line. */
export function condenseText(text: string): string {
  const first = trimmed(text)[0];
  if (first === "[" || first === "{") {
    const done = json(text);
    if (done !== null) return done;
  }
  return lines(text);
}

/**
 * The condensed result for the model, or null when condensing makes it no shorter. `wrapped`: the
 * guard put its markers around the text; they stay as they are.
 */
export function condense(text: string, ref: string, wrapped: boolean): string | null {
  if (wrapped) {
    const firstEnd = text.indexOf("\n");
    if (firstEnd < 0) return null;
    const first = text.slice(0, firstEnd);
    const rest = text.slice(firstEnd + 1);
    const lastStart = rest.lastIndexOf("\n");
    if (lastStart < 0) return null;
    const body = rest.slice(0, lastStart);
    const end = rest.slice(lastStart + 1);
    const condensed = condenseText(body);
    if (condensed.length >= body.length) return null;
    return `${header(ref)}\n${first}\n${condensed}\n${end}`;
  }
  const condensed = condenseText(text);
  if (condensed.length >= text.length) return null;
  return `${header(ref)}\n${condensed}`;
}
