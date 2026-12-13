// Text the Python reference produces with str(), repr(), json.dumps or str.split, reproduced
// byte for byte where it reaches a model or a thread, so both engines write the same history.

const SURROGATE = /[\uD800-\uDFFF]/;
export const PY_SPACE =
  "\\t\\n\\v\\f\\r\\x1c-\\x1f \\x85\\xa0\\u1680\\u2000-\\u200a\\u2028\\u2029\\u202f\\u205f\\u3000";
const SPACE_RUN = new RegExp(`[${PY_SPACE}]+`, "g");
const SPACES = new Set([
  0x09, 0x0a, 0x0b, 0x0c, 0x0d, 0x1c, 0x1d, 0x1e, 0x1f, 0x20, 0x85, 0xa0, 0x1680, 0x2000, 0x2001, 0x2002, 0x2003,
  0x2004, 0x2005, 0x2006, 0x2007, 0x2008, 0x2009, 0x200a, 0x2028, 0x2029, 0x202f, 0x205f, 0x3000,
]);

/** `text.isspace()`: non-empty and all whitespace. */
export function pyIsSpace(text: string): boolean {
  if (!text) return false;
  for (let i = 0; i < text.length; i++) if (!SPACES.has(text.charCodeAt(i))) return false;
  return true;
}

/** `len(text)`: code points, not UTF-16 units. */
export function pyLen(text: string): number {
  if (!SURROGATE.test(text)) return text.length;
  let n = 0;
  for (let i = 0; i < text.length; i++) {
    const code = text.charCodeAt(i);
    if (code >= 0xd800 && code <= 0xdbff && i + 1 < text.length) {
      const next = text.charCodeAt(i + 1);
      if (next >= 0xdc00 && next <= 0xdfff) i++;
    }
    n++;
  }
  return n;
}

function unitIndex(text: string, from: number, points: number): number {
  let i = from;
  while (points > 0 && i < text.length) {
    const code = text.charCodeAt(i);
    if (code >= 0xd800 && code <= 0xdbff && i + 1 < text.length) {
      const next = text.charCodeAt(i + 1);
      if (next >= 0xdc00 && next <= 0xdfff) i++;
    }
    i++;
    points--;
  }
  return i;
}

/** `text[start:end]` by code points (non-negative bounds). */
export function pySlice(text: string, start: number, end?: number): string {
  if (!SURROGATE.test(text)) return text.slice(start, end);
  const from = unitIndex(text, 0, start);
  if (end === undefined) return text.slice(from);
  return end <= start ? "" : text.slice(from, unitIndex(text, from, end - start));
}

/** `text.strip()`. */
export function pyStrip(text: string): string {
  let i = 0;
  let j = text.length;
  while (i < j && SPACES.has(text.charCodeAt(i))) i++;
  while (j > i && SPACES.has(text.charCodeAt(j - 1))) j--;
  return i === 0 && j === text.length ? text : text.slice(i, j);
}

export function pyRstrip(text: string): string {
  let j = text.length;
  while (j > 0 && SPACES.has(text.charCodeAt(j - 1))) j--;
  return j === text.length ? text : text.slice(0, j);
}

/** `text.rstrip(chars)` for single-unit `chars`. */
export function rstripChars(text: string, chars: string): string {
  let j = text.length;
  while (j > 0 && chars.includes(text[j - 1]!)) j--;
  return j === text.length ? text : text.slice(0, j);
}

/** `" ".join(text.split())`. */
export function pyCollapse(text: string): string {
  return pyStrip(text).split(SPACE_RUN).filter(Boolean).join(" ");
}

/** `f"{n:,}"` for an integer. */
export function pyThousands(n: number): string {
  const sign = n < 0 ? "-" : "";
  const digits = String(Math.trunc(Math.abs(n)));
  return sign + digits.replace(/\B(?=(\d{3})+(?!\d))/g, ",");
}

/** `repr(x)` of a float. */
export function pyFloatRepr(x: number): string {
  if (Number.isNaN(x)) return "nan";
  if (x === Infinity) return "inf";
  if (x === -Infinity) return "-inf";
  if (x === 0) return Object.is(x, -0) ? "-0.0" : "0.0";
  const [mantissa, expText] = x.toExponential().split("e");
  const exp = Number(expText);
  if (exp < -4 || exp >= 16) {
    const sign = exp < 0 ? "-" : "+";
    return `${mantissa}e${sign}${String(Math.abs(exp)).padStart(2, "0")}`;
  }
  const text = x.toFixed(Math.max(0, (mantissa!.split(".")[1]?.length ?? 0) - exp));
  return text.includes(".") ? text : `${text}.0`;
}

/** `f"{x:.{precision}g}"`. */
export function pyFormatG(x: number, precision: number): string {
  if (Number.isNaN(x)) return "nan";
  if (!Number.isFinite(x)) return x > 0 ? "inf" : "-inf";
  if (x === 0) return Object.is(x, -0) ? "-0" : "0";
  const p = Math.max(precision, 1);
  const [mantissa, expText] = x.toExponential(p - 1).split("e");
  const exp = Number(expText);
  if (exp < -4 || exp >= p) {
    const trimmed = mantissa!.includes(".") ? mantissa!.replace(/0+$/, "").replace(/\.$/, "") : mantissa!;
    const sign = exp < 0 ? "-" : "+";
    return `${trimmed}e${sign}${String(Math.abs(exp)).padStart(2, "0")}`;
  }
  const fixed = x.toFixed(Math.max(0, p - 1 - exp));
  return fixed.includes(".") ? fixed.replace(/0+$/, "").replace(/\.$/, "") : fixed;
}

function reprString(text: string): string {
  const quote = text.includes("'") && !text.includes('"') ? '"' : "'";
  let out = quote;
  for (const char of text) {
    const code = char.codePointAt(0)!;
    if (char === "\\") out += "\\\\";
    else if (char === quote) out += `\\${quote}`;
    else if (char === "\n") out += "\\n";
    else if (char === "\r") out += "\\r";
    else if (char === "\t") out += "\\t";
    else if (code < 0x20 || code === 0x7f) out += `\\x${code.toString(16).padStart(2, "0")}`;
    else if (code >= 0x80 && code <= 0xa0) out += `\\x${code.toString(16).padStart(2, "0")}`;
    else if (code === 0xad) out += "\\xad";
    else if ((code >= 0xd800 && code <= 0xdfff) || code === 0x2028 || code === 0x2029)
      out += `\\u${code.toString(16).padStart(4, "0")}`;
    else out += char;
  }
  return out + quote;
}

/** `repr(value)` for JSON-like values (a whole JS number counts as a Python int). */
export function pyRepr(value: unknown): string {
  if (value === null || value === undefined) return "None";
  if (value === true) return "True";
  if (value === false) return "False";
  if (typeof value === "number") return Number.isInteger(value) ? String(value) : pyFloatRepr(value);
  if (typeof value === "bigint") return value.toString();
  if (typeof value === "string") return reprString(value);
  if (Array.isArray(value)) return `[${value.map(pyRepr).join(", ")}]`;
  if (typeof value === "object") {
    const entries = Object.entries(value as Record<string, unknown>).map(([k, v]) => `${reprString(k)}: ${pyRepr(v)}`);
    return `{${entries.join(", ")}}`;
  }
  return reprString(String(value));
}

/** `str(value)`. */
export function pyStr(value: unknown): string {
  return typeof value === "string" ? value : pyRepr(value);
}

export interface PyJsonOptions {
  sortKeys?: boolean;
  ensureAscii?: boolean;
  separators?: [string, string];
}

/** `json.dumps(value, ...)` with Python's default separators and ASCII escaping. */
export function pyJsonDumps(value: unknown, options: PyJsonOptions = {}): string {
  const ensureAscii = options.ensureAscii ?? true;
  const [itemSep, keySep] = options.separators ?? [", ", ": "];
  const str = (text: string): string => {
    const json = JSON.stringify(text);
    if (!ensureAscii) return json;
    return json.replace(/[\u007f-￿]/g, (c) => `\\u${c.charCodeAt(0).toString(16).padStart(4, "0")}`);
  };
  const walk = (v: unknown): string => {
    if (v === null || v === undefined) return "null";
    if (v === true) return "true";
    if (v === false) return "false";
    if (typeof v === "number") {
      if (Number.isNaN(v)) return "NaN";
      if (!Number.isFinite(v)) return v > 0 ? "Infinity" : "-Infinity";
      return Number.isInteger(v) ? String(v) : pyFloatRepr(v);
    }
    if (typeof v === "bigint") return v.toString();
    if (typeof v === "string") return str(v);
    if (Array.isArray(v)) return `[${v.map(walk).join(itemSep)}]`;
    if (typeof v === "object") {
      let keys = Object.keys(v as object).filter((k) => (v as Record<string, unknown>)[k] !== undefined);
      if (options.sortKeys) keys = [...keys].sort();
      return `{${keys.map((k) => `${str(k)}${keySep}${walk((v as Record<string, unknown>)[k])}`).join(itemSep)}}`;
    }
    return str(String(v));
  };
  return walk(value);
}

/** `template.format(**args)` for `{name}` fields; `formatValue` renders each value. */
export function pyFormat(
  template: string,
  args: Record<string, unknown>,
  formatValue: (name: string, value: unknown) => string = (_, v) => pyStr(v),
): string {
  return template.replace(/\{\{|\}\}|\{([^{}]*)\}/g, (match, field: string | undefined) => {
    if (match === "{{") return "{";
    if (match === "}}") return "}";
    const name = (field ?? "").split(/[!:]/)[0]!;
    if (!(name in args)) throw new Error(`KeyError: ${pyRepr(name)}`);
    return formatValue(name, args[name]);
  });
}

/** `str(exc)` of an Error: its message. */
export function errorText(error: unknown): string {
  if (error instanceof Error) return error.message;
  return String(error);
}

/** `type(exc).__name__`. */
export function errorName(error: unknown): string {
  if (error instanceof Error) return error.name && error.name !== "Error" ? error.name : error.constructor.name;
  return typeof error;
}
