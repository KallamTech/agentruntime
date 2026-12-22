// `calc`: a safe evaluator for Python-syntax arithmetic. Integers are exact (BigInt), `/` gives a
// float, `//` and `%` floor like Python. Only whitelisted functions and constants.

import { tool } from "@langchain/core/tools";
import { z } from "zod";

import type { EngineTool } from "../host.js";
import { pyFormatG } from "../py.js";

const MAX_BATCH = 50;
const MAX_RESULT_DIGITS = 4000;

export class CalcError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "CalcError";
  }
}

class MathError extends Error {}

type Int = { int: bigint };
type Num = Int | number;
type Value = Num | Num[];

const isInt = (v: Value): v is Int => typeof v === "object" && !Array.isArray(v);
const toFloat = (v: Num): number => (isInt(v) ? Number(v.int) : v);
const int = (v: bigint): Int => ({ int: v });

function number(value: Value): Num {
  if (Array.isArray(value))
    throw new CalcError("arithmetic needs numbers (lists are only allowed as function arguments)");
  return value;
}

function floorDiv(a: bigint, b: bigint): bigint {
  const q = a / b;
  return a % b !== 0n && a < 0n !== b < 0n ? q - 1n : q;
}

function pyMod(a: number, b: number): number {
  const r = a % b;
  return r !== 0 && r < 0 !== b < 0 ? r + b : r;
}

function binop(op: string, left: Num, right: Num): Num {
  if (isInt(left) && isInt(right)) {
    const a = left.int;
    const b = right.int;
    switch (op) {
      case "+":
        return int(a + b);
      case "-":
        return int(a - b);
      case "*":
        return int(a * b);
      case "/":
        if (b === 0n) throw new MathError("division by zero");
        return Number(a) / Number(b);
      case "//":
        if (b === 0n) throw new MathError("integer division or modulo by zero");
        return int(floorDiv(a, b));
      case "%":
        if (b === 0n) throw new MathError("integer modulo by zero");
        return int(a - b * floorDiv(a, b));
      case "**": {
        if (b < 0n) {
          if (a === 0n) throw new MathError("0.0 cannot be raised to a negative power");
          return Math.pow(Number(a), Number(b));
        }
        const abs = a < 0n ? -a : a;
        if (b > 0n && abs > 1n && Number(b) * Math.log10(Number(abs)) > MAX_RESULT_DIGITS) {
          throw new CalcError(`result too large (over ${MAX_RESULT_DIGITS} digits)`);
        }
        return int(a ** b);
      }
    }
  }
  const a = toFloat(left);
  const b = toFloat(right);
  switch (op) {
    case "+":
      return a + b;
    case "-":
      return a - b;
    case "*":
      return a * b;
    case "/":
      if (b === 0) throw new MathError("float division by zero");
      return a / b;
    case "//":
      if (b === 0) throw new MathError("float floor division by zero");
      return Math.floor(a / b);
    case "%":
      if (b === 0) throw new MathError("float modulo by zero");
      return pyMod(a, b);
    case "**": {
      if (a === 0 && b < 0) throw new MathError("0.0 cannot be raised to a negative power");
      const result = Math.pow(a, b);
      if (Number.isNaN(result) && !Number.isNaN(a) && !Number.isNaN(b)) throw new MathError("math domain error");
      return result;
    }
  }
  throw new CalcError(`unsupported binop: ${op}`);
}

function domain(x: number): number {
  if (Number.isNaN(x)) throw new MathError("math domain error");
  return x;
}

function bankersRound(x: number): number {
  const floor = Math.floor(x);
  const diff = x - floor;
  if (diff > 0.5) return floor + 1;
  if (diff < 0.5) return floor;
  return floor % 2 === 0 ? floor : floor + 1;
}

function roundTo(x: number, digits: number): number {
  if (!Number.isFinite(x) || digits > 22) return x;
  if (digits < -308) return x < 0 ? -0 : 0;
  if (digits < 0) {
    const scale = 10 ** -digits;
    return bankersRound(x / scale) * scale;
  }
  const [whole, frac = ""] = Math.abs(x).toFixed(100).split(".");
  const kept = frac.slice(0, digits);
  const rest = frac.slice(digits);
  let up = rest[0]! > "5" || (rest[0] === "5" && /[1-9]/.test(rest.slice(1)));
  if (rest[0] === "5" && !/[1-9]/.test(rest.slice(1))) {
    const last = digits ? kept[kept.length - 1]! : whole![whole!.length - 1]!;
    up = Number(last) % 2 === 1;
  }
  let scaled = BigInt(`${whole}${kept}`);
  if (up) scaled += 1n;
  const text = scaled.toString().padStart(digits + 1, "0");
  const value = Number(digits ? `${text.slice(0, -digits)}.${text.slice(-digits)}` : text);
  return x < 0 ? -value : value;
}

function roundIntTo(x: bigint, digits: bigint): bigint {
  if (digits >= 0n) return x;
  if (-digits > BigInt(x.toString().length)) return 0n;
  const scale = 10n ** -digits;
  const below = floorDiv(x, scale);
  const twice = 2n * (x - below * scale);
  const up = twice > scale || (twice === scale && below % 2n !== 0n);
  return (up ? below + 1n : below) * scale;
}

function args1(name: string, args: Value[]): Num {
  if (args.length !== 1) throw new MathError(`${name}() takes exactly one argument (${args.length} given)`);
  return number(args[0]!);
}

function args2(name: string, args: Value[]): [Num, Num] {
  if (args.length !== 2) throw new MathError(`${name} expected 2 arguments, got ${args.length}`);
  return [number(args[0]!), number(args[1]!)];
}

function items(name: string, args: Value[]): Num[] {
  if (args.length === 1 && Array.isArray(args[0])) return args[0];
  if (args.length === 1) throw new MathError(`'${isInt(args[0] as Num) ? "int" : "float"}' object is not iterable`);
  if (!args.length) throw new MathError(`${name} expected at least 1 argument, got 0`);
  return args.map(number);
}

function compare(a: Num, b: Num): number {
  if (isInt(a) && isInt(b)) return a.int < b.int ? -1 : a.int > b.int ? 1 : 0;
  return toFloat(a) - toFloat(b);
}

function floatFn(fn: (x: number) => number) {
  return (args: Value[], name: string): Num => domain(fn(toFloat(args1(name, args))));
}

function toInt(x: number): Int {
  if (!Number.isFinite(x)) throw new MathError("cannot convert float infinity or NaN to integer");
  return int(BigInt(Math.trunc(x)));
}

const FUNCTIONS: Record<string, (args: Value[], name: string) => Num> = {
  abs: (args, name) => {
    const x = args1(name, args);
    return isInt(x) ? int(x.int < 0n ? -x.int : x.int) : Math.abs(x);
  },
  round: (args) => {
    if (args.length < 1 || args.length > 2)
      throw new MathError(`round() takes at most 2 arguments (${args.length} given)`);
    const x = number(args[0]!);
    const digits = args.length === 2 ? number(args[1]!) : null;
    if (digits === null) return isInt(x) ? x : toInt(bankersRound(x));
    if (!isInt(digits)) throw new MathError("'float' object cannot be interpreted as an integer");
    if (isInt(x)) return int(roundIntTo(x.int, digits.int));
    return roundTo(x, Number(digits.int));
  },
  min: (args, name) => items(name, args).reduce((a, b) => (compare(b, a) < 0 ? b : a)),
  max: (args, name) => items(name, args).reduce((a, b) => (compare(b, a) > 0 ? b : a)),
  sum: (args) => {
    if (!args.length || !Array.isArray(args[0])) throw new MathError("sum() needs a list");
    const start = args.length > 1 ? number(args[1]!) : int(0n);
    return args[0].reduce((acc: Num, v) => binop("+", acc, v), start);
  },
  sqrt: floatFn(Math.sqrt),
  pow: (args, name) => {
    const [a, b] = args2(name, args);
    return domain(Math.pow(toFloat(a), toFloat(b)));
  },
  exp: floatFn(Math.exp),
  log: (args) => {
    if (args.length < 1 || args.length > 2) throw new MathError(`log expected 1 or 2 arguments, got ${args.length}`);
    const x = toFloat(number(args[0]!));
    if (x <= 0) throw new MathError("math domain error");
    if (args.length === 1) return Math.log(x);
    const base = toFloat(number(args[1]!));
    if (base <= 0) throw new MathError("math domain error");
    if (base === 1) throw new MathError("float division by zero");
    return Math.log(x) / Math.log(base);
  },
  log10: floatFn((x) => (x <= 0 ? NaN : Math.log10(x))),
  log2: floatFn((x) => (x <= 0 ? NaN : Math.log2(x))),
  sin: floatFn(Math.sin),
  cos: floatFn(Math.cos),
  tan: floatFn(Math.tan),
  asin: floatFn(Math.asin),
  acos: floatFn(Math.acos),
  atan: floatFn(Math.atan),
  atan2: (args, name) => {
    const [a, b] = args2(name, args);
    return Math.atan2(toFloat(a), toFloat(b));
  },
  floor: (args, name) => {
    const x = args1(name, args);
    return isInt(x) ? x : toInt(Math.floor(x));
  },
  ceil: (args, name) => {
    const x = args1(name, args);
    return isInt(x) ? x : toInt(Math.ceil(x));
  },
  trunc: (args, name) => {
    const x = args1(name, args);
    return isInt(x) ? x : toInt(Math.trunc(x));
  },
  hypot: (args) => Math.hypot(...args.map((a) => toFloat(number(a)))),
  gcd: (args) => {
    let g = 0n;
    for (const a of args.map(number)) {
      if (!isInt(a)) throw new MathError("'float' object cannot be interpreted as an integer");
      let x = a.int < 0n ? -a.int : a.int;
      let y = g;
      while (y) [x, y] = [y, x % y];
      g = x;
    }
    return int(g);
  },
  fabs: floatFn(Math.abs),
  copysign: (args, name) => {
    const [a, b] = args2(name, args);
    const x = Math.abs(toFloat(a));
    const y = toFloat(b);
    return y < 0 || Object.is(y, -0) ? -x : x;
  },
  degrees: floatFn((x) => (x * 180) / Math.PI),
  radians: floatFn((x) => (x * Math.PI) / 180),
};

const CONSTANTS: Record<string, number> = { pi: Math.PI, e: Math.E, tau: 2 * Math.PI, inf: Infinity };

type Token = { kind: "num" | "name" | "op" | "str" | "end"; text: string };

function tokenize(source: string): Token[] {
  const tokens: Token[] = [];
  const pattern =
    /\s*(?:(0[xX][0-9a-fA-F_]+|0[oO][0-7_]+|0[bB][01_]+|(?:\d[\d_]*\.?[\d_]*|\.\d[\d_]*)(?:[eE][+-]?\d[\d_]*)?)|([A-Za-z_][A-Za-z0-9_]*)|(\*\*|\/\/|==|!=|<=|>=|[-+*/%(),[\]<>=.&|^~@:])|('(?:[^'\\]|\\.)*'|"(?:[^"\\]|\\.)*"))/y;
  let at = 0;
  while (at < source.length) {
    if (/^\s*$/.test(source.slice(at))) break;
    pattern.lastIndex = at;
    const match = pattern.exec(source);
    if (!match) throw new CalcError("syntax error: invalid syntax");
    at = pattern.lastIndex;
    if (match[1] !== undefined) tokens.push({ kind: "num", text: match[1] });
    else if (match[2] !== undefined) tokens.push({ kind: "name", text: match[2] });
    else if (match[3] !== undefined) tokens.push({ kind: "op", text: match[3] });
    else tokens.push({ kind: "str", text: match[4]! });
  }
  tokens.push({ kind: "end", text: "" });
  return tokens;
}

function parseNumber(text: string): Num {
  const clean = text.replace(/_/g, "");
  if (/^0[xX]/.test(clean)) return int(BigInt(clean));
  if (/^0[oO]/.test(clean)) return int(BigInt(`0o${clean.slice(2)}`));
  if (/^0[bB]/.test(clean)) return int(BigInt(`0b${clean.slice(2)}`));
  if (/^\d+$/.test(clean)) {
    if (clean.length > 1 && clean.startsWith("0") && /[1-9]/.test(clean)) {
      throw new CalcError("syntax error: leading zeros in decimal integer literals are not permitted");
    }
    return int(BigInt(clean));
  }
  return Number(clean);
}

class Parser {
  private at = 0;

  constructor(private readonly tokens: Token[]) {}

  private peek(): Token {
    return this.tokens[this.at]!;
  }

  private next(): Token {
    return this.tokens[this.at++]!;
  }

  private accept(text: string): boolean {
    const token = this.peek();
    if (token.kind === "op" && token.text === text) {
      this.at++;
      return true;
    }
    return false;
  }

  private expect(text: string): void {
    if (!this.accept(text)) throw new CalcError("syntax error: invalid syntax");
  }

  parse(): Value {
    const value = this.expression();
    if (this.peek().kind !== "end") this.rejectRest();
    return value;
  }

  private rejectRest(): never {
    const token = this.peek();
    if (token.kind === "op" && ["<", ">", "==", "!=", "<=", ">="].includes(token.text)) {
      throw new CalcError("expression node not allowed: Compare");
    }
    if (token.kind === "name" && ["and", "or"].includes(token.text)) {
      throw new CalcError("expression node not allowed: BoolOp");
    }
    if (token.kind === "name" && token.text === "if") throw new CalcError("expression node not allowed: IfExp");
    if (token.kind === "op" && token.text === ".") {
      throw new CalcError("expression node not allowed: Attribute");
    }
    throw new CalcError("syntax error: invalid syntax");
  }

  private expression(asArgument = false): Value {
    let left = this.term(asArgument);
    for (;;) {
      if (this.accept("+")) left = binop("+", number(left), number(this.term(false)));
      else if (this.accept("-")) left = binop("-", number(left), number(this.term(false)));
      else return left;
    }
  }

  private term(asArgument: boolean): Value {
    let left = this.factor(asArgument);
    for (;;) {
      const token = this.peek();
      if (token.kind === "op" && ["*", "/", "//", "%"].includes(token.text)) {
        this.at++;
        left = binop(token.text, number(left), number(this.factor()));
      } else if (token.kind === "op" && token.text === "@") {
        throw new CalcError("operator not allowed: MatMult");
      } else {
        return left;
      }
    }
  }

  private factor(asArgument = false): Value {
    if (this.accept("+")) return number(this.factor());
    if (this.accept("-")) {
      const value = number(this.factor());
      return isInt(value) ? int(-value.int) : -value;
    }
    if (this.accept("~")) throw new CalcError("unary operator not allowed: Invert");
    return this.power(asArgument);
  }

  private power(asArgument: boolean): Value {
    const kind = this.peek().text === "[" ? "List" : "Tuple";
    const base = this.atom(asArgument);
    if (Array.isArray(base) && ![",", ")"].includes(this.peek().text)) {
      throw new CalcError(`expression node not allowed: ${kind}`);
    }
    if (this.accept("**")) return binop("**", number(base), number(this.factor()));
    return base;
  }

  private atom(asArgument: boolean): Value {
    const token = this.next();
    if (token.kind === "num") return parseNumber(token.text);
    if (token.kind === "str") throw new CalcError("unsupported constant type: str");
    if (token.kind === "name") {
      if (this.peek().kind === "op" && this.peek().text === "(") {
        this.at++;
        return this.call(token.text);
      }
      if (this.peek().kind === "op" && this.peek().text === ".") {
        throw new CalcError("only bare function calls are allowed (no attribute access)");
      }
      if (token.text === "True" || token.text === "False") {
        throw new CalcError("arithmetic needs numbers (lists are only allowed as function arguments)");
      }
      if (token.text === "None") throw new CalcError("unsupported constant type: NoneType");
      if (Object.hasOwn(CONSTANTS, token.text)) return CONSTANTS[token.text]!;
      throw new CalcError(`name not allowed: '${token.text}'`);
    }
    if (token.kind === "op" && token.text === "(") {
      if (this.accept(")")) {
        if (asArgument) return [];
        throw new CalcError("expression node not allowed: Tuple");
      }
      const first = this.expression();
      if (this.accept(",")) {
        const items: Num[] = [number(first)];
        while (!this.accept(")")) {
          items.push(number(this.expression()));
          if (!this.accept(",")) {
            this.expect(")");
            break;
          }
        }
        if (asArgument) return items;
        throw new CalcError("expression node not allowed: Tuple");
      }
      this.expect(")");
      return first;
    }
    if (token.kind === "op" && token.text === "[") {
      const items: Num[] = [];
      while (!this.accept("]")) {
        items.push(number(this.expression()));
        if (!this.accept(",")) {
          this.expect("]");
          break;
        }
      }
      if (asArgument) return items;
      throw new CalcError("expression node not allowed: List");
    }
    throw new CalcError("syntax error: invalid syntax");
  }

  private call(name: string): Value {
    if (!Object.hasOwn(FUNCTIONS, name)) throw new CalcError(`function not allowed: '${name}'`);
    const args: Value[] = [];
    while (!this.accept(")")) {
      if (this.peek().kind === "name" && this.tokens[this.at + 1]?.text === "=") {
        throw new CalcError("keyword arguments are not allowed");
      }
      args.push(this.expression(true));
      if (!this.accept(",")) {
        this.expect(")");
        break;
      }
    }
    return FUNCTIONS[name]!(args, name);
  }
}

const MAX_STR_DIGITS = 4300;

function formatResult(value: Num): string {
  if (isInt(value)) {
    const text = value.int.toString();
    const digits = text.replace("-", "").length;
    if (digits > MAX_STR_DIGITS) {
      throw new MathError(
        `Exceeds the limit (${MAX_STR_DIGITS} digits) for integer string conversion: value has ${digits} digits; ` +
          "use sys.set_int_max_str_digits() to increase the limit",
      );
    }
    return text;
  }
  if (!Number.isFinite(value)) return Number.isNaN(value) ? "nan" : value > 0 ? "inf" : "-inf";
  if (Number.isInteger(value) && Math.abs(value) < 1e16) return Math.trunc(value).toString();
  return pyFormatG(value, 12);
}

export interface CalcResult {
  result: number;
  formatted: string;
}

/** Parse and evaluate a math expression; throws `CalcError` on anything not allowed. */
export function evaluateExpression(expression: string): CalcResult {
  if (!expression || !expression.trim()) throw new CalcError("empty expression");
  if (expression.length > 500) throw new CalcError("expression too long (max 500 chars)");
  const result = number(new Parser(tokenize(expression.trim())).parse());
  return { result: isInt(result) ? Number(result.int) : result, formatted: formatResult(result) };
}

function evalOne(expression: string): Record<string, unknown> {
  try {
    return { expression, ...evaluateExpression(expression) };
  } catch (error) {
    if (error instanceof CalcError) return { expression, error: error.message };
    return { expression, error: `evaluation failed: ${error instanceof Error ? error.message : String(error)}` };
  }
}

/** The calc tool's answer for its arguments (one expression, or a batch). */
export function calc(input: { expression?: string | null; expressions?: string[] | null }): Record<string, unknown> {
  const { expression, expressions } = input;
  if ((expression === null || expression === undefined) && !expressions?.length) {
    return { error: "pass either 'expression' or 'expressions'" };
  }
  if (expression !== null && expression !== undefined && expressions?.length) {
    return { error: "pass exactly one of 'expression' or 'expressions', not both" };
  }
  if (expressions !== null && expressions !== undefined) {
    if (!Array.isArray(expressions)) return { error: "'expressions' must be a list of strings" };
    if (expressions.length > MAX_BATCH) {
      return { error: `batch too large: ${expressions.length} > ${MAX_BATCH}. Split into smaller batches.` };
    }
    return { results: expressions.map((e) => evalOne(String(e))) };
  }
  return evalOne(expression ?? "");
}

const DESCRIPTION = `Evaluate one or MANY math expressions exactly. USE THIS for any arithmetic the answer relies on; LLM prose arithmetic flips digits, miscarries, loses cents.

BATCH your expressions in a single call. Whenever you have more than one calculation to do, pass \`expressions\` (a list). Calling \`calc\` many times in a row for one expression each is a bad pattern that wastes turns.

Examples:
- Single:  \`calc(expression="2450 * 0.19")\`
- Batch:   \`calc(expressions=["a-b", "c*d", "e/f"])\`

Args:
    expression: A single Python-syntax math expression. Use for a one-off calculation.
    expressions: A list of expressions (max 50). Preferred when you have several: one round-trip instead of many.
    (Pass exactly one of \`expression\` or \`expressions\`.)

    Supported: operators \`+ - * / // % **\`; functions \`abs round min max sum sqrt pow exp log log10 log2 sin cos tan asin acos atan atan2 floor ceil trunc hypot gcd fabs copysign degrees radians\`; constants \`pi e tau inf\`. No variables / attributes / strings.

Returns:
    Single: \`{"expression": <input>, "result": <number>, "formatted": <string>}\`, or \`{"expression": <input>, "error": <message>}\` on invalid input.

    Batch: \`{"results": [ <same shape per expression> ]}\`, each entry independent so one bad expression doesn't fail the batch.`;

export function createCalcTool(): EngineTool {
  return tool((input: { expression?: string | null; expressions?: string[] | null }) => calc(input), {
    name: "calc",
    description: DESCRIPTION,
    schema: z.object({
      expression: z.string().nullable().optional(),
      expressions: z.array(z.string()).nullable().optional(),
    }),
  }) as unknown as EngineTool;
}
