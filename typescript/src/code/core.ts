// Code execution: the `run_code` tool over a sandbox (SPEC §24).

import { tool } from "@langchain/core/tools";
import { z } from "zod";

import type { Configurable } from "../context.js";
import type { EngineTool } from "../host.js";
import { scope } from "../engine-context.js";
import { ToolModule } from "../modules.js";
import { pyFloatRepr, pyLen, pySlice, pyStrip } from "../py.js";

export const CODE_MODULE = "code";
export const RUN_CODE_TOOL = "run_code";

export const LANGUAGES: readonly string[] = ["python", "typescript", "javascript"];
export const LANGUAGE_NAMES: Readonly<Record<string, string>> = {
  python: "Python",
  typescript: "TypeScript",
  javascript: "JavaScript",
};

export const EXITED = "exited";
export const TIMEOUT = "timeout";
export const CRASHED = "crashed";

export const NO_OUTPUT = "(no output; print the values you need)";
const TRAILING = "\n\r\t ";

/** Without its trailing line breaks, tabs and spaces; one pass, whatever the text. */
function trimmed(text: string): string {
  let end = text.length;
  while (end > 0 && TRAILING.includes(text[end - 1] as string)) end--;
  return text.slice(0, end);
}

export const RUN_CODE_DESCRIPTION =
  "Run a short program and get back what it printed. Use it for work that is easier to " +
  "compute than to reason out: date arithmetic, interest and totals over many rows, " +
  "sorting, counting, parsing or checking structured text.\n\n" +
  "The program runs in an isolated sandbox that starts empty every time: no network, no " +
  "installed packages, nothing kept from an earlier call, and no files except the ones in " +
  "/input, which it can read but not change. Put the data it needs in the code itself, or " +
  "read it from /input when the files you need are there, and print every value you want " +
  "to see.\n\n" +
  "Languages: python (the standard library only; read a file with open('/input/<name>')), " +
  "typescript and javascript (the language's built-ins only; no imports, no Node or " +
  "browser APIs; input.list(), input.text(name) and input.bytes(name) read /input).";

const INPUT_NAME = /^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/;
/** How much of a refused name the error repeats. */
const INPUT_NAME_SHOWN = 64;

export interface CodeLimitsFields {
  seconds?: number;
  memoryMb?: number;
  /** Each of stdout and stderr; what the program writes past it is dropped. */
  outputBytes?: number;
  codeChars?: number;
  /** The files a run may read under /input: how many, and their size in all. */
  inputFiles?: number;
  inputBytes?: number;
}

export class CodeLimits {
  readonly seconds: number;
  readonly memoryMb: number;
  readonly outputBytes: number;
  readonly codeChars: number;
  readonly inputFiles: number;
  readonly inputBytes: number;

  constructor(fields: CodeLimitsFields = {}) {
    this.seconds = fields.seconds ?? 10;
    this.memoryMb = fields.memoryMb ?? 256;
    this.outputBytes = fields.outputBytes ?? 65536;
    this.codeChars = fields.codeChars ?? 100_000;
    this.inputFiles = fields.inputFiles ?? 32;
    this.inputBytes = fields.inputBytes ?? 16 * 1048576;
  }
}

export const DEFAULT_LIMITS = new CodeLimits();

export interface CodeResult {
  status: string;
  exitCode: number | null;
  stdout: string;
  stderr: string;
  truncated: boolean;
}

/** Per run: the files its program may read, by name. Text is sent as UTF-8. */
export type Files = Readonly<Record<string, Uint8Array | string>> | ReadonlyMap<string, Uint8Array | string>;
export type InputFiles = (configurable: Configurable) => Files | null | undefined | Promise<Files | null | undefined>;

/** Runs one program from a clean state, with nothing of the host in its reach. */
export interface Sandbox {
  run(
    language: string,
    code: string,
    limits: CodeLimits,
    files?: ReadonlyMap<string, Uint8Array>,
    signal?: AbortSignal,
  ): Promise<CodeResult>;
}

export function formatSeconds(seconds: number): string {
  return Number.isInteger(seconds) ? String(seconds) : pyFloatRepr(seconds);
}

/** The tool's result text for one run. */
export function formatResult(result: CodeResult, limits: CodeLimits): string {
  const lines: string[] = [];
  const stdout = trimmed(result.stdout);
  if (stdout) lines.push(stdout);
  const stderr = trimmed(result.stderr);
  if (stderr) lines.push("[stderr]\n" + stderr);
  if (result.truncated) {
    lines.push(`[output cut: stdout and stderr are limited to ${limits.outputBytes} bytes each]`);
  }
  if (result.status === TIMEOUT) {
    lines.push(`[timed out after ${formatSeconds(limits.seconds)} s and was stopped]`);
  } else if (result.status === CRASHED) {
    lines.push(
      "[crashed: the interpreter stopped. The usual cause is running out of memory " +
        `(limit ${limits.memoryMb} MB) or runaway recursion]`,
    );
  } else if (result.exitCode) {
    lines.push(`[exit code ${result.exitCode}]`);
  }
  return lines.length ? lines.join("\n") : NO_OUTPUT;
}

/** Throws when the call can't run as it is. */
export function checked(language: string, code: string, limits: CodeLimits, languages: readonly string[]): void {
  if (!languages.includes(language)) {
    throw new Error(`Unknown language ${language}. Use one of: ${languages.join(", ")}.`);
  }
  if (!pyStrip(code)) throw new Error("The code is empty.");
  const length = pyLen(code);
  if (length > limits.codeChars) {
    throw new Error(`The code is ${length} characters; the limit is ${limits.codeChars}.`);
  }
}

const encoder = new TextEncoder();

/**
 * The run's input files as bytes of their own, in name order; throws when they can't be
 * given. A Map, since an object would put names that look like numbers first.
 */
export function checkedFiles(files: Files | null | undefined, limits: CodeLimits): Map<string, Uint8Array> {
  const entries: [string, unknown][] = files instanceof Map ? [...files] : Object.entries(files ?? {});
  entries.sort(([a], [b]) => pyCompare(String(a), String(b)));
  const given = new Map<string, Uint8Array>();
  let size = 0;
  for (const [name, data] of entries) {
    if (typeof name !== "string" || !INPUT_NAME.test(name)) {
      throw new Error(
        `The input file name "${pySlice(String(name), 0, INPUT_NAME_SHOWN)}" is not allowed: ` +
          'use letters, digits, ".", "_" and "-".',
      );
    }
    if (typeof data !== "string" && !(data instanceof Uint8Array)) {
      throw new Error(`The input file "${name}" is neither bytes nor text.`);
    }
    // Bytes of the run's own: a view would bring its whole buffer along, and could change under the run.
    const bytes = typeof data === "string" ? encoder.encode(data) : data;
    size += bytes.length;
    if (size <= limits.inputBytes) given.set(name, typeof data === "string" ? bytes : bytes.slice());
  }
  if (entries.length > limits.inputFiles) {
    throw new Error(`There are ${entries.length} input files; the limit is ${limits.inputFiles}.`);
  }
  if (size > limits.inputBytes) {
    throw new Error(`The input files are ${size} bytes in all; the limit is ${limits.inputBytes}.`);
  }
  return given;
}

/** Python's order of two strings: by code point. */
function pyCompare(a: string, b: string): number {
  const left = Array.from(a);
  const right = Array.from(b);
  for (let i = 0; i < Math.min(left.length, right.length); i++) {
    const diff = (left[i] as string).codePointAt(0)! - (right[i] as string).codePointAt(0)!;
    if (diff) return diff;
  }
  return left.length - right.length;
}

/** `run_code` over `sandbox`; `files()` gives a run's input files, or a promise of them. */
export function createRunCodeTool(
  sandbox: Sandbox,
  limits: CodeLimits = DEFAULT_LIMITS,
  languages: readonly string[] = LANGUAGES,
  files?: () => Files | null | undefined | Promise<Files | null | undefined>,
): EngineTool {
  return tool(
    async ({ language, code }: { language: string; code: string }) => {
      checked(language, code, limits, languages);
      const given = checkedFiles(files ? await files() : null, limits);
      return formatResult(await sandbox.run(language, code, limits, given, scope().signal), limits);
    },
    {
      name: RUN_CODE_TOOL,
      description: RUN_CODE_DESCRIPTION,
      schema: z.object({ language: z.string(), code: z.string() }),
    },
  ) as unknown as EngineTool;
}

export function runCodeLabel(args: unknown): string {
  const language = args && typeof args === "object" ? (args as { language?: unknown }).language : undefined;
  const name =
    typeof language === "string" && Object.prototype.hasOwnProperty.call(LANGUAGE_NAMES, language)
      ? LANGUAGE_NAMES[language]
      : undefined;
  return name ? `Running ${name} code` : "Running code";
}

/**
 * The `code` module: `run_code` over `sandbox`. `files(configurable)` gives the files a
 * run's program may read under `/input`; it is asked at each call.
 */
export function codeModule(
  sandbox: Sandbox,
  limits: CodeLimits = DEFAULT_LIMITS,
  languages: readonly string[] = LANGUAGES,
  files?: InputFiles,
): ToolModule {
  if (!languages.length || languages.some((name) => !LANGUAGES.includes(name))) {
    throw new Error(`languages must be among ${LANGUAGES.join(", ")}`);
  }
  const offered = [...languages];
  return new ToolModule({
    name: CODE_MODULE,
    build: (request) => {
      if (!files) return [createRunCodeTool(sandbox, limits, offered)];
      // With input files a program can print what they hold: its output is outside content,
      // and a guard told otherwise would pass it on unmarked.
      const free = (request.host?.guard as { contentFree?: ReadonlySet<string> } | null | undefined)?.contentFree;
      if (free?.has(RUN_CODE_TOOL)) {
        throw new Error(
          "run_code is given input files, so its output may carry what they hold: " +
            "take run_code out of the guard's contentFree.",
        );
      }
      return [createRunCodeTool(sandbox, limits, offered, () => files(request.configurable))];
    },
    labels: { [RUN_CODE_TOOL]: runCodeLabel },
  });
}
