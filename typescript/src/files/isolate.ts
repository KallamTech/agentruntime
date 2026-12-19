// Reading an untrusted file in a worker thread: a deadline, a heap cap, terminated when either
// runs out. The worker is `dist/files/worker.js`; at most `MAX_CHILDREN` run at once per process,
// the others wait for a slot.

import { existsSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { Worker } from "node:worker_threads";

import { Duration, TimeOfDay } from "./dates.js";
import {
  EmptyFile,
  FileError,
  FileTooLarge,
  ImageOnlyPdf,
  LockedFile,
  MissingDependency,
  TOO_MUCH_MEMORY,
  UnsupportedFile,
} from "./errors.js";
import type { Limits } from "./limits.js";
import { tookTooLong } from "./pdf.js";
import type { CellSheet, Workbook } from "./cells.js";
import type { CellValue, Sheet } from "./sheets.js";

export const MAX_CHILDREN = 2;
export { TOO_MUCH_MEMORY };
const MAX_TIMER_MS = 2_147_483_647;
const ERRORS: Record<string, new (message: string) => FileError> = {
  unreadable: FileError,
  unsupported: UnsupportedFile,
  empty: EmptyFile,
  locked: LockedFile,
  too_large: FileTooLarge,
  image_only: ImageOnlyPdf,
};
const SHEET_KEYS = new Set([
  "name",
  "index",
  "header",
  "rows",
  "preamble",
  "display",
  "columnFormulas",
  "firstDataRow",
  "columns",
]);

let running = 0;
const waiting: (() => void)[] = [];

async function slot(): Promise<() => void> {
  if (running >= MAX_CHILDREN) await new Promise<void>((resolve) => waiting.push(resolve));
  running += 1;
  return () => {
    running -= 1;
    waiting.shift()?.();
  };
}

let workerFile: string | null = null;
let workerSource: string | null = null;

/**
 * Run the worker from this code instead of its file: a program built into one executable (the
 * floor's desktop app) carries the worker's code and has no file to point a thread at.
 */
export function useWorkerSource(source: string): void {
  workerSource = source;
}

/** Where the built worker is, from this module in `src/files`, `dist/files` or a `dist` chunk. */
export function workerPath(): string {
  if (workerFile && existsSync(workerFile)) return workerFile;
  for (const relative of ["./worker.js", "./files/worker.js", "../../dist/files/worker.js"]) {
    const path = fileURLToPath(new URL(relative, import.meta.url));
    if (existsSync(path)) return (workerFile = path);
  }
  throw new Error("the agentruntime.files worker did not start: dist/files/worker.js is missing (build the package)");
}

/** The reply the worker sent, as a value or the error it stands for. */
export function unwrap(reply: unknown): unknown {
  if (!reply || typeof reply !== "object") throw new FileError("unreadable file: the reader stopped");
  const found = reply as { value?: unknown; error?: unknown; message?: unknown };
  if (found.error === undefined) return found.value;
  const message = String(found.message ?? "");
  if (found.error === "import") throw new MissingDependency(message);
  throw new (ERRORS[String(found.error)] ?? FileError)(message);
}

/** `op` on `data` in a worker; its result, or the error it raised. */
export async function run(
  op: string,
  data: Uint8Array,
  limits: Limits,
  args: Record<string, unknown>,
): Promise<unknown> {
  const release = await slot();
  try {
    return await new Promise((resolve, reject) => {
      const worker = new Worker(workerSource ?? workerPath(), {
        eval: workerSource !== null,
        workerData: { agentruntimeFiles: true },
        resourceLimits: { maxOldGenerationSizeMb: limits.memoryMb },
        stdout: true,
        stderr: true,
      });
      worker.stdout.resume();
      worker.stderr.resume();
      let ready = false;
      let settled = false;
      const ms = limits.seconds * 1000;
      const finish = (settle: () => void) => {
        if (settled) return;
        settled = true;
        if (timer) clearTimeout(timer);
        void worker.terminate();
        settle();
      };
      const timer =
        Number.isFinite(ms) && ms <= MAX_TIMER_MS
          ? setTimeout(() => finish(() => reject(tookTooLong(limits.seconds))), Math.max(0, ms))
          : null;
      worker.on("message", (reply: unknown) => {
        if (!ready) {
          ready = true;
          const copy = data.slice();
          worker.postMessage({ op, args, limits: { ...limits, isolate: false }, data: copy }, [copy.buffer]);
          return;
        }
        finish(() => {
          try {
            resolve(unwrap(reply));
          } catch (err) {
            reject(err);
          }
        });
      });
      worker.on("error", (err: Error & { code?: string }) =>
        finish(() => {
          if (err.code === "ERR_WORKER_OUT_OF_MEMORY") reject(new FileTooLarge(TOO_MUCH_MEMORY));
          else if (!ready) reject(new Error(`the agentruntime.files worker did not start: ${err.message}`));
          else reject(new FileError("unreadable file: the reader stopped"));
        }),
      );
      worker.on("exit", () => finish(() => reject(new FileError("unreadable file: the reader stopped"))));
    });
  } finally {
    release();
  }
}

export function encodeValue(value: CellValue): unknown {
  if (value instanceof TimeOfDay) return ["time", value.hours, value.minutes, value.seconds];
  if (value instanceof Duration) return ["duration", value.ms];
  return value;
}

export function decodeValue(value: unknown): CellValue {
  if (!Array.isArray(value)) return value as CellValue;
  if (value[0] === "time") return new TimeOfDay(Number(value[1]), Number(value[2]), Number(value[3]));
  if (value[0] === "duration") return new Duration(Number(value[1]));
  throw new FileError("unreadable file: the reader sent an unknown value");
}

export function encodeSheets(sheets: Sheet[]): unknown[] {
  return sheets.map((sheet) => ({ ...sheet, rows: sheet.rows.map((row) => row.map(encodeValue)) }));
}

export function decodeSheets(found: unknown): Sheet[] {
  if (!Array.isArray(found)) return [];
  return found.map((item: unknown) => {
    if (!item || typeof item !== "object" || Object.keys(item).some((key) => !SHEET_KEYS.has(key))) {
      throw new FileError("unreadable file: the reader sent an unknown sheet");
    }
    const sheet = item as Sheet & { rows: unknown[][] };
    return { ...sheet, rows: (sheet.rows ?? []).map((row) => row.map(decodeValue)) };
  });
}

export function encodeWorkbook(book: Workbook): unknown {
  return {
    sheets: book.sheets.map((sheet) => ({
      name: sheet.name,
      index: sheet.index,
      cells: sheet.cells.map((c) => [c.ref, encodeValue(c.value), c.formula, c.format]),
    })),
    names: book.names.map((n) => [n.name, n.ref, n.sheet]),
  };
}

const sameKeys = (item: object, keys: string[]) =>
  Object.keys(item).length === keys.length && keys.every((k) => Object.hasOwn(item, k));

export function decodeWorkbook(found: unknown): Workbook {
  const unknown = () => new FileError("unreadable file: the reader sent an unknown workbook");
  if (!found || typeof found !== "object" || Array.isArray(found) || !sameKeys(found, ["sheets", "names"])) {
    throw unknown();
  }
  const { sheets, names } = found as { sheets: unknown; names: unknown };
  return {
    sheets: (Array.isArray(sheets) ? sheets : []).map((item: unknown): CellSheet => {
      if (!item || typeof item !== "object" || !sameKeys(item, ["name", "index", "cells"])) throw unknown();
      const sheet = item as { name: string; index: number; cells: unknown[] };
      return {
        name: sheet.name,
        index: sheet.index,
        cells: (Array.isArray(sheet.cells) ? sheet.cells : []).map((cell) => {
          if (!Array.isArray(cell) || cell.length !== 4) throw unknown();
          return {
            ref: cell[0] as string,
            value: decodeValue(cell[1]),
            formula: cell[2] as string | null,
            format: cell[3] as string | null,
          };
        }),
      };
    }),
    names: (Array.isArray(names) ? names : []).map((name: unknown) => {
      if (!Array.isArray(name) || name.length !== 3) throw unknown();
      return { name: name[0] as string, ref: name[1] as string, sheet: name[2] as string | null };
    }),
  };
}

export function decodePages(found: unknown): [Uint8Array[], number] {
  if (!found || typeof found !== "object" || !Array.isArray((found as { pages?: unknown }).pages)) {
    throw new FileError("unreadable file: the reader sent unknown pages");
  }
  const { pages, total } = found as { pages: unknown[]; total?: unknown };
  return [
    pages.map((page) => (page instanceof Uint8Array ? page : new Uint8Array(page as ArrayLike<number>))),
    Number(total ?? 0),
  ];
}
