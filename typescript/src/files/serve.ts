// What the worker does with one request from `isolate.run`.

import { FileError, MissingDependency } from "./errors.js";
import { readCellsHere } from "./cells.js";
import { encodeSheets, encodeWorkbook, TOO_MUCH_MEMORY } from "./isolate.js";
import type { Limits } from "./limits.js";
import { parseHere } from "./parse.js";
import { renderPdf } from "./pdf.js";
import { readSheetsHere } from "./sheets.js";

export interface Job {
  op: string;
  args: Record<string, unknown>;
  limits: Limits;
  data: Uint8Array;
}

/** What the parent gets back for `job`, and the buffers to transfer with it. */
export async function answer(job: Job): Promise<[Record<string, unknown>, ArrayBuffer[]]> {
  const limits = { ...job.limits, isolate: false };
  const { op, args, data } = job;
  try {
    if (op === "parse") return [{ value: await parseHere(data, String(args.kind), limits) }, []];
    if (op === "sheets") return [{ value: encodeSheets(await readSheetsHere(data, String(args.kind), limits)) }, []];
    if (op === "cells")
      return [{ value: encodeWorkbook(await readCellsHere(data, limits, Boolean(args.serials))) }, []];
    if (op === "render") {
      const [pages, total] = await renderPdf(
        data,
        Number(args.maxPages),
        Number(args.dpi),
        Number(args.maxBytes),
        limits.seconds,
        Number(args.firstPage ?? 1),
      );
      return [{ value: { pages, total } }, pages.map((page) => page.buffer as ArrayBuffer)];
    }
    throw new FileError(`unknown operation '${op}'`);
  } catch (err) {
    if (err instanceof FileError) return [{ error: err.code, message: err.message }, []];
    if (err instanceof MissingDependency) return [{ error: "import", message: err.message }, []];
    if (err instanceof RangeError && /length|memory|allocation/i.test(err.message)) {
      return [{ error: "too_large", message: TOO_MUCH_MEMORY }, []];
    }
    return [{ error: "unreadable", message: "unreadable file" }, []];
  }
}
