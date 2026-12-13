// Reading a file to text in this thread.

import { parseDocx } from "./docx.js";
import { asFileError } from "./errors.js";
import type { Limits } from "./limits.js";
import { parsePdf } from "./pdf.js";
import { parseXlsx } from "./sheets.js";
import { capText, parseCsv, parseText } from "./text.js";

export const FILE_TEXT_KINDS = ["pdf", "docx", "xlsx", "csv", "text"];

export interface Parsed {
  kind: string;
  parsed_text: string;
  truncated: boolean;
  pages?: number;
  failed_pages?: number;
}

/** `{kind, parsed_text, truncated}` (plus `pages`, `failed_pages` for a PDF), read in this thread. */
export async function parseHere(data: Uint8Array, kind: string, limits: Limits): Promise<Parsed> {
  try {
    return await parse(data, kind, limits);
  } catch (err) {
    throw asFileError(err, kind);
  }
}

async function parse(data: Uint8Array, kind: string, limits: Limits): Promise<Parsed> {
  if (kind === "pdf") {
    const [text, pages, failed] = await parsePdf(data, limits.pdfPages, limits.textChars, limits.seconds);
    const [capped, cut] = capText(text, limits);
    return { kind, parsed_text: capped, truncated: cut, pages, failed_pages: failed };
  }
  let found: [string, boolean];
  if (kind === "docx") found = capText((await parseDocx(data, limits.textChars))[0], limits);
  else if (kind === "xlsx") found = await parseXlsx(data, limits);
  else if (kind === "csv") found = parseCsv(data, limits);
  else found = parseText(data, limits);
  return { kind, parsed_text: found[0], truncated: found[1] };
}
