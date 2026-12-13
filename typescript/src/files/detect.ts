// The kind of a file from its name and declared MIME type.

import { UnsupportedFile } from "./errors.js";

export const PDF = "application/pdf";
export const DOCX = "application/vnd.openxmlformats-officedocument.wordprocessingml.document";
export const XLSX = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet";
export const CSV = "text/csv";
export const TEXT = "text/plain";
export const IMAGES = new Set(["image/png", "image/jpeg", "image/webp", "image/gif"]);

const KIND_OF: Record<string, string> = { [PDF]: "pdf", [DOCX]: "docx", [XLSX]: "xlsx", [CSV]: "csv", [TEXT]: "text" };
const MIME_OF_EXT: Record<string, string> = {
  ".pdf": PDF,
  ".docx": DOCX,
  ".xlsx": XLSX,
  ".csv": CSV,
  ".txt": TEXT,
  ".png": "image/png",
  ".jpg": "image/jpeg",
  ".jpeg": "image/jpeg",
  ".webp": "image/webp",
  ".gif": "image/gif",
};

function extension(filename: string): string {
  const base = filename.slice(filename.lastIndexOf("/") + 1);
  const dot = base.lastIndexOf(".");
  return dot > 0 && base.slice(0, dot).replace(/\./g, "") ? base.slice(dot).toLowerCase() : "";
}

function startsWith(data: Uint8Array, prefix: number[], at = 0): boolean {
  return prefix.every((byte, i) => data[at + i] === byte);
}

function ascii(text: string): number[] {
  return [...text].map((c) => c.charCodeAt(0));
}

const PDF_MAGIC = ascii("%PDF-");

/** The MIME type `data` starts like, for the kinds that have a signature. */
export function sniff(data: Uint8Array): string | null {
  if (startsWith(data, [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a])) return "image/png";
  if (startsWith(data, [0xff, 0xd8, 0xff])) return "image/jpeg";
  if (startsWith(data, ascii("GIF87a")) || startsWith(data, ascii("GIF89a"))) return "image/gif";
  if (startsWith(data, ascii("RIFF")) && startsWith(data, ascii("WEBP"), 8)) return "image/webp";
  if (startsWith(data, [0x50, 0x4b, 0x03, 0x04])) return "application/zip";
  const head = data.subarray(0, 1024);
  for (let i = 0; i + PDF_MAGIC.length <= head.length; i++) if (startsWith(head, PDF_MAGIC, i)) return PDF;
  return null;
}

/** Whether `data` looks like a `kind` file; text and CSV mustn't look like another kind. */
export function matches(data: Uint8Array, kind: string): boolean {
  const found = sniff(data);
  if (kind === "pdf") return found === PDF;
  if (kind === "docx" || kind === "xlsx") return found === "application/zip";
  if (kind === "image") return found !== null && IMAGES.has(found);
  return found === null;
}

/**
 * `[kind, mime]`: a known MIME wins, `text/plain` defers to the extension. With `data`, content
 * that doesn't look like that kind is refused, and an image's MIME type is the one its content has.
 */
export function detectKind(filename?: string | null, mime?: string | null, data?: Uint8Array | null): [string, string] {
  const ext = extension(filename ?? "");
  const extMime = Object.hasOwn(MIME_OF_EXT, ext) ? MIME_OF_EXT[ext] : undefined;
  const declared = (mime ?? "").toLowerCase().split(";")[0]!.trim();
  let found = Object.hasOwn(KIND_OF, declared) || IMAGES.has(declared) ? declared : extMime;
  if (declared === TEXT && extMime) found = extMime;
  if (found === undefined) throw new UnsupportedFile(`unsupported file type (mime=${mime}, ext=${ext})`);
  if (extMime && found !== extMime && !(IMAGES.has(found) && IMAGES.has(extMime))) {
    throw new UnsupportedFile(`mime/extension mismatch (mime=${found}, ext=${ext})`);
  }
  const kind = IMAGES.has(found) ? "image" : KIND_OF[found]!;
  if (data !== null && data !== undefined) {
    if (!matches(data, kind)) throw new UnsupportedFile(`the file's content is not ${kind}`);
    if (kind === "image") found = sniff(data) ?? found;
  }
  return [kind, found];
}
