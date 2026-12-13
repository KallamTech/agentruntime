// PDF text and page images for scanned PDFs, through pdf.js (unpdf) and @napi-rs/canvas.

import type * as UnpdfModule from "unpdf";

import { log } from "../log.js";
import { pyFormatG, pyLen } from "../py.js";
import { FileError, FileTooLarge, ImageOnlyPdf, LockedFile, requires } from "./errors.js";

type Unpdf = typeof UnpdfModule;
const MAX_SIDE_PX = 2000;
const MAX_IMAGE_PIXELS = 40_000_000;
type Proxy = Awaited<ReturnType<Unpdf["getDocumentProxy"]>>;

export function tookTooLong(seconds: number): FileTooLarge {
  return new FileTooLarge(`reading the file took longer than ${pyFormatG(seconds, 6)} seconds`);
}

async function open(data: Uint8Array): Promise<[Unpdf, Proxy]> {
  const unpdf: Unpdf = await requires("unpdf", () => import("unpdf"));
  try {
    return [
      unpdf,
      await unpdf.getDocumentProxy(new Uint8Array(data), { verbosity: 0, maxImageSize: MAX_IMAGE_PIXELS }),
    ];
  } catch (err) {
    if ((err as { name?: string }).name === "PasswordException") {
      throw new LockedFile("This PDF is password-protected. Remove the password and attach it again.");
    }
    throw new FileError("unreadable pdf");
  }
}

function turn(): Promise<void> {
  return new Promise((resolve) => setImmediate(resolve));
}

/** Runs `work` on the open document, destroying it once `seconds` pass. */
async function withDeadline<T>(pdf: Proxy, seconds: number, work: (expired: () => boolean) => Promise<T>): Promise<T> {
  const wait = Math.max(0, seconds * 1000);
  // The clock decides, not the timer: a timer fires late, and a short document can be read before it does.
  const end = performance.now() + wait;
  const expired = (): boolean => performance.now() >= end;
  const timer = setTimeout(() => void pdf.loadingTask.destroy(), wait);
  try {
    const result = await work(expired);
    if (expired()) throw tookTooLong(seconds);
    return result;
  } catch (err) {
    if (expired()) throw tookTooLong(seconds);
    throw err;
  } finally {
    clearTimeout(timer);
    await pdf.loadingTask.destroy();
  }
}

/**
 * `[text, pages, failedPages]`; a page that fails is counted, not fatal. Pages are read in order
 * until the text passes `maxChars`.
 */
export async function parsePdf(
  data: Uint8Array,
  maxPages: number,
  maxChars: number,
  seconds: number,
): Promise<[string, number, number]> {
  const [, pdf] = await open(data);
  return withDeadline(pdf, seconds, async (expired) => {
    const pages = pdf.numPages;
    if (pages > maxPages) throw new FileTooLarge(`This PDF has ${pages} pages; the limit is ${maxPages}.`);
    const parts: string[] = [];
    let tried = 0;
    let failed = 0;
    let size = -2;
    for (let n = 1; n <= pages; n++) {
      await turn();
      if (expired()) throw tookTooLong(seconds);
      tried += 1;
      let text: string;
      try {
        const content = await (await pdf.getPage(n)).getTextContent();
        text = content.items.map((item) => ("str" in item ? item.str + (item.hasEOL ? "\n" : "") : "")).join("");
      } catch {
        if (expired()) throw tookTooLong(seconds);
        failed += 1;
        continue;
      }
      if (text) {
        parts.push(text);
        size += pyLen(text) + 2;
        if (size > maxChars) break;
      }
    }
    if (tried && failed === tried) throw new FileError(`unreadable pdf: no text could be read from ${tried} pages`);
    if (pages && !parts.length) throw new ImageOnlyPdf(`pdf has no extractable text (${pages} pages)`);
    return [parts.join("\n\n"), pages, failed];
  });
}

/**
 * PNGs of the first pages and the page count; a page that fails is left out. Rendering stops at
 * `maxPages` or before the PNGs pass `maxBytes`.
 */
export async function renderPdf(
  data: Uint8Array,
  maxPages: number,
  dpi: number,
  maxBytes: number,
  seconds: number,
  firstPage = 1,
): Promise<[Uint8Array[], number]> {
  await requires("@napi-rs/canvas", () => import("@napi-rs/canvas"));
  const [unpdf, pdf] = await open(data);
  return withDeadline(pdf, seconds, async (expired) => {
    const total = pdf.numPages;
    const out: Uint8Array[] = [];
    let size = 0;
    const start = Math.max(1, firstPage);
    for (let n = start; n <= Math.min(total, start + maxPages - 1); n++) {
      await turn();
      if (expired()) throw tookTooLong(seconds);
      let png: Uint8Array;
      try {
        const viewport = (await pdf.getPage(n)).getViewport({ scale: 1 });
        const scale = Math.min(dpi / 72, MAX_SIDE_PX / Math.max(viewport.width, viewport.height, 1));
        png = new Uint8Array(
          await unpdf.renderPageAsImage(pdf, n, { canvasImport: () => import("@napi-rs/canvas"), scale }),
        );
      } catch (err) {
        if (expired()) throw tookTooLong(seconds);
        log.debug(`pdf page ${n} could not be rendered`, err);
        continue;
      }
      size += png.length;
      if (size > maxBytes) break;
      out.push(png);
    }
    return [out, total];
  });
}
