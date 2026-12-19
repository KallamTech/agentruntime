import { readFileSync } from "node:fs";
import { resolve } from "node:path";

import { HumanMessage } from "@langchain/core/messages";
import { zipSync } from "fflate";
import { describe, expect, it } from "vitest";

import { Attachments } from "../src/attachments.js";
import { MAX_XML_BYTES } from "../src/files/docx.js";
import {
  fileLoader,
  parseFile,
  pyFixed,
  readSheets,
  renderPdfPages,
  sniffDelimiter,
  splitCsv,
} from "../src/files/index.js";

const FILES = resolve(import.meta.dirname, "../../conformance/cases/files");
const read = (name: string) => new Uint8Array(readFileSync(resolve(FILES, name)));

describe("files", () => {
  it("refuses a docx bomb", async () => {
    const zip = zipSync({ "word/document.xml": new Uint8Array(MAX_XML_BYTES + 1).fill(32) });
    await expect(parseFile(zip, "docx")).rejects.toThrow(/too large/);
  });

  it("renders pages at the asked dpi", async () => {
    const [pages, total] = await renderPdfPages(read("scanned.pdf"), 1, 72);
    const view = new DataView(pages[0]!.buffer, pages[0]!.byteOffset);
    expect([total, view.getUint32(16), view.getUint32(20)]).toEqual([3, 612, 792]);
  });

  it("splits and sniffs csv", () => {
    expect(splitCsv('a,"b,""c"""\r\nd,"e\nf"\rg', ",")).toEqual([["a", 'b,"c"'], ["d", "e\nf"], ["g"]]);
    expect(sniffDelimiter("a|b|c\n1|2|3\n")).toBe("|");
    expect(sniffDelimiter("just one column\nmore\n")).toBe(",");
  });

  it("formats like Python's fixed-point", () => {
    expect(pyFixed(0.125, 2)).toBe("0.12");
    expect(pyFixed(0.375, 2)).toBe("0.38");
    expect(pyFixed(-0.001, 2)).toBe("-0.00");
    expect(pyFixed(1e22, 2)).toBe("10000000000000000000000.00");
    expect(pyFixed(5e-324, 3)).toBe("0.000");
  });

  it("feeds Attachments and is cached", async () => {
    const fetched: unknown[] = [];
    const attachments = new Attachments(
      fileLoader(async (att) => {
        fetched.push(att.id);
        return read(att.file as string);
      }),
    );
    const messages = [new HumanMessage({ content: "Summarize", additional_kwargs: { message_id: "m1" } })];
    const att = { id: "a1", kind: "csv", filename: "t.csv", file: "tabs.csv", message_id: "m1" };
    const first = await attachments.inline(messages, [att], false);
    const again = await attachments.inline(messages, [att], false);
    expect(first[0]!.content).toEqual(again[0]!.content);
    expect(String(first[0]!.content).startsWith('<attachment id="a1" kind="csv" filename="t.csv">\na\tb\tc')).toBe(
      true,
    );
    expect(fetched).toEqual(["a1"]);
  });

  it("renders a huge page within the pixel cap", async () => {
    const [pages] = await renderPdfPages(read("huge_page.pdf"), 1);
    const view = new DataView(pages[0]!.buffer, pages[0]!.byteOffset);
    expect(Math.max(view.getUint32(16), view.getUint32(20))).toBeLessThanOrEqual(2000);
  });

  it("splits runs of quotes in linear time", async () => {
    const started = Date.now();
    await readSheets(new TextEncoder().encode(`h1,h2\nx${'"'.repeat(400_000)}\n`), "csv");
    expect(Date.now() - started).toBeLessThan(3000);
  });
});

describe("folders", () => {
  it("skips links and lists a file's time in whole milliseconds", async () => {
    const { mkdtempSync, mkdirSync, rmSync, symlinkSync, utimesSync, writeFileSync } = await import("node:fs");
    const { tmpdir } = await import("node:os");
    const { join } = await import("node:path");
    const { scanFolder } = await import("../src/files/index.js");
    const root = mkdtempSync(join(tmpdir(), "agentruntime-scan-"));
    const outside = mkdtempSync(join(tmpdir(), "agentruntime-outside-"));
    try {
      writeFileSync(join(outside, "secret.txt"), "not here");
      mkdirSync(join(root, "docs"));
      writeFileSync(join(root, "docs", "a.txt"), "a");
      utimesSync(join(root, "docs", "a.txt"), 1_700_000_000.1234, 1_700_000_000.1234);
      symlinkSync(outside, join(root, "linked"), "dir");
      symlinkSync(join(outside, "secret.txt"), join(root, "secret.txt"));
      const scan = await scanFolder(root);
      expect(scan.files).toEqual([{ path: "docs/a.txt", size: 1, modified: 1_700_000_000_123 }]);
      expect(await scanFolder(join(root, "missing"))).toEqual({ files: [], tooLarge: [], more: false, unread: [""] });
    } finally {
      rmSync(root, { recursive: true, force: true });
      rmSync(outside, { recursive: true, force: true });
    }
  });
});

describe("folders it can't read", () => {
  it("names a folder it can't open, and the root when it is gone", async () => {
    const { chmodSync, mkdtempSync, mkdirSync, rmSync, writeFileSync } = await import("node:fs");
    const { tmpdir } = await import("node:os");
    const { join } = await import("node:path");
    const { scanFolder } = await import("../src/files/index.js");
    const root = mkdtempSync(join(tmpdir(), "agentruntime-unread-"));
    try {
      mkdirSync(join(root, "shut"));
      writeFileSync(join(root, "shut", "x.txt"), "x");
      writeFileSync(join(root, "y.txt"), "y");
      chmodSync(join(root, "shut"), 0o000);
      const scan = await scanFolder(root);
      chmodSync(join(root, "shut"), 0o755);
      expect([scan.files.map((f) => f.path), scan.unread]).toEqual([["y.txt"], ["shut"]]);
      expect((await scanFolder(join(root, "missing"))).unread).toEqual([""]);
    } finally {
      rmSync(root, { recursive: true, force: true });
    }
  });
});
