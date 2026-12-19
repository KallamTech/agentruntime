import { DatabaseSync } from "node:sqlite";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

import { strFromU8, unzipSync } from "fflate";
import { afterEach, beforeEach, describe, expect, it } from "vitest";

import { SourceCollector } from "../src/citations.js";
import { CodeLimits, type Sandbox } from "../src/code/core.js";
import {
  checkCell,
  columnLetters,
  formatSpreadsheet,
  MAX_CELLS,
  parseCellRef,
  READ_ROWS,
  showCell,
} from "../src/draft-kinds.js";
import { draftingModule, SqliteDraftStore, exportDraft, RUN_DRAFT } from "../src/drafting.js";
import type { EngineTool } from "../src/host.js";
import * as agentruntime from "../src/index.js";

let dir: string;
beforeEach(() => {
  dir = mkdtempSync(join(tmpdir(), "agentruntime-kinds-"));
});
afterEach(() => {
  rmSync(dir, { recursive: true, force: true });
});

const BOOK = {
  sheets: [
    {
      name: "Q1 & Q2",
      rows: [
        ["Item", "Amount"],
        ["<Rent>", 1200],
        ["Total", "=SUM(B2:B2)"],
        ["'=literal", true],
        [null, 0.1],
      ],
    },
  ],
};

describe("draft kinds", () => {
  it("keeps cells as values: whole numbers below 2^53 as integers, others as they are", () => {
    expect(checkCell(-0)).toBe(0);
    expect(Object.is(checkCell(-0), 0)).toBe(true);
    expect(() => checkCell(Number.NaN)).toThrow("must be finite");
    expect(() => checkCell({})).toThrow("A cell holds text");
    expect(() => checkCell("x".repeat(32768))).toThrow("limited to 32767");
    expect(() => checkCell(`=${"x".repeat(8193)}`, true)).toThrow("A formula is limited to 8192 characters.");
    expect(checkCell("=x")).toBe("=x");
    expect(showCell(2 ** 53 - 1)).toBe("9007199254740991");
    expect(showCell(2 ** 53)).toBe("9007199254740992.0");
    expect(showCell(1e21)).toBe("1e+21");
    expect(showCell(0.1)).toBe("0.1");
  });

  it("reads A1 references up to Excel's last cell", () => {
    expect(parseCellRef("xfd1048576")).toEqual([1048576, 16384]);
    expect(() => parseCellRef("A1048577")).toThrow("is not a cell reference");
    expect(() => parseCellRef("$A$1")).toThrow("is not a cell reference");
    expect(columnLetters(28)).toBe("AB");
  });

  it("refuses a table or spreadsheet past MAX_CELLS, counting an empty row as a cell", () => {
    const store = new SqliteDraftStore(":memory:");
    const rows = Array.from({ length: MAX_CELLS / 2 + 1 }, () => [1, 2]);
    expect(() => store.create("Big", { columns: ["A", "B"], rows }, "a", "", { kind: "table" })).toThrow(
      `A table is limited to ${MAX_CELLS} cells; this one would have ${MAX_CELLS + 2}.`,
    );
    const book = store.create("Book", { sheets: [{ name: "S", rows: [] }] }, "a", "", { kind: "spreadsheet" });
    expect(() =>
      store.apply(book.draft, { operation: "set_cells", cells: [{ cell: `A${MAX_CELLS + 1}`, value: 1 }] }, "a"),
    ).toThrow(`A spreadsheet is limited to ${MAX_CELLS} cells; this one would have ${MAX_CELLS + 1}.`);
    store.close();
  });

  it("shows at most READ_ROWS rows of a grid", () => {
    const rows = Array.from({ length: READ_ROWS + 3 }, (_, i) => [i]);
    const text = formatSpreadsheet({
      sheets: [
        { name: "S", rows },
        { name: "Empty", rows: [] },
      ],
    });
    expect(text).toContain("(3 more rows not shown)");
    expect(text).toContain('Sheet "Empty": empty.');
  });

  it("exports a workbook with live formulas, escaped text and the literal-text quote dropped", async () => {
    const store = new SqliteDraftStore(":memory:");
    const made = store.create("Book", BOOK, "a", "", { kind: "spreadsheet" });
    const file = await exportDraft(made);
    expect(file.extension).toBe("xlsx");
    const parts = unzipSync(file.data);
    expect(strFromU8(parts["xl/workbook.xml"]!)).toContain('<sheet name="Q1 &amp; Q2"');
    expect(strFromU8(parts["xl/workbook.xml"]!)).toContain('fullCalcOnLoad="1"');
    const sheet = strFromU8(parts["xl/worksheets/sheet1.xml"]!);
    expect(sheet).toContain('<c r="B3"><f>SUM(B2:B2)</f></c>');
    expect(sheet).toContain("&lt;Rent&gt;");
    expect(sheet).toContain('<c r="A4" t="inlineStr"><is><t xml:space="preserve">=literal</t></is></c>');
    expect(sheet).toContain('<c r="B4" t="b"><v>1</v></c>');
    expect(sheet).not.toContain('r="A5"');
    store.close();
  });

  it("adds the kind columns to a drafts file made before them", () => {
    const path = join(dir, "drafts.db");
    const old = new DatabaseSync(path);
    old.exec(`
      CREATE TABLE kare_drafts (id INTEGER PRIMARY KEY AUTOINCREMENT, title TEXT NOT NULL, version INTEGER NOT NULL);
      CREATE TABLE kare_draft_versions (id INTEGER PRIMARY KEY AUTOINCREMENT, draft INTEGER NOT NULL,
        version INTEGER NOT NULL, content TEXT NOT NULL, description TEXT NOT NULL, by TEXT NOT NULL,
        at TEXT NOT NULL, UNIQUE (draft, version));
      INSERT INTO kare_drafts (title, version) VALUES ('Memo', 1);
      INSERT INTO kare_draft_versions (draft, version, content, description, by, at)
        VALUES (1, 1, '# Memo', '', 'agent', '2026-01-01T00:00:00.000Z');
    `);
    old.close();
    const store = new SqliteDraftStore(path);
    expect(store.get("1")).toMatchObject({ content: "# Memo", kind: "document", language: null });
    expect(store.create("T", { columns: ["A"] }, "a", "", { kind: "table" }).kind).toBe("table");
    store.close();
  });

  it("runs a code draft in the module's sandbox with its limits", async () => {
    const store = new SqliteDraftStore(":memory:");
    store.create("Script", "print(1)", "a", "", { kind: "code", language: "python" });
    const runs: [string, string, number][] = [];
    const sandbox: Sandbox = {
      run: (language, code, limits) => {
        runs.push([language, code, limits.seconds]);
        return Promise.resolve({ status: "timeout", exitCode: null, stdout: "", stderr: "", truncated: false });
      },
    };
    const limits = new CodeLimits({ seconds: 3, codeChars: 10 });
    const built = await draftingModule(store, { sandbox, codeLimits: limits }).build({
      configurable: {},
      store: null,
      sources: new SourceCollector(),
      effort: "fast",
    });
    const run = built.find((t) => t.name === RUN_DRAFT) as EngineTool;
    expect(await run.invoke({ draft: "1" })).toBe("[timed out after 3 s and was stopped]");
    expect(runs).toEqual([["python", "print(1)", 3]]);
    store.apply("1", { operation: "replace", content: "print(12345)" }, "a");
    expect(await run.invoke({ draft: "1" })).toBe("The code is 12 characters; the limit is 10.");
    expect(agentruntime.exportDraft).toBe(exportDraft);
    store.close();
  });
});
