import { readFileSync } from "node:fs";
import { resolve } from "node:path";

import { strToU8, zipSync } from "fflate";
import { describe, expect, it, vi } from "vitest";

import { SourceCollector } from "../src/citations.js";
import { applyGridEdit, checkSpreadsheet, DraftError, workbookContent } from "../src/draft-kinds.js";
import { SqliteDraftStore, draftingModule } from "../src/drafting.js";
import type { Cell, Workbook } from "../src/files/cells.js";
import { Duration } from "../src/files/dates.js";
import { cellReferences, isAggregate, moveFormula } from "../src/files/formulas.js";
import { readCells } from "../src/files/index.js";
import { decodeWorkbook } from "../src/files/isolate.js";
import * as xlsx from "../src/files/xlsx.js";
import type { ToolModule } from "../src/modules.js";
import {
  cellText,
  formatWorkbook,
  MAX_NAMES_SHOWN,
  MAX_SECTIONS,
  MAX_TOTALS,
  SHEET_CELLS,
  type SheetSource,
  SheetTables,
  sheetTotals,
  spreadsheetModule,
} from "../src/spreadsheets.js";

const FILES = resolve(import.meta.dirname, "../../conformance/cases/files");
const read = (name: string) => new Uint8Array(readFileSync(resolve(FILES, name)));
const MAIN = "http://schemas.openxmlformats.org/spreadsheetml/2006/main";
const REL = "http://schemas.openxmlformats.org/officeDocument/2006/relationships";
const LOCAL = { isolate: false };

function book(names: string, sheet = '<sheetData><row r="1"><c r="A1"><v>1</v></c></row></sheetData>'): Uint8Array {
  return zipSync({
    "xl/workbook.xml": strToU8(
      `<workbook xmlns="${MAIN}" xmlns:r="${REL}"><sheets><sheet name="S" sheetId="1" r:id="rId1"/></sheets>${names}</workbook>`,
    ),
    "xl/_rels/workbook.xml.rels": strToU8(
      '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">' +
        `<Relationship Id="rId1" Type="${REL}/worksheet" Target="worksheets/sheet1.xml"/></Relationships>`,
    ),
    "xl/worksheets/sheet1.xml": strToU8(`<worksheet xmlns="${MAIN}">${sheet}</worksheet>`),
  });
}

async function tools(module: ToolModule, configurable = {}) {
  const built = await module.build({ configurable, store: null, sources: new SourceCollector(), effort: "fast" });
  return Object.fromEntries(built.map((t) => [t.name, t]));
}

const cell = (
  ref: string,
  value: Cell["value"],
  formula: string | null = null,
  format: string | null = null,
): Cell => ({
  ref,
  value,
  formula,
  format,
});

describe("cells", () => {
  it("leaves what isn't a reference", () => {
    expect(moveFormula('="B2', 1, 1)).toBe('="B2');
    expect(moveFormula("=A1+[x[y]", 1, 1)).toBe("=B2+[x[y]");
    expect(moveFormula("=B2:C3", -1, -2)).toBe("=#REF!:A2");
    expect(cellReferences("=SUM(B2:B9)+'x'!C3")).toEqual([
      [2, 2],
      [9, 2],
      [3, 3],
    ]);
    expect(isAggregate("=Sum(B2)")).toBe(true);
    expect(isAggregate("='SUM(B2)'!A1")).toBe(false);
  });

  it("leaves names past the rules out", async () => {
    const long = "n".repeat(256);
    const names =
      "<definedNames>" +
      '<definedName name="ok">S!$A$1</definedName>' +
      '<definedName name="bad_local" localSheetId="x">S!$A$1</definedName>' +
      '<definedName name="shown" hidden="true">S!$A$1</definedName>' +
      `<definedName name="${long}">S!$A$1</definedName>` +
      '<definedName name="nested">S!<x>$B$2</x>$A$1</definedName>' +
      "</definedNames>" +
      '<definedNames><definedName name="second">S!$A$1</definedName></definedNames>';
    const found = await readCells(book(names), LOCAL);
    expect(found.names).toEqual([
      { name: "ok", ref: "S!$A$1", sheet: null },
      { name: "nested", ref: "S!$A$1", sheet: null },
    ]);
  });

  it("checks the size here and wraps failures", async () => {
    await expect(readCells(new Uint8Array(10), { isolate: false, maxBytes: 5 })).rejects.toThrow(/too large/);
    const spy = vi.spyOn(xlsx, "readBook").mockRejectedValueOnce(new TypeError("boom"));
    await expect(readCells(book(""), LOCAL)).rejects.toThrow(/unreadable xlsx/);
    spy.mockRestore();
  });

  it.each([
    [[]],
    [{ sheets: [], names: [], more: 1 }],
    [{ sheets: [{ name: "S" }], names: [] }],
    [{ sheets: [{ name: "S", index: 1, cells: [["A1"]] }], names: [] }],
    [{ sheets: [], names: [["n", "r"]] }],
  ])("refuses an odd workbook from the worker: %j", (found) => {
    expect(() => decodeWorkbook(found)).toThrow(/unknown workbook/);
  });

  it("reads a workbook back from the worker", () => {
    const found = decodeWorkbook({
      sheets: [{ name: "S", index: 1, cells: [["A1", ["duration", 1000], null, "[h]:mm"]] }],
      names: [["n", "S!$A$1", "S"]],
    });
    expect(found.sheets[0]!.cells[0]!.value).toEqual(new Duration(1000));
    expect(found.names).toEqual([{ name: "n", ref: "S!$A$1", sheet: "S" }]);
  });

  it("shows a value", () => {
    expect([null, true, false, 2, 0.5, "=x", "'y", "a\r\nb\u0001c"].map((v) => cellText(v))).toEqual([
      "",
      "TRUE",
      "FALSE",
      "2",
      "0.5",
      "'=x",
      "''y",
      "a b c",
    ]);
    expect(cellText(new Duration(26 * 3600 * 1000))).toBe("26:00:00");
    expect(cellText(new Date(Date.UTC(2026, 0, 2, 3, 4)))).toBe("2026-01-02 03:04");
  });

  it("cuts a long workbook everywhere", () => {
    const totals = Array.from({ length: MAX_TOTALS + 2 }, (_, i) =>
      cell(`B${i + 1}`, i + 1, `=SUM(A${i + 1}:A${i + 2})`),
    );
    const heads: Cell[] = [];
    for (let n = 0; n < MAX_SECTIONS + 2; n++) {
      const row = 10_000 + n * 4;
      heads.push(cell(`A${row}`, `Part ${n}`), cell(`B${row + 1}`, 1));
    }
    const names = Array.from({ length: MAX_NAMES_SHOWN + 1 }, (_, i) => ({
      name: `n${i}`,
      ref: "S!$A$1",
      sheet: null,
    }));
    const shown = formatWorkbook("Big", {
      sheets: [
        { name: "S", index: 1, cells: [...totals, ...heads] },
        { name: "E", index: 2, cells: [] },
      ],
      names,
    });
    expect(shown).toContain("(2 more totals)");
    expect(shown).toContain("| (2 more)");
    expect(shown).toContain("(1 more names)");
    expect(shown).toContain('Sheet "E": no cells.');
    expect(sheetTotals([])).toEqual([]);
  });

  it("caps a sheet in full", () => {
    const sheet = {
      name: "S",
      index: 1,
      cells: Array.from({ length: SHEET_CELLS + 2 }, (_, i) => cell(`A${i + 1}`, i)),
    };
    const workbook: Workbook = { sheets: [sheet], names: [] };
    expect(formatWorkbook("W", workbook, sheet, new Map([[1, "t_w_1"]]))).toMatch(
      /\(2 cells not shown; query t_w_1 for the rest\)$/,
    );
    expect(formatWorkbook("W", workbook, sheet)).toMatch(/\(2 cells not shown\)$/);
  });

  it("reads the file again for each call", async () => {
    let data = read("ledger.xlsx");
    const tables = new SheetTables();
    await tables.load({ id: "led", title: "Ledger", kind: "xlsx", data: () => Promise.resolve(data) });
    const readTool = (await tools(spreadsheetModule(tables))).read_spreadsheet!;
    expect(String(await readTool.invoke({ source: "led" }))).toMatch(/^"Ledger": 2 sheets\./);
    data = new TextEncoder().encode("not a workbook");
    expect(String(await readTool.invoke({ source: "led" }))).toMatch(/^"Ledger" could not be read: unreadable xlsx/);
    tables.remove("led");
    expect(tables.sources()).toEqual([]);
    tables.close();
  });
});

const sheetWith = (look: Record<string, unknown> = {}) => [{ name: "S", rows: [[1]], ...look }];

describe("a spreadsheet's look", () => {
  it.each([
    [{ formats: "B2" }, 'The formats of sheet "S" are a list.'],
    [{ widths: ["B"] }, 'The widths of sheet "S" map columns, such as B, to widths.'],
    [{ names: "n" }, "names is a list of {name, ref}."],
    [{ names: ["n"] }, "A name is {name, ref}."],
  ])("checks a format edit's parts: %j", (edit, message) => {
    const content = checkSpreadsheet(sheetWith());
    expect(() => applyGridEdit("spreadsheet", content, { operation: "format", ...edit } as never)).toThrow(
      new DraftError(message),
    );
  });

  it("changes nothing when removing a name that isn't there", () => {
    const content = checkSpreadsheet(sheetWith(), [{ name: "a", ref: "S!$A$1" }]);
    const done = applyGridEdit("spreadsheet", content, { operation: "format", names: [{ name: "b", ref: " " }] });
    expect((done as { names?: unknown }).names).toEqual([{ name: "a", ref: "S!$A$1" }]);
  });

  it("makes spreadsheet content from a workbook", () => {
    const content = workbookContent({
      sheets: [
        {
          name: "S",
          index: 1,
          cells: [
            cell("A1", Infinity),
            cell("A2", new Date(Date.UTC(2026, 0, 2))),
            cell("B1", 1, null, "0.0"),
            cell("B2", 2, null, "0.00"),
            cell("B4", 4, null, "0.00"),
            cell("C1", 1, null, "0%"),
            cell("C2", 2),
            cell("C3", 3, null, "0%"),
          ],
        },
      ],
      names: [],
    });
    expect(content.sheets[0]!.rows).toEqual([
      ["#NUM!", 1, 1],
      ["2026-01-02", 2, 2],
      [null, null, 3],
      [null, 4],
    ]);
    expect(content.sheets[0]!.formats!.map((f) => f.cells)).toEqual(["B1", "B2", "B4", "C1", "C3"]);
  });

  it("awaits the workbooks and their bytes", async () => {
    const store = new SqliteDraftStore(":memory:");
    const source: SheetSource = {
      id: "led",
      title: "Ledger",
      kind: "xlsx",
      data: () => Promise.resolve(read("ledger.xlsx")),
    };
    const write = (await tools(draftingModule(store, { workbooks: () => Promise.resolve([source]) }))).write_draft!;
    expect(await write.invoke({ title: "L", from_file: "led" })).toBe("Draft 1 created: L (version 1).");
    expect(store.get("1")!.description).toBe('From "Ledger"');
    store.close();
  });
});
