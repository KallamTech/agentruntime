// An xlsx workbook cell by cell: values, formulas, number formats and defined names (SPEC §23).

import { asFileError, FileTooLarge } from "./errors.js";
import { columnLetters } from "./formulas.js";
import type { Limits } from "./limits.js";
import { type CellValue, type DefinedName, readBook } from "./xlsx.js";

export interface Cell {
  ref: string;
  /** The cached value of a formula cell. */
  value: CellValue;
  formula: string | null;
  /** Its number format, null for General. */
  format: string | null;
}

export interface CellSheet {
  name: string;
  index: number;
  cells: Cell[];
}

export interface Workbook {
  sheets: CellSheet[];
  names: DefinedName[];
}

/** The workbook's cells in this thread; `serials` keeps numbers under date formats as numbers. */
export async function readCellsHere(data: Uint8Array, limits: Limits, serials = false): Promise<Workbook> {
  if (data.length > limits.maxBytes) throw new FileTooLarge("xlsx file is too large");
  let book;
  try {
    book = await readBook(data, limits.cells, { translate: true, serials });
  } catch (err) {
    throw asFileError(err, "xlsx");
  }
  const sheets = book.sheets.map((raw, i): CellSheet => {
    const cells: Cell[] = [];
    for (const row of raw.rows) {
      row.values.forEach((value, c) => {
        let formula = row.formulas[c] ?? null;
        if (formula === "=") formula = null;
        if (value === null && formula === null) return;
        const format = row.formats[c] ?? null;
        cells.push({
          ref: `${columnLetters(c + 1)}${row.number}`,
          value,
          formula,
          format: format === null || format === "General" ? null : format,
        });
      });
    }
    return { name: raw.name, index: i + 1, cells };
  });
  return { sheets, names: book.names };
}
