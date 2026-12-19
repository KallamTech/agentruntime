"""An xlsx workbook cell by cell: values, formulas, number formats and defined names (SPEC §23.1)."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

from agentruntime.files.errors import FileError, FileTooLarge
from agentruntime.files.formulas import column_letters
from agentruntime.files.limits import Limits
from agentruntime.files.xlsx import DefinedName, read_book

log = logging.getLogger(__name__)


@dataclass
class Cell:
    ref: str
    value: Any
    """The cached value of a formula cell."""
    formula: str | None = None
    format: str | None = None
    """Its number format, None for General."""


@dataclass
class CellSheet:
    name: str
    index: int
    cells: list[Cell] = field(default_factory=list)


@dataclass
class Workbook:
    sheets: list[CellSheet]
    names: list[DefinedName]


def read_cells_here(data: bytes, limits: Limits, serials: bool = False) -> Workbook:
    """The workbook's cells in this process; ``serials`` keeps numbers under date formats as
    numbers."""
    if len(data) > limits.max_bytes:
        raise FileTooLarge("xlsx file is too large")
    try:
        book = read_book(data, limits.cells, translate=True, serials=serials)
    except (FileError, ImportError, MemoryError):
        raise
    except Exception as exc:
        log.debug("xlsx could not be read", exc_info=True)
        raise FileError("unreadable xlsx") from exc
    sheets = []
    for index, raw in enumerate(book.sheets, start=1):
        cells = []
        for row in raw.rows:
            for c, value in enumerate(row.values):
                formula = row.formulas[c]
                if formula == "=":
                    formula = None
                if value is None and formula is None:
                    continue
                fmt = row.formats[c]
                cells.append(
                    Cell(
                        f"{column_letters(c + 1)}{row.number}",
                        value,
                        formula,
                        None if fmt in (None, "General") else fmt,
                    )
                )
        sheets.append(CellSheet(raw.name, index, cells))
    return Workbook(sheets, book.names)
