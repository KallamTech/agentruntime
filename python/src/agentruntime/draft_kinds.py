"""Draft kinds (SPEC §36): tables, spreadsheets and code beside §33's markdown documents.

Checking each kind's content, its edits, how ``read_draft`` shows it and the file it exports to.
"""

from __future__ import annotations

import io
import math
import re
from dataclasses import dataclass
from typing import Any

DOCUMENT = "document"
CODE = "code"
TABLE = "table"
SPREADSHEET = "spreadsheet"
KINDS = (DOCUMENT, CODE, TABLE, SPREADSHEET)
TEXT_KINDS = (DOCUMENT, CODE)
GRID_OPERATIONS = ("replace", "append_rows", "set_cells")
SPREADSHEET_OPERATIONS = (*GRID_OPERATIONS, "format")

MAX_COLUMNS = 256
MAX_SHEETS = 32
MAX_SHEET_COLUMNS = 16_384
MAX_SHEET_ROWS = 1_048_576
MAX_CELLS = 100_000
MAX_DATA_CHARS = 1_000_000
MAX_CELL_CHARS = 32_767
MAX_FORMULA_CHARS = 8_192
MAX_SHEET_NAME_CHARS = 31
READ_ROWS = 200
MAX_FORMATS = 1000
MAX_FORMAT_CELLS = 100_000
MAX_NUMBER_FORMAT_CHARS = 255
MAX_NAMES = 256
MAX_NAME_CHARS = 255
MAX_NAME_REF_CHARS = 8192
ALIGNS = ("left", "center", "right")
FORMAT_KEYS = ("cells", "number", "bold", "align", "fill")

XLSX_TYPE = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
EXTENSIONS = {"python": "py", "typescript": "ts", "javascript": "js"}

_LANGUAGE = re.compile(r"[a-z0-9][a-z0-9+#._-]{0,31}")
_SHEET_FORBIDDEN = set(":\\/?*[]")
_CONTROL = re.compile("[\x00-\x08\x0b\x0c\x0e-\x1f]")
_A1 = re.compile(r"([A-Za-z]{1,3})([1-9][0-9]{0,6})")
_COLUMN = re.compile(r"[A-Za-z]{1,3}")
_FILL = re.compile(r"#[0-9A-Fa-f]{6}")
_NAME = re.compile(r"[A-Za-z_\\][A-Za-z0-9_.]*")
_R1C1 = re.compile(r"[Rr][0-9]*(?:[Cc][0-9]*)?|[Cc][0-9]*")
_ANY_CONTROL = re.compile("[\x00-\x1f]")
_BREAK = re.compile(r"\r\n|\r|\n")
_CSV_RISKY = ("=", "+", "-", "@", "\t", "\r")
_SAFE_INT = 2**53
UNKNOWN_KIND = "Unknown kind {kind}: use document, code, table or spreadsheet."


class DraftError(ValueError):
    """An edit or draft that can't be made; its message is meant for the model."""


@dataclass(frozen=True)
class DraftExport:
    """A version as a file: its bytes, their media type and the file extension."""

    data: bytes
    media_type: str
    extension: str


_ASCII_LOWER = str.maketrans("ABCDEFGHIJKLMNOPQRSTUVWXYZ", "abcdefghijklmnopqrstuvwxyz")


def check_language(language: Any) -> str:
    text = language.strip().translate(_ASCII_LOWER) if isinstance(language, str) else ""
    if not _LANGUAGE.fullmatch(text):
        raise DraftError("A code draft needs a language, such as python.")
    return text


def _collapse(text: str) -> str:
    return " ".join(text.split())


def _many(n: int, noun: str) -> str:
    return f"{n} {noun}" if n == 1 else f"{n} {noun}s"


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def check_cell(value: Any, spreadsheet: bool = False) -> Any:
    """A cell as kept: null, a boolean, a number (whole ones below 2^53 as integers) or text."""
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, int):
        if abs(value) < _SAFE_INT:
            return value
        try:
            value = float(value)
        except OverflowError:
            value = math.inf
    if isinstance(value, float):
        if not math.isfinite(value):
            raise DraftError("A number in a cell must be finite.")
        return int(value) if value.is_integer() and abs(value) < _SAFE_INT else value
    if not isinstance(value, str):
        raise DraftError("A cell holds text, a number, true, false or null.")
    if len(value) > MAX_CELL_CHARS:
        raise DraftError(f"A cell is limited to {MAX_CELL_CHARS} characters.")
    if spreadsheet:
        if _CONTROL.search(value):
            raise DraftError(
                "A spreadsheet cell can't hold control characters other than tab and line breaks."
            )
        if value.startswith("="):
            if not value[1:].strip():
                raise DraftError("A formula needs something after =.")
            if len(value) - 1 > MAX_FORMULA_CHARS:
                raise DraftError(f"A formula is limited to {MAX_FORMULA_CHARS} characters.")
    return value


def _rows(rows: Any, where: str) -> list:
    if rows is None:
        return []
    if not isinstance(rows, list):
        raise DraftError(f"The rows of {where} are a list of rows.")
    for n, row in enumerate(rows, 1):
        if not isinstance(row, list):
            raise DraftError(f"Row {n} of {where} is not a list of cells.")
    return rows


def _text_chars(values: Any) -> int:
    return sum(len(v) for v in values if isinstance(v, str))


def _sized(kind: str, cells: int, chars: int) -> None:
    if cells > MAX_CELLS:
        raise DraftError(f"A {kind} is limited to {MAX_CELLS} cells; this one would have {cells}.")
    if chars > MAX_DATA_CHARS:
        raise DraftError(
            f"A {kind} is limited to {MAX_DATA_CHARS} characters of text; this one would have"
            f" {chars}."
        )


def check_table(columns: Any, rows: Any) -> dict:
    """``{columns, rows}`` as kept: names collapsed, rows padded to the columns."""
    if not isinstance(columns, list) or not columns:
        raise DraftError("A table needs columns.")
    if len(columns) > MAX_COLUMNS:
        raise DraftError(f"A table is limited to {MAX_COLUMNS} columns.")
    names: list[str] = []
    for n, name in enumerate(columns, 1):
        clean = _collapse(name) if isinstance(name, str) else ""
        if not clean:
            raise DraftError(f"Column {n} needs a name.")
        if clean in names:
            raise DraftError(f"Column {clean} is named twice.")
        names.append(clean)
    width = len(names)
    kept = []
    for n, row in enumerate(_rows(rows, "the table"), 1):
        if len(row) > width:
            raise DraftError(
                f"Row {n} has {len(row)} cells; the table has {_many(width, 'column')}."
            )
        kept.append([check_cell(v) for v in row] + [None] * (width - len(row)))
    _sized(TABLE, width * len(kept), _text_chars(names) + sum(_text_chars(r) for r in kept))
    return {"columns": names, "rows": kept}


def _sheet_name(name: Any) -> str:
    text = name.strip() if isinstance(name, str) else ""
    if (
        not text
        or len(text) > MAX_SHEET_NAME_CHARS
        or any(c in _SHEET_FORBIDDEN for c in text)
        or text.startswith("'")
        or text.endswith("'")
        or _CONTROL.search(text)
    ):
        raise DraftError(
            f'"{text}" can\'t name a sheet: use 1 to 31 characters, none of : \\ / ? * [ ], not'
            " starting or ending with '."
        )
    return text


def _fold(name: str) -> str:
    return name.translate(_ASCII_LOWER)


def _place(ref: str) -> tuple[int, int] | None:
    found = _A1.fullmatch(ref)
    if found is None:
        return None
    column, row = column_number(found[1]), int(found[2])
    return (row, column) if column <= MAX_SHEET_COLUMNS and row <= MAX_SHEET_ROWS else None


def corners(ref: str) -> tuple[int, int, int, int]:
    """A kept range's top row, left column, bottom row and right column."""
    places = [p for p in (_place(c) for c in ref.split(":")) if p is not None]
    rows = [p[0] for p in places]
    columns = [p[1] for p in places]
    return min(rows), min(columns), max(rows), max(columns)


def _range(text: str) -> tuple[str, int]:
    given = text.strip()
    parts = given.split(":")
    if len(parts) <= 2 and all(_place(c) is not None for c in parts):
        top, left, bottom, right = corners(given)
        first = f"{column_letters(left)}{top}"
        last = f"{column_letters(right)}{bottom}"
        area = (bottom - top + 1) * (right - left + 1)
        return (first if first == last else f"{first}:{last}"), area
    raise DraftError(f"{given} is not a cell or range such as B2:B9.")


def _format(entry: Any) -> tuple[dict, int]:
    if not isinstance(entry, dict) or any(k not in FORMAT_KEYS for k in entry):
        raise DraftError("A format is {cells, number, bold, align, fill}.")
    if not isinstance(entry.get("cells"), str):
        raise DraftError("A format needs cells, such as B2:B9.")
    ref, area = _range(entry["cells"])
    kept: dict[str, Any] = {"cells": ref}
    number, bold, align, fill = (entry.get(k) for k in FORMAT_KEYS[1:])
    if number is not None:
        if (
            not isinstance(number, str)
            or not number.strip()
            or len(number) > MAX_NUMBER_FORMAT_CHARS
            or _ANY_CONTROL.search(number)
        ):
            raise DraftError(
                f"A number format is 1 to {MAX_NUMBER_FORMAT_CHARS} characters, such as #,##0.00."
            )
        kept["number"] = number
    if bold is not None:
        if not isinstance(bold, bool):
            raise DraftError("bold is true or false.")
        kept["bold"] = bold
    if align is not None:
        if not isinstance(align, str) or align not in ALIGNS:
            raise DraftError("align is left, center or right.")
        kept["align"] = align
    if fill is not None:
        if not isinstance(fill, str) or not _FILL.fullmatch(fill.strip()):
            raise DraftError("fill is a color such as #FFEE88.")
        kept["fill"] = fill.strip().upper()
    if len(kept) == 1:
        raise DraftError("A format needs number, bold, align or fill.")
    return kept, area


def _widths(widths: Any, name: str) -> dict:
    if widths is None:
        return {}
    if not isinstance(widths, dict):
        raise DraftError(f'The widths of sheet "{name}" map columns, such as B, to widths.')
    found: dict[str, Any] = {}
    for key, width in widths.items():
        letters = key.strip() if isinstance(key, str) else ""
        if not _COLUMN.fullmatch(letters) or column_number(letters) > MAX_SHEET_COLUMNS:
            raise DraftError(f"{letters} is not a column such as B.")
        letters = letters.upper()
        if letters in found:
            raise DraftError(f"Column {letters} is given two widths.")
        if (
            isinstance(width, bool)
            or not isinstance(width, (int, float))
            or not (math.isfinite(width) and 1 <= width <= 255)
        ):
            raise DraftError("A column width is a number from 1 to 255.")
        found[letters] = check_cell(width)
    return dict(sorted(found.items(), key=lambda item: column_number(item[0])))


def _freeze(freeze: Any) -> str | None:
    if freeze is None:
        return None
    row, column = parse_cell_ref(freeze)
    return None if (row, column) == (1, 1) else f"{column_letters(column)}{row}"


def good_name(name: str) -> bool:
    """Whether Excel takes ``name`` for a range: a letter, _ or a backslash first, then letters,
    digits, _ and ., and not like a cell (B4, R1C1)."""
    return (
        bool(_NAME.fullmatch(name))
        and len(name) <= MAX_NAME_CHARS
        and _place(name) is None
        and not _R1C1.fullmatch(name)
    )


def name_ref(ref: Any) -> str | None:
    """A name's reference as kept (without a leading =), or None when it can't be one."""
    text = ref.strip() if isinstance(ref, str) else ""
    if text.startswith("="):
        text = text[1:].strip()
    if not text or len(text) > MAX_NAME_REF_CHARS or _ANY_CONTROL.search(text):
        return None
    return text


def _names(names: Any) -> list:
    if names is None:
        return []
    if not isinstance(names, list):
        raise DraftError("names is a list of {name, ref}.")
    if len(names) > MAX_NAMES:
        raise DraftError(f"A spreadsheet is limited to {MAX_NAMES} names.")
    kept: list[dict] = []
    seen: set[str] = set()
    for entry in names:
        if not isinstance(entry, dict) or any(k not in ("name", "ref") for k in entry):
            raise DraftError("A name is {name, ref}.")
        name = entry.get("name")
        name = name.strip() if isinstance(name, str) else ""
        if not good_name(name):
            raise DraftError(
                f'"{name}" can\'t name a range: start with a letter or _, then letters, digits, _'
                f" or ., at most {MAX_NAME_CHARS} characters, not like a cell such as B4."
            )
        if _fold(name) in seen:
            raise DraftError(f"The name {name} is given twice.")
        seen.add(_fold(name))
        ref = name_ref(entry.get("ref"))
        if ref is None:
            raise DraftError(f"The name {name} needs a reference such as Sheet1!$B$2.")
        kept.append({"name": name, "ref": ref})
    return kept


def check_spreadsheet(sheets: Any, names: Any = None) -> dict:
    """``{sheets: [{name, rows, formats?, widths?, freeze?}], names?}`` as kept."""
    if not isinstance(sheets, list) or not sheets:
        raise DraftError("A spreadsheet needs a sheet.")
    if len(sheets) > MAX_SHEETS:
        raise DraftError(f"A spreadsheet is limited to {MAX_SHEETS} sheets.")
    kept: list[dict] = []
    seen: set[str] = set()
    cells = 0
    chars = 0
    covered = 0
    for sheet in sheets:
        if not isinstance(sheet, dict):
            raise DraftError("A sheet is {name, rows}.")
        name = _sheet_name(sheet.get("name"))
        if _fold(name) in seen:
            raise DraftError(f'Two sheets are named "{name}".')
        seen.add(_fold(name))
        rows = _rows(sheet.get("rows"), f'sheet "{name}"')
        if len(rows) > MAX_SHEET_ROWS:
            raise DraftError(f'Sheet "{name}" is limited to {MAX_SHEET_ROWS} rows.')
        out = []
        for row in rows:
            if len(row) > MAX_SHEET_COLUMNS:
                raise DraftError(f'Sheet "{name}" is limited to {MAX_SHEET_COLUMNS} columns.')
            out.append([check_cell(v, True) for v in row])
            cells += max(len(row), 1)
            chars += _text_chars(out[-1])
        chars += len(name)
        done: dict[str, Any] = {"name": name, "rows": out}
        given = sheet.get("formats")
        if given is not None:
            if not isinstance(given, list):
                raise DraftError(f'The formats of sheet "{name}" are a list.')
            if len(given) > MAX_FORMATS:
                raise DraftError(f'Sheet "{name}" is limited to {MAX_FORMATS} formats.')
            formats = []
            for entry in given:
                found, area = _format(entry)
                formats.append(found)
                covered += area
                chars += _text_chars(found.values())
            if formats:
                done["formats"] = formats
        widths = _widths(sheet.get("widths"), name)
        if widths:
            done["widths"] = widths
        freeze = _freeze(sheet.get("freeze"))
        if freeze is not None:
            done["freeze"] = freeze
        kept.append(done)
    if covered > MAX_FORMAT_CELLS:
        raise DraftError(
            f"Formats are limited to {MAX_FORMAT_CELLS} cells; these would cover {covered}."
        )
    named = _names(names)
    chars += sum(len(n["name"]) + len(n["ref"]) for n in named)
    _sized(SPREADSHEET, cells, chars)
    return {"sheets": kept, "names": named} if named else {"sheets": kept}


def check_content(kind: str, content: Any) -> Any:
    """Grid content as kept; text kinds are checked by the store."""
    if kind == TABLE:
        if not isinstance(content, dict):
            raise DraftError("A table needs columns.")
        return check_table(content.get("columns"), content.get("rows"))
    if kind == SPREADSHEET:
        if not isinstance(content, dict):
            raise DraftError("A spreadsheet needs a sheet.")
        return check_spreadsheet(content.get("sheets"), content.get("names"))
    raise DraftError(UNKNOWN_KIND.format(kind=kind))


def _need(items: Any, operation: str, what: str) -> list:
    if not isinstance(items, list) or not items:
        raise DraftError(f"{operation} needs {what}.")
    return items


def _sheet_index(content: dict, sheet: Any) -> int:
    sheets = content["sheets"]
    if sheet is None or not str(sheet).strip():
        return 0
    wanted = _fold(str(sheet).strip())
    for i, found in enumerate(sheets):
        if _fold(found["name"]) == wanted:
            return i
    names = ", ".join(f'"{s["name"]}"' for s in sheets)
    raise DraftError(f'No sheet "{str(sheet).strip()}"; the sheets are {names}.')


def column_number(letters: str) -> int:
    n = 0
    for c in letters.upper():
        n = n * 26 + ord(c) - 64
    return n


def column_letters(n: int) -> str:
    out = ""
    while n:
        n, r = divmod(n - 1, 26)
        out = chr(65 + r) + out
    return out


def parse_cell_ref(ref: Any) -> tuple[int, int]:
    """``B4`` as (row, column), both from 1."""
    if not isinstance(ref, str):
        raise DraftError("A spreadsheet cell is given by its reference, such as B4.")
    text = ref.strip()
    found = _place(text)
    if found is not None:
        return found
    raise DraftError(f"{text} is not a cell reference such as B4.")


def _get(edit: Any, name: str) -> Any:
    return edit.get(name) if isinstance(edit, dict) else getattr(edit, name, None)


def apply_grid_edit(kind: str, content: dict, edit: Any) -> dict:
    """The content a table or spreadsheet edit makes; raises a DraftError when it can't apply."""
    operation = _get(edit, "operation")
    if kind == TABLE and operation not in GRID_OPERATIONS:
        raise DraftError(f"Unknown operation {operation}: use replace, append_rows or set_cells.")
    if kind != TABLE and operation not in SPREADSHEET_OPERATIONS:
        raise DraftError(
            f"Unknown operation {operation}: use replace, append_rows, set_cells or format."
        )
    if kind == TABLE:
        if operation == "replace":
            return check_table(_get(edit, "columns"), _get(edit, "rows"))
        rows = [list(r) for r in content["rows"]]
        if operation == "append_rows":
            rows += _rows(_need(_get(edit, "rows"), "append_rows", "rows"), "the new rows")
            return check_table(content["columns"], rows)
        columns = content["columns"]
        for spec in _need(_get(edit, "cells"), "set_cells", "cells"):
            spec = spec if isinstance(spec, dict) else {}
            row, column = spec.get("row"), spec.get("column")
            if not _is_int(row) or not isinstance(column, str):
                raise DraftError("A table cell is given by its row (a number from 1) and column.")
            if not 1 <= row <= len(rows):
                raise DraftError(
                    f"Row {row} is not in the table, which has {_many(len(rows), 'row')}."
                )
            name = _collapse(column)
            if name not in columns:
                raise DraftError(f"No column {name}; the columns are {', '.join(columns)}.")
            rows[row - 1][columns.index(name)] = check_cell(spec.get("value"))
        return check_table(columns, rows)
    if operation == "replace":
        return check_spreadsheet(_keeping_look(_get(edit, "sheets"), content), _get(edit, "names"))
    sheets = [{**s, "rows": [list(r) for r in s["rows"]]} for s in content["sheets"]]
    names = content.get("names")
    target = sheets[_sheet_index(content, _get(edit, "sheet"))]
    if operation == "append_rows":
        target["rows"] += _rows(_need(_get(edit, "rows"), "append_rows", "rows"), "the new rows")
        return check_spreadsheet(sheets, names)
    if operation == "format":
        return check_spreadsheet(sheets, _formatted(target, names, edit))
    for spec in _need(_get(edit, "cells"), "set_cells", "cells"):
        spec = spec if isinstance(spec, dict) else {}
        row, column = parse_cell_ref(spec.get("cell"))
        while len(target["rows"]) < row:
            target["rows"].append([])
        cells = target["rows"][row - 1]
        if len(cells) < column:
            cells.extend([None] * (column - len(cells)))
        cells[column - 1] = check_cell(spec.get("value"), True)
    return check_spreadsheet(sheets, names)


_LOOK = ("formats", "widths", "freeze")


def _keeping_look(given: Any, content: Any) -> Any:
    """A replace's sheets: one that sets none of formats, widths and freeze keeps those of the sheet
    it replaces, the one with its name; format changes them."""
    if not isinstance(given, list) or not isinstance(content, dict):
        return given
    before = {_fold(s["name"]): s for s in content.get("sheets", [])}
    kept = []
    for sheet in given:
        if (
            isinstance(sheet, dict)
            and isinstance(sheet.get("name"), str)
            and all(sheet.get(key) is None for key in _LOOK)
        ):
            old = before.get(_fold(sheet["name"].strip()))
            if old is not None:
                sheet = {**sheet, **{key: old[key] for key in _LOOK if key in old}}
        kept.append(sheet)
    return kept


def _formatted(target: dict, names: Any, edit: Any) -> Any:
    """Applies a format edit to the sheet ``target``; the workbook's names after it."""
    formats, widths, freeze, given = (
        _get(edit, k) for k in ("formats", "widths", "freeze", "names")
    )
    if formats is None and widths is None and freeze is None and given is None:
        raise DraftError("format needs formats, widths, freeze or names.")
    if formats is not None:
        if not isinstance(formats, list):
            raise DraftError(f'The formats of sheet "{target["name"]}" are a list.')
        target["formats"] = [*target.get("formats", []), *formats]
    if widths is not None:
        if not isinstance(widths, dict):
            raise DraftError(
                f'The widths of sheet "{target["name"]}" map columns, such as B, to widths.'
            )
        merged = dict(target.get("widths", {}))
        for key, width in widths.items():
            letters = key.strip().upper() if isinstance(key, str) else key
            if width is None:
                merged.pop(letters, None)
            else:
                merged[letters] = width
        target["widths"] = merged
    if freeze is not None:
        target["freeze"] = freeze
    if given is None:
        return names
    if not isinstance(given, list):
        raise DraftError("names is a list of {name, ref}.")
    merged_names = [dict(n) for n in names or []]
    for entry in given:
        if not isinstance(entry, dict):
            raise DraftError("A name is {name, ref}.")
        name = entry.get("name")
        key = _fold(name.strip()) if isinstance(name, str) else None
        at = next((i for i, n in enumerate(merged_names) if _fold(n["name"]) == key), None)
        ref = entry.get("ref")
        if ref is None or (isinstance(ref, str) and not ref.strip()):
            if at is not None:
                merged_names.pop(at)
        elif at is not None:
            merged_names[at] = entry
        else:
            merged_names.append(entry)
    return merged_names


def show_cell(value: Any) -> str:
    """A cell as text: empty for null, TRUE or FALSE, whole numbers below 2^53 as digits, others
    as ``repr``."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return "TRUE" if value else "FALSE"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return str(int(value)) if value.is_integer() and abs(value) < _SAFE_INT else repr(value)
    return value


def _md_cell(value: Any) -> str:
    return _BREAK.sub(" ", show_cell(value)).replace("|", "\\|")


def _md_row(cells: list[str]) -> str:
    return "| " + " | ".join(cells) + " |"


def _md_grid(header: list[str], rows: list[list[str]]) -> str:
    lines = [_md_row(header), _md_row(["---"] * len(header))]
    lines += [_md_row(r) for r in rows[:READ_ROWS]]
    if len(rows) > READ_ROWS:
        lines.append(f"({len(rows) - READ_ROWS} more rows not shown)")
    return "\n".join(lines)


def format_table(content: dict) -> str:
    header = ["#"] + [_md_cell(c) for c in content["columns"]]
    rows = [[str(n)] + [_md_cell(v) for v in row] for n, row in enumerate(content["rows"], 1)]
    return _md_grid(header, rows)


def _format_text(entry: dict) -> str:
    parts = []
    if "number" in entry:
        parts.append(f"number {entry['number']}")
    if "bold" in entry:
        parts.append("bold" if entry["bold"] else "not bold")
    if "align" in entry:
        parts.append(f"align {entry['align']}")
    if "fill" in entry:
        parts.append(f"fill {entry['fill']}")
    return f"- {entry['cells']}: {', '.join(parts)}"


def format_spreadsheet(content: dict) -> str:
    parts = []
    for sheet in content["sheets"]:
        rows = sheet["rows"]
        width = max((len(r) for r in rows), default=0)
        if not width:
            lines = [f'Sheet "{sheet["name"]}": empty.']
        else:
            header = [""] + [column_letters(c) for c in range(1, width + 1)]
            grid = [
                [str(n)] + [_md_cell(v) for v in row] + [""] * (width - len(row))
                for n, row in enumerate(rows, 1)
            ]
            lines = [f'Sheet "{sheet["name"]}":\n{_md_grid(header, grid)}']
        if sheet.get("formats"):
            lines.append("Formats:")
            lines += [_format_text(f) for f in sheet["formats"]]
        if sheet.get("widths"):
            shown = ", ".join(f"{k} {show_cell(w)}" for k, w in sheet["widths"].items())
            lines.append(f"Widths: {shown}")
        if sheet.get("freeze"):
            lines.append(f"Freeze: {sheet['freeze']}")
        parts.append("\n".join(lines))
    if content.get("names"):
        parts.append(
            "\n".join(["Names:", *(f"- {n['name']} = {n['ref']}" for n in content["names"])])
        )
    return "\n\n".join(parts)


def _imported(cell: Any) -> Any:
    from agentruntime.files import format_cell

    if cell.formula is not None:
        return cell.formula
    value = cell.value
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value if math.isfinite(float(value)) else "#NUM!"
    if isinstance(value, str):
        text = _CONTROL.sub("", value)
        return "'" + text if text.startswith(("=", "'")) else text
    return format_cell(value)


def _number_runs(cells: Any) -> list[dict]:
    """Number formats as runs of one format in consecutive rows down each column, by column and
    first row, the first ``MAX_FORMATS``."""
    runs: dict[int, list] = {}
    found: list[tuple[int, int, dict]] = []

    def close(column: int) -> None:
        number, top, bottom = runs.pop(column)
        ref = f"{column_letters(column)}{top}"
        if bottom != top:
            ref += f":{column_letters(column)}{bottom}"
        found.append((column, top, {"cells": ref, "number": number}))

    for cell in cells:
        row, column = _place(cell.ref) or (0, 0)
        run = runs.get(column)
        if run is not None and (run[0] != cell.format or run[2] != row - 1):
            close(column)
            run = None
        if cell.format is None:
            continue
        if run is None:
            runs[column] = [cell.format, row, row]
        else:
            run[2] = row
    for column in list(runs):
        close(column)
    found.sort(key=lambda f: f[:2])
    return [f[2] for f in found[:MAX_FORMATS]]


def workbook_content(book: Any) -> dict:
    """A workbook read by ``agentruntime.files.read_cells`` (with ``serials``) as spreadsheet content:
    formulas kept, values, number formats by runs down each column, and the names Excel's rules
    take. Not checked."""
    sheets = []
    for sheet in book.sheets:
        rows: list[list] = []
        for cell in sheet.cells:
            row, column = _place(cell.ref) or (0, 0)
            while len(rows) < row:
                rows.append([])
            cells = rows[row - 1]
            if len(cells) < column:
                cells.extend([None] * (column - len(cells)))
            cells[column - 1] = _imported(cell)
        done: dict[str, Any] = {"name": sheet.name, "rows": rows}
        formats = _number_runs(sheet.cells)
        if formats:
            done["formats"] = formats
        sheets.append(done)
    names: list[dict] = []
    seen: set[str] = set()
    for defined in book.names:
        ref = name_ref(defined.ref)
        if good_name(defined.name) and ref is not None and _fold(defined.name) not in seen:
            seen.add(_fold(defined.name))
            names.append({"name": defined.name, "ref": ref})
    content: dict[str, Any] = {"sheets": sheets}
    if names:
        content["names"] = names[:MAX_NAMES]
    return content


def kind_label(kind: str, language: str | None) -> str:
    """How a list or a read names a draft's kind: ``table``, ``python code``."""
    return f"{language} code" if kind == CODE else kind


def utf8(text: str) -> bytes:
    """UTF-8, a lone surrogate as U+FFFD."""
    return text.encode("utf-16", "surrogatepass").decode("utf-16", "replace").encode("utf-8")


def _csv_field(value: Any) -> str:
    text = show_cell(value)
    if isinstance(value, str) and text.startswith(_CSV_RISKY):
        text = "'" + text
    if any(c in text for c in ',"\r\n'):
        text = '"' + text.replace('"', '""') + '"'
    return text


def to_csv(content: dict) -> bytes:
    """A table as CSV: UTF-8 with a byte order mark, CRLF line ends."""
    lines = [content["columns"], *content["rows"]]
    body = "".join(",".join(_csv_field(v) for v in line) + "\r\n" for line in lines)
    return utf8("﻿" + body)


def _xlsx_text(text: str) -> str:
    return text.encode("utf-16", "surrogatepass").decode("utf-16", "replace")


def cell_styles(sheet: dict) -> dict[tuple[int, int], dict]:
    """Each formatted cell's (row, column) and what its formats, applied in order, give it."""
    found: dict[tuple[int, int], dict] = {}
    for entry in sheet.get("formats", []):
        top, left, bottom, right = corners(entry["cells"])
        given = {k: v for k, v in entry.items() if k != "cells"}
        for r in range(top, bottom + 1):
            for c in range(left, right + 1):
                found.setdefault((r, c), {}).update(given)
    return found


def to_xlsx(content: dict) -> bytes:
    """A spreadsheet as an Excel workbook with live formulas (needs openpyxl, ``kallam-agentruntime[xlsx]``)."""
    try:
        from openpyxl import Workbook
        from openpyxl.styles import Alignment, Font, PatternFill
        from openpyxl.workbook.defined_name import DefinedName
    except ImportError as err:  # pragma: no cover - the extra is installed for tests
        raise ImportError(
            "Exporting a spreadsheet needs openpyxl: pip install 'kallam-agentruntime[xlsx]'"
        ) from err
    book = Workbook()
    book.remove(book.active)
    for sheet in content["sheets"]:
        page = book.create_sheet(sheet["name"])
        for r, row in enumerate(sheet["rows"], 1):
            for c, value in enumerate(row, 1):
                if value is None:
                    continue
                cell = page.cell(row=r, column=c)
                if isinstance(value, str):
                    text = _xlsx_text(value[1:] if value.startswith("'") else value)
                    cell.value = text
                    cell.data_type = "f" if value.startswith("=") else "s"
                else:
                    cell.value = value
        for (r, c), style in cell_styles(sheet).items():
            cell = page.cell(row=r, column=c)
            if "number" in style:
                cell.number_format = style["number"]
            if style.get("bold"):
                cell.font = Font(bold=True)
            if "align" in style:
                cell.alignment = Alignment(horizontal=style["align"])
            if "fill" in style:
                color = "FF" + style["fill"][1:]
                cell.fill = PatternFill(fill_type="solid", start_color=color, end_color=color)
        for letters, width in sheet.get("widths", {}).items():
            page.column_dimensions[letters].width = width
        if sheet.get("freeze"):
            page.freeze_panes = sheet["freeze"]
    for name in content.get("names", []):
        book.defined_names.add(DefinedName(name["name"], attr_text=name["ref"]))
    book.calculation.fullCalcOnLoad = True
    out = io.BytesIO()
    book.save(out)
    return out.getvalue()


def export_draft(version: Any) -> DraftExport:
    """A version as the file a host offers for download."""
    kind = getattr(version, "kind", DOCUMENT)
    if kind == TABLE:
        return DraftExport(to_csv(version.content), "text/csv; charset=utf-8", "csv")
    if kind == SPREADSHEET:
        return DraftExport(to_xlsx(version.content), XLSX_TYPE, "xlsx")
    if kind == CODE:
        extension = EXTENSIONS.get(version.language or "", "txt")
        return DraftExport(utf8(version.content), "text/plain; charset=utf-8", extension)
    return DraftExport(utf8(version.content), "text/markdown; charset=utf-8", "md")
