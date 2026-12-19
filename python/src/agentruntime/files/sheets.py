"""Spreadsheets (xlsx, csv) as sheets of header + rows, and as text for a model."""

from __future__ import annotations

import logging
import re
import sys
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta
from typing import Any, Iterator, Sequence

from agentruntime.files.errors import EmptyFile, FileError, FileTooLarge
from agentruntime.files.limits import Limits
from agentruntime.files.text import cap_text, decode
from agentruntime.files.xlsx import MAX_FORMAT_CHARS, RawRow, read_workbook

log = logging.getLogger(__name__)

SHEET_MARKER = "# Sheet: "
CELL_SEP = "\t"
EXCEL_ERRORS = {"#DIV/0!", "#N/A", "#REF!", "#VALUE!", "#NAME?", "#NUM!", "#NULL!"}
DELIMITERS = (",", ";", "\t", "|")

_NUMERIC_STR_RE = re.compile(r"[-+]?\d[\d.,:\-\s]*%?")
_FMT_DECIMALS_RE = re.compile(r"0\.(0+)")
_HEADER_SCAN_ROWS = 15
_SYNTH_COL_RE = re.compile(r"col_\d+")
_PUNCT_ONLY_RE = re.compile(r"[\W_]+")
_COL_REF_RE = re.compile(r"\$?([A-Z]{1,3})\$?\d+")
_SNIFF_CHARS = 8192
_MAX_DECIMALS = 30


@dataclass
class Sheet:
    name: str
    index: int
    header: list[str]
    rows: list[list[Any]]
    preamble: list[str] = field(default_factory=list)
    display: list[list[str]] = field(default_factory=list)
    column_formulas: list[dict] | None = None
    first_data_row: int = 0
    columns: list[int] = field(default_factory=list)

    @property
    def row_count(self) -> int:
        return len(self.rows)


def _trim_number(text: str) -> str:
    return text.rstrip("0").rstrip(".") if "." in text else text


def format_cell(value: object, number_format: str | None = None) -> str:
    """A cell as text: whitespace collapsed, errors blank, dates ISO, numbers by their format."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str):
        cleaned = " ".join(value.split())
        return "" if cleaned in EXCEL_ERRORS else cleaned
    if isinstance(value, datetime):
        day = f"{value.year:04d}-{value.month:02d}-{value.day:02d}"
        return day if value.time() == time(0) else f"{day} {value.hour:02d}:{value.minute:02d}"
    if isinstance(value, date):
        return f"{value.year:04d}-{value.month:02d}-{value.day:02d}"
    if isinstance(value, time):
        return f"{value.hour:02d}:{value.minute:02d}:{value.second:02d}"
    if isinstance(value, timedelta):
        ms = value // timedelta(milliseconds=1)
        sign, ms = ("-", -ms) if ms < 0 else ("", ms)
        seconds = ms // 1000
        return f"{sign}{seconds // 3600}:{seconds // 60 % 60:02d}:{seconds % 60:02d}"
    if isinstance(value, (int, float)):
        fmt = number_format or ""
        if len(fmt) > MAX_FORMAT_CHARS:
            fmt = ""
        match = _FMT_DECIMALS_RE.search(fmt)
        fmt_decimals = min(len(match.group(1)), _MAX_DECIMALS) if match else None
        if "%" in fmt:
            decimals = fmt_decimals if fmt_decimals is not None else 2
            return _trim_number(f"{value * 100:.{decimals}f}") + " %"
        as_float = float(value)
        if as_float.is_integer() and abs(as_float) < 1e15:
            return str(int(as_float))
        if fmt_decimals is not None:
            decimals = fmt_decimals
        else:
            decimals = 2 if abs(as_float) >= 1 else 4
        return _trim_number(f"{as_float:.{decimals}f}")
    return str(value)


def _cell_kind(value: object) -> str:
    if value is None:
        return "empty"
    if isinstance(value, (bool, int, float, datetime, date, time, timedelta)):
        return "number"
    text = str(value).strip()
    if not text or text in EXCEL_ERRORS or _PUNCT_ONLY_RE.fullmatch(text):
        return "empty"
    return "number" if _NUMERIC_STR_RE.fullmatch(text) else "text"


def _text_score(row: Sequence[object]) -> int:
    return sum(1 for c in row if _cell_kind(c) == "text")


def _has_number(row: Sequence[object]) -> bool:
    return any(_cell_kind(c) == "number" for c in row)


def _trim_trailing_empty(row: Sequence[object]) -> list[object]:
    trimmed = list(row)
    while trimmed and _cell_kind(trimmed[-1]) == "empty":
        trimmed.pop()
    return trimmed


def _name_cell(value: object) -> str:
    return format_cell(value) if _cell_kind(value) == "text" else ""


def _forward_fill(row: Sequence[object], width: int) -> list[str]:
    out: list[str] = []
    last = ""
    for i in range(width):
        cell = _name_cell(row[i]) if i < len(row) else ""
        if cell:
            last = cell
        out.append(last)
    return out


def _dedupe_names(names: list[str]) -> list[str]:
    seen: dict[str, int] = {}
    out: list[str] = []
    for name in names:
        count = seen.get(name, 0) + 1
        seen[name] = count
        out.append(name if count == 1 else f"{name} ({count})")
    return out


def detect_header(rows: list[list[object]]) -> tuple[list[str], list[str], int]:
    """``(header, preamble, first_data_row)`` for a sheet's rows.

    Banner rows above the header become the preamble; a group row directly above and a
    sub-header row directly below fold into the column names. An all-numeric sheet gets
    ``col_N`` names and no header row.
    """
    candidates = rows[:_HEADER_SCAN_ROWS]
    scores = [_text_score(r) for r in candidates]
    best = max(scores, default=0)
    if best == 0:
        width = len(_trim_trailing_empty(rows[0])) if rows else 0
        return [f"col_{i}" for i in range(width)], [], 0

    threshold = max(1, 0.6 * best)
    header_idx = next(i for i, s in enumerate(scores) if s >= threshold)
    header_score = scores[header_idx]

    above_idx: int | None = None
    if header_idx > 0:
        above = candidates[header_idx - 1]
        if (
            not _has_number(above)
            and 3 <= scores[header_idx - 1] < header_score
            and scores[header_idx - 1] >= 0.2 * header_score
        ):
            above_idx = header_idx - 1

    below_idx: int | None = None
    numeric_rows = sum(1 for r in candidates if _has_number(r))
    if header_idx + 1 < len(candidates) and numeric_rows >= 0.5 * len(candidates):
        below = candidates[header_idx + 1]
        if not _has_number(below) and 2 <= scores[header_idx + 1] < header_score:
            below_idx = header_idx + 1

    block = [candidates[i] for i in (above_idx, header_idx, below_idx) if i is not None]
    width = max(len(_trim_trailing_empty(r)) for r in block)
    main = [_name_cell(c) for c in candidates[header_idx][:width]]
    main += [""] * (width - len(main))
    above_cells = (
        _forward_fill(candidates[above_idx], width) if above_idx is not None else [""] * width
    )
    below_cells = (
        [_name_cell(c) for c in candidates[below_idx][:width]] if below_idx is not None else []
    )
    below_cells += [""] * (width - len(below_cells))

    names: list[str] = []
    for i in range(width):
        parts: list[str] = []
        for part in (above_cells[i], main[i], below_cells[i]):
            if part and (not parts or parts[-1] != part):
                parts.append(part)
        names.append(" / ".join(parts) or f"col_{i}")

    preamble_end = above_idx if above_idx is not None else header_idx
    preamble = [
        " | ".join(
            cell
            for cell in (format_cell(c) for c in r)
            if cell and not _PUNCT_ONLY_RE.fullmatch(cell)
        )
        for r in candidates[:preamble_end]
    ]
    first_data = (below_idx if below_idx is not None else header_idx) + 1
    return _dedupe_names(names), preamble, first_data


def _fit_width(row: list[Any], width: int, pad: Any) -> list[Any]:
    if len(row) < width:
        return row + [pad] * (width - len(row))
    return row[:width]


def _repeats_header(names: Sequence[set[str]], cells: Sequence[str]) -> bool:
    filled = [(i, c) for i, c in enumerate(cells) if c]
    if len(filled) < 3:
        return False
    hits = sum(1 for i, c in filled if c.casefold() in names[i])
    return hits >= 0.8 * len(filled)


def _columns_to_keep(header: Sequence[str], display: Sequence[Sequence[str]]) -> list[int]:
    keep = [
        i
        for i, name in enumerate(header)
        if not (_SYNTH_COL_RE.fullmatch(name) and len({row[i] for row in display}) <= 1)
    ]
    return keep or list(range(len(header)))


class _Budget:
    """Cells a read may still lay out, once rows are padded to their sheet's width."""

    def __init__(self, cells: int) -> None:
        self.cells = cells

    def take(self, n: int) -> None:
        self.cells -= n
        if self.cells < 0:
            raise FileTooLarge("spreadsheet has too many cells")


def _shower() -> Any:
    seen: dict[str, str] = {}

    def show(value: object, fmt: str | None) -> str:
        if isinstance(value, str):
            out = seen.get(value)
            if out is None:
                out = seen[value] = format_cell(value)
            return out
        return format_cell(value, fmt)

    return show


def build_sheet(
    name: str,
    index: int,
    rows: list[list[object]],
    formats: list[list[str | None]] | None = None,
) -> Sheet | None:
    """A sheet from its non-empty rows (and their number formats), or None when there are none."""
    return _build(name, index, rows, formats, None, _Budget(sys.maxsize))[0]


def _build(
    name: str,
    index: int,
    rows: list[list[object]],
    formats: list[list[str | None]] | None,
    max_rows: int | None,
    budget: _Budget,
) -> tuple[Sheet | None, bool]:
    """The sheet and whether data rows past ``max_rows`` were left out."""
    if not rows:
        return None, False
    header, preamble, first_data = detect_header(rows)
    width = len(header)
    names = [set(h.casefold().split(" / ")) for h in header]
    show = _shower()
    data_rows: list[list[object]] = []
    display: list[list[str]] = []
    more = False
    for i in range(first_data, len(rows)):
        raw = _fit_width(list(rows[i]), width, None)
        fmts = _fit_width(list(formats[i]), width, None) if formats is not None else [None] * width
        raw = [None if isinstance(c, str) and c.strip() in EXCEL_ERRORS else c for c in raw]
        shown = [show(c, f) for c, f in zip(raw, fmts, strict=True)]
        if _repeats_header(names, shown):
            continue
        if max_rows is not None and len(data_rows) >= max_rows:
            more = True
            break
        budget.take(width)
        data_rows.append(raw)
        display.append(shown)
    keep = _columns_to_keep(header, display)
    if len(keep) < width:
        header = [header[i] for i in keep]
        data_rows = [[row[i] for i in keep] for row in data_rows]
        display = [[row[i] for i in keep] for row in display]
    sheet = Sheet(
        name=name,
        index=index,
        header=header,
        rows=data_rows,
        preamble=preamble,
        display=display,
        first_data_row=first_data,
        columns=keep,
    )
    return sheet, more


def render_sheet(sheet: Sheet, max_rows: int | None = None) -> str:
    """Marker, preamble, tab-separated header, a blank line, then one line per row."""
    lines: list[str] = [f"{SHEET_MARKER}{sheet.name}"]
    lines.extend(line for line in sheet.preamble if line)
    lines.append(CELL_SEP.join(sheet.header))
    lines.append("")
    for cells in sheet.display[:max_rows]:
        rendered = CELL_SEP.join(cells).rstrip(CELL_SEP)
        if rendered:
            lines.append(rendered)
    return "\n".join(lines)


def column_formulas(rows: list[list[object]], width: int) -> list[dict]:
    """Per column of the data rows: ``role`` (formula / value / mixed / empty), first formula, columns it reads."""
    stats = [
        {"role": "empty", "formula_preview": None, "depends_on_columns": []} for _ in range(width)
    ]
    for row in rows:
        for i, value in enumerate(row[:width]):
            if value is None or (isinstance(value, str) and not value.strip()):
                continue
            entry = stats[i]
            if isinstance(value, str) and value.startswith("="):
                if entry["role"] == "empty":
                    entry["role"] = "formula"
                elif entry["role"] == "value":
                    entry["role"] = "mixed"
                if entry["formula_preview"] is None:
                    entry["formula_preview"] = value[:120]
                    entry["depends_on_columns"] = sorted(
                        {m.group(1) for m in _COL_REF_RE.finditer(value)}
                    )
            elif entry["role"] == "empty":
                entry["role"] = "value"
            elif entry["role"] == "formula":
                entry["role"] = "mixed"
    return stats


def _raw_xlsx(data: bytes, limits: Limits) -> list[tuple[str, list[RawRow], list[RawRow]]]:
    out = []
    for raw in read_workbook(data, limits.cells):
        filled = [row for row in raw.rows if any(_cell_kind(v) != "empty" for v in row.values)]
        out.append((raw.name, raw.rows, filled))
    return out


def _read_xlsx(data: bytes, limits: Limits) -> list[Sheet]:
    sheets: list[Sheet] = []
    budget = _Budget(limits.cells)
    for index, (name, all_rows, filled) in enumerate(_raw_xlsx(data, limits), start=1):
        sheet, _ = _build(
            name,
            index,
            [row.values for row in filled],
            [row.formats for row in filled],
            None,
            budget,
        )
        if sheet is None:
            continue
        start = filled[sheet.first_data_row].number if sheet.first_data_row < len(filled) else None
        rows = [
            [f if f is not None else v for v, f in zip(row.values, row.formulas, strict=True)]
            for row in all_rows
            if start is not None and row.number >= start
        ]
        stats = column_formulas(rows, max(sheet.columns, default=-1) + 1)
        sheet.column_formulas = [stats[i] for i in sheet.columns]
        sheets.append(sheet)
    if not sheets:
        raise EmptyFile("xlsx has no readable cell data")
    return sheets


def _csv_rows(text: str, delimiter: str) -> Iterator[list[str]]:
    special = re.compile('["\r\n' + re.escape(delimiter) + "]")
    row: list[str] = []
    cell: list[str] = []
    filled = False
    i = 0
    n = len(text)
    while i < n:
        found = special.search(text, i)
        j = found.start() if found else n
        if j > i:
            chunk = text[i:j]
            cell.append(chunk)
            filled = filled or not chunk.isspace()
        if j >= n:
            break
        ch = text[j]
        i = j + 1
        if ch == '"':
            if filled:
                cell.append('"')
                continue
            cell = []
            while True:
                end = text.find('"', i)
                if end < 0:
                    chunk = text[i:]
                    if chunk:
                        cell.append(chunk)
                        filled = filled or not chunk.isspace()
                    i = n
                    break
                if end > i:
                    chunk = text[i:end]
                    cell.append(chunk)
                    filled = filled or not chunk.isspace()
                if end + 1 < n and text[end + 1] == '"':
                    cell.append('"')
                    filled = True
                    i = end + 2
                    continue
                i = end + 1
                break
        elif ch == delimiter:
            row.append("".join(cell))
            cell, filled = [], False
        else:
            row.append("".join(cell))
            yield row
            row, cell, filled = [], [], False
            if ch == "\r" and i < n and text[i] == "\n":
                i += 1
    if cell or row:
        row.append("".join(cell))
        yield row


def split_csv(text: str, delimiter: str) -> list[list[str]]:
    """Rows of ``text``: ``"`` quotes a field and doubles inside one; CR, LF and CRLF end a row."""
    return list(_csv_rows(text, delimiter))


def sniff_delimiter(text: str) -> str:
    """The delimiter that splits the most sample rows into the same number (>1) of fields."""
    sample = text[:_SNIFF_CHARS]
    cut = max(sample.rfind("\n"), sample.rfind("\r"))
    if 0 < cut < len(sample) - 1 and len(text) > _SNIFF_CHARS:
        sample = sample[:cut]
    best, best_score = ",", 0
    for delimiter in DELIMITERS:
        counts: dict[int, int] = {}
        for row in _csv_rows(sample, delimiter):
            if any(c.strip() for c in row):
                counts[len(row)] = counts.get(len(row), 0) + 1
        score = max((n for width, n in counts.items() if width > 1), default=0)
        if score > best_score:
            best, best_score = delimiter, score
    return best


def _read_csv(data: bytes, limits: Limits) -> list[Sheet]:
    text = decode(data)
    if text is None:
        raise FileError("unreadable csv: not decodable text")
    rows: list[list[object]] = []
    cells = 0
    for row in _csv_rows(text, sniff_delimiter(text)):
        stripped = [c.strip() for c in row]
        if any(stripped):
            cells += len(stripped)
            if cells > limits.cells:
                raise FileTooLarge("spreadsheet has too many cells")
            rows.append(stripped)
    sheet, _ = _build("data", 1, rows, None, None, _Budget(limits.cells))
    if sheet is None:
        raise EmptyFile("csv has no readable rows")
    return [sheet]


def read_sheets_here(data: bytes, kind: str, limits: Limits) -> list[Sheet]:
    """The sheets of an ``xlsx`` or ``csv`` file, read in this process."""
    if kind not in ("xlsx", "csv"):
        raise FileError(f"not a spreadsheet kind: {kind!r}")
    if len(data) > limits.max_bytes:
        raise FileTooLarge(f"{kind} file is too large")
    try:
        return _read_xlsx(data, limits) if kind == "xlsx" else _read_csv(data, limits)
    except (FileError, ImportError, MemoryError):
        raise
    except Exception as exc:
        log.debug("%s could not be read", kind, exc_info=True)
        raise FileError(f"unreadable {kind}") from exc


def _row_text(cells: Sequence[str], budget: int) -> str:
    last = len(cells)
    while last and not cells[last - 1]:
        last -= 1
    taken: list[str] = []
    size = -1
    for cell in cells[:last]:
        taken.append(cell)
        size += len(cell) + 1
        if size > budget:
            break
    return CELL_SEP.join(taken)


class _Out:
    """Lines joined by ``\\n``, stopping once past ``limit`` characters."""

    def __init__(self, limit: int) -> None:
        self.limit = limit
        self.lines: list[str] = []
        self.size = -1

    @property
    def full(self) -> bool:
        return self.size > self.limit

    def add(self, line: str) -> None:
        if not self.full:
            line = line[: self.room() + 1]
            self.lines.append(line)
            self.size += len(line) + 1

    def room(self) -> int:
        return max(self.limit - self.size, 0)

    def text(self) -> str:
        return "\n".join(self.lines)


def parse_xlsx(data: bytes, limits: Limits) -> tuple[str, bool]:
    """Every sheet as text, ``limits.rows`` data rows at most across them."""
    out = _Out(limits.text_chars)
    remaining = limits.rows
    truncated = False
    budget = _Budget(limits.cells)
    first = True
    for name, _, filled in _raw_xlsx(data, limits):
        sheet, more = _build(
            name,
            0,
            [row.values for row in filled],
            [row.formats for row in filled],
            remaining,
            budget,
        )
        if sheet is None:
            continue
        if more:
            truncated = True
            if remaining <= 0:
                break
        if not first:
            out.add("")
        first = False
        out.add(f"{SHEET_MARKER}{sheet.name}")
        for line in sheet.preamble:
            if line:
                out.add(line)
        out.add(_row_text(sheet.header, out.room()))
        out.add("")
        for cells in sheet.display:
            if out.full:
                break
            rendered = _row_text(cells, out.room())
            if rendered:
                out.add(rendered)
        remaining -= sheet.row_count
    if first:
        raise EmptyFile("xlsx has no readable cell data")
    body, cut = cap_text(out.text(), limits)
    if truncated:
        banner = (
            f"⚠️ Truncated to first {limits.rows} rows across all sheets ({limits.truncated()})."
        )
        return f"{banner}\n\n{body}", True
    return body, cut
