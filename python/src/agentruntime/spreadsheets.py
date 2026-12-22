"""Spreadsheets as SQL tables (SPEC §34).

Each sheet of a host's xlsx and CSV files in an in-memory SQLite table with typed columns,
read-only queries over the tables a run may read, and tools for agents.
"""

from __future__ import annotations

import asyncio
import inspect
import re
import sqlite3
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import date
from typing import TYPE_CHECKING, Any, Awaitable, Callable, Iterable, Iterator, Literal, Sequence

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from agentruntime.host import ToolPolicy, ToolRequest
from agentruntime.modules import ToolModule
from agentruntime.search import _open, _transaction

if TYPE_CHECKING:
    from agentruntime.files import Limits, Sheet

SPREADSHEETS_MODULE = "spreadsheets"
LIST_TABLES_TOOL = "list_spreadsheet_tables"
QUERY_TOOL = "query_spreadsheets"
READ_TOOL = "read_spreadsheet"
QUERY_LIMIT = 200
MAX_QUERY_LIMIT = 2000
MAX_COMBINATIONS = 100_000_000
MAX_VALUE_BYTES = 10_000_000
MAX_RESULT_CHARS = 50_000_000
QUERY_SECONDS = 10
CELL_CHARS = 1000
SAMPLE_CHARS = 40
SAMPLES = 3
MAX_COLUMNS = 2000
OVERVIEW_CELLS = 400
SHEET_CELLS = 5000
MAX_TOTALS = 40
MAX_SECTIONS = 40
MAX_NAMES_SHOWN = 100
VALUE_CHARS = 200
SECTION_CHARS = 120

SPREADSHEET_GUIDANCE = (
    "Spreadsheets can be queried with SQL. Call list_spreadsheet_tables first, then query_spreadsheets "
    "against the table aliases it gives, quoting column names in double quotes exactly as listed. Let SQL "
    "do the arithmetic (SUM, AVG, COUNT, GROUP BY) instead of reading rows and adding them up yourself. "
    "A formula column holds the sheet's own results: use them rather than recomputing them. A sheet's own "
    "total and subtotal rows are rows too: leave them out of sums. To see how an Excel sheet works out its "
    "numbers (its formulas, its own totals, its named ranges), read it with read_spreadsheet, and quote a "
    "total the file computes, by its cell, rather than recomputing it. Quote numbers exactly as the results "
    "give them."
)

LIST_DESCRIPTION = (
    "List the spreadsheet tables you can query: each sheet is a table, with its alias, its row count and "
    "its columns (name, type, sample values and, for Excel, whether the column is a formula). Call this "
    f"before {QUERY_TOOL}."
)

QUERY_DESCRIPTION = (
    "Run one read-only SQL query (SQLite: a SELECT or WITH statement) over the spreadsheet tables, "
    f"using the aliases {LIST_TABLES_TOOL} gives and column names in double quotes exactly as listed. "
    f"Returns the rows tab-separated, at most `limit` of them (default {QUERY_LIMIT}, at most "
    f"{MAX_QUERY_LIMIT})."
)

_NUMBER_TEXT = re.compile(r"[-+]?(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?|[-+]?\.[0-9]+")
_DATE_TEXT = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}(?:[ T][0-9]{2}:[0-9]{2}(?::[0-9]{2})?)?")
_SQL_TYPES = {
    "number": "REAL",
    "boolean": "INTEGER",
    "date": "TEXT",
    "text": "TEXT",
    "mixed": "TEXT",
}
_ASCII_LOWER = str.maketrans("ABCDEFGHIJKLMNOPQRSTUVWXYZ", "abcdefghijklmnopqrstuvwxyz")
_NOT_ALIAS = re.compile(r"[^a-z0-9_]")
_WORD_START = re.compile(r"[A-Za-z_]")
_WORD_CHAR = re.compile(r"[A-Za-z0-9_$]")
_CONTROL = re.compile(r"[\t\r\n]")

ColumnType = Literal["number", "text", "date", "boolean", "mixed"]
_ONE_STATEMENT = "Run one statement at a time."
_READ_ONLY = "Only SELECT or WITH queries can be run."


@dataclass
class SheetSource:
    """A host's spreadsheet file; ``data()`` gives its bytes (or an awaitable of them)."""

    id: str
    title: str
    kind: Literal["xlsx", "csv"]
    data: Callable[[], bytes | Awaitable[bytes]]


@dataclass
class TableColumn:
    name: str
    type: ColumnType
    # For an xlsx: formula, value, mixed or empty (§23); None for a CSV.
    role: str | None
    formula: str | None
    samples: list[str] = field(default_factory=list)


@dataclass
class TableInfo:
    alias: str
    source: str
    title: str
    sheet: str
    preamble: list[str]
    columns: list[TableColumn]
    rows: int
    # Rows past ``limits.rows`` were left out.
    truncated: bool


@dataclass
class QueryResult:
    columns: list[str]
    rows: list[list[Any]]
    truncated: bool


class SpreadsheetQueryError(Exception):
    pass


def _classify(raw: object, shown: str) -> tuple[str, Any]:
    if raw is None:
        return "blank", None
    if isinstance(raw, bool):
        return "boolean", 1 if raw else 0
    if isinstance(raw, (int, float)):
        return "number", float(raw)
    if isinstance(raw, date):
        return "date", shown
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return "blank", None
        if _NUMBER_TEXT.fullmatch(text):
            return "number", float(text.replace(",", ""))
        if _DATE_TEXT.fullmatch(text):
            return "date", text
    return "text", shown


def _ascii_lower(text: str) -> str:
    return text.translate(_ASCII_LOWER)


def column_names(header: Sequence[str]) -> list[str]:
    """Header names made distinct the way SQLite compares identifiers (ASCII letters folded)."""
    seen: set[str] = set()
    out = []
    for name in header:
        candidate, n = name, 2
        while _ascii_lower(candidate) in seen:
            candidate, n = f"{name} ({n})", n + 1
        seen.add(_ascii_lower(candidate))
        out.append(candidate)
    return out


def quote_name(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def table_alias(source: str, index: int) -> str:
    """``t_<id>_<sheet index>``, the id's ASCII letters lower-cased and every other character but
    digits and ``_`` made ``_``."""
    return f"t_{_NOT_ALIAS.sub('_', _ascii_lower(source))}_{index}"


def _cut(text: str, limit: int) -> str:
    return text[:limit] + "…" if len(text) > limit else text


def show_value(value: Any) -> str:
    """A value as the tools show it: whole numbers below 10¹⁶ plainly, other numbers by ``repr``."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return str(int(value))
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return str(int(value)) if value.is_integer() and abs(value) < 1e16 else repr(value)
    if isinstance(value, (bytes, bytearray, memoryview)):
        return f"<{len(value)} bytes>"
    return str(value)


@dataclass
class _Built:
    info: TableInfo
    sql_types: list[str]
    rows: list[list[Any]]


def _build_table(source: SheetSource, sheet: Sheet, max_rows: int) -> _Built | None:
    width = min(len(sheet.header), MAX_COLUMNS)
    if not width:
        return None
    names = column_names(sheet.header[:width])
    kept = sheet.rows[:max_rows]

    def shown(r: int, c: int) -> str:
        row = sheet.display[r] if r < len(sheet.display) else []
        return row[c] if c < len(row) else ""

    cells = [
        [_classify(row[c] if c < len(row) else None, shown(r, c)) for c in range(width)]
        for r, row in enumerate(kept)
    ]
    types: list[str] = []
    for c in range(width):
        kinds = {row[c][0] for row in cells} - {"blank"}
        types.append("mixed" if len(kinds) > 1 else next(iter(kinds), "text"))
    rows = [
        [
            None if kind == "blank" else shown(r, c) if types[c] == "mixed" else value
            for c, (kind, value) in enumerate(row)
        ]
        for r, row in enumerate(cells)
    ]
    columns = []
    for c, name in enumerate(names):
        stats = sheet.column_formulas[c] if sheet.column_formulas else None
        samples: list[str] = []
        for row in rows:
            if len(samples) >= SAMPLES:
                break
            if row[c] is None:
                continue
            text = _cut(show_value(row[c]), SAMPLE_CHARS)
            if text not in samples:
                samples.append(text)
        columns.append(
            TableColumn(
                name=name,
                type=types[c],  # type: ignore[arg-type]
                role=stats["role"] if stats else None,
                formula=stats["formula_preview"] if stats else None,
                samples=samples,
            )
        )
    info = TableInfo(
        alias=table_alias(source.id, sheet.index),
        source=source.id,
        title=source.title,
        sheet=sheet.name,
        preamble=[p for p in sheet.preamble if p],
        columns=columns,
        rows=len(rows),
        truncated=len(sheet.rows) > max_rows,
    )
    return _Built(info, [_SQL_TYPES[t] for t in types], rows)


def _tables_note(allowed: Sequence[TableInfo]) -> str:
    if not allowed:
        return "No tables are available."
    return "Tables: " + ", ".join(t.alias for t in allowed) + "."


def check_statement(sql: str) -> str:
    """The statement up to its ``;``. Refuses a blank query, a second statement and any but SELECT
    and WITH; comments, strings and quoted names are skipped."""
    return _scan(sql)[0]


def _scan(sql: str) -> tuple[str, list[str]]:
    text = sql.strip()
    quoted: list[str] = []
    first: str | None = None
    end: int | None = None
    i = 0
    while i < len(text):
        c = text[i]
        if text.startswith("--", i):
            stop = text.find("\n", i)
            i = len(text) if stop < 0 else stop + 1
            continue
        if text.startswith("/*", i):
            stop = text.find("*/", i + 2)
            i = len(text) if stop < 0 else stop + 2
            continue
        if c.isspace():
            i += 1
            continue
        if c == ";":
            if end is None:
                end = i
            i += 1
            continue
        if end is not None:
            raise SpreadsheetQueryError(_ONE_STATEMENT)
        if c in "'\"`[":
            close = "]" if c == "[" else c
            j = i + 1
            while True:
                stop = text.find(close, j)
                if stop < 0:
                    j = len(text)
                    break
                j = stop + 1
                if close == "]" or text[j : j + 1] != close:
                    break
                j += 1
            if first is None:
                first = ""
            quoted.append(text[i:j])
            i = j
        elif _WORD_START.match(c):
            j = i + 1
            while j < len(text) and _WORD_CHAR.match(text[j]):
                j += 1
            if first is None:
                first = text[i:j]
            i = j
        else:
            if first is None:
                first = ""
            i += 1
    if first is None:
        raise SpreadsheetQueryError("Write a query.")
    if _ascii_lower(first) not in ("select", "with"):
        raise SpreadsheetQueryError(_READ_ONLY)
    return (text if end is None else text[:end].strip()), quoted


def _sql_message(err: Exception, allowed: Sequence[TableInfo]) -> str:
    message = str(err).split(" - should this be", 1)[0]
    # SQLite quotes the name in newer versions only; one text in every version.
    message = re.sub(r'^no such column: "(.*)"$', r"no such column: \1", message)
    return f"{message}. {_tables_note(allowed)}" if message.startswith("no such table") else message


_JOIN_HINT = "Join tables on matching columns (ON a.x = b.x), or narrow each one first."
_TOO_MANY = f"The query goes through too many combinations of rows. {_JOIN_HINT}"
_TOO_LARGE = "The result is too large. Select fewer or shorter values."


def _combinations(program: Sequence[Sequence[Any]], rows: dict[int, int]) -> int:
    """How many combinations of rows the busiest nested full scans of a compiled query go
    through; ``rows`` by each table's root page. What runs once in a loop counts once."""
    sizes: dict[int, int] = {}
    scans: list[tuple[int, int, int]] = []
    once: list[tuple[int, int]] = []
    for addr, opcode, p1, p2, *_ in program:
        if opcode == "OpenRead":
            sizes[p1] = rows.get(p2, 0)
        elif opcode == "Once":
            once.append((addr, p2))
        elif opcode in ("Rewind", "Last") and p1 in sizes:
            end = next(
                (
                    op[0]
                    for op in program[addr + 1 :]
                    if op[1] in ("Next", "Prev") and op[2] == p1 and op[3] > addr
                ),
                None,
            )
            if end is not None:
                scans.append((addr, end, sizes[p1]))
    most = 0
    for start, _, size in scans:
        total = size
        for outer, end, times in scans:
            repeated = not any(outer < o < start < stop for o, stop in once)
            if outer < start < end and repeated:
                total *= times
        most = max(most, total)
    return most


class SheetTables:
    """A host's spreadsheets as tables of an in-memory SQLite database, one per sheet."""

    def __init__(self, limits: Limits | None = None) -> None:
        self.limits = limits
        self._db = _open(":memory:")
        # Without it a misspelt "column" is read as a string; Python 3.11 can't turn it off.
        self._strings = not hasattr(self._db, "setconfig")
        if not self._strings:
            self._db.setconfig(sqlite3.SQLITE_DBCONFIG_DQS_DML, False)
            self._db.setconfig(sqlite3.SQLITE_DBCONFIG_DQS_DDL, False)
        self._db.execute("PRAGMA query_only = ON")
        self._using = threading.RLock()
        self._loaded: dict[str, list[TableInfo]] = {}
        self._sources: dict[str, SheetSource] = {}

    def _max_rows(self) -> int:
        from agentruntime.files import DEFAULT_LIMITS

        return (self.limits or DEFAULT_LIMITS).rows

    async def load(self, source: SheetSource) -> list[TableInfo]:
        """Reads the source and (re)places its tables. Fails, keeping what was there, when it
        can't be read."""
        from agentruntime.files import DEFAULT_LIMITS, read_sheets

        data = source.data()
        if inspect.isawaitable(data):
            data = await data
        sheets = await asyncio.to_thread(
            read_sheets, bytes(data), source.kind, self.limits or DEFAULT_LIMITS
        )
        built = [b for b in (_build_table(source, s, self._max_rows()) for s in sheets) if b]
        return await asyncio.to_thread(self._replace, source, built)

    def _replace(self, source: SheetSource, built: Sequence[_Built]) -> list[TableInfo]:
        aliases = {b.info.alias for b in built}

        def write() -> None:
            self._drop(source.id)
            for b in built:
                columns = ", ".join(
                    f"{quote_name(c.name)} {t}"
                    for c, t in zip(b.info.columns, b.sql_types, strict=True)
                )
                self._db.execute(f"CREATE TABLE {quote_name(b.info.alias)} ({columns})")
                marks = ", ".join("?" for _ in b.info.columns)
                self._db.executemany(
                    f"INSERT INTO {quote_name(b.info.alias)} VALUES ({marks})", b.rows
                )

        with self._using:
            for other, infos in self._loaded.items():
                if other != source.id and any(t.alias in aliases for t in infos):
                    raise ValueError(
                        f'source "{source.id}" would share table names with source "{other}"'
                    )
            self._writing(lambda: _transaction(self._db, write))
            loaded = {k: v for k, v in self._loaded.items() if k != source.id}
            sources = {k: v for k, v in self._sources.items() if k != source.id}
            infos = [b.info for b in built]
            self._loaded = {**loaded, source.id: infos}
            self._sources = {**sources, source.id: source}
        return infos

    def has(self, source_id: str) -> bool:
        return source_id in self._loaded

    def sources(self, ids: Iterable[str] | None = None) -> list[SheetSource]:
        """The loaded sources among ``ids`` (all for None), in load order."""
        allowed = None if ids is None else set(ids)
        return [s for i, s in self._sources.items() if allowed is None or i in allowed]

    def remove(self, source_id: str) -> None:
        with self._using:
            if source_id not in self._loaded:
                return
            self._writing(lambda: _transaction(self._db, lambda: self._drop(source_id)))
            self._loaded = {k: v for k, v in self._loaded.items() if k != source_id}
            self._sources = {k: v for k, v in self._sources.items() if k != source_id}

    def tables(self, sources: Iterable[str] | None = None) -> list[TableInfo]:
        """The tables of the allowed sources (all for None), in the order the sources were loaded."""
        allowed = None if sources is None else set(sources)
        return [
            t
            for source_id, infos in self._loaded.items()
            if allowed is None or source_id in allowed
            for t in infos
        ]

    def query(
        self, sql: str, *, sources: Iterable[str] | None = None, limit: int = QUERY_LIMIT
    ) -> QueryResult:
        """Runs one read-only query over the allowed sources' tables. Refusals and SQL errors are
        ``SpreadsheetQueryError``s."""
        limit = min(max(int(limit), 1), MAX_QUERY_LIMIT)
        text, quoted = _scan(sql)
        with self._using, self._bounded():
            return self._run(text, quoted, self.tables(sources), limit)

    def _run(
        self, text: str, quoted: Sequence[str], allowed: Sequence[TableInfo], limit: int
    ) -> QueryResult:
        try:
            plan = self._db.execute(f"EXPLAIN QUERY PLAN {text}").fetchall()
            if self._strings:
                self._refuse_strings(text, quoted)
            if any(row[3] == "RECURSIVE STEP" for row in plan):
                raise SpreadsheetQueryError("Recursive queries can't be run.")
            self._check_reads(text, allowed)
            cursor = self._db.execute(text)
            columns = [d[0] for d in cursor.description or []]
            rows: list[list] = []
            size = 0
            for row in cursor:
                if len(rows) > limit:
                    break
                size += sum(len(v) for v in row if isinstance(v, (str, bytes)))
                if size > MAX_RESULT_CHARS:
                    raise SpreadsheetQueryError(_TOO_LARGE)
                rows.append(list(row))
            cursor.close()
        except sqlite3.Error as err:
            if getattr(err, "sqlite_errorcode", None) == sqlite3.SQLITE_INTERRUPT:
                raise SpreadsheetQueryError(
                    f"The query took longer than {QUERY_SECONDS} seconds. {_JOIN_HINT}"
                ) from None
            raise SpreadsheetQueryError(_sql_message(err, allowed)) from None
        return QueryResult(columns, rows[:limit], len(rows) > limit)

    @contextmanager
    def _bounded(self) -> Iterator[None]:
        """What the database runs stops after ``QUERY_SECONDS`` and makes no larger value."""
        deadline = time.monotonic() + QUERY_SECONDS
        length = self._db.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, MAX_VALUE_BYTES)
        self._db.set_progress_handler(lambda: time.monotonic() > deadline, 10_000)
        try:
            yield
        finally:
            self._db.set_progress_handler(None, 0)
            self._db.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, length)

    def close(self) -> None:
        with self._using:
            self._db.close()

    def _refuse_strings(self, text: str, quoted: Sequence[str]) -> None:
        strings = {op[5] for op in self._db.execute(f"EXPLAIN {text}") if op[1] == "String8"}
        literals = {q[1:-1].replace("''", "'") for q in quoted if q[0] == "'"}
        for q in quoted:
            if q[0] == '"' and q.endswith('"') and len(q) > 1:
                name = q[1:-1].replace('""', '"')
                if name in strings and name not in literals:
                    raise SpreadsheetQueryError(f"no such column: {name}")

    def _check_reads(self, text: str, allowed: Sequence[TableInfo]) -> None:
        names = {
            int(root): name
            for name, root in self._db.execute(
                "SELECT name, rootpage FROM sqlite_schema WHERE type = 'table'"
            )
        }
        names[1] = "sqlite_schema"
        ok = {t.alias for t in allowed}
        program = self._db.execute(f"EXPLAIN {text}").fetchall()
        for op in program:
            opcode, p2, p3 = op[1], op[3], op[4]
            if opcode == "OpenWrite":
                raise SpreadsheetQueryError(_READ_ONLY)
            if opcode == "VOpen":
                raise SpreadsheetQueryError("Table-valued functions can't be used here.")
            if opcode == "OpenRead":
                name = names.get(int(p2))
                if int(p3) != 0 or name is None or name not in ok:
                    raise SpreadsheetQueryError(
                        f"The table {name or 'read'} isn't available. {_tables_note(allowed)}"
                    )
        sizes = {t.alias: t.rows for t in allowed}
        rows = {root: sizes[name] for root, name in names.items() if name in sizes}
        if _combinations(program, rows) > MAX_COMBINATIONS:
            raise SpreadsheetQueryError(_TOO_MANY)

    def _drop(self, source_id: str) -> None:
        for info in self._loaded.get(source_id, []):
            self._db.execute(f"DROP TABLE IF EXISTS {quote_name(info.alias)}")

    def _writing(self, work: Callable[[], Any]) -> None:
        self._db.execute("PRAGMA query_only = OFF")
        try:
            work()
        finally:
            self._db.execute("PRAGMA query_only = ON")


def format_tables(tables: Sequence[TableInfo], failed: Sequence[tuple[str, str]] = ()) -> str:
    """The tables as ``list_spreadsheet_tables`` shows them, then the sources that could not be read."""
    parts = []
    for t in tables:
        more = f" (the first {t.rows}; the sheet has more)" if t.truncated else ""
        lines = [f'{t.alias}: sheet "{t.sheet}" of "{t.title}", {t.rows} rows{more}']
        if t.preamble:
            lines.append("Above the table: " + " | ".join(_cut(p, 200) for p in t.preamble))
        for c in t.columns:
            line = f"- {quote_name(c.name)} {c.type}"
            if c.formula and c.role in ("formula", "mixed"):
                line += f", formula {c.formula}" + (" in some rows" if c.role == "mixed" else "")
            if c.samples:
                line += ": " + " | ".join(c.samples)
            lines.append(line)
        parts.append("\n".join(lines))
    parts += [f'"{title}" could not be read: {message}' for title, message in failed]
    return "\n\n".join(parts) if parts else "No spreadsheets are available."


def _cell(value: Any) -> str:
    return _cut(_CONTROL.sub(" ", show_value(value)), CELL_CHARS)


def format_result(result: QueryResult, limit: int) -> str:
    """A result as ``query_spreadsheets`` shows it: tab-separated, header first."""
    lines = ["\t".join(_cell(c) for c in result.columns)]
    lines += ["\t".join(_cell(v) for v in row) for row in result.rows]
    if not result.rows:
        lines.append("(no rows)")
    if result.truncated:
        lines.append(
            f"(only the first {limit} rows are shown; aggregate or narrow the query to see the rest)"
        )
    return "\n".join(lines)


class _ListArgs(BaseModel):
    pass


class _ReadArgs(BaseModel):
    source: str = Field(description="A file's id, or a table alias.")
    sheet: str | None = Field(default=None, description="A sheet's name, to see it in full.")


class _QueryArgs(BaseModel):
    sql: str = Field(description="One SQLite SELECT or WITH statement.")
    limit: int | None = Field(
        default=None,
        description=f"The most rows to return (default {QUERY_LIMIT}, at most {MAX_QUERY_LIMIT}).",
    )


READ_DESCRIPTION = (
    "Read an Excel workbook cell by cell: formulas with their results, number formats, named ranges, "
    "and first each sheet's own totals (SUM, SUBTOTAL…). source: a file's id or a table alias from "
    f"{LIST_TABLES_TOOL}. sheet: one sheet in full; without it, an overview of every sheet."
)

_BREAKS = re.compile("\r\n|[\x00-\x1f\x7f]")
_REF = re.compile(r"([A-Z]+)([0-9]+)")


def cell_text(value: Any) -> str:
    """A cell's value as ``read_spreadsheet`` shows it."""
    from agentruntime.files import format_cell

    if value is None:
        return ""
    if isinstance(value, bool):
        return "TRUE" if value else "FALSE"
    if isinstance(value, (int, float)):
        return show_value(float(value))
    if isinstance(value, str):
        text = _cut(_BREAKS.sub(" ", value), VALUE_CHARS)
        return "'" + text if text.startswith(("=", "'")) else text
    return format_cell(value)


def _place(ref: str) -> tuple[int, int]:
    from agentruntime.files.formulas import column_number

    m = _REF.fullmatch(ref)
    assert m is not None
    return int(m[2]), column_number(m[1])


def _shown(cell: Any) -> str:
    if cell.formula is None:
        return f"{cell.ref} {cell_text(cell.value)}"
    cached = "" if cell.value is None else f" [{cell_text(cell.value)}]"
    return f"{cell.ref} {_cut(cell.formula, VALUE_CHARS)}{cached}"


_RANK = {"grand total": 0, "column subtotal": 1, "row total": 2, None: 3}


def sheet_totals(cells: Sequence[Any]) -> list[tuple[Any, str | None]]:
    """The cells whose formula aggregates, with a hint from the shape of what they read: grand
    totals first, then column subtotals, row totals and the rest, each by row and column."""
    from agentruntime.files.formulas import cell_references, is_aggregate

    if not cells:
        return []
    last = max(_place(c.ref)[0] for c in cells)
    found = []
    for cell in cells:
        if not cell.formula or not is_aggregate(cell.formula):
            continue
        refs = cell_references(cell.formula)
        rows = {r for r, _ in refs}
        columns = {c for _, c in refs}
        row, column = _place(cell.ref)
        hint = None
        if len(refs) >= 2 and len(columns) == 1 and len(rows) > 1:
            hint = "grand total" if row == last else "column subtotal"
        elif len(refs) >= 2 and len(rows) == 1 and len(columns) > 1:
            hint = "row total"
        found.append((_RANK[hint], row, column, cell, hint))
    found.sort(key=lambda f: f[:3])
    return [(f[3], f[4]) for f in found]


def sheet_sections(cells: Sequence[Any]) -> list[tuple[str, str]]:
    """Text cells in column A alone on their row, with column A empty for the next three rows and
    some other cell in them: the headings of blocks of rows."""
    filled: dict[int, int] = {}
    in_a: set[int] = set()
    beside: set[int] = set()
    for cell in cells:
        row, column = _place(cell.ref)
        filled[row] = filled.get(row, 0) + 1
        (in_a if column == 1 else beside).add(row)
    found = []
    for cell in cells:
        row, column = _place(cell.ref)
        if column != 1 or cell.formula is not None or not isinstance(cell.value, str):
            continue
        text = " ".join(cell.value.split())
        if not text or filled[row] > 1:
            continue
        below = range(row + 1, row + 4)
        if any(r in in_a for r in below) or not any(r in beside for r in below):
            continue
        found.append((cell.ref, _cut(text, SECTION_CHARS)))
    return found


def _count(n: int, noun: str) -> str:
    return f"{n} {noun}" if n == 1 else f"{n} {noun}s"


def format_workbook(
    title: str,
    book: Any,
    focus: Any = None,
    aliases: dict[int, str] | None = None,
) -> str:
    """A workbook as ``read_spreadsheet`` shows it: every sheet within a shared cell budget, or the
    sheet ``focus`` in full."""
    aliases = aliases or {}
    budget = OVERVIEW_CELLS if focus is None else SHEET_CELLS
    parts = [f'"{title}": {_count(len(book.sheets), "sheet")}.']
    for sheet in book.sheets if focus is None else [focus]:
        alias = aliases.get(sheet.index)
        head = f'Sheet "{sheet.name}"' + (f" (table {alias})" if alias else "")
        if not sheet.cells:
            parts.append(f"{head}: no cells.")
            continue
        lines = [f"{head}, {_count(len(sheet.cells), 'cell')}."]
        totals = sheet_totals(sheet.cells)
        if totals:
            lines.append("Totals:")
            lines += [
                f"- {_shown(c)}" + (f": {hint}" if hint else "") for c, hint in totals[:MAX_TOTALS]
            ]
            if len(totals) > MAX_TOTALS:
                lines.append(f"({len(totals) - MAX_TOTALS} more totals)")
        sections = sheet_sections(sheet.cells)
        if sections:
            shown = [f"{ref} {text}" for ref, text in sections[:MAX_SECTIONS]]
            if len(sections) > MAX_SECTIONS:
                shown.append(f"({len(sections) - MAX_SECTIONS} more)")
            lines.append("Sections: " + " | ".join(shown))
        take = min(budget, len(sheet.cells))
        budget -= take
        formats = {_place(c.ref): c.format for c in sheet.cells}
        rows: list[list[str]] = []
        last_row = None
        for cell in sheet.cells[:take]:
            row, column = _place(cell.ref)
            text = _shown(cell)
            if cell.format is not None and formats.get((row - 1, column)) != cell.format:
                text += f" ({cell.format})"
            if row != last_row:
                rows.append([])
                last_row = row
            rows[-1].append(text)
        if rows:
            lines.append("Cells:")
            lines += [" | ".join(r) for r in rows]
        rest = len(sheet.cells) - take
        if rest and focus is None:
            lines.append(f'({rest} cells not shown: read_spreadsheet with sheet "{sheet.name}")')
        elif rest:
            more = f"; query {alias} for the rest" if alias else ""
            lines.append(f"({rest} cells not shown{more})")
        parts.append("\n".join(lines))
    if book.names:
        lines = ["Names:"]
        for n in book.names[:MAX_NAMES_SHOWN]:
            local = f' (sheet "{n.sheet}")' if n.sheet is not None else ""
            lines.append(f"- {n.name}{local} = {_cut(n.ref, VALUE_CHARS)}")
        if len(book.names) > MAX_NAMES_SHOWN:
            lines.append(f"({len(book.names) - MAX_NAMES_SHOWN} more names)")
        parts.append("\n".join(lines))
    return "\n\n".join(parts)


def find_source(
    sources: Sequence[SheetSource], given: str
) -> tuple[SheetSource, int | None] | None:
    """The source ``given`` names, by its id or a table alias (``t_<id>_<n>``), and the sheet index
    an alias names."""
    text = given.strip()
    for source in sources:
        if source.id == text:
            return source, None
    lower = _ascii_lower(text)
    for source in sources:
        prefix = table_alias(source.id, 0)[:-1]
        rest = lower[len(prefix) :]
        if lower.startswith(prefix) and rest.isascii() and rest.isdigit() and len(rest) <= 9:
            return source, int(rest)
    return None


_Sources = Sequence[SheetSource] | None


def _arg(args: Any, key: str) -> str:
    value = args.get(key) if isinstance(args, dict) else None
    return str("" if value is None else value)[:80]


def spreadsheet_module(
    tables: SheetTables,
    *,
    sources: Callable[[dict], Iterable[str] | None] | None = None,
    list: Callable[[dict], _Sources | Awaitable[_Sources]] | None = None,
) -> ToolModule:
    """The ``spreadsheets`` module: ``list_spreadsheet_tables``, ``query_spreadsheets`` and
    ``read_spreadsheet``.

    ``sources(configurable)`` gives the sources a run may read; when it gives None, the listed
    ones, or all without ``list``. ``list(configurable)`` gives the run's sources (None: no list),
    loaded before a call when they aren't yet."""
    lock = asyncio.Lock()
    list_sources = list

    async def prepare(configurable: dict) -> tuple[Sequence[str] | None, Sequence[tuple[str, str]]]:
        listed = None
        failed: list[tuple[str, str]] = []
        if list_sources is not None:
            found = list_sources(configurable)
            listed = await found if inspect.isawaitable(found) else found
        if listed is not None:
            async with lock:
                for source in listed:
                    if tables.has(source.id):
                        continue
                    try:
                        await tables.load(source)
                    except Exception as err:
                        failed.append((source.title, str(err)))
        given = sources(configurable) if sources is not None else None
        if given is not None:
            allowed: Sequence[str] | None = [*given]
        else:
            allowed = None if listed is None else [s.id for s in listed]
        return allowed, failed

    def build(request: ToolRequest) -> list:
        configurable = request.configurable

        async def list_spreadsheet_tables() -> str:
            allowed, failed = await prepare(configurable)
            return format_tables(tables.tables(allowed), failed)

        async def read_spreadsheet(source: str, sheet: str | None = None) -> str:
            from agentruntime.files import DEFAULT_LIMITS, FileError, read_cells

            allowed, _ = await prepare(configurable)
            visible = tables.tables(allowed)
            found = find_source(tables.sources(allowed), source)
            if found is None:
                return f'No spreadsheet "{source.strip()}". {_tables_note(visible)}'
            chosen, index = found
            own = [t for t in visible if t.source == chosen.id]
            if chosen.kind != "xlsx":
                query = f"Query {own[0].alias}" if own else "Query it"
                return (
                    f'"{chosen.title}" is a CSV file, so it has no formulas. {query} with'
                    f" {QUERY_TOOL}."
                )
            data = chosen.data()
            if inspect.isawaitable(data):
                data = await data
            try:
                book = await asyncio.to_thread(
                    read_cells, bytes(data), tables.limits or DEFAULT_LIMITS
                )
            except FileError as err:
                return f'"{chosen.title}" could not be read: {err}'
            aliases = {t.alias: t for t in own}
            named = {
                s.index: table_alias(chosen.id, s.index)
                for s in book.sheets
                if table_alias(chosen.id, s.index) in aliases
            }
            focus = None
            wanted = (sheet or "").strip()
            if wanted:
                key = _ascii_lower(wanted)
                focus = next((s for s in book.sheets if _ascii_lower(s.name) == key), None)
                if focus is None:
                    names = ", ".join(f'"{s.name}"' for s in book.sheets)
                    return f'No sheet "{wanted}" in "{chosen.title}"; the sheets are {names}.'
            elif index is not None:
                focus = next((s for s in book.sheets if s.index == index), None)
            return format_workbook(chosen.title, book, focus, named)

        async def query_spreadsheets(sql: str, limit: int | None = None) -> str:
            allowed, _ = await prepare(configurable)
            rows = min(max(int(QUERY_LIMIT if limit is None else limit), 1), MAX_QUERY_LIMIT)
            try:
                found = await asyncio.to_thread(tables.query, sql, sources=allowed, limit=rows)
                return format_result(found, rows)
            except SpreadsheetQueryError as err:
                return f"The query failed: {err}"

        return [
            StructuredTool.from_function(
                coroutine=list_spreadsheet_tables,
                name=LIST_TABLES_TOOL,
                description=LIST_DESCRIPTION,
                args_schema=_ListArgs,
            ),
            StructuredTool.from_function(
                coroutine=query_spreadsheets,
                name=QUERY_TOOL,
                description=QUERY_DESCRIPTION,
                args_schema=_QueryArgs,
            ),
            StructuredTool.from_function(
                coroutine=read_spreadsheet,
                name=READ_TOOL,
                description=READ_DESCRIPTION,
                args_schema=_ReadArgs,
            ),
        ]

    both = frozenset({LIST_TABLES_TOOL, QUERY_TOOL, READ_TOOL})
    return ToolModule(
        name=SPREADSHEETS_MODULE,
        build=build,
        policy=ToolPolicy(repeat_free=both, concurrent=both),
        labels={
            LIST_TABLES_TOOL: lambda args: "Listing spreadsheet tables",
            QUERY_TOOL: lambda args: "Querying spreadsheets",
            READ_TOOL: lambda args: f"Reading spreadsheet {_arg(args, 'source')}",
        },
    )


__all__ = [
    "LIST_TABLES_TOOL",
    "QUERY_TOOL",
    "READ_TOOL",
    "SPREADSHEETS_MODULE",
    "SPREADSHEET_GUIDANCE",
    "QueryResult",
    "SheetSource",
    "SheetTables",
    "SpreadsheetQueryError",
    "TableColumn",
    "TableInfo",
    "cell_text",
    "check_statement",
    "column_names",
    "find_source",
    "format_workbook",
    "format_result",
    "format_tables",
    "sheet_sections",
    "sheet_totals",
    "show_value",
    "spreadsheet_module",
    "table_alias",
]
