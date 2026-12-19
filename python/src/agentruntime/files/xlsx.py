"""Cells of an xlsx workbook, streamed from its XML so both languages read the same values."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from agentruntime.files.archive import Archive
from agentruntime.files.dates import (
    BUILTIN_FORMATS,
    MAC_EPOCH,
    WINDOWS_EPOCH,
    from_excel,
    is_date_format,
    is_timedelta_format,
)
from agentruntime.files.errors import FileError, FileTooLarge
from agentruntime.files.formulas import move_formula
from agentruntime.files.xmlscan import scan_xml

M = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
R = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
P = "{http://schemas.openxmlformats.org/package/2006/relationships}"
MAX_PART_BYTES = 200 * 1024 * 1024
MAX_TOTAL_BYTES = 500 * 1024 * 1024
MAX_ELEMENTS = 30_000_000
MAX_SHEETS = 256
MAX_RELATIONSHIPS = 10_000
MAX_STYLES = 65_536
MAX_STRING_CHARS = 50_000_000
MAX_SHEET_CHARS = 100_000_000
MAX_CELL_CHARS = 32_767
MAX_FORMULA_CHARS = 8_192
MAX_FORMAT_CHARS = 255
MAX_NUMBER_CHARS = 100
MAX_COLUMN = 16384
MAX_NAMES = 1000
MAX_NAME_CHARS = 255
MAX_NAME_REF_CHARS = 8_192

_REF_RE = re.compile(r"([A-Z]{1,3})([0-9]+)")
_NUMBER_RE = re.compile(
    r"[ \t\r\n]*[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?[ \t\r\n]*"
)
_INDEX_RE = re.compile(r"[ \t\r\n]*[+-]?[0-9]{1,15}[ \t\r\n]*")
_ESCAPE_RE = re.compile(r"_x([0-9A-Fa-f]{4})_")
_UNSAFE_RE = re.compile("[\x00\ud800-\udfff]")


@dataclass(frozen=True)
class Style:
    format: str
    date: bool
    duration: bool


GENERAL = Style("General", False, False)


@dataclass
class RawRow:
    number: int
    values: list[Any]
    formats: list[str | None]
    formulas: list[str | None]


@dataclass
class RawSheet:
    name: str
    rows: list[RawRow]


@dataclass(frozen=True)
class DefinedName:
    name: str
    ref: str
    sheet: str | None = None
    """The sheet the name is local to; None for the workbook."""


@dataclass
class RawBook:
    sheets: list[RawSheet]
    names: list[DefinedName]


def clean(text: str) -> str:
    """``text`` without NULs or unpaired surrogates; an escaped surrogate pair becomes its character."""
    if not _UNSAFE_RE.search(text):
        return text
    return (
        text.encode("utf-16-le", "surrogatepass").decode("utf-16-le", "ignore").replace("\x00", "")
    )


def _unescape(text: str) -> str:
    if "_x" not in text:
        return text
    return clean(_ESCAPE_RE.sub(lambda m: chr(int(m.group(1), 16)), text))


def cap(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[:limit]


def _column(letters: str) -> int:
    n = 0
    for ch in letters:
        n = n * 26 + ord(ch) - 64
    return n


def _target(base: str, target: str) -> str | None:
    """``target`` resolved against the part ``base``; None when it climbs out of the package."""
    path = target[1:] if target.startswith("/") else base.rpartition("/")[0] + "/" + target
    parts: list[str] = []
    for segment in path.split("/"):
        if segment in ("", "."):
            continue
        if segment == "..":
            if not parts:
                return None
            parts.pop()
        else:
            parts.append(segment)
    return "/".join(parts)


def _int(text: str | None) -> int | None:
    return int(text) if text is not None and _INDEX_RE.fullmatch(text) else None


class _Part:
    def __init__(self) -> None:
        self.depth = 0

    def open(self, tag: str, attrs: dict[str, str]) -> None:
        self.depth += 1
        self.enter(tag, attrs, self.depth)

    def close(self, tag: str) -> None:
        self.leave(tag, self.depth)
        self.depth -= 1

    def text(self, text: str) -> None:
        pass

    def enter(self, tag: str, attrs: dict[str, str], depth: int) -> None: ...

    def leave(self, tag: str, depth: int) -> None:
        pass


class _Item:
    """An ``si`` or ``is``: its ``t`` and its runs' ``t`` (before each one's first child), not
    phonetic runs."""

    def __init__(self, depth: int) -> None:
        self.parts: list[str] | None = None
        self.base = depth
        self.found: list[str] = []
        self.run = False
        self.within: int | None = None

    def enter(self, tag: str, depth: int) -> None:
        if self.within is not None:
            self.parts = None
            return
        if depth == self.base + 1 and tag == f"{M}r":
            self.run = True
        elif tag == f"{M}t" and (depth == self.base + 1 or (self.run and depth == self.base + 2)):
            self.within = depth
            self.parts = self.found

    def leave(self, tag: str, depth: int) -> None:
        if depth == self.within:
            self.within = None
            self.parts = None
        elif depth == self.base + 1 and tag == f"{M}r":
            self.run = False

    def text(self, text: str) -> None:
        self.found.append(text)

    def value(self) -> str:
        return _unescape("".join(self.found))


class _Rels(_Part):
    def __init__(self, part: str) -> None:
        super().__init__()
        self.part = part
        self.found: list[tuple[str, str, str | None]] = []

    def enter(self, tag: str, attrs: dict[str, str], depth: int) -> None:
        if depth == 2 and tag == f"{P}Relationship":
            if len(self.found) >= MAX_RELATIONSHIPS:
                raise FileTooLarge("xlsx has too many relationships")
            self.found.append(
                (
                    attrs.get("Id") or "",
                    (attrs.get("Type") or "").rsplit("/", 1)[-1],
                    _target(self.part, attrs.get("Target") or ""),
                )
            )


class _Book(_Part):
    def __init__(self) -> None:
        super().__init__()
        self.date1904 = False
        self.props = False
        self.sheets: list[tuple[str, str]] = []
        self.listed = False
        self.listing = False
        self.named = False
        self.naming = False
        self.names: list[tuple[dict[str, str], list[str]]] = []
        self.name: tuple[dict[str, str], list[str]] | None = None
        self.name_chars = 0

    def enter(self, tag: str, attrs: dict[str, str], depth: int) -> None:
        if depth == 2:
            if tag == f"{M}workbookPr" and not self.props:
                self.props = True
                self.date1904 = (attrs.get("date1904") or "").lower() in ("1", "true")
            elif tag == f"{M}sheets" and not self.listed:
                self.listed = self.listing = True
            elif tag == f"{M}definedNames" and not self.named:
                self.named = self.naming = True
        elif depth == 3 and self.listing and tag == f"{M}sheet":
            if len(self.sheets) >= MAX_SHEETS:
                raise FileTooLarge("xlsx has too many sheets")
            self.sheets.append((attrs.get("name") or "", attrs.get(f"{R}id") or ""))
        elif depth == 3 and self.naming and tag == f"{M}definedName":
            if len(self.names) < MAX_NAMES:
                self.name = (attrs, [])
                self.name_chars = 0

    def leave(self, tag: str, depth: int) -> None:
        if depth == 2:
            self.listing = self.naming = False
        elif depth == 3 and self.name is not None:
            self.names.append(self.name)
            self.name = None

    def text(self, text: str) -> None:
        if self.name is not None and self.depth == 3 and self.name_chars <= MAX_NAME_REF_CHARS:
            self.name[1].append(text)
            self.name_chars += len(text)

    def defined(self) -> list[DefinedName]:
        """The names a reader shows: not hidden, not Excel's own, with a reference."""
        out: list[DefinedName] = []
        for attrs, parts in self.names:
            name = clean(attrs.get("name") or "")
            ref = clean("".join(parts)).strip()
            if (
                not name
                or len(name) > MAX_NAME_CHARS
                or (attrs.get("hidden") or "").lower() in ("1", "true")
                or name[:6].lower() == "_xlnm."
                or not ref
                or len(ref) > MAX_NAME_REF_CHARS
            ):
                continue
            sheet = None
            local = attrs.get("localSheetId")
            if local is not None:
                index = (
                    int(local)
                    if 0 < len(local) <= 9 and local.isascii() and local.isdigit()
                    else -1
                )
                if not 0 <= index < len(self.sheets):
                    continue
                sheet = cap(self.sheets[index][0], MAX_CELL_CHARS)
            out.append(DefinedName(name, ref, sheet))
        return out


class _Strings(_Part):
    def __init__(self, cells: int) -> None:
        super().__init__()
        self.cells = cells
        self.items: list[str] = []
        self.item: _Item | None = None
        self.chars = 0

    def enter(self, tag: str, attrs: dict[str, str], depth: int) -> None:
        if self.item is not None:
            self.item.enter(tag, depth)
        elif depth == 2 and tag == f"{M}si":
            self.item = _Item(depth)

    def leave(self, tag: str, depth: int) -> None:
        if self.item is None:
            return
        if depth == self.item.base:
            if len(self.items) >= self.cells:
                raise FileTooLarge("xlsx has too many strings")
            self.items.append(cap(self.item.value(), MAX_CELL_CHARS))
            self.item = None
        else:
            self.item.leave(tag, depth)

    def text(self, text: str) -> None:
        if self.item is not None and self.item.parts is not None:
            self.chars += len(text)
            if self.chars > MAX_STRING_CHARS:
                raise FileTooLarge("xlsx has too much text")
            self.item.text(text)


class _Styles(_Part):
    def __init__(self) -> None:
        super().__init__()
        self.custom: dict[int, str] = {}
        self.ids: list[int] = []
        self.section = ""
        self.seen: set[str] = set()

    def enter(self, tag: str, attrs: dict[str, str], depth: int) -> None:
        if depth == 2:
            if tag in (f"{M}numFmts", f"{M}cellXfs") and tag not in self.seen:
                self.seen.add(tag)
                self.section = tag
        elif depth == 3 and self.section == f"{M}numFmts" and tag == f"{M}numFmt":
            fid = _int(attrs.get("numFmtId") or "")
            if fid is not None and (fid in self.custom or len(self.custom) < MAX_STYLES):
                self.custom[fid] = attrs.get("formatCode") or ""
        elif depth == 3 and self.section == f"{M}cellXfs" and tag == f"{M}xf":
            if len(self.ids) < MAX_STYLES:
                fid = _int(attrs.get("numFmtId") or "0")
                self.ids.append(fid if fid is not None else 0)

    def leave(self, tag: str, depth: int) -> None:
        if depth == 2:
            self.section = ""

    def styles(self) -> list[Style]:
        made: dict[int, Style] = {}
        out: list[Style] = []
        for fid in self.ids:
            style = made.get(fid)
            if style is None:
                code = self.custom.get(fid) or BUILTIN_FORMATS.get(fid) or "General"
                if len(code) > MAX_FORMAT_CHARS:
                    code = "General"
                style = made[fid] = Style(code, is_date_format(code), is_timedelta_format(code))
            out.append(style)
        return out


def _number(text: str) -> int | float:
    if len(text) > MAX_NUMBER_CHARS or not _NUMBER_RE.fullmatch(text):
        raise FileError("unreadable xlsx: a number cell is not a number")
    stripped = text.strip()
    return float(stripped) if any(c in stripped for c in ".eE") else int(stripped)


def _iso(text: str) -> Any:
    if len(text) <= 64:
        try:
            value = datetime.fromisoformat(text.strip())
        except ValueError:
            return text
        if value.tzinfo is not None:
            value = value.astimezone(timezone.utc).replace(tzinfo=None)
        return value
    return cap(text, MAX_CELL_CHARS)


class _Sheet(_Part):
    def __init__(
        self,
        reader: _Reader,
        strings: list[str],
        styles: list[Style],
        epoch: datetime,
        budget: int,
        translate: bool = False,
        serials: bool = False,
    ) -> None:
        super().__init__()
        self.reader = reader
        self.strings = strings
        self.styles = styles
        self.epoch = epoch
        self.budget = budget
        self.translate = translate
        self.serials = serials
        self.rows: dict[int, dict[int, tuple[Any, str, str | None]]] = {}
        self.shared: dict[str, str] = {}
        self.masters: dict[str, tuple[str, int, int]] = {}
        self.row = 0
        self.column = 0
        self.stored = 0
        self.cell: dict[str, str] | None = None
        self.base = 0
        self.v: list[str] | None = None
        self.f: tuple[dict[str, str], list[str]] | None = None
        self.inline: _Item | None = None
        self.inline_done = False
        self.text_into: list[str] | None = None
        self.text_at = 0

    def enter(self, tag: str, attrs: dict[str, str], depth: int) -> None:
        if self.text_into is not None:
            self.text_into = None
        if self.cell is None:
            if tag == f"{M}row":
                given = attrs.get("r")
                self.row = (
                    int(given)
                    if given and len(given) <= 10 and given.isascii() and given.isdigit()
                    else self.row + 1
                )
                self.column = 0
            elif tag == f"{M}c":
                self.cell, self.base = attrs, depth
                self.v = self.f = self.inline = None
                self.inline_done = False
            return
        if tag == f"{M}c":
            raise FileError("unreadable xlsx: a cell inside a cell")
        if self.inline is not None and not self.inline_done and depth > self.inline.base:
            self.inline.enter(tag, depth)
            return
        if depth != self.base + 1:
            return
        if tag == f"{M}v" and self.v is None:
            self.v = []
            self.text_into, self.text_at = self.v, depth
        elif tag == f"{M}f" and self.f is None:
            self.f = (attrs, [])
            self.text_into, self.text_at = self.f[1], depth
        elif tag == f"{M}is" and self.inline is None:
            self.inline = _Item(depth)

    def leave(self, tag: str, depth: int) -> None:
        if depth == self.text_at:
            self.text_into = None
            self.text_at = 0
        if self.cell is None:
            return
        if depth == self.base:
            self._store()
            self.cell = None
        elif self.inline is not None and not self.inline_done:
            if depth == self.inline.base:
                self.inline_done = True
            else:
                self.inline.leave(tag, depth)

    def text(self, text: str) -> None:
        if self.text_into is not None:
            self.text_into.append(text)
        elif self.inline is not None and not self.inline_done and self.inline.parts is not None:
            self.inline.text(text)

    def _store(self) -> None:
        attrs = self.cell or {}
        ref = attrs.get("r")
        match = _REF_RE.fullmatch(ref) if ref else None
        self.column = _column(match.group(1)) if match else self.column + 1
        if self.column > MAX_COLUMN:
            raise FileError("unreadable xlsx: column out of range")
        given = attrs.get("s")
        index = (
            int(given) if given and len(given) <= 9 and given.isascii() and given.isdigit() else 0
        )
        style = self.styles[index] if index < len(self.styles) else GENERAL
        value = self._value(attrs.get("t") or "n", style)
        formula = None
        if self.f is not None:
            f_attrs, parts = self.f
            text = cap("".join(parts), MAX_FORMULA_CHARS)
            si = f_attrs.get("si")
            if f_attrs.get("t") == "shared" and si is not None and self.translate:
                if text:
                    self.masters[si] = (text, self.row, self.column)
                    formula = "=" + text
                elif si in self.masters:
                    first, row, col = self.masters[si]
                    moved = move_formula(first, self.row - row, self.column - col)
                    formula = "=" + cap(moved, MAX_FORMULA_CHARS)
                else:
                    formula = "="
            elif f_attrs.get("t") == "shared" and si is not None:
                if text:
                    self.shared[si] = "=" + text
                formula = self.shared.get(si, "=")
            else:
                formula = "=" + text
        if value is not None or formula is not None:
            self.rows.setdefault(self.row, {})[self.column] = (value, style.format, formula)
            self.stored += 1
            if self.stored > self.budget:
                raise FileTooLarge("xlsx has too many cells")
            self.reader.chars -= (len(value) if isinstance(value, str) else 0) + len(formula or "")
            if self.reader.chars < 0:
                raise FileTooLarge("xlsx has too much text")

    def _value(self, kind: str, style: Style) -> Any:
        if kind == "inlineStr":
            return cap(self.inline.value(), MAX_CELL_CHARS) if self.inline is not None else None
        text = "".join(self.v) if self.v is not None else None
        if not text:
            return None
        if kind == "s":
            index = _int(text)
            if index is None or not 0 <= index < len(self.strings):
                raise FileError("unreadable xlsx: a shared string is missing")
            return self.strings[index]
        if kind == "b":
            return text.strip() in ("1", "true")
        if kind in ("e", "str"):
            return cap(text, MAX_CELL_CHARS)
        if kind == "d":
            return _iso(text)
        number = _number(text)
        if not style.date or self.serials:
            return number
        try:
            return from_excel(number, self.epoch, style.duration)
        except (OverflowError, ValueError):
            return "#VALUE!"

    def result(self) -> list[RawRow]:
        if sum(max(found) for found in self.rows.values()) > self.budget:
            raise FileTooLarge("xlsx has too many cells")
        out: list[RawRow] = []
        for number in sorted(self.rows):
            found = self.rows.pop(number)
            width = max(found)
            values: list[Any] = [None] * width
            formats: list[str | None] = [None] * width
            formulas: list[str | None] = [None] * width
            for col, (value, fmt, formula) in found.items():
                values[col - 1], formats[col - 1], formulas[col - 1] = value, fmt, formula
            out.append(RawRow(number, values, formats, formulas))
        return out


class _Reader:
    def __init__(self, data: bytes) -> None:
        self.archive = Archive(data, "xlsx", MAX_TOTAL_BYTES)
        self.left = MAX_ELEMENTS
        self.chars = MAX_SHEET_CHARS

    def scan(self, part: str, handler: Any) -> Any:
        self.left -= scan_xml(self.archive.read(part, MAX_PART_BYTES), handler, "xlsx", self.left)
        return handler

    def rels(self, part: str) -> list[tuple[str, str, str | None]]:
        head, _, name = part.rpartition("/")
        path = f"{head}/_rels/{name}.rels" if head else f"_rels/{name}.rels"
        return self.scan(path, _Rels(part)).found if self.archive.has(path) else []


def read_workbook(data: bytes, cells: int) -> list[RawSheet]:
    """Every worksheet's rows that hold a value or a formula, in sheet order."""
    return read_book(data, cells).sheets


def read_book(
    data: bytes, cells: int, *, translate: bool = False, serials: bool = False
) -> RawBook:
    """The worksheets and the defined names. ``translate`` moves a shared formula's references to
    each cell of the group; ``serials`` keeps numbers under date formats as numbers."""
    reader = _Reader(data)
    archive = reader.archive
    book_part = "xl/workbook.xml"
    for _, kind, target in reader.rels(""):
        if kind == "officeDocument" and target is not None:
            book_part = target
    if not archive.has(book_part):
        raise FileError("unreadable xlsx: no workbook")
    book = reader.scan(book_part, _Book())
    epoch = MAC_EPOCH if book.date1904 else WINDOWS_EPOCH
    rels = reader.rels(book_part)
    targets = {rid: (kind, target) for rid, kind, target in rels}

    strings: list[str] = []
    styles: list[Style] = []
    for _, kind, target in rels:
        if target is None or not archive.has(target):
            continue
        if kind == "sharedStrings":
            strings = reader.scan(target, _Strings(cells)).items
        elif kind == "styles":
            styles = reader.scan(target, _Styles()).styles()

    sheets: list[RawSheet] = []
    read: set[str] = set()
    stored = 0
    for name, rid in book.sheets:
        kind, target = targets.get(rid, ("", None))
        if kind != "worksheet" or target is None or target in read or not archive.has(target):
            continue
        read.add(target)
        sheet = reader.scan(
            target, _Sheet(reader, strings, styles, epoch, cells - stored, translate, serials)
        )
        rows = sheet.result()
        stored += sum(len(row.values) for row in rows)
        sheets.append(RawSheet(cap(name, MAX_CELL_CHARS), rows))
    return RawBook(sheets, book.defined())
