"""References in Excel formulas: moving a shared formula to another cell, finding aggregates."""

from __future__ import annotations

import re
from typing import Iterator

MAX_COLUMN = 16384
MAX_ROW = 1_048_576

_CELL = re.compile(r"(\$?)([A-Z]{1,3})(\$?)([0-9]{1,7})")
_COLS = re.compile(r"(\$?)([A-Z]{1,3}):(\$?)([A-Z]{1,3})")
_ROWS = re.compile(r"(\$?)([0-9]{1,7}):(\$?)([0-9]{1,7})")
_WORD = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_.")
_BEFORE = _WORD | {"$"}
_AFTER = _WORD | {"("}
_AFTER_ROWS = _AFTER | {":"}
_AGGREGATE = re.compile(
    r"(?<![A-Za-z0-9_.])(SUM|SUMIF|SUMIFS|SUBTOTAL|AGGREGATE|SUMPRODUCT|COUNT|COUNTA|AVERAGE|MAX|MIN) *\(",
    re.IGNORECASE | re.ASCII,
)


def column_number(letters: str) -> int:
    n = 0
    for ch in letters:
        n = n * 26 + ord(ch) - 64
    return n


def column_letters(n: int) -> str:
    out = ""
    while n:
        n, r = divmod(n - 1, 26)
        out = chr(65 + r) + out
    return out


def _quoted_end(text: str, i: int) -> int:
    quote, j, n = text[i], i + 1, len(text)
    while j < n:
        if text[j] == quote:
            if j + 1 < n and text[j + 1] == quote:
                j += 2
                continue
            return j + 1
        j += 1
    return n


def _bracket_end(text: str, i: int) -> int:
    depth, j, n = 0, i, len(text)
    while j < n:
        if text[j] == "[":
            depth += 1
        elif text[j] == "]":
            depth -= 1
            if depth == 0:
                return j + 1
        j += 1
    return n


def _valid(kind: str, m: re.Match[str]) -> bool:
    if kind == "cell":
        return column_number(m[2]) <= MAX_COLUMN and 1 <= int(m[4]) <= MAX_ROW
    if kind == "cols":
        return column_number(m[2]) <= MAX_COLUMN and column_number(m[4]) <= MAX_COLUMN
    return 1 <= int(m[2]) <= MAX_ROW and 1 <= int(m[4]) <= MAX_ROW


def tokens(text: str) -> Iterator[tuple[str, int, int, re.Match[str] | None]]:
    """``text`` as pieces: ``skip`` (a string, a quoted name or a bracketed part), ``cell``,
    ``cols`` and ``rows`` references, and single ``char``s."""
    i, n = 0, len(text)
    while i < n:
        c = text[i]
        if c in "\"'":
            j = _quoted_end(text, i)
            yield "skip", i, j, None
            i = j
            continue
        if c == "[":
            j = _bracket_end(text, i)
            yield "skip", i, j, None
            i = j
            continue
        if i == 0 or text[i - 1] not in _BEFORE:
            found = None
            for kind, pattern, after in (
                ("cell", _CELL, _AFTER),
                ("cols", _COLS, _AFTER),
                ("rows", _ROWS, _AFTER_ROWS),
            ):
                m = pattern.match(text, i)
                if m and (m.end() == n or text[m.end()] not in after) and _valid(kind, m):
                    found = kind, m
                    break
            if found is not None:
                yield found[0], i, found[1].end(), found[1]
                i = found[1].end()
                continue
        yield "char", i, i + 1, None
        i += 1


def _moved_column(anchor: str, letters: str, by: int) -> str | None:
    n = column_number(letters) + (0 if anchor else by)
    return anchor + column_letters(n) if 1 <= n <= MAX_COLUMN else None


def _moved_row(anchor: str, digits: str, by: int) -> str | None:
    n = int(digits) + (0 if anchor else by)
    return anchor + str(n) if 1 <= n <= MAX_ROW else None


def move_formula(text: str, rows: int, columns: int) -> str:
    """``text`` with each relative reference moved by ``rows`` and ``columns``; one moved off the
    sheet becomes ``#REF!``."""
    out: list[str] = []
    for kind, start, end, m in tokens(text):
        if m is None:
            out.append(text[start:end])
            continue
        if kind == "cell":
            parts = [_moved_column(m[1], m[2], columns), _moved_row(m[3], m[4], rows)]
            joiner = ""
        elif kind == "cols":
            parts = [_moved_column(m[1], m[2], columns), _moved_column(m[3], m[4], columns)]
            joiner = ":"
        else:
            parts = [_moved_row(m[1], m[2], rows), _moved_row(m[3], m[4], rows)]
            joiner = ":"
        first, second = parts
        out.append("#REF!" if first is None or second is None else first + joiner + second)
    return "".join(out)


def cell_references(text: str) -> list[tuple[int, int]]:
    """The cells ``text`` refers to, as (row, column), in order."""
    return [
        (int(m[4]), column_number(m[2]))
        for kind, _, _, m in tokens(text)
        if kind == "cell" and m is not None
    ]


def is_aggregate(text: str) -> bool:
    """Whether ``text`` calls SUM, SUMIF(S), SUBTOTAL, AGGREGATE, SUMPRODUCT, COUNT(A), AVERAGE,
    MAX or MIN outside its strings and quoted names."""
    masked = "".join(
        " " * (end - start) if kind == "skip" else text[start:end]
        for kind, start, end, _ in tokens(text)
    )
    return _AGGREGATE.search(masked) is not None
