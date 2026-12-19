"""Condensing large tool results (SPEC §8): long JSON lists and repeated lines shortened, the
rest kept exactly as written. The result store keeps the whole result; the model gets this.

Deterministic, so every implementation condenses a result to the same text: JSON is scanned,
never parsed and printed again (kept values keep their own text), and nothing counts characters.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

MAX_ITEMS = 20
HEAD_ITEMS = 10
TAIL_ITEMS = 3
NOTABLE_ITEMS = 10

MAX_LINES = 100
HEAD_LINES = 40
TAIL_LINES = 20
NOTABLE_LINES = 40
# Deeper JSON is read as lines: every implementation stops at the same depth.
MAX_DEPTH = 200

NOTABLE = re.compile(
    r"error|fail|fatal|exception|panic|traceback|warn|denied|refused|timed out",
    re.IGNORECASE | re.ASCII,
)
_DIGITS = re.compile(r"[0-9]+")
_WS = " \t\n\r"


def header(ref: str) -> str:
    return (
        "[Condensed: long lists and repeated lines shortened."
        f' The whole result: recall_result(ref="{ref}").]'
    )


@dataclass
class _Value:
    start: int
    end: int
    kind: str  # "array", "object" or "scalar"
    children: list[_Value] = field(default_factory=list)


class _NotJson(Exception):
    pass


class _Scanner:
    """A strict JSON scanner (RFC 8259) that keeps where each value is in the text."""

    def __init__(self, text: str):
        self.text = text
        self.i = 0

    def space(self) -> None:
        while self.i < len(self.text) and self.text[self.i] in _WS:
            self.i += 1

    def value(self, depth: int = 0) -> _Value:
        if depth > MAX_DEPTH:
            raise _NotJson
        self.space()
        if self.i >= len(self.text):
            raise _NotJson
        c = self.text[self.i]
        if c == "[":
            return self.array(depth)
        if c == "{":
            return self.object(depth)
        if c == '"':
            start = self.i
            self.string()
            return _Value(start, self.i, "scalar")
        start = self.i
        for word in ("true", "false", "null"):
            if self.text.startswith(word, self.i):
                self.i += len(word)
                return _Value(start, self.i, "scalar")
        self.number()
        return _Value(start, self.i, "scalar")

    def string(self) -> None:
        text = self.text
        self.i += 1
        while self.i < len(text):
            c = text[self.i]
            if c == '"':
                self.i += 1
                return
            if c == "\\":
                if self.i + 1 >= len(text):
                    raise _NotJson
                e = text[self.i + 1]
                if e in '"\\/bfnrt':
                    self.i += 2
                elif e == "u":
                    hex_ = text[self.i + 2 : self.i + 6]
                    if len(hex_) != 4 or any(h not in "0123456789abcdefABCDEF" for h in hex_):
                        raise _NotJson
                    self.i += 6
                else:
                    raise _NotJson
            elif ord(c) < 0x20:
                raise _NotJson
            else:
                self.i += 1
        raise _NotJson

    def number(self) -> None:
        text, start = self.text, self.i
        digits = "0123456789"
        if self.i < len(text) and text[self.i] == "-":
            self.i += 1
        if self.i < len(text) and text[self.i] == "0":
            self.i += 1
        elif self.i < len(text) and text[self.i] in "123456789":
            while self.i < len(text) and text[self.i] in digits:
                self.i += 1
        else:
            raise _NotJson
        if self.i < len(text) and text[self.i] == ".":
            self.i += 1
            if not (self.i < len(text) and text[self.i] in digits):
                raise _NotJson
            while self.i < len(text) and text[self.i] in digits:
                self.i += 1
        if self.i < len(text) and text[self.i] in "eE":
            self.i += 1
            if self.i < len(text) and text[self.i] in "+-":
                self.i += 1
            if not (self.i < len(text) and text[self.i] in digits):
                raise _NotJson
            while self.i < len(text) and text[self.i] in digits:
                self.i += 1
        if self.i == start:
            raise _NotJson

    def array(self, depth: int) -> _Value:
        start = self.i
        self.i += 1
        items: list[_Value] = []
        self.space()
        if self.i < len(self.text) and self.text[self.i] == "]":
            self.i += 1
            return _Value(start, self.i, "array", items)
        while True:
            items.append(self.value(depth + 1))
            self.space()
            if self.i >= len(self.text):
                raise _NotJson
            if self.text[self.i] == ",":
                self.i += 1
            elif self.text[self.i] == "]":
                self.i += 1
                return _Value(start, self.i, "array", items)
            else:
                raise _NotJson

    def object(self, depth: int) -> _Value:
        start = self.i
        self.i += 1
        values: list[_Value] = []
        self.space()
        if self.i < len(self.text) and self.text[self.i] == "}":
            self.i += 1
            return _Value(start, self.i, "object", values)
        while True:
            self.space()
            if self.i >= len(self.text) or self.text[self.i] != '"':
                raise _NotJson
            self.string()
            self.space()
            if self.i >= len(self.text) or self.text[self.i] != ":":
                raise _NotJson
            self.i += 1
            values.append(self.value(depth + 1))
            self.space()
            if self.i >= len(self.text):
                raise _NotJson
            if self.text[self.i] == ",":
                self.i += 1
            elif self.text[self.i] == "}":
                self.i += 1
                return _Value(start, self.i, "object", values)
            else:
                raise _NotJson


def _left_out(n: int, what: str) -> str:
    return f"[… {n} {what} left out]"


def _kept(count: int, notable: list[bool], head: int, tail: int, most: int) -> list[int]:
    """Indices kept: the first ``head``, the last ``tail``, and up to ``most`` notable between."""
    middle = [i for i in range(head, count - tail) if notable[i]][:most]
    return sorted({*range(head), *middle, *range(count - tail, count)})


def _render(text: str, value: _Value) -> str:
    if value.kind == "scalar":
        return text[value.start : value.end]
    if value.kind == "array" and len(value.children) > MAX_ITEMS:
        items = value.children
        notable = [bool(NOTABLE.search(text[v.start : v.end])) for v in items]
        parts: list[str] = []
        last = -1
        for i in _kept(len(items), notable, HEAD_ITEMS, TAIL_ITEMS, NOTABLE_ITEMS):
            if i > last + 1:
                parts.append(f'"{_left_out(i - last - 1, "items")}"')
            parts.append(_render(text, items[i]))
            last = i
        return "[" + ",".join(parts) + "]"
    # Its own text, with what changed inside it put in place.
    out, at = [], value.start
    for child in value.children:
        out.append(text[at : child.start])
        out.append(_render(text, child))
        at = child.end
    out.append(text[at : value.end])
    return "".join(out)


def _json(text: str) -> str | None:
    scanner = _Scanner(text)
    try:
        value = scanner.value()
        scanner.space()
    except _NotJson:
        return None
    if scanner.i != len(text):
        return None
    return text[: value.start] + _render(text, value) + text[value.end :]


def _lines(text: str) -> str:
    lines = text.split("\n")
    folded: list[str] = []
    i = 0
    while i < len(lines):
        same = _DIGITS.sub("0", lines[i])
        j = i + 1
        while j < len(lines) and _DIGITS.sub("0", lines[j]) == same:
            j += 1
        folded.append(lines[i])
        if j - i > 1:
            folded.append(f"[… the line above {j - i - 1} more times]")
        i = j
    if len(folded) <= MAX_LINES:
        return "\n".join(folded)
    notable = [bool(NOTABLE.search(line)) for line in folded]
    out: list[str] = []
    last = -1
    for i in _kept(len(folded), notable, HEAD_LINES, TAIL_LINES, NOTABLE_LINES):
        if i > last + 1:
            out.append(_left_out(i - last - 1, "lines"))
        out.append(folded[i])
        last = i
    return "\n".join(out)


def condense_text(text: str) -> str:
    """``text`` condensed: as one JSON value when it is one, else line by line."""
    stripped = text.strip(_WS)
    if stripped[:1] in ("[", "{"):
        done = _json(text)
        if done is not None:
            return done
    return _lines(text)


def condense(text: str, ref: str, wrapped: bool) -> str | None:
    """The condensed result for the model, or None when condensing makes it no shorter.

    ``wrapped``: the guard put its markers around the text; they stay as they are."""
    if wrapped:
        first, _, rest = text.partition("\n")
        body, newline, end = rest.rpartition("\n")
        if not newline:
            return None
        condensed = condense_text(body)
        if len(condensed) >= len(body):
            return None
        return f"{header(ref)}\n{first}\n{condensed}\n{end}"
    condensed = condense_text(text)
    if len(condensed) >= len(text):
        return None
    return f"{header(ref)}\n{condensed}"
