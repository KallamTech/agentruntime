"""Word text from ``word/document.xml``, streamed in document order.

Read by hand rather than with python-docx so the TypeScript reader gives the same text.
"""

from __future__ import annotations

import re

from agentruntime.files.archive import Archive
from agentruntime.files.errors import FileError, FileTooLarge
from agentruntime.files.xmlscan import scan_xml

W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
MC = "{http://schemas.openxmlformats.org/markup-compatibility/2006}"
MAX_XML_BYTES = 50 * 1024 * 1024
MAX_ELEMENTS = 5_000_000
MAX_TEXT_CHARS = 20_000_000
MAX_DEPTH = 64
MAX_SPAN = 64

SKIP = {f"{W}del", f"{W}moveFrom", f"{W}txbxContent", f"{MC}Fallback", f"{W}rPr", f"{W}pPr"}
WRAPPERS = {f"{W}sdt", f"{W}sdtContent", f"{W}customXml"}
_SPAN_RE = re.compile(r"[ \t\r\n]*([+-]?)([0-9]+)[ \t\r\n]*")

ROOT, IGNORE, BLOCK, TABLE, ROW, CELL, PROPS, PARA, LEAF, TEXT = range(10)


class _Done(Exception):
    pass


class _Frame:
    __slots__ = (
        "mode",
        "lines",
        "parts",
        "cells",
        "span",
        "continues",
        "props",
        "spanned",
        "merged",
    )

    def __init__(self, mode: int, lines: list[str] | None = None, parts: list[str] | None = None):
        self.mode = mode
        self.lines = lines
        self.parts = parts
        self.cells: list[tuple[str, int]] = []
        self.span = 1
        self.continues = False
        self.props = False
        self.spanned = False
        self.merged = False


def _grid_span(value: str | None) -> int:
    match = _SPAN_RE.fullmatch(value or "")
    if match is None or match.group(1) == "-":
        return 1
    digits = match.group(2).lstrip("0")
    return MAX_SPAN if len(digits) > 4 else min(MAX_SPAN, max(1, int(digits or "0")))


class _Reader:
    """One frame per open element; a frame's mode says what its children are."""

    def __init__(self, stop: int) -> None:
        self.stop = stop
        self.left = MAX_TEXT_CHARS
        self.lines: list[str] = []
        self.size = -1
        self.done = False
        self.body = False
        self.stack: list[_Frame] = []

    def charge(self, n: int) -> None:
        self.left -= n
        if self.left < 0:
            raise FileTooLarge("docx text is too large")

    def emit(self, lines: list[str], line: str) -> None:
        lines.append(line)
        if lines is self.lines:
            self.size += len(line) + 1
            if self.size > self.stop:
                self.done = True
                raise _Done

    def open(self, tag: str, attrs: dict[str, str]) -> None:
        stack = self.stack
        if not stack:
            stack.append(_Frame(ROOT))
            return
        frame = self._child(stack[-1], tag, attrs)
        if frame.mode != IGNORE and len(stack) - 1 > MAX_DEPTH:
            raise FileError("unreadable docx: nested too deeply")
        stack.append(frame)

    def _child(self, parent: _Frame, tag: str, attrs: dict[str, str]) -> _Frame:
        mode = parent.mode
        if mode == ROOT:
            if tag == f"{W}body" and not self.body:
                self.body = True
                return _Frame(BLOCK, self.lines)
            return _Frame(IGNORE)
        if mode in (BLOCK, CELL):
            if mode == CELL and tag == f"{W}tcPr" and not parent.props:
                parent.props = True
                return _Frame(PROPS)
            if tag == f"{W}p":
                return _Frame(PARA, parent.lines, [])
            if tag == f"{W}tbl":
                return _Frame(TABLE, parent.lines)
            if tag in WRAPPERS or tag == f"{W}ins":
                return _Frame(BLOCK, parent.lines)
            return _Frame(IGNORE)
        if mode == TABLE:
            if tag == f"{W}tr":
                return _Frame(ROW, parent.lines)
            return _Frame(TABLE, parent.lines) if tag in WRAPPERS else _Frame(IGNORE)
        if mode == ROW:
            if tag == f"{W}tc":
                cell = _Frame(CELL, [])
                cell.cells = parent.cells
                return cell
            if tag in WRAPPERS:
                inner = _Frame(ROW, parent.lines)
                inner.cells = parent.cells
                return inner
            return _Frame(IGNORE)
        if mode == PROPS:
            cell = self.stack[-2]
            if tag == f"{W}gridSpan" and not parent.spanned:
                parent.spanned = True
                cell.span = _grid_span(attrs.get(f"{W}val"))
            elif tag == f"{W}vMerge" and not parent.merged:
                parent.merged = True
                cell.continues = attrs.get(f"{W}val") != "restart"
            return _Frame(IGNORE)
        if mode == PARA:
            if tag in SKIP:
                return _Frame(IGNORE)
            parts = parent.parts
            assert parts is not None
            if tag == f"{W}t":
                return _Frame(TEXT, parts=parts)
            if tag in (f"{W}tab", f"{W}ptab"):
                parts.append("\t")
            elif tag in (f"{W}br", f"{W}cr"):
                if attrs.get(f"{W}type") not in ("page", "column"):
                    parts.append("\n")
            elif tag == f"{W}noBreakHyphen":
                parts.append("-")
            else:
                return _Frame(PARA, parent.lines, parts)
            return _Frame(LEAF)
        if mode == TEXT:
            parent.parts = None
        return _Frame(IGNORE)

    def close(self, tag: str) -> None:
        frame = self.stack.pop()
        if frame.mode == PARA and self.stack and self.stack[-1].mode != PARA:
            text = "".join(frame.parts or [])
            self.charge(len(text))
            if text:
                self.emit(frame.lines, text)
        elif frame.mode == CELL:
            text = "" if frame.continues else "\n".join(frame.lines or [])
            frame.cells.append((text, frame.span))
        elif frame.mode == ROW and self.stack[-1].mode == TABLE:
            size = sum(len(text) * span + span for text, span in frame.cells) - 1
            self.charge(max(size, 0))
            line = "\t".join(text for text, span in frame.cells for _ in range(span))
            if line.strip():
                self.emit(frame.lines, line)

    def text(self, text: str) -> None:
        frame = self.stack[-1] if self.stack else None
        if frame is not None and frame.mode == TEXT and frame.parts is not None:
            frame.parts.append(text)


def parse_docx(data: bytes, max_chars: int) -> tuple[str, bool]:
    """``(text, stopped)``: reading stops once the text passes ``max_chars``."""
    archive = Archive(data, "docx", MAX_XML_BYTES)
    if not archive.has("word/document.xml"):
        raise FileError("unreadable docx: no word/document.xml")
    reader = _Reader(max_chars)
    try:
        scan_xml(archive.read("word/document.xml", MAX_XML_BYTES), reader, "docx", MAX_ELEMENTS)
    except _Done:
        pass
    return "\n".join(reader.lines), reader.done
