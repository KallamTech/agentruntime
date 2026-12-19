"""Plain text and CSV attachments."""

from __future__ import annotations

import re
from typing import Iterator

from agentruntime.files.errors import EmptyFile, FileError
from agentruntime.files.limits import Limits

_BREAK = re.compile("\r\n|[\n\r\x0b\x0c\x1c\x1d\x1e\x85  ]")


def decode(data: bytes) -> str | None:
    """Text from bytes: UTF-16 by its BOM, else utf-8-sig, utf-8, latin-1; NULs dropped."""
    utf16 = data[:2] in (b"\xff\xfe", b"\xfe\xff")
    for encoding in ("utf-16",) if utf16 else ("utf-8-sig", "utf-8", "latin-1"):
        try:
            return data.decode(encoding).replace("\x00", "")
        except UnicodeDecodeError:
            continue
    return None


def cap_text(text: str, limits: Limits) -> tuple[str, bool]:
    """``text`` cut at ``limits.text_chars`` with a note, and whether it was cut."""
    if len(text) <= limits.text_chars:
        return text, False
    return text[: limits.text_chars] + f"\n… ({limits.truncated()})", True


def lines(text: str) -> Iterator[str]:
    """``text.splitlines()``, one line at a time."""
    start = 0
    for found in _BREAK.finditer(text):
        yield text[start : found.start()]
        start = found.end()
    if start < len(text):
        yield text[start:]


def parse_text(data: bytes, limits: Limits) -> tuple[str, bool]:
    """``(text, truncated)``."""
    text = decode(data)
    if text is None:
        raise FileError("unreadable text: not decodable")
    text = text.strip()
    if not text:
        raise EmptyFile("text file is empty")
    return cap_text(text, limits)


def parse_csv(data: bytes, limits: Limits) -> tuple[str, bool]:
    """The CSV as it is, blank lines dropped, capped at ``limits.rows`` lines."""
    text = decode(data)
    if text is None:
        raise FileError("unreadable csv: not decodable")
    kept: list[str] = []
    size = -1
    total = 0
    for line in lines(text):
        if not line.strip():
            continue
        total += 1
        if total <= limits.rows and size <= limits.text_chars:
            kept.append(line[: limits.text_chars - size])
            size += len(kept[-1]) + 1
    if not total:
        raise EmptyFile("csv is empty")
    body, cut = cap_text("\n".join(kept), limits)
    if total <= limits.rows:
        return body, cut
    return f"{body}\n… ({total - limits.rows} more rows truncated)", True
