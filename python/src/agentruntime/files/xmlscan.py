"""Office XML parts as a stream of elements; no DTDs, UTF-8 whatever the declaration says."""

from __future__ import annotations

from typing import Protocol
from xml.parsers import expat

from agentruntime.files.errors import FileError, FileTooLarge

MAX_DEPTH = 256
_CHUNK = 1 << 20


class Handler(Protocol):
    def open(self, tag: str, attrs: dict[str, str]) -> None: ...

    def close(self, tag: str) -> None: ...

    def text(self, text: str) -> None: ...


def _name(raw: str) -> str:
    return "{" + raw if "}" in raw else raw


def scan_xml(data: bytes, handler: Handler, kind: str, max_elements: int) -> int:
    """Feeds ``data``'s elements and text to ``handler``; returns how many elements it held."""
    parser = expat.ParserCreate(encoding="UTF-8", namespace_separator="}")
    parser.buffer_text = True
    parser.SetParamEntityParsing(expat.XML_PARAM_ENTITY_PARSING_NEVER)
    seen = 0
    depth = 0

    def refuse(*_args) -> None:
        raise FileError(f"unreadable {kind}: DTDs are not allowed")

    def start(raw: str, attrs: dict[str, str]) -> None:
        nonlocal seen, depth
        seen += 1
        depth += 1
        if seen > max_elements:
            raise FileTooLarge(f"{kind} has too many XML elements")
        if depth > MAX_DEPTH:
            raise FileError(f"unreadable {kind}: XML nested too deeply")
        handler.open(_name(raw), {_name(k): v for k, v in attrs.items()} if attrs else {})

    def end(raw: str) -> None:
        nonlocal depth
        depth -= 1
        handler.close(_name(raw))

    parser.StartElementHandler = start
    parser.EndElementHandler = end
    parser.CharacterDataHandler = handler.text
    parser.StartDoctypeDeclHandler = refuse
    parser.EntityDeclHandler = refuse
    parser.UnparsedEntityDeclHandler = refuse
    parser.ExternalEntityRefHandler = refuse
    try:
        for at in range(0, len(data), _CHUNK):
            parser.Parse(data[at : at + _CHUNK], False)
        parser.Parse(b"", True)
    except expat.ExpatError as exc:
        raise FileError(f"unreadable {kind}: {expat.ErrorString(exc.code)}") from None
    return seen
