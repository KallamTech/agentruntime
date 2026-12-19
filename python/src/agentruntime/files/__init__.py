"""Reading attached files: PDF, Word, Excel, CSV and text to text; scanned PDFs to page images.

Install with ``kallam-agentruntime[files]``. ``loader`` gives ``Attachments`` a ``load`` that only needs the
file's bytes.
"""

from __future__ import annotations

import asyncio
import base64
import logging
from typing import Any, Awaitable, Callable

from agentruntime.files import isolate
from agentruntime.files.cells import Cell, CellSheet, Workbook, read_cells_here
from agentruntime.files.detect import detect, matches, sniff
from agentruntime.files.docx import parse_docx
from agentruntime.files.errors import (
    EmptyFile,
    FileError,
    FileTooLarge,
    ImageOnlyPdf,
    LockedFile,
    UnsupportedFile,
)
from agentruntime.files.folder import folder_changes, scan_folder
from agentruntime.files.limits import Limits
from agentruntime.files.pdf import parse_pdf, render_pdf
from agentruntime.files.sheets import (
    Sheet,
    build_sheet,
    column_formulas,
    detect_header,
    format_cell,
    parse_xlsx,
    read_sheets_here,
    render_sheet,
)
from agentruntime.files.text import cap_text, decode, parse_csv, parse_text
from agentruntime.files.xlsx import DefinedName

log = logging.getLogger(__name__)

TEXT_KINDS = ("pdf", "docx", "xlsx", "csv", "text")
DEFAULT_LIMITS = Limits()


def _isolated(limits: Limits) -> bool:
    return limits.isolate and isolate.available()


def parse(data: bytes, kind: str, limits: Limits = DEFAULT_LIMITS) -> dict[str, Any]:
    """``{kind, parsed_text, truncated}``, plus ``pages`` and ``failed_pages`` for a PDF.

    Runs in a child process unless ``limits.isolate`` is off.
    """
    if kind not in TEXT_KINDS:
        raise UnsupportedFile(f"not a text kind: {kind!r}")
    if len(data) > limits.max_bytes:
        raise FileTooLarge(f"{kind} file is too large")
    if _isolated(limits):
        found = isolate.run("parse", data, limits, kind=kind)
        if not isinstance(found, dict) or not isinstance(found.get("parsed_text"), str):
            raise FileError(f"unreadable {kind}")
        return found
    try:
        return _parse(data, kind, limits)
    except (FileError, ImportError, MemoryError):
        raise
    except Exception as exc:
        log.debug("%s could not be parsed", kind, exc_info=True)
        raise FileError(f"unreadable {kind}") from exc


def _parse(data: bytes, kind: str, limits: Limits) -> dict[str, Any]:
    if kind == "pdf":
        text, pages, failed = parse_pdf(data, limits.pdf_pages, limits.text_chars)
        text, cut = cap_text(text, limits)
        return {
            "kind": kind,
            "parsed_text": text,
            "truncated": cut,
            "pages": pages,
            "failed_pages": failed,
        }
    if kind == "docx":
        text, cut = cap_text(parse_docx(data, limits.text_chars)[0], limits)
    elif kind == "xlsx":
        text, cut = parse_xlsx(data, limits)
    elif kind == "csv":
        text, cut = parse_csv(data, limits)
    else:
        text, cut = parse_text(data, limits)
    return {"kind": kind, "parsed_text": text, "truncated": cut}


def read_sheets(data: bytes, kind: str, limits: Limits = DEFAULT_LIMITS) -> list[Sheet]:
    """The sheets of an ``xlsx`` or ``csv`` file, in a child process unless ``limits.isolate`` is off."""
    if kind not in ("xlsx", "csv"):
        raise FileError(f"not a spreadsheet kind: {kind!r}")
    if _isolated(limits):
        if len(data) > limits.max_bytes:
            raise FileTooLarge(f"{kind} file is too large")
        return isolate.decode_sheets(isolate.run("sheets", data, limits, kind=kind))
    return read_sheets_here(data, kind, limits)


def read_cells(data: bytes, limits: Limits = DEFAULT_LIMITS, *, serials: bool = False) -> Workbook:
    """An xlsx workbook cell by cell, in a child process unless ``limits.isolate`` is off."""
    if _isolated(limits):
        if len(data) > limits.max_bytes:
            raise FileTooLarge("xlsx file is too large")
        return isolate.decode_workbook(isolate.run("cells", data, limits, serials=serials))
    return read_cells_here(data, limits, serials)


def render_pages(
    data: bytes,
    max_pages: int | None = None,
    dpi: int | None = None,
    limits: Limits = DEFAULT_LIMITS,
    first_page: int = 1,
) -> tuple[list[bytes], int]:
    """PNGs of a PDF's pages from ``first_page`` (1, the first) and its page count, within ``limits.render_bytes``.

    ``max_pages`` and ``dpi`` default to ``limits.render_pages`` and ``limits.dpi``.
    """
    if len(data) > limits.max_bytes:
        raise FileTooLarge("pdf file is too large")
    args = {
        "max_pages": limits.render_pages if max_pages is None else max_pages,
        "dpi": limits.dpi if dpi is None else dpi,
        "max_bytes": limits.render_bytes,
        "first_page": first_page,
    }
    if _isolated(limits):
        return isolate.decode_pages(isolate.run("render", data, limits, **args))
    return render_pdf(data, **args)


Fetch = Callable[[dict], Awaitable[bytes | None]]
Parsed = Callable[[dict], Awaitable[str | None]]


def loader(
    fetch: Fetch, parsed: Parsed | None = None, limits: Limits = DEFAULT_LIMITS
) -> Callable[[dict, bool], Awaitable[dict | None]]:
    """A ``load(attachment, vision)`` for ``Attachments`` from ``fetch(attachment) -> bytes``.

    ``parsed(attachment)`` returns text the host already has (``None`` to parse the bytes).
    """

    async def scanned(att: dict, vision: bool, data: bytes | None) -> dict:
        if not vision:
            return {"kind": "pdf_scanned", "unavailable": True}
        try:
            if data is None:
                data = await fetch(att)
        except Exception:
            log.exception("attachment %s could not be fetched", att.get("id"))
            return {"kind": "pdf_scanned", "unavailable": True, "retry": True}
        if not data:
            return {"kind": "pdf_scanned", "unavailable": True}
        try:
            pages, total = await asyncio.to_thread(render_pages, data, None, None, limits)
        except FileError as exc:
            log.info("scanned pdf %s could not be rendered: %s", att.get("id"), exc)
            return {"kind": "pdf_scanned", "unavailable": True}
        except Exception:
            log.exception("scanned pdf %s could not be rendered", att.get("id"))
            return {"kind": "pdf_scanned", "unavailable": True, "retry": True}
        if not pages:
            return {"kind": "pdf_scanned", "unavailable": True}
        return {
            "kind": "pdf_scanned",
            "images": [
                {"b64": base64.b64encode(png).decode("ascii"), "media_type": "image/png"}
                for png in pages
            ],
            "total_pages": total,
        }

    async def load(att: dict, vision: bool) -> dict | None:
        kind = (att.get("kind") or "").lower()
        if kind in TEXT_KINDS:
            try:
                text = await parsed(att) if parsed is not None else None
                data = await fetch(att) if text is None else None
            except Exception:
                log.exception("attachment %s could not be fetched", att.get("id"))
                return {"kind": kind, "parsed_text": "", "retry": True}
            if text is None:
                if not data:
                    return {"kind": kind, "parsed_text": ""}
                try:
                    text = (await asyncio.to_thread(parse, data, kind, limits))["parsed_text"]
                except ImageOnlyPdf:
                    return await scanned(att, vision, data)
                except FileError as exc:
                    log.info("attachment %s could not be parsed: %s", att.get("id"), exc)
                    return {"kind": kind, "parsed_text": ""}
            if kind == "pdf" and not text.strip():
                return await scanned(att, vision, data)
            return {"kind": kind, "parsed_text": cap_text(text, limits)[0]}
        if kind == "image":
            if not vision:
                return {"kind": "image", "unavailable": True}
            try:
                data = await fetch(att)
            except Exception:
                log.exception("attachment %s could not be fetched", att.get("id"))
                return {"kind": "image", "unavailable": True, "retry": True}
            media_type = sniff(data) if data else None
            if not data or not matches(data, "image") or len(data) > limits.max_bytes:
                return {"kind": "image", "unavailable": True}
            return {
                "kind": "image",
                "b64": base64.b64encode(data).decode("ascii"),
                "media_type": media_type,
            }
        return None

    return load


__all__ = [
    "Cell",
    "CellSheet",
    "DefinedName",
    "EmptyFile",
    "FileError",
    "FileTooLarge",
    "ImageOnlyPdf",
    "Limits",
    "LockedFile",
    "Sheet",
    "TEXT_KINDS",
    "UnsupportedFile",
    "Workbook",
    "build_sheet",
    "column_formulas",
    "decode",
    "detect",
    "detect_header",
    "folder_changes",
    "format_cell",
    "loader",
    "matches",
    "parse",
    "read_cells",
    "read_sheets",
    "render_pages",
    "render_sheet",
    "scan_folder",
    "sniff",
]
