"""Reading an untrusted file in a child process: a deadline, a memory cap, no inherited secrets.

The child (``python -m agentruntime.files.worker``) gets the bytes and the limits on stdin and answers
with JSON on stdout, so nothing it sends back is unpickled. At most ``MAX_CHILDREN`` run at once
per process; the others wait for a slot.
"""

from __future__ import annotations

import base64
import json
import os
import signal
import subprocess
import sys
import threading
from dataclasses import asdict, fields
from datetime import date, datetime, time, timedelta
from typing import Any

from agentruntime.files.errors import (
    EmptyFile,
    FileError,
    FileTooLarge,
    ImageOnlyPdf,
    LockedFile,
    UnsupportedFile,
)
from agentruntime.files.limits import Limits

MAX_CHILDREN = 2
READY = b"K"
_SLOTS = threading.BoundedSemaphore(MAX_CHILDREN)
_ENV = (
    "PATH",
    "PYTHONPATH",
    "PYTHONHOME",
    "SYSTEMROOT",
    "TMPDIR",
    "TEMP",
    "TMP",
    "LANG",
    "LC_ALL",
    "LC_CTYPE",
    "VIRTUAL_ENV",
    "COVERAGE_PROCESS_CONFIG",
    "COVERAGE_PROCESS_START",
)
ERRORS: dict[str, type[FileError]] = {
    cls.code: cls
    for cls in (FileError, UnsupportedFile, EmptyFile, LockedFile, FileTooLarge, ImageOnlyPdf)
}


def available() -> bool:
    """Whether a child interpreter can be started (not in a frozen app)."""
    return not getattr(sys, "frozen", False) and bool(sys.executable)


def run(op: str, data: bytes, limits: Limits, **args: Any) -> Any:
    """``op`` on ``data`` in a child; its result, or the error it raised."""
    header = json.dumps({"op": op, "args": args, "limits": asdict(limits)}).encode()
    payload = len(header).to_bytes(4, "big") + header + data
    env = {key: os.environ[key] for key in _ENV if key in os.environ}
    with _SLOTS:
        proc = subprocess.Popen(
            [sys.executable, "-P", "-m", "agentruntime.files.worker"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            env=env,
        )
        try:
            out, _ = proc.communicate(payload, timeout=limits.seconds)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.communicate()
            raise FileTooLarge(
                f"reading the file took longer than {limits.seconds:g} seconds"
            ) from None
        except BaseException:
            proc.kill()
            proc.communicate()
            raise
    if not out.startswith(READY):
        raise RuntimeError(f"the agentruntime.files worker did not start (exit {proc.returncode})")
    if proc.returncode in (-signal.SIGKILL, -getattr(signal, "SIGXCPU", signal.SIGKILL)):
        raise FileTooLarge("reading the file needed too much memory or time")
    try:
        reply = json.loads(out[len(READY) :])
    except ValueError:
        raise FileError("unreadable file: the reader stopped") from None
    if not isinstance(reply, dict):
        raise FileError("unreadable file: the reader stopped")
    if "error" in reply:
        if reply["error"] == "import":
            raise ImportError(str(reply.get("message")))
        raise ERRORS.get(str(reply["error"]), FileError)(str(reply.get("message") or ""))
    return reply.get("value")


def encode_value(value: Any) -> Any:
    if isinstance(value, datetime):
        return ["datetime", value.isoformat()]
    if isinstance(value, date):
        return ["date", value.isoformat()]
    if isinstance(value, time):
        return ["time", value.isoformat()]
    if isinstance(value, timedelta):
        return ["timedelta", value.days, value.seconds, value.microseconds]
    return value


def decode_value(value: Any) -> Any:
    if not isinstance(value, list):
        return value
    tag = value[0] if value else None
    if tag == "datetime":
        return datetime.fromisoformat(value[1])
    if tag == "date":
        return date.fromisoformat(value[1])
    if tag == "time":
        return time.fromisoformat(value[1])
    if tag == "timedelta":
        return timedelta(days=value[1], seconds=value[2], microseconds=value[3])
    raise FileError("unreadable file: the reader sent an unknown value")


def encode_sheets(sheets: list) -> list[dict]:
    out = []
    for sheet in sheets:
        found = asdict(sheet)
        found["rows"] = [[encode_value(v) for v in row] for row in sheet.rows]
        out.append(found)
    return out


def decode_sheets(found: Any) -> list:
    from agentruntime.files.sheets import Sheet

    names = {f.name for f in fields(Sheet)}
    sheets = []
    for item in found if isinstance(found, list) else []:
        if not isinstance(item, dict) or set(item) - names:
            raise FileError("unreadable file: the reader sent an unknown sheet")
        item["rows"] = [[decode_value(v) for v in row] for row in item.get("rows") or []]
        sheets.append(Sheet(**item))
    return sheets


def encode_workbook(book: Any) -> dict:
    return {
        "sheets": [
            {
                "name": sheet.name,
                "index": sheet.index,
                "cells": [[c.ref, encode_value(c.value), c.formula, c.format] for c in sheet.cells],
            }
            for sheet in book.sheets
        ],
        "names": [[n.name, n.ref, n.sheet] for n in book.names],
    }


def decode_workbook(found: Any) -> Any:
    from agentruntime.files.cells import Cell, CellSheet, Workbook
    from agentruntime.files.xlsx import DefinedName

    unknown = FileError("unreadable file: the reader sent an unknown workbook")
    if not isinstance(found, dict) or set(found) != {"sheets", "names"}:
        raise unknown
    sheets = []
    for item in found["sheets"] if isinstance(found["sheets"], list) else []:
        if not isinstance(item, dict) or set(item) != {"name", "index", "cells"}:
            raise unknown
        cells = []
        for cell in item["cells"]:
            if not isinstance(cell, list) or len(cell) != 4:
                raise unknown
            cells.append(Cell(cell[0], decode_value(cell[1]), cell[2], cell[3]))
        sheets.append(CellSheet(item["name"], item["index"], cells))
    names = []
    for name in found["names"] if isinstance(found["names"], list) else []:
        if not isinstance(name, list) or len(name) != 3:
            raise unknown
        names.append(DefinedName(name[0], name[1], name[2]))
    return Workbook(sheets, names)


def encode_pages(pages: list[bytes], total: int) -> dict:
    return {"pages": [base64.b64encode(p).decode("ascii") for p in pages], "total": total}


def decode_pages(found: Any) -> tuple[list[bytes], int]:
    if not isinstance(found, dict):
        raise FileError("unreadable file: the reader sent unknown pages")
    return [base64.b64decode(p) for p in found.get("pages") or []], int(found.get("total") or 0)
