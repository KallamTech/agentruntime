"""The child that reads one file for ``agentruntime.files.isolate``; run as ``python -m agentruntime.files.worker``."""

from __future__ import annotations

import json
import math
import os
import sys
from typing import Any

from agentruntime.files.isolate import READY, encode_pages, encode_sheets, encode_workbook


def limit(memory_mb: int, seconds: float) -> None:
    """Caps this process's data segment and CPU time where the platform allows it."""
    try:
        import resource
    except ImportError:
        return
    for name, value in (
        ("RLIMIT_DATA", memory_mb * 1024 * 1024),
        ("RLIMIT_CPU", math.ceil(seconds) + 1),
    ):
        kind = getattr(resource, name, None)
        if kind is None:
            continue
        try:
            hard = resource.getrlimit(kind)[1]
            if hard != resource.RLIM_INFINITY:
                value = min(value, hard)
            resource.setrlimit(kind, (value, hard))
        except (OSError, ValueError):
            continue


def oom_first(path: str = "/proc/self/oom_score_adj") -> None:
    """Asks Linux to kill this process before its parent when memory runs out."""
    try:
        with open(path, "w") as found:
            found.write("1000")
    except OSError:
        pass


def answer(header: dict[str, Any], data: bytes) -> dict[str, Any]:
    """What the parent gets back for ``header``'s operation on ``data``."""
    from agentruntime.files import FileError, Limits, parse
    from agentruntime.files.cells import read_cells_here
    from agentruntime.files.pdf import render_pdf
    from agentruntime.files.sheets import read_sheets_here

    limits = Limits(**{**header["limits"], "isolate": False})
    op, args = header["op"], header["args"]
    reserve = bytearray(4 << 20)
    try:
        if op == "parse":
            return {"value": parse(data, args["kind"], limits)}
        if op == "sheets":
            return {"value": encode_sheets(read_sheets_here(data, args["kind"], limits))}
        if op == "cells":
            return {"value": encode_workbook(read_cells_here(data, limits, bool(args["serials"])))}
        if op == "render":
            pages = render_pdf(
                data, args["max_pages"], args["dpi"], args["max_bytes"], args.get("first_page", 1)
            )
            return {"value": encode_pages(*pages)}
        raise FileError(f"unknown operation {op!r}")
    except MemoryError:
        del reserve
        return {"error": "too_large", "message": "reading the file needed too much memory"}
    except FileError as exc:
        return {"error": exc.code, "message": str(exc)}
    except ImportError as exc:
        return {"error": "import", "message": str(exc)}
    except Exception:
        return {"error": "unreadable", "message": "unreadable file"}


def main() -> None:
    reply_to = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)
    reply_to.write(READY)
    reply_to.flush()
    raw = sys.stdin.buffer.read()
    size = int.from_bytes(raw[:4], "big")
    header = json.loads(raw[4 : 4 + size])
    data = raw[4 + size :]
    del raw
    limit(header["limits"]["memory_mb"], header["limits"]["seconds"])
    oom_first()
    reply_to.write(json.dumps(answer(header, data)).encode())
    reply_to.flush()


if __name__ == "__main__":
    main()
