"""The kind of a file from its name and declared MIME type."""

from __future__ import annotations

import os

from agentruntime.files.errors import UnsupportedFile

PDF = "application/pdf"
DOCX = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
XLSX = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
CSV = "text/csv"
TEXT = "text/plain"
IMAGES = {"image/png", "image/jpeg", "image/webp", "image/gif"}

KIND_OF = {PDF: "pdf", DOCX: "docx", XLSX: "xlsx", CSV: "csv", TEXT: "text"}
MIME_OF_EXT = {
    ".pdf": PDF,
    ".docx": DOCX,
    ".xlsx": XLSX,
    ".csv": CSV,
    ".txt": TEXT,
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".gif": "image/gif",
}


def sniff(data: bytes) -> str | None:
    """The MIME type ``data`` starts like, for the kinds that have a signature."""
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    if data.startswith(b"PK\x03\x04"):
        return "application/zip"
    if b"%PDF-" in data[:1024]:
        return PDF
    return None


def matches(data: bytes, kind: str) -> bool:
    """Whether ``data`` looks like a ``kind`` file; text and CSV mustn't look like another kind."""
    found = sniff(data)
    if kind == "pdf":
        return found == PDF
    if kind in ("docx", "xlsx"):
        return found == "application/zip"
    if kind == "image":
        return found in IMAGES
    return found is None


def detect(
    filename: str | None, mime: str | None = None, data: bytes | None = None
) -> tuple[str, str]:
    """``(kind, mime)``: a known MIME wins, ``text/plain`` defers to the extension.

    With ``data``, content that doesn't look like that kind is refused, and an image's MIME
    type is the one its content has.
    """
    ext = os.path.splitext(filename or "")[1].lower()
    ext_mime = MIME_OF_EXT.get(ext)
    declared = (mime or "").lower().split(";")[0].strip()
    found = declared if declared in KIND_OF or declared in IMAGES else ext_mime
    if declared == TEXT and ext_mime:
        found = ext_mime
    if found is None:
        raise UnsupportedFile(f"unsupported file type (mime={mime!r}, ext={ext!r})")
    if ext_mime and found != ext_mime and not (found in IMAGES and ext_mime in IMAGES):
        raise UnsupportedFile(f"mime/extension mismatch (mime={found}, ext={ext})")
    kind = "image" if found in IMAGES else KIND_OF[found]
    if data is not None:
        if not matches(data, kind):
            raise UnsupportedFile(f"the file's content is not {kind}")
        if kind == "image":
            found = sniff(data) or found
    return kind, found
