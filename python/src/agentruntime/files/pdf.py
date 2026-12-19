"""PDF text (pypdf) and page images for scanned PDFs (pypdfium2)."""

from __future__ import annotations

import io
import logging
import struct
import threading
import zlib

from agentruntime.files.errors import FileError, FileTooLarge, ImageOnlyPdf, LockedFile, requires

log = logging.getLogger(__name__)
MAX_SIDE_PX = 2000
_PDFIUM = threading.Lock()
_PYPDF_LIMITS = {
    "stream_parsing_work_maximum_count": 200_000,
    "xform_maximum_invocations_per_extraction": 500,
    "jbig2dec_binary": None,
}


def parse_pdf(data: bytes, max_pages: int, max_chars: int) -> tuple[str, int, int]:
    """``(text, pages, failed_pages)``; a page that fails is counted, not fatal.

    Pages are read in order until the text passes ``max_chars``.
    """
    pypdf = requires("pypdf")
    with pypdf.apply_configuration(**_PYPDF_LIMITS):
        return _parse(pypdf, data, max_pages, max_chars)


def _parse(pypdf, data: bytes, max_pages: int, max_chars: int) -> tuple[str, int, int]:
    missing = pypdf.errors.DependencyError
    try:
        reader = pypdf.PdfReader(io.BytesIO(data))
        locked = reader.is_encrypted and not reader.decrypt("")
    except missing as exc:
        raise ImportError(f"{exc}: install kallam-agentruntime[files]") from exc
    except MemoryError:
        raise
    except Exception as exc:
        raise FileError("unreadable pdf") from exc
    if locked:
        raise LockedFile("This PDF is password-protected. Remove the password and attach it again.")
    try:
        pages = len(reader.pages)
    except MemoryError:
        raise
    except Exception as exc:
        raise FileError("unreadable pdf: no page tree") from exc
    if pages > max_pages:
        raise FileTooLarge(f"This PDF has {pages} pages; the limit is {max_pages}.")
    parts: list[str] = []
    tried = failed = 0
    size = -2
    for page in reader.pages:
        tried += 1
        try:
            text = page.extract_text() or ""
        except MemoryError:
            raise
        except Exception:
            failed += 1
            continue
        if text:
            parts.append(text)
            size += len(text) + 2
            if size > max_chars:
                break
    if tried and failed == tried:
        raise FileError(f"unreadable pdf: no text could be read from {tried} pages")
    if pages and not parts:
        raise ImageOnlyPdf(f"pdf has no extractable text ({pages} pages)")
    return "\n\n".join(parts), pages, failed


def _png(width: int, height: int, stride: int, rgb: bytes) -> bytes:
    rows = b"".join(b"\x00" + rgb[y * stride : y * stride + width * 3] for y in range(height))

    def chunk(tag: bytes, body: bytes) -> bytes:
        return struct.pack(">I", len(body)) + tag + body + struct.pack(">I", zlib.crc32(tag + body))

    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(rows, 6))
        + chunk(b"IEND", b"")
    )


def render_pdf(
    data: bytes, max_pages: int, dpi: int, max_bytes: int, first_page: int = 1
) -> tuple[list[bytes], int]:
    """PNGs of the pages from ``first_page`` (1, the first) and the page count; a page that fails is left out.

    Rendering stops at ``max_pages`` or before the PNGs pass ``max_bytes``. PDFium is not
    thread-safe, so one render runs at a time per process.
    """
    pdfium = requires("pypdfium2")
    with _PDFIUM:
        try:
            doc = pdfium.PdfDocument(data)
        except MemoryError:
            raise
        except Exception as exc:
            raise FileError("unreadable pdf") from exc
        try:
            total = len(doc)
            out: list[bytes] = []
            size = 0
            start = max(1, first_page) - 1
            for i in range(start, min(total, start + max_pages)):
                try:
                    png = _render(doc, i, dpi)
                except MemoryError:
                    raise
                except Exception:
                    log.debug("pdf page %d could not be rendered", i + 1, exc_info=True)
                    continue
                size += len(png)
                if size > max_bytes:
                    break
                out.append(png)
            return out, total
        finally:
            doc.close()


def _render(doc, index: int, dpi: int) -> bytes:
    page = doc[index]
    try:
        scale = min(dpi / 72, MAX_SIDE_PX / max(*page.get_size(), 1))
        bitmap = page.render(scale=scale, rev_byteorder=True)
        try:
            return _png(bitmap.width, bitmap.height, bitmap.stride, bytes(bitmap.buffer))
        finally:
            bitmap.close()
    finally:
        page.close()
