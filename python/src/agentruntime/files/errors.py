"""Why a file could not be read; ``code`` is what hosts and conformance compare."""

from __future__ import annotations


class FileError(Exception):
    code = "unreadable"


class UnsupportedFile(FileError):
    code = "unsupported"


class EmptyFile(FileError):
    code = "empty"


class LockedFile(FileError):
    code = "locked"


class FileTooLarge(FileError):
    code = "too_large"


class ImageOnlyPdf(FileError):
    code = "image_only"


def requires(module: str, extra: str = "files"):
    """``module`` imported, or an ``ImportError`` naming the extra that brings it."""
    import importlib

    try:
        return importlib.import_module(module)
    except ImportError as exc:
        raise ImportError(f"{module} is missing: install kallam-agentruntime[{extra}]") from exc
