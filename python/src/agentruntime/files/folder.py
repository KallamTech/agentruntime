"""A folder on disk as a list of files, and what changed in it since it was last listed."""

from __future__ import annotations

import os
from typing import Any, Sequence

from agentruntime.files.limits import Limits


def _key(text: str) -> bytes:
    return text.encode("utf-8", "surrogatepass")


def _hidden(name: str) -> bool:
    return name.startswith(".") or name.startswith("~$")


def scan_folder(
    root: str | os.PathLike[str],
    max_files: int = 2000,
    max_bytes: int = Limits().max_bytes,
    depth: int = 16,
    ignore: Sequence[str] = (),
) -> dict[str, Any]:
    """``{files: [{path, size, modified}], too_large, more, unread}``: the files under ``root``.

    Hidden names, links and the paths in ``ignore`` (with what is under them) are skipped; a folder or file that can't be read is named in ``unread``. Folders
    are walked depth-first, each one's entries in the order of their names' bytes, ``depth``
    folders deep at most; the walk stops once ``max_files`` files are found.
    """
    skip = set(ignore)
    files: list[dict[str, Any]] = []
    too_large: list[str] = []
    unread: list[str] = []
    more = False

    def walk(folder: str, prefix: str, level: int) -> None:
        nonlocal more
        try:
            with os.scandir(folder) as it:
                entries = sorted(it, key=lambda e: _key(e.name))
        except OSError:
            unread.append(prefix)
            return
        for entry in entries:
            if more:
                return
            if _hidden(entry.name) or entry.is_symlink():
                continue
            path = f"{prefix}/{entry.name}" if prefix else entry.name
            if path in skip:
                continue
            if entry.is_dir(follow_symlinks=False):
                if level < depth:
                    walk(entry.path, path, level + 1)
                continue
            if not entry.is_file(follow_symlinks=False):
                continue
            try:
                stat = entry.stat(follow_symlinks=False)
            except OSError:
                unread.append(path)
                continue
            if stat.st_size > max_bytes:
                too_large.append(path)
                continue
            if len(files) == max_files:
                more = True
                return
            files.append(
                {"path": path, "size": stat.st_size, "modified": stat.st_mtime_ns // 1_000_000}
            )

    walk(os.fspath(root), "", 1)
    files.sort(key=lambda f: _key(f["path"]))
    too_large.sort(key=_key)
    unread.sort(key=_key)
    return {"files": files, "too_large": too_large, "more": more, "unread": unread}


def folder_changes(
    known: list[dict[str, Any]],
    found: list[dict[str, Any]],
    unread: Sequence[str] = (),
    more: bool = False,
) -> dict[str, list[str]]:
    """What changed between two listings of a folder: a file whose size or time differs has changed.

    A listing that stopped at its cap (``more``) removes nothing, and nothing under what it couldn't
    read (``unread``) is removed: not seeing a file there doesn't mean it went.
    """
    before = {f["path"]: f for f in known}
    now = {f["path"] for f in found}
    added: list[str] = []
    changed: list[str] = []
    for file in found:
        was = before.get(file["path"])
        if was is None:
            added.append(file["path"])
        elif was["size"] != file["size"] or was["modified"] != file["modified"]:
            changed.append(file["path"])

    def unknown(path: str) -> bool:
        return any(u == "" or path == u or path.startswith(f"{u}/") for u in unread)

    removed = (
        []
        if more
        else [f["path"] for f in known if f["path"] not in now and not unknown(f["path"])]
    )
    return {
        "added": sorted(added, key=_key),
        "changed": sorted(changed, key=_key),
        "removed": sorted(removed, key=_key),
    }
