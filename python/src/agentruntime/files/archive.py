"""Office files as zip archives, read by hand so both languages accept and refuse the same bytes.

Only stored and deflated, unencrypted, non-zip64 entries; the central directory must end where
the end record starts and list exactly the entries it counts; names are refused when they hold a
NUL, start with ``/`` or a BOM; a local header must repeat its central name; a part must inflate
to exactly its declared size and CRC; the last of two entries with one name wins.
"""

from __future__ import annotations

import struct
import zlib
from typing import NoReturn

from agentruntime.files.errors import FileError, FileTooLarge

MAX_ENTRIES = 10_000
_EOCD = b"PK\x05\x06"
_CENTRAL = b"PK\x01\x02"
_LOCAL = b"PK\x03\x04"


class Archive:
    def __init__(self, data: bytes, kind: str, max_total: int):
        self.kind = kind
        self.data = data
        self.left = max_total
        self.entries: dict[str, tuple[int, int, int, int, int]] = {}
        end = self._end()
        disk, start_disk, here, count, size, offset = struct.unpack_from("<HHHHII", data, end + 4)
        if 0xFFFF in (disk, here, count) or 0xFFFFFFFF in (size, offset):
            self._fail("zip64 is not supported")
        if disk or start_disk or here != count:
            self._fail("multi-disk zip")
        if count > MAX_ENTRIES:
            raise FileTooLarge(f"{kind} has too many parts")
        if offset + size != end:
            self._fail("bad central directory")
        at = offset
        seen = 0
        while at < end:
            if at + 46 > end or data[at : at + 4] != _CENTRAL:
                self._fail("bad central directory")
            flags, method = struct.unpack_from("<HH", data, at + 8)
            crc, packed, unpacked, name_len, extra_len, note_len = struct.unpack_from(
                "<IIIHHH", data, at + 16
            )
            (local,) = struct.unpack_from("<I", data, at + 42)
            raw = data[at + 46 : at + 46 + name_len]
            at += 46 + name_len + extra_len + note_len
            if at > end:
                self._fail("bad central directory")
            seen += 1
            if flags & 0x1:
                self._fail("encrypted parts are not supported")
            if method not in (0, 8):
                self._fail("unsupported compression")
            name = self._name(raw, flags)
            if local + 30 > offset or data[local : local + 4] != _LOCAL:
                self._fail("bad local header")
            local_name, local_extra = struct.unpack_from("<HH", data, local + 26)
            if data[local + 30 : local + 30 + local_name] != raw:
                self._fail("bad local header")
            body = local + 30 + local_name + local_extra
            if body + packed > offset:
                self._fail("truncated part")
            self.entries[name] = (method, crc, packed, unpacked, body)
        if seen != count:
            self._fail("bad central directory")

    def _fail(self, why: str) -> NoReturn:
        raise FileError(f"unreadable {self.kind}: {why}")

    def _end(self) -> int:
        data = self.data
        last = len(data) - 22
        for at in range(last, max(-1, last - 65536), -1):
            if data[at : at + 4] == _EOCD and at + 22 + data[at + 20] + 256 * data[at + 21] == len(
                data
            ):
                return at
        self._fail("not a zip file")

    def _name(self, raw: bytes, flags: int) -> str:
        try:
            name = raw.decode("utf-8") if flags & 0x800 else raw.decode("cp437")
        except UnicodeDecodeError:
            self._fail("bad part name")
        if "\x00" in name or name.startswith(("/", "﻿")):
            self._fail("bad part name")
        return name

    def has(self, name: str) -> bool:
        return name in self.entries

    def read(self, name: str, cap: int) -> bytes:
        """The part ``name``, refused past ``cap`` bytes unzipped or the archive's total."""
        entry = self.entries.get(name)
        if entry is None:
            self._fail("a part is missing")
        method, crc, packed, unpacked, body = entry
        limit = min(cap, self.left)
        if unpacked > limit:
            raise FileTooLarge(f"{self.kind} part is too large")
        if method == 0:
            out = self.data[body : body + packed]
        else:
            inflate = zlib.decompressobj(-15)
            parts: list[bytes] = []
            total = 0
            pending = self.data[body : body + packed]
            try:
                while True:
                    chunk = inflate.decompress(pending, limit + 1 - total)
                    total += len(chunk)
                    if total > limit:
                        raise FileTooLarge(f"{self.kind} part is too large")
                    parts.append(chunk)
                    pending = inflate.unconsumed_tail
                    if not pending:
                        break
            except zlib.error:
                self._fail("bad deflate data")
            if not inflate.eof:
                self._fail("truncated part")
            out = b"".join(parts)
        if len(out) != unpacked or zlib.crc32(out) != crc:
            self._fail("bad CRC-32")
        self.left -= len(out)
        return out
