"""The sandbox's WASI: what a guest can ask of the host (SPEC §24.3).

Written by hand so that nothing else exists. A guest gets its arguments, an
empty environment, stdin, capped stdout and stderr, a clock, random bytes, a
sleep, an exit, and a read-only tree of files held in the host's memory. No
call reaches the host's own filesystem, because no code here does.
"""

from __future__ import annotations

import os
import time
from typing import Callable, Mapping, Protocol, Union

WASI_MODULE = "wasi_snapshot_preview1"

SUCCESS = 0
BADF = 8
INVAL = 28
ISDIR = 31
MFILE = 33
NAMETOOLONG = 37
NOENT = 44
NOSYS = 52
NOTDIR = 54
NOTSUP = 58
ROFS = 69
SPIPE = 70
NOTCAPABLE = 76

UNKNOWN = 0
CHARACTER_DEVICE = 2
DIRECTORY = 3
REGULAR_FILE = 4
RIGHT_FD_READ = 1 << 1
RIGHT_FD_WRITE = 1 << 6
# What an open file or directory of the tree may be used for: reading only.
RIGHTS_READ_ONLY = (
    RIGHT_FD_READ
    | 1 << 2  # fd_seek
    | 1 << 5  # fd_tell
    | 1 << 7  # fd_advise
    | 1 << 13  # path_open
    | 1 << 14  # fd_readdir
    | 1 << 15  # path_readlink
    | 1 << 18  # path_filestat_get
    | 1 << 21  # fd_filestat_get
    | 1 << 27  # poll_fd_readwrite
)
# A directory says every right can be asked of it, so that a guest's libc passes
# on a request to write instead of dropping it, and path_open can refuse it.
RIGHTS_ALL = (1 << 30) - 1
# Rights and flags that ask to change something.
RIGHTS_WRITING = RIGHT_FD_WRITE | 1 << 8 | 1 << 22  # fd_write, fd_allocate, fd_filestat_set_size
OFLAGS_DIRECTORY = 2
OFLAGS_WRITING = 1 | 4 | 8  # creat, excl, trunc
FDFLAGS_APPEND = 1

CLOCK_REALTIME = 0
CLOCK_STEP_NS = 1_000_000
MAX_IOVS = 1024
MAX_SUBSCRIPTIONS = 64
MAX_RANDOM_BYTES = 1 << 20
MAX_PATH_BYTES = 4096
MAX_OPEN = 256
SUBSCRIPTION_BYTES = 48
DIRENT_BYTES = 24
ABSOLUTE_TIME = 1
ROOT_FD = 3
ROOT_NAME = b"/"

# Calls that name a file descriptor or a path that isn't there.
NO_SUCH_FD = ("fd_", "path_", "sock_")
# Calls that would change the tree, with the position of their descriptor: an
# open one answers read-only.
CHANGING = {
    "fd_allocate": 0,
    "fd_filestat_set_size": 0,
    "fd_filestat_set_times": 0,
    "fd_pwrite": 0,
    "path_create_directory": 0,
    "path_filestat_set_times": 0,
    "path_link": 0,
    "path_remove_directory": 0,
    "path_rename": 0,
    "path_symlink": 2,
    "path_unlink_file": 0,
}

U32 = 0xFFFFFFFF
U64 = 0xFFFFFFFFFFFFFFFF

IMPLEMENTED = frozenset(
    {
        "args_get",
        "args_sizes_get",
        "clock_res_get",
        "clock_time_get",
        "environ_get",
        "environ_sizes_get",
        "fd_advise",
        "fd_close",
        "fd_datasync",
        "fd_fdstat_get",
        "fd_fdstat_set_flags",
        "fd_filestat_get",
        "fd_pread",
        "fd_prestat_dir_name",
        "fd_prestat_get",
        "fd_read",
        "fd_readdir",
        "fd_seek",
        "fd_sync",
        "fd_tell",
        "fd_write",
        "path_filestat_get",
        "path_open",
        "path_readlink",
        "poll_oneoff",
        "proc_exit",
        "random_get",
        "sched_yield",
    }
)

# The tree: a directory is a dict of names (bytes) in sorted order, a file is its bytes.
Node = Union[dict, bytes]


def tree(files: Mapping[str, bytes]) -> dict:
    """The directory holding ``files``, given by ``/``-separated path.

    A path ending in ``/`` is a folder, there even when nothing is in it.
    """
    root: dict = {}
    for path, data in files.items():
        *folders, name = path.encode().split(b"/")
        folder = root
        for part in folders:
            folder = folder.setdefault(part, {})
            if not isinstance(folder, dict):
                raise ValueError(f"{path}: a file and a folder have the same name")
        if name:
            if isinstance(folder.get(name), dict):
                raise ValueError(f"{path}: a file and a folder have the same name")
            folder[name] = bytes(data)
    return _sorted(root)


def _sorted(folder: dict) -> dict:
    return {
        name: _sorted(node) if isinstance(node, dict) else node
        for name, node in sorted(folder.items())
    }


def inode(path: bytes) -> int:
    """A file's number: the 64-bit FNV-1a hash of its path, so it needs no table."""
    value = 0xCBF29CE484222325
    for byte in path:
        value = ((value ^ byte) * 0x100000001B3) & U64
    return value


class _Open:
    """An open file or directory: the directories from the root down to it, and their names."""

    __slots__ = ("chain", "names", "at")

    def __init__(self, chain: tuple, names: tuple):
        self.chain = chain
        self.names = names
        self.at = 0

    @property
    def node(self) -> Node:
        return self.chain[-1]

    @property
    def path(self) -> bytes:
        return b"/" + b"/".join(self.names)


class GuestMemory(Protocol):
    def read(self, pointer: int, length: int) -> bytes: ...

    def write(self, pointer: int, data: bytes) -> None: ...


class ProcExit(Exception):
    def __init__(self, code: int):
        super().__init__(f"exit {code}")
        self.code = code


class DeadlinePassed(Exception):
    pass


def u32(value: int) -> int:
    return value & U32


class Wasi:
    def __init__(
        self,
        args: list[bytes],
        stdin: bytes,
        output_bytes: int,
        deadline: float,
        *,
        root: dict | None = None,
        environment: list[bytes] | None = None,
        monotonic: Callable[[], float] = time.monotonic,
        realtime_ns: Callable[[], int] = time.time_ns,
        sleep: Callable[[float], None] = time.sleep,
        random: Callable[[int], bytes] = os.urandom,
    ):
        self.args = [arg + b"\0" for arg in args]
        self.environment = [entry + b"\0" for entry in environment or []]
        self.stdin = stdin
        self.read_at = 0
        self.output_bytes = output_bytes
        self.deadline = deadline
        self.stdout = bytearray()
        self.stderr = bytearray()
        self.truncated = False
        # How the run ended, once a call of its own ended it: (status, exit code).
        self.ended: tuple[str, int | None] | None = None
        # Open files and directories of the tree, by descriptor; 3 is its root.
        self.open: dict[int, _Open] = {ROOT_FD: _Open((root if root is not None else {},), ())}
        self._started = monotonic()
        self._monotonic = monotonic
        self._realtime_ns = realtime_ns
        self._sleep = sleep
        self._random = random

    def call(self, name: str, memory: GuestMemory, args: tuple) -> int:
        """One import call; raises ``ProcExit`` or ``DeadlinePassed`` to end the run."""
        if self._monotonic() >= self.deadline:
            raise DeadlinePassed()
        if name in IMPLEMENTED:
            return getattr(self, "_" + name)(memory, *args)
        at = CHANGING.get(name)
        if at is not None and len(args) > at and u32(args[at]) in self.open:
            return ROFS
        return BADF if name.startswith(NO_SUCH_FD) else NOSYS

    def _args_sizes_get(self, memory, count, size):
        return _sizes(memory, self.args, count, size)

    def _args_get(self, memory, pointers, buffer):
        return _strings(memory, self.args, pointers, buffer)

    def _environ_sizes_get(self, memory, count, size):
        return _sizes(memory, self.environment, count, size)

    def _environ_get(self, memory, pointers, buffer):
        return _strings(memory, self.environment, pointers, buffer)

    def _clock_ns(self, clock: int) -> int:
        if clock == CLOCK_REALTIME:
            now = self._realtime_ns()
        else:
            # Counted from the run's start: the host's own clock says how long it has been up.
            now = int((self._monotonic() - self._started) * 1e9)
        return now - now % CLOCK_STEP_NS

    def _clock_res_get(self, memory, clock, out):
        _put64(memory, out, CLOCK_STEP_NS)
        return SUCCESS

    def _clock_time_get(self, memory, clock, precision, out):
        _put64(memory, out, self._clock_ns(u32(clock)))
        return SUCCESS

    def _fd_write(self, memory, fd, iovs, count, written):
        fd = u32(fd)
        if fd not in (1, 2):
            return BADF
        vectors = _iovs(memory, iovs, count)
        if vectors is None:
            return INVAL
        buffer = self.stdout if fd == 1 else self.stderr
        total = 0
        for pointer, length in vectors:
            room = self.output_bytes - len(buffer)
            buffer += memory.read(pointer, min(length, room))
            if length > room:
                self.truncated = True
            total += length
        _put32(memory, written, total & U32)
        return SUCCESS

    def _fd_read(self, memory, fd, iovs, count, read):
        fd = u32(fd)
        if fd == 0:
            data, at = self.stdin, self.read_at
        else:
            entry = self.open.get(fd)
            if entry is None:
                return BADF
            if isinstance(entry.node, dict):
                return ISDIR
            data, at = entry.node, entry.at
        got = self._fill(memory, iovs, count, read, data, at)
        if got is None:
            return INVAL
        if fd == 0:
            self.read_at += got
        else:
            entry.at += got
        return SUCCESS

    def _fd_pread(self, memory, fd, iovs, count, offset, read):
        entry = self.open.get(u32(fd))
        if entry is None:
            return BADF
        if isinstance(entry.node, dict):
            return ISDIR
        got = self._fill(memory, iovs, count, read, entry.node, offset & U64)
        return INVAL if got is None else SUCCESS

    def _fill(self, memory, iovs, count, read, data: bytes, at: int) -> int | None:
        """Copies ``data`` from ``at`` into the guest's vectors; how much, or None for too many."""
        vectors = _iovs(memory, iovs, count)
        if vectors is None:
            return None
        total = 0
        for pointer, length in vectors:
            chunk = data[at + total : at + total + length]
            memory.write(pointer, chunk)
            total += len(chunk)
            if len(chunk) < length:
                break
        _put32(memory, read, total)
        return total

    def _fd_fdstat_get(self, memory, fd, out):
        fd = u32(fd)
        if fd <= 2:
            kind = _filetype(fd)
            rights, inheriting = (RIGHT_FD_READ if fd == 0 else RIGHT_FD_WRITE), 0
        else:
            entry = self.open.get(fd)
            if entry is None:
                return BADF
            folder = isinstance(entry.node, dict)
            kind = DIRECTORY if folder else REGULAR_FILE
            rights, inheriting = (RIGHTS_ALL, RIGHTS_ALL) if folder else (RIGHTS_READ_ONLY, 0)
        stat = (
            bytes([kind])
            + bytes(7)
            + rights.to_bytes(8, "little")
            + inheriting.to_bytes(8, "little")
        )
        memory.write(u32(out), stat)
        return SUCCESS

    def _fd_fdstat_set_flags(self, memory, fd, flags):
        fd = u32(fd)
        if fd <= 2:
            return SUCCESS
        if fd not in self.open:
            return BADF
        return ROFS if u32(flags) & FDFLAGS_APPEND else SUCCESS

    def _fd_filestat_get(self, memory, fd, out):
        fd = u32(fd)
        if fd <= 2:
            memory.write(u32(out), bytes(16) + bytes([_filetype(fd)]) + bytes(47))
            return SUCCESS
        entry = self.open.get(fd)
        if entry is None:
            return BADF
        memory.write(u32(out), _filestat(entry.node, entry.path))
        return SUCCESS

    def _fd_close(self, memory, fd):
        fd = u32(fd)
        if fd <= 2:
            return SUCCESS
        return SUCCESS if self.open.pop(fd, None) is not None else BADF

    def _fd_seek(self, memory, fd, offset, whence, out):
        fd = u32(fd)
        if fd <= 2:
            return SPIPE
        entry = self.open.get(fd)
        if entry is None:
            return BADF
        if isinstance(entry.node, dict):
            return ISDIR
        whence = u32(whence)
        if whence > 2:
            return INVAL
        offset = offset & U64
        if offset >> 63:
            offset -= 1 << 64
        to = offset + (0, entry.at, len(entry.node))[whence]
        if to < 0 or to >> 63:
            return INVAL
        entry.at = to
        _put64(memory, out, to)
        return SUCCESS

    def _fd_tell(self, memory, fd, out):
        fd = u32(fd)
        if fd <= 2:
            return SPIPE
        entry = self.open.get(fd)
        if entry is None:
            return BADF
        _put64(memory, out, entry.at)
        return SUCCESS

    def _fd_advise(self, memory, fd, offset, length, advice):
        return SUCCESS if u32(fd) in self.open else BADF

    def _fd_sync(self, memory, fd):
        return SUCCESS if u32(fd) in self.open else BADF

    _fd_datasync = _fd_sync

    def _fd_prestat_get(self, memory, fd, out):
        if u32(fd) != ROOT_FD or ROOT_FD not in self.open:
            return BADF
        memory.write(u32(out), bytes(4) + len(ROOT_NAME).to_bytes(4, "little"))
        return SUCCESS

    def _fd_prestat_dir_name(self, memory, fd, out, length):
        if u32(fd) != ROOT_FD or ROOT_FD not in self.open:
            return BADF
        if u32(length) < len(ROOT_NAME):
            return NAMETOOLONG
        memory.write(u32(out), ROOT_NAME)
        return SUCCESS

    def _folder(self, fd) -> _Open | int:
        entry = self.open.get(u32(fd))
        if entry is None:
            return BADF
        return entry if isinstance(entry.node, dict) else NOTDIR

    def _walk(self, memory, entry: _Open, pointer, length) -> _Open | int:
        """What a path names from an open directory, or an error.

        The walk keeps every directory it passed, so ``..`` goes up through them
        and stops at the root: there is nothing above it to reach.
        """
        length = u32(length)
        if length > MAX_PATH_BYTES:
            return NAMETOOLONG
        path = memory.read(u32(pointer), length)
        if not path:
            return NOENT
        if b"\0" in path:
            return INVAL
        if path.startswith(b"/"):
            return NOTCAPABLE
        chain, names = list(entry.chain), list(entry.names)
        for name in path.split(b"/"):
            if not name:
                continue
            if not isinstance(chain[-1], dict):
                return NOTDIR
            if name == b".":
                continue
            if name == b"..":
                if len(chain) == 1:
                    return NOTCAPABLE
                chain.pop()
                names.pop()
                continue
            child = chain[-1].get(name)
            if child is None:
                return NOENT
            chain.append(child)
            names.append(name)
        if path.endswith(b"/") and not isinstance(chain[-1], dict):
            return NOTDIR
        return _Open(tuple(chain), tuple(names))

    def _path_open(
        self, memory, fd, dirflags, path, length, oflags, rights, inheriting, fdflags, out
    ):
        folder = self._folder(fd)
        if isinstance(folder, int):
            return folder
        oflags = u32(oflags)
        if oflags & OFLAGS_WRITING or rights & RIGHTS_WRITING or u32(fdflags) & FDFLAGS_APPEND:
            return ROFS
        found = self._walk(memory, folder, path, length)
        if isinstance(found, int):
            return found
        if oflags & OFLAGS_DIRECTORY and not isinstance(found.node, dict):
            return NOTDIR
        if len(self.open) >= MAX_OPEN:
            return MFILE
        number = ROOT_FD + 1
        while number in self.open:
            number += 1
        _put32(memory, out, number)
        self.open[number] = found
        return SUCCESS

    def _path_filestat_get(self, memory, fd, flags, path, length, out):
        folder = self._folder(fd)
        if isinstance(folder, int):
            return folder
        found = self._walk(memory, folder, path, length)
        if isinstance(found, int):
            return found
        memory.write(u32(out), _filestat(found.node, found.path))
        return SUCCESS

    def _path_readlink(self, memory, fd, path, length, buffer, size, used):
        folder = self._folder(fd)
        if isinstance(folder, int):
            return folder
        found = self._walk(memory, folder, path, length)
        # Nothing in the tree is a link.
        return found if isinstance(found, int) else INVAL

    def _fd_readdir(self, memory, fd, buffer, size, cookie, used):
        folder = self._folder(fd)
        if isinstance(folder, int):
            return folder
        size, cookie = u32(size), cookie & U64
        parent = _Open(folder.chain[:-1] or folder.chain, folder.names[:-1])
        listed = [(b".", folder), (b"..", parent)]
        out = bytearray()
        names = list(folder.node)
        for index in range(cookie, len(names) + 2):
            if len(out) >= size:
                break
            if index < 2:
                name, entry = listed[index]
            else:
                name = names[index - 2]
                entry = _Open((*folder.chain, folder.node[name]), (*folder.names, name))
            out += (
                (index + 1).to_bytes(8, "little")
                + inode(entry.path).to_bytes(8, "little")
                + len(name).to_bytes(4, "little")
                + bytes([DIRECTORY if isinstance(entry.node, dict) else REGULAR_FILE])
                + bytes(3)
                + name
            )
        memory.write(u32(buffer), bytes(out[:size]))
        _put32(memory, used, min(len(out), size))
        return SUCCESS

    def _random_get(self, memory, pointer, length):
        length = u32(length)
        if length > MAX_RANDOM_BYTES:
            return INVAL
        memory.write(u32(pointer), self._random(length))
        return SUCCESS

    def _sched_yield(self, memory):
        return SUCCESS

    def _proc_exit(self, memory, code):
        raise ProcExit(u32(code))

    def _poll_oneoff(self, memory, subscriptions, out, count, events_out):
        subscriptions, out, count = u32(subscriptions), u32(out), u32(count)
        if count == 0 or count > MAX_SUBSCRIPTIONS:
            return INVAL
        events = []
        clocks = []
        for index in range(count):
            sub = memory.read(subscriptions + index * SUBSCRIPTION_BYTES, SUBSCRIPTION_BYTES)
            userdata, kind = sub[0:8], sub[8]
            if kind != 0:
                events.append(userdata + NOTSUP.to_bytes(2, "little") + bytes([kind]) + bytes(21))
                continue
            timeout = int.from_bytes(sub[24:32], "little")
            if int.from_bytes(sub[40:42], "little") & ABSOLUTE_TIME:
                clock = int.from_bytes(sub[16:20], "little")
                timeout = max(0, timeout - self._clock_ns(clock))
            clocks.append((timeout, index, userdata))
        if not events:
            timeout, _, userdata = min(clocks)
            self._wait(timeout / 1e9)
            events.append(userdata + bytes(24))
        memory.write(out, b"".join(events))
        _put32(memory, events_out, len(events))
        return SUCCESS

    def _wait(self, seconds: float) -> None:
        left = self.deadline - self._monotonic()
        if seconds >= left:
            self._sleep(max(0.0, left))
            raise DeadlinePassed()
        self._sleep(seconds)


def _filetype(fd: int) -> int:
    # stdin is a stream of unknown type, not a terminal: an interpreter given a
    # terminal there starts its interactive prompt.
    return UNKNOWN if fd == 0 else CHARACTER_DEVICE


def _sizes(memory: GuestMemory, strings: list[bytes], count: int, size: int) -> int:
    _put32(memory, count, len(strings))
    _put32(memory, size, sum(len(string) for string in strings))
    return SUCCESS


def _strings(memory: GuestMemory, strings: list[bytes], pointers: int, buffer: int) -> int:
    pointers, buffer = u32(pointers), u32(buffer)
    for string in strings:
        _put32(memory, pointers, buffer)
        memory.write(buffer, string)
        pointers += 4
        buffer += len(string)
    return SUCCESS


def _filestat(node: Node, path: bytes) -> bytes:
    folder = isinstance(node, dict)
    return (
        bytes(8)
        + inode(path).to_bytes(8, "little")
        + bytes([DIRECTORY if folder else REGULAR_FILE])
        + bytes(7)
        + (1).to_bytes(8, "little")
        + (0 if folder else len(node)).to_bytes(8, "little")
        + bytes(24)
    )


def _put32(memory: GuestMemory, pointer: int, value: int) -> None:
    memory.write(u32(pointer), value.to_bytes(4, "little"))


def _put64(memory: GuestMemory, pointer: int, value: int) -> None:
    memory.write(u32(pointer), value.to_bytes(8, "little"))


def _iovs(memory: GuestMemory, pointer: int, count: int) -> list[tuple[int, int]] | None:
    pointer, count = u32(pointer), u32(count)
    if count > MAX_IOVS:
        return None
    table = memory.read(pointer, count * 8)
    return [
        (
            int.from_bytes(table[i * 8 : i * 8 + 4], "little"),
            int.from_bytes(table[i * 8 + 4 : i * 8 + 8], "little"),
        )
        for i in range(count)
    ]
