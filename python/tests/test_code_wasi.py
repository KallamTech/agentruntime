import pytest

from agentruntime.code.wasi import (
    BADF,
    INVAL,
    ISDIR,
    MAX_IOVS,
    MAX_OPEN,
    MAX_PATH_BYTES,
    MAX_RANDOM_BYTES,
    MAX_SUBSCRIPTIONS,
    MFILE,
    NAMETOOLONG,
    NOENT,
    NOSYS,
    NOTCAPABLE,
    NOTDIR,
    NOTSUP,
    RIGHTS_ALL,
    RIGHTS_READ_ONLY,
    ROFS,
    SPIPE,
    SUCCESS,
    DeadlinePassed,
    ProcExit,
    Wasi,
    inode,
    tree,
)

SIZE = 4096


class Memory:
    def __init__(self):
        self.data = bytearray(SIZE)

    def read(self, pointer, length):
        if pointer + length > SIZE:
            raise IndexError("read outside")
        return bytes(self.data[pointer : pointer + length])

    def write(self, pointer, data):
        if pointer + len(data) > SIZE:
            raise IndexError("write outside")
        self.data[pointer : pointer + len(data)] = data

    def u32(self, pointer):
        return int.from_bytes(self.data[pointer : pointer + 4], "little")

    def u64(self, pointer):
        return int.from_bytes(self.data[pointer : pointer + 8], "little")

    def iovs(self, at, *chunks):
        """Writes an iov table at ``at`` for ``chunks`` of (pointer, length)."""
        for index, (pointer, length) in enumerate(chunks):
            self.write(at + index * 8, pointer.to_bytes(4, "little") + length.to_bytes(4, "little"))


class Clock:
    def __init__(self):
        self.now = 100.0
        self.slept: list = []

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.slept.append(seconds)
        self.now += seconds


FILES = {
    "input/a.txt": b"hello world",
    "input/b.bin": bytes(range(8)),
    "lib/python/os.py": b"import sys\n",
    "lib/python/empty/": b"",
}


def make(
    args=(b"prog",),
    stdin=b"",
    output_bytes=64,
    seconds=10.0,
    clock=None,
    files=None,
    environment=None,
):
    clock = clock or Clock()
    wasi = Wasi(
        list(args),
        stdin,
        output_bytes,
        clock.now + seconds,
        root=tree(FILES if files is None else files),
        environment=environment,
        monotonic=clock.monotonic,
        realtime_ns=lambda: 1_700_000_000_123_456_789,
        sleep=clock.sleep,
        random=lambda n: bytes(range(n)),
    )
    return wasi, Memory(), clock


def call(wasi, memory, name, *args):
    return wasi.call(name, memory, args)


class TestArgsAndEnvironment:
    def test_args(self):
        wasi, memory, _ = make(args=(b"python", b"-c"))

        assert call(wasi, memory, "args_sizes_get", 0, 4) == SUCCESS
        assert (memory.u32(0), memory.u32(4)) == (2, 10)
        assert call(wasi, memory, "args_get", 16, 64) == SUCCESS
        assert (memory.u32(16), memory.u32(20)) == (64, 71)
        assert memory.read(64, 10) == b"python\0-c\0"

    def test_environment_is_empty_unless_the_sandbox_sets_it(self):
        wasi, memory, _ = make()
        memory.write(0, b"\xff" * 8)

        assert call(wasi, memory, "environ_sizes_get", 0, 4) == SUCCESS
        assert (memory.u32(0), memory.u32(4)) == (0, 0)
        assert call(wasi, memory, "environ_get", 0, 0) == SUCCESS

        wasi, memory, _ = make(environment=[b"NO_COLOR=1"])
        assert call(wasi, memory, "environ_sizes_get", 0, 4) == SUCCESS
        assert (memory.u32(0), memory.u32(4)) == (1, 11)
        assert call(wasi, memory, "environ_get", 16, 64) == SUCCESS
        assert (memory.u32(16), memory.read(64, 11)) == (64, b"NO_COLOR=1\0")


class TestClock:
    def test_realtime_is_whole_milliseconds(self):
        wasi, memory, _ = make()

        assert call(wasi, memory, "clock_time_get", 0, 1, 8) == SUCCESS
        assert memory.u64(8) == 1_700_000_000_123_000_000

    def test_other_clocks_are_monotonic_from_the_run_s_start(self):
        wasi, memory, clock = make()
        clock.now += 5.0004

        for clock_id in (1, 2, 3):
            assert call(wasi, memory, "clock_time_get", clock_id, 0, 8) == SUCCESS
            assert memory.u64(8) == 5_000_000_000

    def test_resolution(self):
        wasi, memory, _ = make()

        assert call(wasi, memory, "clock_res_get", 0, 8) == SUCCESS
        assert memory.u64(8) == 1_000_000


class TestOutput:
    def test_stdout_and_stderr_are_captured(self):
        wasi, memory, _ = make()
        memory.write(100, b"hello world")
        memory.iovs(0, (100, 5), (105, 6))

        assert call(wasi, memory, "fd_write", 1, 0, 2, 32) == SUCCESS
        assert memory.u32(32) == 11
        assert call(wasi, memory, "fd_write", 2, 0, 1, 32) == SUCCESS
        assert (bytes(wasi.stdout), bytes(wasi.stderr)) == (b"hello world", b"hello")
        assert not wasi.truncated

    def test_output_past_the_limit_is_dropped_but_counts_as_written(self):
        wasi, memory, _ = make(output_bytes=8)
        memory.write(100, b"0123456789")
        memory.iovs(0, (100, 10))

        assert call(wasi, memory, "fd_write", 1, 0, 1, 32) == SUCCESS
        assert memory.u32(32) == 10
        assert bytes(wasi.stdout) == b"01234567"
        assert wasi.truncated
        assert call(wasi, memory, "fd_write", 1, 0, 1, 32) == SUCCESS
        assert bytes(wasi.stdout) == b"01234567"

    def test_each_stream_has_its_own_limit(self):
        wasi, memory, _ = make(output_bytes=4)
        memory.write(100, b"abcd")
        memory.iovs(0, (100, 4))

        call(wasi, memory, "fd_write", 1, 0, 1, 32)
        call(wasi, memory, "fd_write", 2, 0, 1, 32)

        assert (bytes(wasi.stdout), bytes(wasi.stderr), wasi.truncated) == (b"abcd", b"abcd", False)

    @pytest.mark.parametrize("fd", [0, 3, 4, 1000, -1])
    def test_no_other_descriptor_can_be_written(self, fd):
        wasi, memory, _ = make()
        memory.iovs(0, (100, 4))

        assert call(wasi, memory, "fd_write", fd, 0, 1, 32) == BADF
        assert not wasi.stdout and not wasi.stderr

    def test_too_many_iovs(self):
        wasi, memory, _ = make()

        assert call(wasi, memory, "fd_write", 1, 0, MAX_IOVS + 1, 32) == INVAL
        assert call(wasi, memory, "fd_read", 0, 0, MAX_IOVS + 1, 32) == INVAL

    def test_an_iov_outside_memory_raises(self):
        wasi, memory, _ = make()
        memory.iovs(0, (SIZE - 2, 8))

        with pytest.raises(IndexError):
            call(wasi, memory, "fd_write", 1, 0, 1, 32)

    def test_a_negative_pointer_is_an_unsigned_one(self):
        wasi, memory, _ = make()

        with pytest.raises(IndexError):
            call(wasi, memory, "fd_write", 1, -8, 1, 32)

    def test_a_table_outside_memory_raises(self):
        wasi, memory, _ = make()

        with pytest.raises(IndexError):
            call(wasi, memory, "fd_write", 1, SIZE - 4, 1, 32)


class TestStdin:
    def test_stdin_is_read_once_then_ends(self):
        wasi, memory, _ = make(stdin=b"print(1)")
        memory.iovs(0, (100, 5), (200, 5))

        assert call(wasi, memory, "fd_read", 0, 0, 2, 32) == SUCCESS
        assert memory.u32(32) == 8
        assert (memory.read(100, 5), memory.read(200, 3)) == (b"print", b"(1)")
        assert call(wasi, memory, "fd_read", 0, 0, 2, 32) == SUCCESS
        assert memory.u32(32) == 0

    @pytest.mark.parametrize(("fd", "error"), [(1, BADF), (2, BADF), (3, ISDIR), (77, BADF)])
    def test_no_other_descriptor_gives_stdin(self, fd, error):
        wasi, memory, _ = make(stdin=b"secret")
        memory.iovs(0, (100, 6))

        assert call(wasi, memory, "fd_read", fd, 0, 1, 32) == error
        assert memory.read(100, 6) == bytes(6)


class TestDescriptors:
    def test_stdio_stats(self):
        wasi, memory, _ = make()

        assert call(wasi, memory, "fd_fdstat_get", 0, 0) == SUCCESS
        assert (memory.data[0], memory.u64(8), memory.u64(16)) == (0, 2, 0)
        assert call(wasi, memory, "fd_fdstat_get", 1, 0) == SUCCESS
        assert (memory.data[0], memory.u64(8), memory.u64(16)) == (2, 64, 0)
        assert call(wasi, memory, "fd_filestat_get", 2, 100) == SUCCESS
        assert memory.read(100, 64) == bytes(16) + b"\x02" + bytes(47)
        assert call(wasi, memory, "fd_filestat_get", 0, 100) == SUCCESS
        assert memory.read(100, 64) == bytes(64)

    def test_stdio_can_be_closed_and_flagged_but_not_sought(self):
        wasi, memory, _ = make()

        for fd in (0, 1, 2):
            assert call(wasi, memory, "fd_close", fd) == SUCCESS
            assert call(wasi, memory, "fd_fdstat_set_flags", fd, 1) == SUCCESS
            assert call(wasi, memory, "fd_seek", fd, 0, 0, 8) == SPIPE
            assert call(wasi, memory, "fd_tell", fd, 8) == SPIPE

    @pytest.mark.parametrize(
        ("name", "args"),
        [
            ("fd_fdstat_get", (9, 0)),
            ("fd_fdstat_set_flags", (9, 0)),
            ("fd_filestat_get", (9, 0)),
            ("fd_close", (9,)),
            ("fd_seek", (9, 0, 0, 0)),
            ("fd_tell", (9, 0)),
            ("fd_read", (9, 0, 1, 0)),
            ("fd_pread", (9, 0, 1, 0, 0)),
            ("fd_advise", (9, 0, 0, 0)),
            ("fd_sync", (9,)),
            ("fd_datasync", (9,)),
            ("fd_prestat_get", (9, 0)),
            ("fd_prestat_get", (4, 0)),
            ("fd_prestat_dir_name", (9, 0, 8)),
            ("fd_readdir", (9, 0, 0, 0, 0)),
            ("fd_pwrite", (9, 0, 0, 0, 0)),
            ("fd_allocate", (9, 0, 8)),
            ("fd_renumber", (3, 5)),
            ("path_open", (9, 0, 0, 5, 0, 0, 0, 0, 0)),
            ("path_filestat_get", (9, 0, 0, 5, 0)),
            ("path_readlink", (9, 0, 5, 0, 0, 0)),
            ("path_create_directory", (9, 0, 5)),
            ("path_unlink_file", (9, 0, 5)),
            ("path_rename", (9, 0, 5, 3, 0, 5)),
            ("path_symlink", (0, 5, 9, 0, 5)),
            ("sock_accept", (3, 0, 0)),
            ("sock_recv", (3, 0, 0, 0, 0, 0)),
            ("sock_send", (3, 0, 0, 0, 0)),
            ("sock_shutdown", (3, 0)),
        ],
    )
    def test_a_descriptor_that_is_not_open_is_bad(self, name, args):
        wasi, memory, _ = make()
        before = bytes(memory.data)

        assert call(wasi, memory, name, *args) == BADF
        assert bytes(memory.data) == before

    @pytest.mark.parametrize("name", ["proc_raise", "thread-spawn", "clock_ns", "wait", "call"])
    def test_anything_else_is_not_implemented(self, name):
        wasi, memory, _ = make()

        assert call(wasi, memory, name, 1) == NOSYS


def path(memory, text: bytes, at=1024) -> tuple[int, int]:
    memory.write(at, text)
    return at, len(text)


def opened(wasi, memory, name: bytes, *, fd=3, oflags=0, rights=2, fdflags=0) -> int:
    """Opens ``name``; the new descriptor, or minus the error."""
    error = call(
        wasi, memory, "path_open", fd, 0, *path(memory, name), oflags, rights, 0, fdflags, 900
    )
    return memory.u32(900) if error == SUCCESS else -error


def read(wasi, memory, fd, length=64) -> bytes:
    memory.iovs(0, (2000, length))
    assert call(wasi, memory, "fd_read", fd, 0, 1, 32) == SUCCESS
    return memory.read(2000, memory.u32(32))


def listing(wasi, memory, fd, size=1024, cookie=0) -> list[tuple[int, int, bytes, int]]:
    """A directory's entries as (next, inode, name, type), cut ones left out."""
    assert call(wasi, memory, "fd_readdir", fd, 2000, size, cookie, 32) == SUCCESS
    data = memory.read(2000, memory.u32(32))
    entries = []
    while len(data) >= 24:
        length = int.from_bytes(data[16:20], "little")
        if len(data) < 24 + length:
            break
        entries.append(
            (
                int.from_bytes(data[0:8], "little"),
                int.from_bytes(data[8:16], "little"),
                data[24 : 24 + length],
                data[20],
            )
        )
        data = data[24 + length :]
    return entries


class TestTree:
    def test_tree_sorts_names_and_keeps_empty_folders(self):
        root = tree({"b/z": b"1", "b/a/": b"", "a": b"2"})

        assert root == {b"a": b"2", b"b": {b"a": {}, b"z": b"1"}}
        assert list(root) == [b"a", b"b"] and list(root[b"b"]) == [b"a", b"z"]

    @pytest.mark.parametrize(
        "files",
        [
            {"lib/a": b"1", "lib/a/b": b"2"},
            {"lib/a/b": b"2", "lib/a": b"1"},
            {"lib/a": b"1", "lib/a/": b""},
            {"lib/a/": b"", "lib/a": b"1"},
        ],
    )
    def test_a_file_and_a_folder_cannot_share_a_name(self, files):
        with pytest.raises(ValueError, match="a file and a folder have the same name"):
            tree(files)

    def test_inode_is_the_fnv_hash_of_the_path(self):
        assert inode(b"") == 0xCBF29CE484222325
        assert inode(b"a") == 0xAF63DC4C8601EC8C
        assert inode(b"/input/a.txt") != inode(b"/input/b.bin")

    def test_the_root_is_preopened_as_slash(self):
        wasi, memory, _ = make()

        assert call(wasi, memory, "fd_prestat_get", 3, 0) == SUCCESS
        assert (memory.u32(0), memory.u32(4)) == (0, 1)
        assert call(wasi, memory, "fd_prestat_dir_name", 3, 100, 1) == SUCCESS
        assert memory.read(100, 2) == b"/\0"
        assert call(wasi, memory, "fd_prestat_dir_name", 3, 100, 0) == NAMETOOLONG

    def test_a_file_is_opened_read_and_closed(self):
        wasi, memory, _ = make()

        fd = opened(wasi, memory, b"input/a.txt")

        assert fd == 4
        assert read(wasi, memory, fd, 5) == b"hello"
        assert read(wasi, memory, fd) == b" world"
        assert read(wasi, memory, fd) == b""
        assert call(wasi, memory, "fd_close", fd) == SUCCESS
        assert call(wasi, memory, "fd_close", fd) == BADF
        assert opened(wasi, memory, b"input/a.txt") == 4

    def test_descriptors_are_the_lowest_free_from_4(self):
        wasi, memory, _ = make()

        first, second, third = (opened(wasi, memory, b"input/a.txt") for _ in range(3))
        call(wasi, memory, "fd_close", second)

        assert (first, second, third) == (4, 5, 6)
        assert opened(wasi, memory, b"input") == 5

    @pytest.mark.parametrize(
        "name",
        [
            b"input/a.txt",
            b"./input/./a.txt",
            b"input//a.txt",
            b"lib/../input/a.txt",
            b"input/../input/a.txt",
        ],
    )
    def test_paths_are_walked_from_the_open_directory(self, name):
        wasi, memory, _ = make()

        assert read(wasi, memory, opened(wasi, memory, name)) == b"hello world"

    def test_a_path_is_relative_to_the_directory_it_is_opened_from(self):
        wasi, memory, _ = make()
        folder = opened(wasi, memory, b"lib/python", oflags=2)

        assert read(wasi, memory, opened(wasi, memory, b"os.py", fd=folder)) == b"import sys\n"
        assert read(wasi, memory, opened(wasi, memory, b"../../input/a.txt", fd=folder)) == (
            b"hello world"
        )
        assert opened(wasi, memory, b"../../..", fd=folder) == -NOTCAPABLE
        assert opened(wasi, memory, b".", fd=folder) > 4

    @pytest.mark.parametrize(
        ("name", "error"),
        [
            (b"", NOENT),
            (b"input/missing.txt", NOENT),
            (b"missing/a.txt", NOENT),
            (b"input/a.txt/x", NOTDIR),
            (b"input/a.txt/", NOTDIR),
            (b"input/a.txt/..", NOTDIR),
            (b"input/a.txt/.", NOTDIR),
            (b"input/a.txt/../a.txt", NOTDIR),
            (b"..", NOTCAPABLE),
            (b"input/../..", NOTCAPABLE),
            (b"input/../../etc/passwd", NOTCAPABLE),
            (b"/input/a.txt", NOTCAPABLE),
            (b"/etc/passwd", NOTCAPABLE),
            (b"input/a\0.txt", INVAL),
        ],
    )
    def test_paths_that_name_nothing(self, name, error):
        wasi, memory, _ = make()

        assert opened(wasi, memory, name) == -error
        assert call(wasi, memory, "path_filestat_get", 3, 0, *path(memory, name), 800) == error
        assert list(wasi.open) == [3]

    def test_a_path_too_long_is_refused_before_it_is_read(self):
        wasi, memory, _ = make()

        error = call(wasi, memory, "path_open", 3, 0, 0, MAX_PATH_BYTES + 1, 0, 2, 0, 0, 900)

        assert error == NAMETOOLONG

    def test_a_path_outside_memory_raises(self):
        wasi, memory, _ = make()

        with pytest.raises(IndexError):
            call(wasi, memory, "path_open", 3, 0, SIZE - 2, 8, 0, 2, 0, 0, 900)

    def test_a_file_is_not_a_directory_to_open_from(self):
        wasi, memory, _ = make()
        fd = opened(wasi, memory, b"input/a.txt")

        assert opened(wasi, memory, b"x", fd=fd) == -NOTDIR
        assert call(wasi, memory, "path_filestat_get", fd, 0, *path(memory, b"x"), 800) == NOTDIR
        assert call(wasi, memory, "fd_readdir", fd, 2000, 64, 0, 32) == NOTDIR
        assert call(wasi, memory, "path_readlink", fd, *path(memory, b"x"), 0, 0, 0) == NOTDIR

    @pytest.mark.parametrize(
        "options",
        [
            {"oflags": 1},
            {"oflags": 4},
            {"oflags": 8},
            {"oflags": 1 | 8},
            {"rights": 2 | 64},
            {"rights": 1 << 8},
            {"rights": 1 << 22},
            {"fdflags": 1},
        ],
    )
    @pytest.mark.parametrize("name", [b"input/a.txt", b"input/new.txt", b"lib/python"])
    def test_nothing_can_be_opened_to_change_it(self, name, options):
        wasi, memory, _ = make()

        assert opened(wasi, memory, name, **options) == -ROFS
        assert list(wasi.open) == [3]

    def test_the_directory_flag_needs_a_directory(self):
        wasi, memory, _ = make()

        assert opened(wasi, memory, b"input/a.txt", oflags=2) == -NOTDIR
        assert opened(wasi, memory, b"input", oflags=2) == 4

    def test_open_files_are_limited(self):
        wasi, memory, _ = make()

        for _ in range(MAX_OPEN - 1):
            assert opened(wasi, memory, b"input/a.txt") > 3

        assert opened(wasi, memory, b"input/a.txt") == -MFILE

    @pytest.mark.parametrize(
        ("name", "args"),
        [
            ("fd_allocate", (3, 0, 8)),
            ("fd_filestat_set_size", (3, 0)),
            ("fd_filestat_set_times", (3, 0, 0, 0)),
            ("fd_pwrite", (3, 0, 0, 0, 0)),
            ("path_create_directory", (3, 0, 5)),
            ("path_filestat_set_times", (3, 0, 0, 5, 0, 0, 0)),
            ("path_link", (3, 0, 0, 5, 3, 0, 5)),
            ("path_remove_directory", (3, 0, 5)),
            ("path_rename", (3, 0, 5, 3, 0, 5)),
            ("path_symlink", (0, 5, 3, 0, 5)),
            ("path_unlink_file", (3, 0, 5)),
        ],
    )
    def test_every_changing_call_answers_read_only(self, name, args):
        wasi, memory, _ = make()
        before = bytes(memory.data)

        assert call(wasi, memory, name, *args) == ROFS
        assert bytes(memory.data) == before
        assert call(wasi, memory, name) == BADF

    def test_writing_to_an_open_file_is_a_bad_descriptor(self):
        wasi, memory, _ = make()
        fd = opened(wasi, memory, b"input/a.txt")
        memory.iovs(0, (100, 4))

        assert call(wasi, memory, "fd_write", fd, 0, 1, 32) == BADF
        assert call(wasi, memory, "fd_fdstat_set_flags", fd, 1) == ROFS
        assert call(wasi, memory, "fd_fdstat_set_flags", fd, 4) == SUCCESS
        assert read(wasi, memory, fd) == b"hello world"

    def test_seek_tell_and_pread(self):
        wasi, memory, _ = make()
        fd = opened(wasi, memory, b"input/a.txt")

        assert call(wasi, memory, "fd_seek", fd, 6, 0, 8) == SUCCESS
        assert memory.u64(8) == 6
        assert call(wasi, memory, "fd_seek", fd, -2, 1, 8) == SUCCESS
        assert memory.u64(8) == 4
        assert read(wasi, memory, fd, 3) == b"o w"
        assert call(wasi, memory, "fd_tell", fd, 8) == SUCCESS
        assert memory.u64(8) == 7
        assert call(wasi, memory, "fd_seek", fd, -5, 2, 8) == SUCCESS
        assert read(wasi, memory, fd) == b"world"
        assert call(wasi, memory, "fd_seek", fd, (1 << 64) - 3, 2, 8) == SUCCESS
        assert memory.u64(8) == 8
        assert call(wasi, memory, "fd_seek", fd, 100, 0, 8) == SUCCESS
        assert read(wasi, memory, fd) == b""
        memory.iovs(0, (2000, 5))
        assert call(wasi, memory, "fd_pread", fd, 0, 1, 6, 32) == SUCCESS
        assert memory.read(2000, 5) == b"world"
        assert call(wasi, memory, "fd_tell", fd, 8) == SUCCESS
        assert memory.u64(8) == 100

    @pytest.mark.parametrize(("offset", "whence"), [(-1, 0), (-12, 2), (0, 3), (1 << 62, 2)])
    def test_bad_seeks(self, offset, whence):
        wasi, memory, _ = make()
        fd = opened(wasi, memory, b"input/a.txt")
        call(wasi, memory, "fd_seek", fd, 1 << 62, 0, 8)

        assert call(wasi, memory, "fd_seek", fd, offset, whence, 8) == (
            INVAL if (offset, whence) != (1 << 62, 2) else SUCCESS
        )

    def test_a_seek_past_what_a_file_can_hold_is_invalid(self):
        wasi, memory, _ = make()
        fd = opened(wasi, memory, b"input/a.txt")
        call(wasi, memory, "fd_seek", fd, (1 << 63) - 1, 0, 8)

        assert call(wasi, memory, "fd_seek", fd, 5, 1, 8) == INVAL

    def test_a_directory_is_not_read_or_sought(self):
        wasi, memory, _ = make()
        memory.iovs(0, (2000, 8))

        assert call(wasi, memory, "fd_read", 3, 0, 1, 32) == ISDIR
        assert call(wasi, memory, "fd_pread", 3, 0, 1, 0, 32) == ISDIR
        assert call(wasi, memory, "fd_seek", 3, 0, 0, 8) == ISDIR
        assert call(wasi, memory, "fd_tell", 3, 8) == SUCCESS

    def test_too_many_vectors_to_read_into(self):
        wasi, memory, _ = make()
        fd = opened(wasi, memory, b"input/a.txt")

        assert call(wasi, memory, "fd_read", fd, 0, MAX_IOVS + 1, 32) == INVAL
        assert call(wasi, memory, "fd_pread", fd, 0, MAX_IOVS + 1, 0, 32) == INVAL

    def test_stats(self):
        wasi, memory, _ = make()
        fd = opened(wasi, memory, b"input/a.txt")

        def stat(at):
            data = memory.read(at, 64)
            return (
                int.from_bytes(data[8:16], "little"),
                data[16],
                int.from_bytes(data[24:32], "little"),
                int.from_bytes(data[32:40], "little"),
                data[:8] + data[17:24] + data[40:],
            )

        assert call(wasi, memory, "fd_filestat_get", fd, 100) == SUCCESS
        assert stat(100) == (inode(b"/input/a.txt"), 4, 1, 11, bytes(39))
        assert call(
            wasi, memory, "path_filestat_get", 3, 0, *path(memory, b"input/a.txt"), 200
        ) == (SUCCESS)
        assert memory.read(200, 64) == memory.read(100, 64)
        assert call(wasi, memory, "path_filestat_get", 3, 0, *path(memory, b"lib"), 200) == SUCCESS
        assert stat(200) == (inode(b"/lib"), 3, 1, 0, bytes(39))
        assert call(wasi, memory, "fd_filestat_get", 3, 200) == SUCCESS
        assert stat(200)[:2] == (inode(b"/"), 3)

    def test_descriptor_stats_say_what_each_may_do(self):
        wasi, memory, _ = make()
        fd = opened(wasi, memory, b"input/a.txt")

        assert call(wasi, memory, "fd_fdstat_get", fd, 0) == SUCCESS
        assert (memory.data[0], memory.u64(8), memory.u64(16)) == (4, RIGHTS_READ_ONLY, 0)
        assert call(wasi, memory, "fd_fdstat_get", 3, 0) == SUCCESS
        assert (memory.data[0], memory.u64(8), memory.u64(16)) == (3, RIGHTS_ALL, RIGHTS_ALL)
        assert not RIGHTS_READ_ONLY & (1 << 6)

    def test_advise_and_sync_do_nothing(self):
        wasi, memory, _ = make()
        fd = opened(wasi, memory, b"input/a.txt")

        assert call(wasi, memory, "fd_advise", fd, 0, 0, 0) == SUCCESS
        assert call(wasi, memory, "fd_sync", fd) == SUCCESS
        assert call(wasi, memory, "fd_datasync", fd) == SUCCESS

    def test_nothing_is_a_link(self):
        wasi, memory, _ = make()

        assert (
            call(wasi, memory, "path_readlink", 3, *path(memory, b"input/a.txt"), 0, 0, 0) == INVAL
        )
        assert call(wasi, memory, "path_readlink", 3, *path(memory, b"nope"), 0, 0, 0) == NOENT

    def test_a_directory_lists_itself_its_parent_and_its_names_in_order(self):
        wasi, memory, _ = make()
        folder = opened(wasi, memory, b"lib/python", oflags=2)

        assert listing(wasi, memory, 3) == [
            (1, inode(b"/"), b".", 3),
            (2, inode(b"/"), b"..", 3),
            (3, inode(b"/input"), b"input", 3),
            (4, inode(b"/lib"), b"lib", 3),
        ]
        assert listing(wasi, memory, folder) == [
            (1, inode(b"/lib/python"), b".", 3),
            (2, inode(b"/lib"), b"..", 3),
            (3, inode(b"/lib/python/empty"), b"empty", 3),
            (4, inode(b"/lib/python/os.py"), b"os.py", 4),
        ]

    def test_a_listing_goes_on_from_a_cookie_and_is_cut_at_the_buffer(self):
        wasi, memory, _ = make()

        assert [entry[2] for entry in listing(wasi, memory, 3, cookie=2)] == [b"input", b"lib"]
        assert listing(wasi, memory, 3, cookie=4) == []
        assert listing(wasi, memory, 3, cookie=99) == []
        assert listing(wasi, memory, 3, cookie=(1 << 64) - 1) == []
        assert [entry[2] for entry in listing(wasi, memory, 3, size=60)] == [b".", b".."]
        assert memory.u32(32) == 60
        assert listing(wasi, memory, 3, size=0) == []

    def test_the_root_can_be_closed_and_what_was_opened_from_it_stays(self):
        wasi, memory, _ = make()
        folder = opened(wasi, memory, b"input", oflags=2)

        assert call(wasi, memory, "fd_close", 3) == SUCCESS
        assert call(wasi, memory, "fd_prestat_get", 3, 0) == BADF
        assert call(wasi, memory, "fd_prestat_dir_name", 3, 0, 8) == BADF
        assert opened(wasi, memory, b"input/a.txt") == -BADF
        assert read(wasi, memory, opened(wasi, memory, b"a.txt", fd=folder)) == b"hello world"
        assert read(wasi, memory, opened(wasi, memory, b"../lib/python/os.py", fd=folder)) == (
            b"import sys\n"
        )

    def test_without_files_the_root_is_empty(self):
        wasi = Wasi([b"prog"], b"", 8, time_limit())
        memory = Memory()

        assert [entry[2] for entry in listing(wasi, memory, 3)] == [b".", b".."]


def time_limit() -> float:
    import time

    return time.monotonic() + 10


class TestRandomYieldExit:
    def test_random(self):
        wasi, memory, _ = make()

        assert call(wasi, memory, "random_get", 10, 4) == SUCCESS
        assert memory.read(10, 4) == bytes([0, 1, 2, 3])

    def test_random_is_capped_per_call(self):
        wasi, memory, _ = make()

        assert call(wasi, memory, "random_get", 0, MAX_RANDOM_BYTES + 1) == INVAL
        assert call(wasi, memory, "random_get", 0, -1) == INVAL

    def test_yield(self):
        wasi, memory, _ = make()

        assert call(wasi, memory, "sched_yield") == SUCCESS

    def test_exit_raises_with_the_code(self):
        wasi, memory, _ = make()

        with pytest.raises(ProcExit) as raised:
            call(wasi, memory, "proc_exit", 7)

        assert raised.value.code == 7


def subscription(userdata, *, kind=0, clock=1, timeout=0, absolute=False):
    return (
        userdata.to_bytes(8, "little")
        + bytes([kind])
        + bytes(7)
        + clock.to_bytes(4, "little")
        + bytes(4)
        + timeout.to_bytes(8, "little")
        + bytes(8)
        + (1 if absolute else 0).to_bytes(2, "little")
        + bytes(6)
    )


class TestPoll:
    def test_sleeps_for_the_shortest_clock_and_reports_it(self):
        wasi, memory, clock = make()
        memory.write(
            0, subscription(7, timeout=2_000_000_000) + subscription(9, timeout=500_000_000)
        )

        assert call(wasi, memory, "poll_oneoff", 0, 200, 2, 300) == SUCCESS
        assert clock.slept == [0.5]
        assert memory.u32(300) == 1
        assert memory.read(200, 32) == (9).to_bytes(8, "little") + bytes(24)

    def test_absolute_timeouts_count_from_now(self):
        wasi, memory, clock = make()
        clock.now += 5.0
        memory.write(0, subscription(1, timeout=5_250_000_000, absolute=True))

        assert call(wasi, memory, "poll_oneoff", 0, 200, 1, 300) == SUCCESS
        assert clock.slept == [0.25]

    def test_an_absolute_time_already_past_returns_at_once(self):
        wasi, memory, clock = make()
        clock.now += 1.0
        memory.write(0, subscription(1, timeout=5, absolute=True))

        assert call(wasi, memory, "poll_oneoff", 0, 200, 1, 300) == SUCCESS
        assert clock.slept == [0.0]

    def test_descriptor_subscriptions_are_refused_without_sleeping(self):
        wasi, memory, clock = make()
        memory.write(0, subscription(3, kind=1) + subscription(4, timeout=10**9))

        assert call(wasi, memory, "poll_oneoff", 0, 200, 2, 300) == SUCCESS
        assert clock.slept == []
        assert memory.u32(300) == 1
        event = memory.read(200, 32)
        assert event[:8] == (3).to_bytes(8, "little")
        assert (int.from_bytes(event[8:10], "little"), event[10]) == (NOTSUP, 1)

    @pytest.mark.parametrize("count", [0, MAX_SUBSCRIPTIONS + 1])
    def test_bad_counts(self, count):
        wasi, memory, _ = make()

        assert call(wasi, memory, "poll_oneoff", 0, 200, count, 300) == INVAL

    def test_a_sleep_past_the_deadline_ends_the_run_at_the_deadline(self):
        wasi, memory, clock = make(seconds=1.0)
        memory.write(0, subscription(1, timeout=3600 * 10**9))

        with pytest.raises(DeadlinePassed):
            call(wasi, memory, "poll_oneoff", 0, 200, 1, 300)

        assert clock.slept == [1.0]


def test_any_call_after_the_deadline_ends_the_run():
    wasi, memory, clock = make(seconds=1.0)
    clock.now += 1.0

    with pytest.raises(DeadlinePassed):
        call(wasi, memory, "sched_yield")
