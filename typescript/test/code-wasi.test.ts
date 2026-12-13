import { describe, expect, it } from "vitest";

import {
  BADF,
  DeadlinePassed,
  type GuestMemory,
  inode,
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
  ProcExit,
  RIGHTS_ALL,
  RIGHTS_READ_ONLY,
  ROFS,
  SPIPE,
  SUCCESS,
  tree,
  Wasi,
} from "../src/code/wasi.js";

const SIZE = 4096;
const text = (value: string): Uint8Array => new TextEncoder().encode(value);

class Memory implements GuestMemory {
  data = new Uint8Array(SIZE);
  view = new DataView(this.data.buffer);

  read(pointer: number, length: number): Uint8Array {
    if (pointer + length > SIZE) throw new RangeError("read outside");
    return this.data.slice(pointer, pointer + length);
  }

  write(pointer: number, data: Uint8Array): void {
    if (pointer + data.length > SIZE) throw new RangeError("write outside");
    this.data.set(data, pointer);
  }

  u32(pointer: number): number {
    return this.view.getUint32(pointer, true);
  }

  u64(pointer: number): bigint {
    return this.view.getBigUint64(pointer, true);
  }

  /** Writes an iov table at `at` for `chunks` of [pointer, length]. */
  iovs(at: number, ...chunks: [number, number][]): void {
    chunks.forEach(([pointer, length], index) => {
      this.view.setUint32(at + index * 8, pointer, true);
      this.view.setUint32(at + index * 8 + 4, length, true);
    });
  }
}

class Clock {
  now = 100;
  slept: number[] = [];
  monotonic = (): number => this.now;
  sleep = (seconds: number): void => {
    this.slept.push(seconds);
    this.now += seconds;
  };
}

interface Setup {
  args?: string[];
  stdin?: string;
  outputBytes?: number;
  seconds?: number;
  files?: Record<string, Uint8Array>;
  environment?: string[];
}

const FILES: Record<string, Uint8Array> = {
  "input/a.txt": text("hello world"),
  "input/b.bin": Uint8Array.from([0, 1, 2, 3, 4, 5, 6, 7]),
  "lib/python/os.py": text("import sys\n"),
  "lib/python/empty/": new Uint8Array(),
};

function make(setup: Setup = {}) {
  const clock = new Clock();
  const memory = new Memory();
  const outputBytes = setup.outputBytes ?? 64;
  const streams = {
    stdout: new Uint8Array(outputBytes),
    stderr: new Uint8Array(outputBytes),
    meta: new Int32Array(3),
  };
  const wasi = new Wasi({
    args: (setup.args ?? ["prog"]).map(text),
    environment: (setup.environment ?? []).map(text),
    stdin: text(setup.stdin ?? ""),
    root: tree(setup.files ?? FILES),
    streams,
    deadline: clock.now + (setup.seconds ?? 10),
    monotonic: clock.monotonic,
    realtimeMs: () => 1_700_000_000_123.456,
    sleep: clock.sleep,
    random: (length) => Uint8Array.from({ length }, (_, index) => index),
  });
  const call = (name: string, ...args: unknown[]): number => wasi.call(name, memory, args);
  const out = (stream: 1 | 2): string =>
    new TextDecoder().decode(
      (stream === 1 ? streams.stdout : streams.stderr).subarray(0, streams.meta[stream - 1] as number),
    );
  return { wasi, memory, clock, call, out, truncated: () => streams.meta[2] === 1 };
}

describe("args and environment", () => {
  it("gives the arguments", () => {
    const { memory, call } = make({ args: ["python", "-c"] });

    expect(call("args_sizes_get", 0, 4)).toBe(SUCCESS);
    expect([memory.u32(0), memory.u32(4)]).toEqual([2, 10]);
    expect(call("args_get", 16, 64)).toBe(SUCCESS);
    expect([memory.u32(16), memory.u32(20)]).toEqual([64, 71]);
    expect(memory.read(64, 10)).toEqual(text("python\0-c\0"));
  });

  it("has an empty environment unless the sandbox sets it", () => {
    const { memory, call } = make();
    memory.write(0, new Uint8Array(8).fill(255));

    expect(call("environ_sizes_get", 0, 4)).toBe(SUCCESS);
    expect([memory.u32(0), memory.u32(4)]).toEqual([0, 0]);
    expect(call("environ_get", 0, 0)).toBe(SUCCESS);

    const set = make({ environment: ["NO_COLOR=1"] });
    expect(set.call("environ_sizes_get", 0, 4)).toBe(SUCCESS);
    expect([set.memory.u32(0), set.memory.u32(4)]).toEqual([1, 11]);
    expect(set.call("environ_get", 16, 64)).toBe(SUCCESS);
    expect([set.memory.u32(16), set.memory.read(64, 11)]).toEqual([64, text("NO_COLOR=1\0")]);
  });
});

describe("clock", () => {
  it("gives real time in whole milliseconds", () => {
    const { memory, call } = make();

    expect(call("clock_time_get", 0, 1n, 8)).toBe(SUCCESS);
    expect(memory.u64(8)).toBe(1_700_000_000_123_000_000n);
  });

  it("treats every other clock as monotonic, from the run's start", () => {
    const { memory, call, clock } = make();
    clock.now += 5.0004;

    for (const id of [1, 2, 3]) {
      expect(call("clock_time_get", id, 0n, 8)).toBe(SUCCESS);
      expect(memory.u64(8)).toBe(5_000_000_000n);
    }
  });

  it("reports its resolution", () => {
    const { memory, call } = make();

    expect(call("clock_res_get", 0, 8)).toBe(SUCCESS);
    expect(memory.u64(8)).toBe(1_000_000n);
  });
});

describe("output", () => {
  it("captures stdout and stderr", () => {
    const { memory, call, out, truncated } = make();
    memory.write(100, text("hello world"));
    memory.iovs(0, [100, 5], [105, 6]);

    expect(call("fd_write", 1, 0, 2, 32)).toBe(SUCCESS);
    expect(memory.u32(32)).toBe(11);
    expect(call("fd_write", 2, 0, 1, 32)).toBe(SUCCESS);
    expect([out(1), out(2), truncated()]).toEqual(["hello world", "hello", false]);
  });

  it("drops output past the limit but counts it as written", () => {
    const { memory, call, out, truncated } = make({ outputBytes: 8 });
    memory.write(100, text("0123456789"));
    memory.iovs(0, [100, 10]);

    expect(call("fd_write", 1, 0, 1, 32)).toBe(SUCCESS);
    expect(memory.u32(32)).toBe(10);
    expect([out(1), truncated()]).toEqual(["01234567", true]);
    expect(call("fd_write", 1, 0, 1, 32)).toBe(SUCCESS);
    expect(out(1)).toBe("01234567");
  });

  it("limits each stream on its own", () => {
    const { memory, call, out, truncated } = make({ outputBytes: 4 });
    memory.write(100, text("abcd"));
    memory.iovs(0, [100, 4]);

    call("fd_write", 1, 0, 1, 32);
    call("fd_write", 2, 0, 1, 32);

    expect([out(1), out(2), truncated()]).toEqual(["abcd", "abcd", false]);
  });

  it.each([0, 3, 4, 1000, -1])("lets no other descriptor be written: %d", (fd) => {
    const { memory, call, out } = make();
    memory.iovs(0, [100, 4]);

    expect(call("fd_write", fd, 0, 1, 32)).toBe(BADF);
    expect(out(1) + out(2)).toBe("");
  });

  it("refuses too many iovs", () => {
    const { call } = make();

    expect(call("fd_write", 1, 0, MAX_IOVS + 1, 32)).toBe(INVAL);
    expect(call("fd_read", 0, 0, MAX_IOVS + 1, 32)).toBe(INVAL);
  });

  it("throws on an iov, a table or a pointer outside memory", () => {
    const { memory, call } = make();
    memory.iovs(0, [SIZE - 2, 8]);

    expect(() => call("fd_write", 1, 0, 1, 32)).toThrow(RangeError);
    expect(() => call("fd_write", 1, -8, 1, 32)).toThrow(RangeError);
    expect(() => call("fd_write", 1, SIZE - 4, 1, 32)).toThrow(RangeError);
  });
});

describe("stdin", () => {
  it("is read once, then ends", () => {
    const { memory, call } = make({ stdin: "print(1)" });
    memory.iovs(0, [100, 5], [200, 5]);

    expect(call("fd_read", 0, 0, 2, 32)).toBe(SUCCESS);
    expect(memory.u32(32)).toBe(8);
    expect([memory.read(100, 5), memory.read(200, 3)]).toEqual([text("print"), text("(1)")]);
    expect(call("fd_read", 0, 0, 2, 32)).toBe(SUCCESS);
    expect(memory.u32(32)).toBe(0);
  });

  it.each([
    [1, BADF],
    [2, BADF],
    [3, ISDIR],
    [77, BADF],
  ])("gives stdin to no other descriptor: %d", (fd, error) => {
    const { memory, call } = make({ stdin: "secret" });
    memory.iovs(0, [100, 6]);

    expect(call("fd_read", fd, 0, 1, 32)).toBe(error);
    expect(memory.read(100, 6)).toEqual(new Uint8Array(6));
  });
});

describe("descriptors", () => {
  it("describes stdio", () => {
    const { memory, call } = make();
    const stderrStat = new Uint8Array(64);
    stderrStat[16] = 2;

    expect(call("fd_fdstat_get", 0, 0)).toBe(SUCCESS);
    expect([memory.data[0], memory.u64(8), memory.u64(16)]).toEqual([0, 2n, 0n]);
    expect(call("fd_fdstat_get", 1, 0)).toBe(SUCCESS);
    expect([memory.data[0], memory.u64(8), memory.u64(16)]).toEqual([2, 64n, 0n]);
    expect(call("fd_filestat_get", 2, 100)).toBe(SUCCESS);
    expect(memory.read(100, 64)).toEqual(stderrStat);
    expect(call("fd_filestat_get", 0, 100)).toBe(SUCCESS);
    expect(memory.read(100, 64)).toEqual(new Uint8Array(64));
  });

  it("lets stdio be closed and flagged but not sought", () => {
    const { call } = make();

    for (const fd of [0, 1, 2]) {
      expect(call("fd_close", fd)).toBe(SUCCESS);
      expect(call("fd_fdstat_set_flags", fd, 1)).toBe(SUCCESS);
      expect(call("fd_seek", fd, 0n, 0, 8)).toBe(SPIPE);
      expect(call("fd_tell", fd, 8)).toBe(SPIPE);
    }
  });

  it.each<[string, unknown[]]>([
    ["fd_fdstat_get", [9, 0]],
    ["fd_fdstat_set_flags", [9, 0]],
    ["fd_filestat_get", [9, 0]],
    ["fd_close", [9]],
    ["fd_seek", [9, 0n, 0, 0]],
    ["fd_tell", [9, 0]],
    ["fd_read", [9, 0, 1, 0]],
    ["fd_pread", [9, 0, 1, 0n, 0]],
    ["fd_advise", [9, 0n, 0n, 0]],
    ["fd_sync", [9]],
    ["fd_datasync", [9]],
    ["fd_prestat_get", [9, 0]],
    ["fd_prestat_get", [4, 0]],
    ["fd_prestat_dir_name", [9, 0, 8]],
    ["fd_readdir", [9, 0, 0, 0n, 0]],
    ["fd_pwrite", [9, 0, 0, 0n, 0]],
    ["fd_allocate", [9, 0n, 8n]],
    ["fd_renumber", [3, 5]],
    ["path_open", [9, 0, 0, 5, 0, 0n, 0n, 0, 0]],
    ["path_filestat_get", [9, 0, 0, 5, 0]],
    ["path_readlink", [9, 0, 5, 0, 0, 0]],
    ["path_create_directory", [9, 0, 5]],
    ["path_unlink_file", [9, 0, 5]],
    ["path_rename", [9, 0, 5, 3, 0, 5]],
    ["path_symlink", [0, 5, 9, 0, 5]],
    ["sock_accept", [3, 0, 0]],
    ["sock_recv", [3, 0, 0, 0, 0, 0]],
    ["sock_send", [3, 0, 0, 0, 0]],
    ["sock_shutdown", [3, 0]],
  ])("answers bad descriptor for one that isn't open: %s (%#)", (name, args) => {
    const { memory, call } = make();
    const before = memory.data.slice();

    expect(call(name, ...args)).toBe(BADF);
    expect(memory.data).toEqual(before);
  });

  it.each(["proc_raise", "thread-spawn", "clockNs", "wait", "call", "constructor", "toString", "__proto__"])(
    "does not implement %s",
    (name) => {
      const { call } = make();

      expect(call(name, 1)).toBe(NOSYS);
    },
  );
});

describe("the tree", () => {
  type Made = ReturnType<typeof make>;

  function path(made: Made, name: string, at = 1024): [number, number] {
    const bytes = Uint8Array.from(Buffer.from(name, "latin1"));
    made.memory.write(at, bytes);
    return [at, bytes.length];
  }

  interface Opening {
    fd?: number;
    oflags?: number;
    rights?: bigint;
    fdflags?: number;
  }

  /** Opens `name`; the new descriptor, or minus the error. */
  function opened(made: Made, name: string, options: Opening = {}): number {
    const error = made.call(
      "path_open",
      options.fd ?? 3,
      0,
      ...path(made, name),
      options.oflags ?? 0,
      options.rights ?? 2n,
      0n,
      options.fdflags ?? 0,
      900,
    );
    return error === SUCCESS ? made.memory.u32(900) : -error;
  }

  function read(made: Made, fd: number, length = 64): string {
    made.memory.iovs(0, [2000, length]);
    expect(made.call("fd_read", fd, 0, 1, 32)).toBe(SUCCESS);
    return Buffer.from(made.memory.read(2000, made.memory.u32(32))).toString("latin1");
  }

  /** A directory's entries as [next, inode, name, type], cut ones left out. */
  function listing(made: Made, fd: number, size = 1024, cookie = 0n): [bigint, bigint, string, number][] {
    expect(made.call("fd_readdir", fd, 2000, size, cookie, 32)).toBe(SUCCESS);
    let data = made.memory.read(2000, made.memory.u32(32));
    const entries: [bigint, bigint, string, number][] = [];
    while (data.length >= 24) {
      const view = new DataView(data.buffer, data.byteOffset, data.byteLength);
      const length = view.getUint32(16, true);
      if (data.length < 24 + length) break;
      entries.push([
        view.getBigUint64(0, true),
        view.getBigUint64(8, true),
        Buffer.from(data.subarray(24, 24 + length)).toString("latin1"),
        data[20] as number,
      ]);
      data = data.subarray(24 + length);
    }
    return entries;
  }

  it("sorts names and keeps empty folders", () => {
    const root = tree({ "b/z": text("1"), "b/a/": new Uint8Array(), a: text("2") });

    expect([...root.keys()]).toEqual(["a", "b"]);
    expect([...(root.get("b") as Map<string, unknown>).keys()]).toEqual(["a", "z"]);
    expect((root.get("b") as Map<string, unknown>).get("a")).toEqual(new Map());
    expect(root.get("a")).toEqual(text("2"));
  });

  it.each([
    [{ "lib/a": text("1"), "lib/a/b": text("2") }],
    [{ "lib/a/b": text("2"), "lib/a": text("1") }],
    [{ "lib/a": text("1"), "lib/a/": new Uint8Array() }],
    [{ "lib/a/": new Uint8Array(), "lib/a": text("1") }],
  ])("refuses a file and a folder of the same name: %#", (files) => {
    expect(() => tree(files as Record<string, Uint8Array>)).toThrow("a file and a folder have the same name");
  });

  it("names files by their UTF-8 bytes", () => {
    expect([...tree({ "é/x": text("1") }).keys()]).toEqual(["\u00c3\u00a9"]);
  });

  it("numbers a file by the FNV hash of its path", () => {
    expect(inode("")).toBe(0xcbf29ce484222325n);
    expect(inode("a")).toBe(0xaf63dc4c8601ec8cn);
    expect(inode("/input/a.txt")).not.toBe(inode("/input/b.bin"));
  });

  it("preopens the root as /", () => {
    const made = make();

    expect(made.call("fd_prestat_get", 3, 0)).toBe(SUCCESS);
    expect([made.memory.u32(0), made.memory.u32(4)]).toEqual([0, 1]);
    expect(made.call("fd_prestat_dir_name", 3, 100, 1)).toBe(SUCCESS);
    expect(made.memory.read(100, 2)).toEqual(text("/\0"));
    expect(made.call("fd_prestat_dir_name", 3, 100, 0)).toBe(NAMETOOLONG);
  });

  it("opens, reads and closes a file", () => {
    const made = make();

    const fd = opened(made, "input/a.txt");

    expect(fd).toBe(4);
    expect(read(made, fd, 5)).toBe("hello");
    expect(read(made, fd)).toBe(" world");
    expect(read(made, fd)).toBe("");
    expect(made.call("fd_close", fd)).toBe(SUCCESS);
    expect(made.call("fd_close", fd)).toBe(BADF);
    expect(opened(made, "input/a.txt")).toBe(4);
  });

  it("gives the lowest free descriptor from 4", () => {
    const made = make();

    const fds = [0, 1, 2].map(() => opened(made, "input/a.txt"));
    made.call("fd_close", fds[1]);

    expect(fds).toEqual([4, 5, 6]);
    expect(opened(made, "input")).toBe(5);
  });

  it.each(["input/a.txt", "./input/./a.txt", "input//a.txt", "lib/../input/a.txt", "input/../input/a.txt"])(
    "walks %s from the open directory",
    (name) => {
      const made = make();

      expect(read(made, opened(made, name))).toBe("hello world");
    },
  );

  it("resolves a path from the directory it is opened from", () => {
    const made = make();
    const folder = opened(made, "lib/python", { oflags: 2 });

    expect(read(made, opened(made, "os.py", { fd: folder }))).toBe("import sys\n");
    expect(read(made, opened(made, "../../input/a.txt", { fd: folder }))).toBe("hello world");
    expect(opened(made, "../../..", { fd: folder })).toBe(-NOTCAPABLE);
    expect(opened(made, ".", { fd: folder })).toBeGreaterThan(4);
  });

  it.each([
    ["", NOENT],
    ["input/missing.txt", NOENT],
    ["missing/a.txt", NOENT],
    ["input/a.txt/x", NOTDIR],
    ["input/a.txt/", NOTDIR],
    ["input/a.txt/..", NOTDIR],
    ["input/a.txt/.", NOTDIR],
    ["input/a.txt/../a.txt", NOTDIR],
    ["..", NOTCAPABLE],
    ["input/../..", NOTCAPABLE],
    ["input/../../etc/passwd", NOTCAPABLE],
    ["/input/a.txt", NOTCAPABLE],
    ["/etc/passwd", NOTCAPABLE],
    ["input/a\0.txt", INVAL],
  ])("names nothing with %j", (name, error) => {
    const made = make();

    expect(opened(made, name)).toBe(-error);
    expect(made.call("path_filestat_get", 3, 0, ...path(made, name), 800)).toBe(error);
    expect([...made.wasi.open.keys()]).toEqual([3]);
  });

  it("refuses a path too long before reading it, and throws on one outside memory", () => {
    const made = make();

    expect(made.call("path_open", 3, 0, 0, MAX_PATH_BYTES + 1, 0, 2n, 0n, 0, 900)).toBe(NAMETOOLONG);
    expect(() => made.call("path_open", 3, 0, SIZE - 2, 8, 0, 2n, 0n, 0, 900)).toThrow(RangeError);
  });

  it("does not open from a file", () => {
    const made = make();
    const fd = opened(made, "input/a.txt");

    expect(opened(made, "x", { fd })).toBe(-NOTDIR);
    expect(made.call("path_filestat_get", fd, 0, ...path(made, "x"), 800)).toBe(NOTDIR);
    expect(made.call("fd_readdir", fd, 2000, 64, 0n, 32)).toBe(NOTDIR);
    expect(made.call("path_readlink", fd, ...path(made, "x"), 0, 0, 0)).toBe(NOTDIR);
  });

  describe.each<Opening>([
    { oflags: 1 },
    { oflags: 4 },
    { oflags: 8 },
    { oflags: 1 | 8 },
    { rights: 2n | 64n },
    { rights: 1n << 8n },
    { rights: 1n << 22n },
    { fdflags: 1 },
  ])("opening to change something (%#)", (options) => {
    it.each(["input/a.txt", "input/new.txt", "lib/python"])("answers read-only for %s", (name) => {
      const made = make();

      expect(opened(made, name, options)).toBe(-ROFS);
      expect([...made.wasi.open.keys()]).toEqual([3]);
    });
  });

  it("needs a directory for the directory flag", () => {
    const made = make();

    expect(opened(made, "input/a.txt", { oflags: 2 })).toBe(-NOTDIR);
    expect(opened(made, "input", { oflags: 2 })).toBe(4);
  });

  it("limits the open files", () => {
    const made = make();

    for (let i = 0; i < MAX_OPEN - 1; i++) expect(opened(made, "input/a.txt")).toBeGreaterThan(3);

    expect(opened(made, "input/a.txt")).toBe(-MFILE);
  });

  it.each<[string, unknown[]]>([
    ["fd_allocate", [3, 0n, 8n]],
    ["fd_filestat_set_size", [3, 0n]],
    ["fd_filestat_set_times", [3, 0n, 0n, 0]],
    ["fd_pwrite", [3, 0, 0, 0n, 0]],
    ["path_create_directory", [3, 0, 5]],
    ["path_filestat_set_times", [3, 0, 0, 5, 0n, 0n, 0]],
    ["path_link", [3, 0, 0, 5, 3, 0, 5]],
    ["path_remove_directory", [3, 0, 5]],
    ["path_rename", [3, 0, 5, 3, 0, 5]],
    ["path_symlink", [0, 5, 3, 0, 5]],
    ["path_unlink_file", [3, 0, 5]],
  ])("answers read-only for %s", (name, args) => {
    const made = make();
    const before = made.memory.data.slice();

    expect(made.call(name, ...args)).toBe(ROFS);
    expect(made.memory.data).toEqual(before);
    expect(made.call(name)).toBe(BADF);
  });

  it("answers bad descriptor for a write to an open file", () => {
    const made = make();
    const fd = opened(made, "input/a.txt");
    made.memory.iovs(0, [100, 4]);

    expect(made.call("fd_write", fd, 0, 1, 32)).toBe(BADF);
    expect(made.call("fd_fdstat_set_flags", fd, 1)).toBe(ROFS);
    expect(made.call("fd_fdstat_set_flags", fd, 4)).toBe(SUCCESS);
    expect(read(made, fd)).toBe("hello world");
  });

  it("seeks, tells and reads at an offset", () => {
    const made = make();
    const { memory, call } = made;
    const fd = opened(made, "input/a.txt");

    expect(call("fd_seek", fd, 6n, 0, 8)).toBe(SUCCESS);
    expect(memory.u64(8)).toBe(6n);
    expect(call("fd_seek", fd, -2n, 1, 8)).toBe(SUCCESS);
    expect(memory.u64(8)).toBe(4n);
    expect(read(made, fd, 3)).toBe("o w");
    expect(call("fd_tell", fd, 8)).toBe(SUCCESS);
    expect(memory.u64(8)).toBe(7n);
    expect(call("fd_seek", fd, -5n, 2, 8)).toBe(SUCCESS);
    expect(read(made, fd)).toBe("world");
    expect(call("fd_seek", fd, (1n << 64n) - 3n, 2, 8)).toBe(SUCCESS);
    expect(memory.u64(8)).toBe(8n);
    expect(call("fd_seek", fd, 100n, 0, 8)).toBe(SUCCESS);
    expect(read(made, fd)).toBe("");
    memory.iovs(0, [2000, 5]);
    expect(call("fd_pread", fd, 0, 1, 6n, 32)).toBe(SUCCESS);
    expect(memory.read(2000, 5)).toEqual(text("world"));
    expect(call("fd_tell", fd, 8)).toBe(SUCCESS);
    expect(memory.u64(8)).toBe(100n);
  });

  it.each<[bigint, number, number]>([
    [-1n, 0, INVAL],
    [-12n, 2, INVAL],
    [0n, 3, INVAL],
    [1n << 62n, 2, SUCCESS],
  ])("seeks %s from %d", (offset, whence, answer) => {
    const made = make();
    const fd = opened(made, "input/a.txt");
    made.call("fd_seek", fd, 1n << 62n, 0, 8);

    expect(made.call("fd_seek", fd, offset, whence, 8)).toBe(answer);
  });

  it("refuses a seek past what a file can hold", () => {
    const made = make();
    const fd = opened(made, "input/a.txt");
    made.call("fd_seek", fd, (1n << 63n) - 1n, 0, 8);

    expect(made.call("fd_seek", fd, 5n, 1, 8)).toBe(INVAL);
  });

  it("neither reads nor seeks a directory", () => {
    const { memory, call } = make();
    memory.iovs(0, [2000, 8]);

    expect(call("fd_read", 3, 0, 1, 32)).toBe(ISDIR);
    expect(call("fd_pread", 3, 0, 1, 0n, 32)).toBe(ISDIR);
    expect(call("fd_seek", 3, 0n, 0, 8)).toBe(ISDIR);
    expect(call("fd_tell", 3, 8)).toBe(SUCCESS);
  });

  it("refuses too many vectors to read into", () => {
    const made = make();
    const fd = opened(made, "input/a.txt");

    expect(made.call("fd_read", fd, 0, MAX_IOVS + 1, 32)).toBe(INVAL);
    expect(made.call("fd_pread", fd, 0, MAX_IOVS + 1, 0n, 32)).toBe(INVAL);
  });

  it("stats files and directories", () => {
    const made = make();
    const { memory, call } = made;
    const fd = opened(made, "input/a.txt");
    const stat = (at: number): [bigint, number, bigint, bigint] => [
      memory.u64(at + 8),
      memory.data[at + 16] as number,
      memory.u64(at + 24),
      memory.u64(at + 32),
    ];
    const rest = (at: number): number[] => [
      ...memory.read(at, 8),
      ...memory.read(at + 17, 7),
      ...memory.read(at + 40, 24),
    ];

    expect(call("fd_filestat_get", fd, 100)).toBe(SUCCESS);
    expect(stat(100)).toEqual([inode("/input/a.txt"), 4, 1n, 11n]);
    expect(rest(100)).toEqual(new Array(39).fill(0));
    expect(call("path_filestat_get", 3, 0, ...path(made, "input/a.txt"), 200)).toBe(SUCCESS);
    expect(memory.read(200, 64)).toEqual(memory.read(100, 64));
    expect(call("path_filestat_get", 3, 0, ...path(made, "lib"), 200)).toBe(SUCCESS);
    expect(stat(200)).toEqual([inode("/lib"), 3, 1n, 0n]);
    expect(call("fd_filestat_get", 3, 200)).toBe(SUCCESS);
    expect(stat(200).slice(0, 2)).toEqual([inode("/"), 3]);
  });

  it("says what each descriptor may do", () => {
    const made = make();
    const { memory, call } = made;
    const fd = opened(made, "input/a.txt");

    expect(call("fd_fdstat_get", fd, 0)).toBe(SUCCESS);
    expect([memory.data[0], memory.u64(8), memory.u64(16)]).toEqual([4, RIGHTS_READ_ONLY, 0n]);
    expect(call("fd_fdstat_get", 3, 0)).toBe(SUCCESS);
    expect([memory.data[0], memory.u64(8), memory.u64(16)]).toEqual([3, RIGHTS_ALL, RIGHTS_ALL]);
    expect(RIGHTS_READ_ONLY & (1n << 6n)).toBe(0n);
  });

  it("does nothing for advise and sync", () => {
    const made = make();
    const fd = opened(made, "input/a.txt");

    expect(made.call("fd_advise", fd, 0n, 0n, 0)).toBe(SUCCESS);
    expect(made.call("fd_sync", fd)).toBe(SUCCESS);
    expect(made.call("fd_datasync", fd)).toBe(SUCCESS);
  });

  it("has no links", () => {
    const made = make();

    expect(made.call("path_readlink", 3, ...path(made, "input/a.txt"), 0, 0, 0)).toBe(INVAL);
    expect(made.call("path_readlink", 3, ...path(made, "nope"), 0, 0, 0)).toBe(NOENT);
  });

  it("lists a directory: itself, its parent and its names in order", () => {
    const made = make();
    const folder = opened(made, "lib/python", { oflags: 2 });

    expect(listing(made, 3)).toEqual([
      [1n, inode("/"), ".", 3],
      [2n, inode("/"), "..", 3],
      [3n, inode("/input"), "input", 3],
      [4n, inode("/lib"), "lib", 3],
    ]);
    expect(listing(made, folder)).toEqual([
      [1n, inode("/lib/python"), ".", 3],
      [2n, inode("/lib"), "..", 3],
      [3n, inode("/lib/python/empty"), "empty", 3],
      [4n, inode("/lib/python/os.py"), "os.py", 4],
    ]);
  });

  it("goes on from a cookie and cuts a listing at the buffer", () => {
    const made = make();

    expect(listing(made, 3, 1024, 2n).map((entry) => entry[2])).toEqual(["input", "lib"]);
    expect(listing(made, 3, 1024, 4n)).toEqual([]);
    expect(listing(made, 3, 1024, 99n)).toEqual([]);
    expect(listing(made, 3, 1024, (1n << 64n) - 1n)).toEqual([]);
    expect(listing(made, 3, 60).map((entry) => entry[2])).toEqual([".", ".."]);
    expect(made.memory.u32(32)).toBe(60);
    expect(listing(made, 3, 0)).toEqual([]);
  });

  it("lets the root be closed, and keeps what was opened from it", () => {
    const made = make();
    const folder = opened(made, "input", { oflags: 2 });

    expect(made.call("fd_close", 3)).toBe(SUCCESS);
    expect(made.call("fd_prestat_get", 3, 0)).toBe(BADF);
    expect(made.call("fd_prestat_dir_name", 3, 0, 8)).toBe(BADF);
    expect(opened(made, "input/a.txt")).toBe(-BADF);
    expect(read(made, opened(made, "a.txt", { fd: folder }))).toBe("hello world");
    expect(read(made, opened(made, "../lib/python/os.py", { fd: folder }))).toBe("import sys\n");
  });

  it("has an empty root without files", () => {
    const made = make({ files: {} });

    expect(listing(made, 3).map((entry) => entry[2])).toEqual([".", ".."]);
  });
});

describe("random, yield, exit", () => {
  it("fills random bytes", () => {
    const { memory, call } = make();

    expect(call("random_get", 10, 4)).toBe(SUCCESS);
    expect(memory.read(10, 4)).toEqual(Uint8Array.from([0, 1, 2, 3]));
  });

  it("caps random bytes per call", () => {
    const { call } = make();

    expect(call("random_get", 0, MAX_RANDOM_BYTES + 1)).toBe(INVAL);
    expect(call("random_get", 0, -1)).toBe(INVAL);
  });

  it("yields", () => {
    expect(make().call("sched_yield")).toBe(SUCCESS);
  });

  it("exits by throwing the code", () => {
    const { call } = make();

    expect(() => call("proc_exit", 7)).toThrow(ProcExit);
    try {
      call("proc_exit", 7);
    } catch (error) {
      expect((error as InstanceType<typeof ProcExit>).code).toBe(7);
    }
  });
});

interface Sub {
  kind?: number;
  clock?: number;
  timeout?: bigint;
  absolute?: boolean;
}

function subscription(userdata: number, sub: Sub = {}): Uint8Array {
  const bytes = new Uint8Array(48);
  const view = new DataView(bytes.buffer);
  view.setBigUint64(0, BigInt(userdata), true);
  bytes[8] = sub.kind ?? 0;
  view.setUint32(16, sub.clock ?? 1, true);
  view.setBigUint64(24, sub.timeout ?? 0n, true);
  view.setUint16(40, sub.absolute ? 1 : 0, true);
  return bytes;
}

describe("poll_oneoff", () => {
  it("sleeps for the shortest clock and reports it", () => {
    const { memory, call, clock } = make();
    memory.write(0, subscription(7, { timeout: 2_000_000_000n }));
    memory.write(48, subscription(9, { timeout: 500_000_000n }));
    const event = new Uint8Array(32);
    event[0] = 9;

    expect(call("poll_oneoff", 0, 200, 2, 300)).toBe(SUCCESS);
    expect(clock.slept).toEqual([0.5]);
    expect(memory.u32(300)).toBe(1);
    expect(memory.read(200, 32)).toEqual(event);
  });

  it("counts absolute timeouts from now", () => {
    const { memory, call, clock } = make();
    clock.now += 5;
    memory.write(0, subscription(1, { timeout: 5_250_000_000n, absolute: true }));

    expect(call("poll_oneoff", 0, 200, 1, 300)).toBe(SUCCESS);
    expect(clock.slept).toEqual([0.25]);
  });

  it("returns at once for an absolute time already past", () => {
    const { memory, call, clock } = make();
    clock.now += 1;
    memory.write(0, subscription(1, { timeout: 5n, absolute: true }));

    expect(call("poll_oneoff", 0, 200, 1, 300)).toBe(SUCCESS);
    expect(clock.slept).toEqual([0]);
  });

  it("refuses descriptor subscriptions without sleeping", () => {
    const { memory, call, clock } = make();
    memory.write(0, subscription(3, { kind: 1 }));
    memory.write(48, subscription(4, { timeout: 1_000_000_000n }));

    expect(call("poll_oneoff", 0, 200, 2, 300)).toBe(SUCCESS);
    expect(clock.slept).toEqual([]);
    expect(memory.u32(300)).toBe(1);
    const event = memory.read(200, 32);
    expect([event[0], new DataView(event.buffer).getUint16(8, true), event[10]]).toEqual([3, NOTSUP, 1]);
  });

  it.each([0, MAX_SUBSCRIPTIONS + 1])("refuses %d subscriptions", (count) => {
    expect(make().call("poll_oneoff", 0, 200, count, 300)).toBe(INVAL);
  });

  it("ends the run at the deadline when a sleep would pass it", () => {
    const { memory, call, clock } = make({ seconds: 1 });
    memory.write(0, subscription(1, { timeout: 3_600_000_000_000n }));

    expect(() => call("poll_oneoff", 0, 200, 1, 300)).toThrow(DeadlinePassed);
    expect(clock.slept).toEqual([1]);
  });
});

it("ends the run on any call after the deadline", () => {
  const { call, clock } = make({ seconds: 1 });
  clock.now += 1;

  expect(() => call("sched_yield")).toThrow(DeadlinePassed);
});
