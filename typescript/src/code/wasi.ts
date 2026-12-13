// The sandbox's WASI: what a guest can ask of the host (SPEC §24.3).
//
// Written by hand so that nothing else exists. A guest gets its arguments, an environment
// the sandbox fixes, stdin, capped stdout and stderr, a clock, random bytes, a sleep, an
// exit, and a read-only tree of files held in the host's memory. No call reaches the
// host's own filesystem, because no code here does.

export interface GuestMemory {
  read(pointer: number, length: number): Uint8Array;
  write(pointer: number, data: Uint8Array): void;
}

/** Where a run's output goes: fixed buffers, and `meta` = [stdout length, stderr length, truncated]. */
export interface Streams {
  stdout: Uint8Array;
  stderr: Uint8Array;
  meta: Int32Array;
}

/**
 * The tree: a directory is a Map of names in sorted order, a file is its bytes. A name is
 * its UTF-8 bytes, one character per byte, so both sorting and lookup go by bytes.
 */
export type TreeNode = Map<string, TreeNode> | Uint8Array;
export type TreeDir = Map<string, TreeNode>;

/** An open file or directory: the directories from the root down to it, and their names. */
export interface Open {
  chain: TreeNode[];
  names: string[];
  at: bigint;
}

export interface WasiOptions {
  args: readonly Uint8Array[];
  environment?: readonly Uint8Array[];
  stdin: Uint8Array;
  streams: Streams;
  root?: TreeDir;
  /** On the `monotonic` clock, in seconds. */
  deadline: number;
  monotonic: () => number;
  realtimeMs: () => number;
  sleep: (seconds: number) => void;
  random: (length: number) => Uint8Array;
}

/**
 * Everything the WASI needs, in one function with no outside references: the sandbox's
 * worker is started from this function's source, so it must stand on its own.
 */
export function wasiRuntime() {
  const SUCCESS = 0;
  const BADF = 8;
  const INVAL = 28;
  const ISDIR = 31;
  const MFILE = 33;
  const NAMETOOLONG = 37;
  const NOENT = 44;
  const NOSYS = 52;
  const NOTDIR = 54;
  const NOTSUP = 58;
  const ROFS = 69;
  const SPIPE = 70;
  const NOTCAPABLE = 76;

  const UNKNOWN = 0;
  const CHARACTER_DEVICE = 2;
  const DIRECTORY = 3;
  const REGULAR_FILE = 4;
  const RIGHT_FD_READ = 1n << 1n;
  const RIGHT_FD_WRITE = 1n << 6n;
  // What an open file of the tree may be used for: reading only.
  const RIGHTS_READ_ONLY =
    RIGHT_FD_READ |
    (1n << 2n) | // fd_seek
    (1n << 5n) | // fd_tell
    (1n << 7n) | // fd_advise
    (1n << 13n) | // path_open
    (1n << 14n) | // fd_readdir
    (1n << 15n) | // path_readlink
    (1n << 18n) | // path_filestat_get
    (1n << 21n) | // fd_filestat_get
    (1n << 27n); // poll_fd_readwrite
  // A directory says every right can be asked of it, so that a guest's libc passes on a
  // request to write instead of dropping it, and path_open can refuse it.
  const RIGHTS_ALL = (1n << 30n) - 1n;
  // Rights and flags that ask to change something.
  const RIGHTS_WRITING = RIGHT_FD_WRITE | (1n << 8n) | (1n << 22n); // fd_write, fd_allocate, fd_filestat_set_size
  const OFLAGS_DIRECTORY = 2;
  const OFLAGS_WRITING = 1 | 4 | 8; // creat, excl, trunc
  const FDFLAGS_APPEND = 1;

  const CLOCK_REALTIME = 0;
  const CLOCK_STEP_NS = 1_000_000n;
  const MAX_IOVS = 1024;
  const MAX_SUBSCRIPTIONS = 64;
  const MAX_RANDOM_BYTES = 1 << 20;
  const MAX_PATH_BYTES = 4096;
  const MAX_OPEN = 256;
  const SUBSCRIPTION_BYTES = 48;
  const EVENT_BYTES = 32;
  const DIRENT_BYTES = 24;
  const ABSOLUTE_TIME = 1;
  const ROOT_FD = 3;
  const U64 = (1n << 64n) - 1n;

  // Calls that name a file descriptor or a path that isn't there.
  const NO_SUCH_FD = ["fd_", "path_", "sock_"];
  // Calls that would change the tree, with the position of their descriptor: an open one
  // answers read-only.
  const CHANGING: Record<string, number> = {
    fd_allocate: 0,
    fd_filestat_set_size: 0,
    fd_filestat_set_times: 0,
    fd_pwrite: 0,
    path_create_directory: 0,
    path_filestat_set_times: 0,
    path_link: 0,
    path_remove_directory: 0,
    path_rename: 0,
    path_symlink: 2,
    path_unlink_file: 0,
  };

  class ProcExit extends Error {
    readonly code: number;
    constructor(code: number) {
      super(`exit ${code}`);
      this.code = code;
    }
  }

  class DeadlinePassed extends Error {}

  const u32 = (value: unknown): number => Number(value) >>> 0;
  const u64 = (value: unknown): bigint => BigInt(value as bigint | number) & U64;

  // stdin is a stream of unknown type, not a terminal: an interpreter given a terminal
  // there starts its interactive prompt.
  const filetype = (fd: number): number => (fd === 0 ? UNKNOWN : CHARACTER_DEVICE);

  const isDir = (node: TreeNode): node is TreeDir => node instanceof Map;

  const bytesOf = (name: string): Uint8Array => {
    const out = new Uint8Array(name.length);
    for (let i = 0; i < name.length; i++) out[i] = name.charCodeAt(i);
    return out;
  };

  const nameOf = (bytes: Uint8Array): string => {
    let out = "";
    for (let i = 0; i < bytes.length; i++) out += String.fromCharCode(bytes[i] as number);
    return out;
  };

  /** A file's number: the 64-bit FNV-1a hash of its path, so it needs no table. */
  const inode = (path: string): bigint => {
    let value = 0xcbf29ce484222325n;
    for (let i = 0; i < path.length; i++) value = ((value ^ BigInt(path.charCodeAt(i))) * 0x100000001b3n) & U64;
    return value;
  };

  const nodeOf = (entry: Open): TreeNode => entry.chain[entry.chain.length - 1] as TreeNode;
  const pathOf = (names: readonly string[]): string => "/" + names.join("/");

  const put32 = (memory: GuestMemory, pointer: unknown, value: number): void => {
    const data = new Uint8Array(4);
    new DataView(data.buffer).setUint32(0, value, true);
    memory.write(u32(pointer), data);
  };

  const put64 = (memory: GuestMemory, pointer: unknown, value: bigint): void => {
    const data = new Uint8Array(8);
    new DataView(data.buffer).setBigUint64(0, value, true);
    memory.write(u32(pointer), data);
  };

  const iovs = (memory: GuestMemory, pointer: unknown, count: unknown): [number, number][] | null => {
    const n = u32(count);
    if (n > MAX_IOVS) return null;
    const table = memory.read(u32(pointer), n * 8);
    const view = new DataView(table.buffer, table.byteOffset, table.byteLength);
    const vectors: [number, number][] = [];
    for (let i = 0; i < n; i++) vectors.push([view.getUint32(i * 8, true), view.getUint32(i * 8 + 4, true)]);
    return vectors;
  };

  const sizes = (memory: GuestMemory, list: readonly Uint8Array[], count: unknown, size: unknown): number => {
    put32(memory, count, list.length);
    put32(
      memory,
      size,
      list.reduce((total, string) => total + string.length, 0),
    );
    return SUCCESS;
  };

  const strings = (memory: GuestMemory, list: readonly Uint8Array[], pointers: unknown, buffer: unknown): number => {
    let at = u32(pointers);
    let to = u32(buffer);
    for (const string of list) {
      put32(memory, at, to);
      memory.write(to, string);
      at += 4;
      to += string.length;
    }
    return SUCCESS;
  };

  const terminated = (list: readonly Uint8Array[]): Uint8Array[] =>
    list.map((string) => {
      const out = new Uint8Array(string.length + 1);
      out.set(string);
      return out;
    });

  const filestat = (node: TreeNode, path: string): Uint8Array => {
    const stat = new Uint8Array(64);
    const view = new DataView(stat.buffer);
    view.setBigUint64(8, inode(path), true);
    stat[16] = isDir(node) ? DIRECTORY : REGULAR_FILE;
    view.setBigUint64(24, 1n, true);
    view.setBigUint64(32, BigInt(isDir(node) ? 0 : node.length), true);
    return stat;
  };

  type Handler = (memory: GuestMemory, ...args: unknown[]) => number;

  class Wasi {
    readonly args: Uint8Array[];
    readonly environment: Uint8Array[];
    readonly stdin: Uint8Array;
    readonly streams: Streams;
    readonly deadline: number;
    /** Open files and directories of the tree, by descriptor; 3 is its root. */
    readonly open = new Map<number, Open>();
    readAt = 0;
    readonly started: number;
    readonly monotonic: () => number;
    readonly realtimeMs: () => number;
    readonly sleep: (seconds: number) => void;
    readonly random: (length: number) => Uint8Array;
    readonly handlers: Record<string, Handler>;

    constructor(options: WasiOptions) {
      this.args = terminated(options.args);
      this.environment = terminated(options.environment ?? []);
      this.stdin = options.stdin;
      this.streams = options.streams;
      this.deadline = options.deadline;
      this.monotonic = options.monotonic;
      this.started = options.monotonic();
      this.realtimeMs = options.realtimeMs;
      this.sleep = options.sleep;
      this.random = options.random;
      this.open.set(ROOT_FD, { chain: [options.root ?? new Map()], names: [], at: 0n });
      const sync: Handler = (_memory, fd) => (this.open.has(u32(fd)) ? SUCCESS : BADF);
      this.handlers = {
        args_sizes_get: (memory, count, size) => sizes(memory, this.args, count, size),
        args_get: (memory, pointers, buffer) => strings(memory, this.args, pointers, buffer),
        environ_sizes_get: (memory, count, size) => sizes(memory, this.environment, count, size),
        environ_get: (memory, pointers, buffer) => strings(memory, this.environment, pointers, buffer),
        clock_res_get: (memory, _clock, out) => {
          put64(memory, out, CLOCK_STEP_NS);
          return SUCCESS;
        },
        clock_time_get: (memory, clock, _precision, out) => {
          put64(memory, out, this.clockNs(u32(clock)));
          return SUCCESS;
        },
        fd_write: (memory, fd, table, count, written) => {
          const stream = u32(fd);
          if (stream !== 1 && stream !== 2) return BADF;
          const vectors = iovs(memory, table, count);
          if (vectors === null) return INVAL;
          const buffer = stream === 1 ? this.streams.stdout : this.streams.stderr;
          const meta = this.streams.meta;
          let total = 0;
          for (const [pointer, length] of vectors) {
            const used = meta[stream - 1] as number;
            const room = buffer.length - used;
            const kept = Math.min(length, room);
            buffer.set(memory.read(pointer, kept), used);
            meta[stream - 1] = used + kept;
            if (length > room) meta[2] = 1;
            total += length;
          }
          put32(memory, written, total >>> 0);
          return SUCCESS;
        },
        fd_read: (memory, fd, table, count, read) => {
          const number = u32(fd);
          if (number === 0) {
            const got = this.fill(memory, table, count, read, this.stdin, BigInt(this.readAt));
            if (got === null) return INVAL;
            this.readAt += got;
            return SUCCESS;
          }
          const entry = this.open.get(number);
          if (entry === undefined) return BADF;
          const node = nodeOf(entry);
          if (isDir(node)) return ISDIR;
          const got = this.fill(memory, table, count, read, node, entry.at);
          if (got === null) return INVAL;
          entry.at += BigInt(got);
          return SUCCESS;
        },
        fd_pread: (memory, fd, table, count, offset, read) => {
          const entry = this.open.get(u32(fd));
          if (entry === undefined) return BADF;
          const node = nodeOf(entry);
          if (isDir(node)) return ISDIR;
          return this.fill(memory, table, count, read, node, u64(offset)) === null ? INVAL : SUCCESS;
        },
        fd_fdstat_get: (memory, fd, out) => {
          const number = u32(fd);
          const stat = new Uint8Array(24);
          const view = new DataView(stat.buffer);
          if (number <= 2) {
            stat[0] = filetype(number);
            view.setBigUint64(8, number === 0 ? RIGHT_FD_READ : RIGHT_FD_WRITE, true);
          } else {
            const entry = this.open.get(number);
            if (entry === undefined) return BADF;
            const folder = isDir(nodeOf(entry));
            stat[0] = folder ? DIRECTORY : REGULAR_FILE;
            view.setBigUint64(8, folder ? RIGHTS_ALL : RIGHTS_READ_ONLY, true);
            view.setBigUint64(16, folder ? RIGHTS_ALL : 0n, true);
          }
          memory.write(u32(out), stat);
          return SUCCESS;
        },
        fd_fdstat_set_flags: (_memory, fd, flags) => {
          const number = u32(fd);
          if (number <= 2) return SUCCESS;
          if (!this.open.has(number)) return BADF;
          return u32(flags) & FDFLAGS_APPEND ? ROFS : SUCCESS;
        },
        fd_filestat_get: (memory, fd, out) => {
          const number = u32(fd);
          if (number <= 2) {
            const stat = new Uint8Array(64);
            stat[16] = filetype(number);
            memory.write(u32(out), stat);
            return SUCCESS;
          }
          const entry = this.open.get(number);
          if (entry === undefined) return BADF;
          memory.write(u32(out), filestat(nodeOf(entry), pathOf(entry.names)));
          return SUCCESS;
        },
        fd_close: (_memory, fd) => {
          const number = u32(fd);
          if (number <= 2) return SUCCESS;
          return this.open.delete(number) ? SUCCESS : BADF;
        },
        fd_seek: (memory, fd, offset, whence, out) => {
          const number = u32(fd);
          if (number <= 2) return SPIPE;
          const entry = this.open.get(number);
          if (entry === undefined) return BADF;
          const node = nodeOf(entry);
          if (isDir(node)) return ISDIR;
          const from = u32(whence);
          if (from > 2) return INVAL;
          const base = from === 0 ? 0n : from === 1 ? entry.at : BigInt(node.length);
          const to = BigInt.asIntN(64, u64(offset)) + base;
          if (to < 0n || to >> 63n) return INVAL;
          entry.at = to;
          put64(memory, out, to);
          return SUCCESS;
        },
        fd_tell: (memory, fd, out) => {
          const number = u32(fd);
          if (number <= 2) return SPIPE;
          const entry = this.open.get(number);
          if (entry === undefined) return BADF;
          put64(memory, out, entry.at);
          return SUCCESS;
        },
        fd_advise: sync,
        fd_sync: sync,
        fd_datasync: sync,
        fd_prestat_get: (memory, fd, out) => {
          if (u32(fd) !== ROOT_FD || !this.open.has(ROOT_FD)) return BADF;
          const prestat = new Uint8Array(8);
          prestat[4] = 1;
          memory.write(u32(out), prestat);
          return SUCCESS;
        },
        fd_prestat_dir_name: (memory, fd, out, length) => {
          if (u32(fd) !== ROOT_FD || !this.open.has(ROOT_FD)) return BADF;
          if (u32(length) < 1) return NAMETOOLONG;
          memory.write(u32(out), bytesOf("/"));
          return SUCCESS;
        },
        path_open: (memory, fd, _dirflags, path, length, oflags, rights, _inheriting, fdflags, out) => {
          const folder = this.folder(fd);
          if (typeof folder === "number") return folder;
          const flags = u32(oflags);
          if (flags & OFLAGS_WRITING || u64(rights) & RIGHTS_WRITING || u32(fdflags) & FDFLAGS_APPEND) return ROFS;
          const found = this.walk(memory, folder, path, length);
          if (typeof found === "number") return found;
          if (flags & OFLAGS_DIRECTORY && !isDir(nodeOf(found))) return NOTDIR;
          if (this.open.size >= MAX_OPEN) return MFILE;
          let number = ROOT_FD + 1;
          while (this.open.has(number)) number++;
          put32(memory, out, number);
          this.open.set(number, found);
          return SUCCESS;
        },
        path_filestat_get: (memory, fd, _flags, path, length, out) => {
          const folder = this.folder(fd);
          if (typeof folder === "number") return folder;
          const found = this.walk(memory, folder, path, length);
          if (typeof found === "number") return found;
          memory.write(u32(out), filestat(nodeOf(found), pathOf(found.names)));
          return SUCCESS;
        },
        path_readlink: (memory, fd, path, length) => {
          const folder = this.folder(fd);
          if (typeof folder === "number") return folder;
          const found = this.walk(memory, folder, path, length);
          // Nothing in the tree is a link.
          return typeof found === "number" ? found : INVAL;
        },
        fd_readdir: (memory, fd, buffer, size, cookie, used) => {
          const folder = this.folder(fd);
          if (typeof folder === "number") return folder;
          const room = u32(size);
          const node = nodeOf(folder) as TreeDir;
          const names = [...node.keys()];
          const chunks: Uint8Array[] = [];
          let total = 0;
          for (let index = u64(cookie); index < BigInt(names.length + 2) && total < room; index++) {
            const at = Number(index);
            let name = ".";
            let child: TreeNode = node;
            let path = pathOf(folder.names);
            if (at === 1) {
              name = "..";
              path = pathOf(folder.names.slice(0, -1));
            } else if (at > 1) {
              name = names[at - 2] as string;
              child = node.get(name) as TreeNode;
              path = pathOf([...folder.names, name]);
            }
            const entry = new Uint8Array(DIRENT_BYTES + name.length);
            const view = new DataView(entry.buffer);
            view.setBigUint64(0, index + 1n, true);
            view.setBigUint64(8, inode(path), true);
            view.setUint32(16, name.length, true);
            entry[20] = isDir(child) ? DIRECTORY : REGULAR_FILE;
            entry.set(bytesOf(name), DIRENT_BYTES);
            chunks.push(entry);
            total += entry.length;
          }
          const all = new Uint8Array(total);
          let at = 0;
          for (const chunk of chunks) {
            all.set(chunk, at);
            at += chunk.length;
          }
          memory.write(u32(buffer), all.subarray(0, room));
          put32(memory, used, Math.min(total, room));
          return SUCCESS;
        },
        random_get: (memory, pointer, length) => {
          const n = u32(length);
          if (n > MAX_RANDOM_BYTES) return INVAL;
          memory.write(u32(pointer), this.random(n));
          return SUCCESS;
        },
        sched_yield: () => SUCCESS,
        proc_exit: (_memory, code) => {
          throw new ProcExit(u32(code));
        },
        poll_oneoff: (memory, subscriptions, out, count, eventsOut) => {
          const n = u32(count);
          if (n === 0 || n > MAX_SUBSCRIPTIONS) return INVAL;
          const events: Uint8Array[] = [];
          let soonest: { timeout: bigint; userdata: Uint8Array } | null = null;
          for (let index = 0; index < n; index++) {
            const sub = memory.read(u32(subscriptions) + index * SUBSCRIPTION_BYTES, SUBSCRIPTION_BYTES);
            const view = new DataView(sub.buffer, sub.byteOffset, sub.byteLength);
            const userdata = sub.slice(0, 8);
            const kind = sub[8] as number;
            if (kind !== 0) {
              const event = new Uint8Array(EVENT_BYTES);
              event.set(userdata);
              new DataView(event.buffer).setUint16(8, NOTSUP, true);
              event[10] = kind;
              events.push(event);
              continue;
            }
            let timeout = view.getBigUint64(24, true);
            if (view.getUint16(40, true) & ABSOLUTE_TIME) {
              const now = this.clockNs(view.getUint32(16, true));
              timeout = timeout > now ? timeout - now : 0n;
            }
            if (soonest === null || timeout < soonest.timeout) soonest = { timeout, userdata };
          }
          if (!events.length && soonest !== null) {
            this.wait(Number(soonest.timeout) / 1e9);
            const event = new Uint8Array(EVENT_BYTES);
            event.set(soonest.userdata);
            events.push(event);
          }
          const all = new Uint8Array(events.length * EVENT_BYTES);
          events.forEach((event, index) => all.set(event, index * EVENT_BYTES));
          memory.write(u32(out), all);
          put32(memory, eventsOut, events.length);
          return SUCCESS;
        },
      };
    }

    /** One import call; throws `ProcExit` or `DeadlinePassed` to end the run. */
    call(name: string, memory: GuestMemory, args: readonly unknown[]): number {
      if (this.monotonic() >= this.deadline) throw new DeadlinePassed();
      const own = (table: object): boolean => Object.prototype.hasOwnProperty.call(table, name);
      if (own(this.handlers)) return (this.handlers[name] as Handler)(memory, ...args);
      if (own(CHANGING)) {
        const at = CHANGING[name] as number;
        if (args.length > at && this.open.has(u32(args[at]))) return ROFS;
      }
      return NO_SUCH_FD.some((prefix) => name.startsWith(prefix)) ? BADF : NOSYS;
    }

    /** Copies `data` from `at` into the guest's vectors; how much, or null for too many. */
    fill(
      memory: GuestMemory,
      table: unknown,
      count: unknown,
      read: unknown,
      data: Uint8Array,
      at: bigint,
    ): number | null {
      const vectors = iovs(memory, table, count);
      if (vectors === null) return null;
      const start = at > BigInt(data.length) ? data.length : Number(at);
      let total = 0;
      for (const [pointer, length] of vectors) {
        const chunk = data.subarray(start + total, start + total + length);
        memory.write(pointer, chunk);
        total += chunk.length;
        if (chunk.length < length) break;
      }
      put32(memory, read, total);
      return total;
    }

    folder(fd: unknown): Open | number {
      const entry = this.open.get(u32(fd));
      if (entry === undefined) return BADF;
      return isDir(nodeOf(entry)) ? entry : NOTDIR;
    }

    /**
     * What a path names from an open directory, or an error. The walk keeps every directory
     * it passed, so `..` goes up through them and stops at the root: there is nothing above
     * it to reach.
     */
    walk(memory: GuestMemory, entry: Open, pointer: unknown, length: unknown): Open | number {
      const size = u32(length);
      if (size > MAX_PATH_BYTES) return NAMETOOLONG;
      const path = nameOf(memory.read(u32(pointer), size));
      if (!path) return NOENT;
      if (path.includes("\0")) return INVAL;
      if (path.startsWith("/")) return NOTCAPABLE;
      const chain = [...entry.chain];
      const names = [...entry.names];
      for (const name of path.split("/")) {
        if (!name) continue;
        const here = chain[chain.length - 1] as TreeNode;
        if (!isDir(here)) return NOTDIR;
        if (name === ".") continue;
        if (name === "..") {
          if (chain.length === 1) return NOTCAPABLE;
          chain.pop();
          names.pop();
          continue;
        }
        const child = here.get(name);
        if (child === undefined) return NOENT;
        chain.push(child);
        names.push(name);
      }
      if (path.endsWith("/") && !isDir(chain[chain.length - 1] as TreeNode)) return NOTDIR;
      return { chain, names, at: 0n };
    }

    clockNs(clock: number): bigint {
      // Monotonic time is counted from the run's start: the host's own clock says how long it has been up.
      const ms = clock === CLOCK_REALTIME ? this.realtimeMs() : (this.monotonic() - this.started) * 1000;
      return BigInt(Math.floor(ms)) * CLOCK_STEP_NS;
    }

    wait(seconds: number): void {
      const left = this.deadline - this.monotonic();
      if (seconds >= left) {
        this.sleep(Math.max(0, left));
        throw new DeadlinePassed();
      }
      this.sleep(seconds);
    }
  }

  return {
    Wasi,
    ProcExit,
    DeadlinePassed,
    inode,
    SUCCESS,
    BADF,
    INVAL,
    ISDIR,
    MFILE,
    NAMETOOLONG,
    NOENT,
    NOSYS,
    NOTDIR,
    NOTSUP,
    ROFS,
    SPIPE,
    NOTCAPABLE,
    RIGHTS_ALL,
    RIGHTS_READ_ONLY,
    MAX_IOVS,
    MAX_OPEN,
    MAX_PATH_BYTES,
    MAX_SUBSCRIPTIONS,
    MAX_RANDOM_BYTES,
  };
}

export const WASI_MODULE = "wasi_snapshot_preview1";

/**
 * The directory holding `files`, given by `/`-separated path. A path ending in `/` is a
 * folder, there even when nothing is in it.
 */
export function tree(files: Readonly<Record<string, Uint8Array>>): TreeDir {
  const root: TreeDir = new Map();
  for (const [path, data] of Object.entries(files)) {
    const parts = Buffer.from(path, "utf8").toString("latin1").split("/");
    const name = parts.pop() as string;
    let folder = root;
    const conflict = (): Error => new Error(`${path}: a file and a folder have the same name`);
    for (const part of parts) {
      let next = folder.get(part);
      if (next === undefined) {
        next = new Map();
        folder.set(part, next);
      }
      if (!(next instanceof Map)) throw conflict();
      folder = next;
    }
    if (name) {
      if (folder.get(name) instanceof Map) throw conflict();
      folder.set(name, data);
    }
  }
  return sorted(root);
}

function sorted(folder: TreeDir): TreeDir {
  const names = [...folder.keys()].sort((a, b) => (a < b ? -1 : a > b ? 1 : 0));
  return new Map(
    names.map((name) => {
      const node = folder.get(name) as TreeNode;
      return [name, node instanceof Map ? sorted(node) : node];
    }),
  );
}

const runtime = wasiRuntime();
export const { Wasi, ProcExit, DeadlinePassed, inode } = runtime;
export const {
  SUCCESS,
  BADF,
  INVAL,
  ISDIR,
  MFILE,
  NAMETOOLONG,
  NOENT,
  NOSYS,
  NOTDIR,
  NOTSUP,
  ROFS,
  SPIPE,
  NOTCAPABLE,
  RIGHTS_ALL,
  RIGHTS_READ_ONLY,
  MAX_IOVS,
  MAX_OPEN,
  MAX_PATH_BYTES,
  MAX_SUBSCRIPTIONS,
  MAX_RANDOM_BYTES,
} = runtime;
export type Wasi = InstanceType<typeof Wasi>;
