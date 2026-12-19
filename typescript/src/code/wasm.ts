// `WasmSandbox`: the built-in sandbox (SPEC §24.2), on Node's own WebAssembly.
//
// A run is one fresh instance of a pinned interpreter build, in a worker thread of its
// own. Its only imports are the calls in `wasi.ts`, so it has no filesystem, network,
// environment or process to reach, and nothing it does outlives it.

import { join } from "node:path";
import { Worker } from "node:worker_threads";

import { abortReason } from "../engine-context.js";
import {
  type Artifact,
  ArtifactError,
  defaultDir,
  exists,
  load,
  PYTHON,
  QUICKJS,
  script,
  unpacked,
} from "./artifacts.js";
import { type CodeLimits, type CodeResult, CRASHED, EXITED, TIMEOUT } from "./core.js";
import { tree, type TreeDir, WASI_MODULE, wasiRuntime } from "./wasi.js";

export const PYTHON_ARGS: readonly string[] = ["python", "-I", "-u", "-B", "-"];
// The stack limit is QuickJS's own, in KiB: reached before any host's, so runaway recursion is the
// same catchable error everywhere.
export const QUICKJS_ARGS: readonly string[] = ["qjs", "--std", "--stack-size", "512", "-e"];

// Node's WebAssembly, typed here: the project's libs leave the DOM's declarations out.
export interface WasmModule {
  readonly wasmModule?: never;
}
interface WasmMemory {
  readonly buffer: ArrayBuffer;
}
interface WasmApi {
  compile(bytes: Uint8Array): Promise<WasmModule>;
  Module: {
    imports(module: WasmModule): { module: string; name: string; kind: string }[];
    exports(module: WasmModule): { name: string; kind: string }[];
  };
  Instance: new (
    module: WasmModule,
    imports: Record<string, Record<string, unknown>>,
  ) => { exports: Record<string, unknown> };
}
const wasm = (globalThis as unknown as { WebAssembly: WasmApi }).WebAssembly;

const PAGE_BYTES = 65536;
const MEMORY_SECTION = 5;
/** How long past its time limit a run that makes no host call may go before its worker is ended. */
const GRACE_MS = 250;

const encoder = new TextEncoder();

/** Python colours its tracebacks for a terminal unless told not to. */
export const PYTHON_ENVIRONMENT: readonly string[] = ["NO_COLOR=1"];
export const INPUT_DIR = "input";

export interface Guest {
  artifact: Artifact;
  args: Uint8Array[];
  environment: Uint8Array[];
  stdin: Uint8Array;
}

/** The interpreter, its arguments, its environment and its stdin for one program. */
export function guest(language: string, code: string): Guest {
  const encoded = (list: readonly string[]): Uint8Array[] => list.map((item) => encoder.encode(item));
  if (language === "python") {
    return {
      artifact: PYTHON,
      args: encoded(PYTHON_ARGS),
      environment: encoded(PYTHON_ENVIRONMENT),
      stdin: encoder.encode(code),
    };
  }
  let prelude = script("prelude.js");
  if (language === "typescript") prelude = script("ts_strip.js") + "\n" + prelude;
  else if (language !== "javascript") throw new Error(`Unknown language ${language}.`);
  return {
    artifact: QUICKJS,
    args: encoded([...QUICKJS_ARGS, prelude]),
    environment: [],
    stdin: encoder.encode(code),
  };
}

export class MemoryTooSmall extends Error {}

function leb(bytes: Uint8Array, at: number): [number, number] {
  let value = 0;
  for (let shift = 0; shift < 35; shift += 7) {
    const byte = bytes[at++];
    if (byte === undefined) break;
    value += (byte & 0x7f) * 2 ** shift;
    if (!(byte & 0x80)) return [value, at];
  }
  throw new ArtifactError("not a WebAssembly module");
}

function encodeLeb(value: number): number[] {
  const out: number[] = [];
  do {
    const byte = value % 128;
    value = Math.floor(value / 128);
    out.push(value ? byte | 0x80 : byte);
  } while (value);
  return out;
}

/**
 * The module with its memory limited to `pages` 64 KiB pages. V8 has no limit of its own
 * per instance, so the limit is written into the module: growth past it fails in the guest.
 */
export function capMemory(bytes: Uint8Array, pages: number): Uint8Array {
  if (bytes.length < 8 || bytes[0] !== 0 || bytes[1] !== 0x61 || bytes[2] !== 0x73 || bytes[3] !== 0x6d) {
    throw new ArtifactError("not a WebAssembly module");
  }
  let at = 8;
  while (at < bytes.length) {
    const id = bytes[at] as number;
    const [size, body] = leb(bytes, at + 1);
    if (body + size > bytes.length) throw new ArtifactError("not a WebAssembly module");
    if (id !== MEMORY_SECTION) {
      at = body + size;
      continue;
    }
    const [count, first] = leb(bytes, body);
    const flags = bytes[first];
    if (count !== 1 || flags === undefined || flags > 1) throw new ArtifactError("unsupported memory declaration");
    const [initial, afterInitial] = leb(bytes, first + 1);
    let max = pages;
    if (flags === 1) max = Math.min(max, leb(bytes, afterInitial)[0]);
    if (initial > max) throw new MemoryTooSmall();
    const section = [1, 1, ...encodeLeb(initial), ...encodeLeb(max)];
    const head = [MEMORY_SECTION, ...encodeLeb(section.length), ...section];
    const out = new Uint8Array(at + head.length + bytes.length - (body + size));
    out.set(bytes.subarray(0, at));
    out.set(head, at);
    out.set(bytes.subarray(body + size), at + head.length);
    return out;
  }
  throw new ArtifactError("the module declares no memory");
}

/** A guest may import the WASI functions and nothing else. */
export function checkModule(module: WasmModule, artifact: Artifact): void {
  for (const item of wasm.Module.imports(module)) {
    if (item.module !== WASI_MODULE || item.kind !== "function") {
      throw new ArtifactError(`${artifact.file} imports ${item.module}.${item.name}`);
    }
  }
  const exported = new Map(wasm.Module.exports(module).map((item) => [item.name, item.kind]));
  if (exported.get("memory") !== "memory" || exported.get("_start") !== "function") {
    throw new ArtifactError(`${artifact.file} does not export memory and _start`);
  }
}

interface GuestData {
  module: WasmModule;
  args: Uint8Array[];
  environment: Uint8Array[];
  stdin: Uint8Array;
  root: TreeDir;
  seconds: number;
  stdout: SharedArrayBuffer;
  stderr: SharedArrayBuffer;
  meta: SharedArrayBuffer;
}

interface WorkerThreads {
  workerData: GuestData;
  parentPort: { postMessage(message: unknown): void };
}

/**
 * The worker's whole program. Like `wasiRuntime`, it refers to nothing outside itself:
 * the worker is started from its source.
 */
export function guestMain(runtime: ReturnType<typeof wasiRuntime>, threads: WorkerThreads): void {
  const data = threads.workerData;
  const api = (globalThis as unknown as { WebAssembly: WasmApi }).WebAssembly;
  const sleeper = new Int32Array(new SharedArrayBuffer(4));
  const monotonic = (): number => performance.now() / 1000;
  const wasi = new runtime.Wasi({
    args: data.args,
    environment: data.environment,
    stdin: data.stdin,
    root: data.root,
    streams: {
      stdout: new Uint8Array(data.stdout),
      stderr: new Uint8Array(data.stderr),
      meta: new Int32Array(data.meta),
    },
    deadline: monotonic() + data.seconds,
    monotonic,
    realtimeMs: () => Date.now(),
    sleep: (seconds) => {
      Atomics.wait(sleeper, 0, 0, seconds * 1000);
    },
    random: (length) => {
      const out = new Uint8Array(length);
      for (let at = 0; at < length; at += 65536) {
        crypto.getRandomValues(out.subarray(at, Math.min(length, at + 65536)));
      }
      return out;
    },
  });
  let memory: WasmMemory | undefined;
  const guestMemory = {
    read(pointer: number, length: number): Uint8Array {
      return new Uint8Array((memory as WasmMemory).buffer, pointer, length).slice();
    },
    write(pointer: number, bytes: Uint8Array): void {
      new Uint8Array((memory as WasmMemory).buffer, pointer, bytes.length).set(bytes);
    },
  };
  const imports: Record<string, (...args: unknown[]) => number> = {};
  for (const item of api.Module.imports(data.module)) {
    imports[item.name] = (...args) => wasi.call(item.name, guestMemory, args);
  }
  let status = "exited";
  let exitCode: number | null = 0;
  let instance: { exports: Record<string, unknown> };
  try {
    instance = new api.Instance(data.module, { wasi_snapshot_preview1: imports });
  } catch (error) {
    // The interpreter didn't start (its memory couldn't be had, say): nothing of the program ran.
    threads.parentPort.postMessage({ status: "unstarted", exitCode: null, reason: String(error) });
    return;
  }
  try {
    memory = instance.exports.memory as WasmMemory;
    (instance.exports._start as () => void)();
  } catch (error) {
    if (error instanceof runtime.ProcExit) {
      exitCode = error.code;
    } else {
      status = error instanceof runtime.DeadlinePassed ? "timeout" : "crashed";
      exitCode = null;
    }
  }
  threads.parentPort.postMessage({ status, exitCode });
}

// `__name` is the one helper a bundler may leave in a function's source (esbuild's keepNames).
export const WORKER_SOURCE =
  "const __name = (target) => target;\n" +
  `(${guestMain.toString()})((${wasiRuntime.toString()})(), require("node:worker_threads"));`;

/** A run whose interpreter never started: tried once more, then told as a crash with its reason. */
const UNSTARTED = "unstarted";

interface Loaded {
  module: WasmModule;
  library: TreeDir;
}

/**
 * `files` over one block of shared memory, so that handing them to each run's worker
 * copies nothing.
 */
function shared(files: Readonly<Record<string, Uint8Array>>): Record<string, Uint8Array> {
  const total = Object.values(files).reduce((sum, data) => sum + data.length, 0);
  const block = new Uint8Array(new SharedArrayBuffer(total));
  const out: Record<string, Uint8Array> = {};
  let at = 0;
  for (const [name, data] of Object.entries(files)) {
    block.set(data, at);
    out[name] = block.subarray(at, at + data.length);
    at += data.length;
  }
  return out;
}

export interface WasmSandboxOptions {
  /** How many programs run at once; the rest wait. */
  parallel?: number;
}

/** Runs programs in the pinned interpreters under `directory`, `parallel` at a time. */
export class WasmSandbox {
  readonly directory: string;
  private readonly parallel: number;
  private running = 0;
  private readonly waiting: (() => void)[] = [];
  /** Per interpreter and memory limit: its compiled module, and the tree of files it reads. */
  private readonly modules = new Map<string, Promise<Loaded>>();
  private readonly libraries = new Map<string, TreeDir>();
  private readonly workers = new Set<Worker>();

  constructor(directory: string = defaultDir(), options: WasmSandboxOptions = {}) {
    this.directory = directory;
    this.parallel = options.parallel ?? 2;
  }

  async available(): Promise<boolean> {
    const found = await Promise.all([PYTHON, QUICKJS].map((artifact) => exists(join(this.directory, artifact.file))));
    return found.every(Boolean);
  }

  /** Checks and compiles both interpreters ahead of the first run. */
  async prepare(limits: CodeLimits): Promise<void> {
    for (const artifact of [PYTHON, QUICKJS]) await this.module(artifact, limits.memoryMb);
  }

  /** One program; `files` are what it may read under `/input`, by name. */
  async run(
    language: string,
    code: string,
    limits: CodeLimits,
    files?: ReadonlyMap<string, Uint8Array> | Readonly<Record<string, Uint8Array>>,
    signal?: AbortSignal,
  ): Promise<CodeResult> {
    const program = guest(language, code);
    // Taken now, into memory shared with the run's worker: what the files hold later, while
    // the run waits for a slot, is not the run's, and handing them over copies nothing.
    const given = files instanceof Map ? [...files] : Object.entries(files ?? {});
    const input = tree(shared(Object.fromEntries(given.map(([name, data]) => [`${INPUT_DIR}/${name}`, data]))));
    await this.acquire();
    try {
      if (signal?.aborted) throw abortReason(signal);
      let loaded: Loaded;
      try {
        loaded = await this.module(program.artifact, limits.memoryMb);
      } catch (error) {
        if (error instanceof MemoryTooSmall) {
          return { status: CRASHED, exitCode: null, stdout: "", stderr: "", truncated: false };
        }
        throw error;
      }
      // The interpreter's own files are shared between runs and never change; the run's
      // input files are its own.
      const root: TreeDir = new Map(
        [...loaded.library, [INPUT_DIR, input.get(INPUT_DIR) ?? new Map()] as const].sort(([a], [b]) =>
          a < b ? -1 : a > b ? 1 : 0,
        ),
      );
      let result = await this.execute(loaded.module, program, root, limits, signal);
      if (result.status === UNSTARTED) {
        // Nothing of the program ran: once more, with the interpreter compiled afresh, after a
        // moment (the memory a run that just ended held is given back by then).
        this.modules.delete(`${program.artifact.name}:${limits.memoryMb}`);
        await new Promise((resolve) => setTimeout(resolve, 500));
        if (signal?.aborted) throw abortReason(signal);
        const again = await this.module(program.artifact, limits.memoryMb);
        // Stopped while it compiled: not run.
        if (signal?.aborted) throw abortReason(signal);
        result = await this.execute(again.module, program, root, limits, signal);
      }
      if (result.status === UNSTARTED) {
        return {
          ...result,
          status: CRASHED,
          stderr: `The sandbox could not start the interpreter, so nothing of the program ran: ${result.stderr}`,
        };
      }
      return result;
    } finally {
      this.release();
    }
  }

  /** Ends the runs still going. */
  close(): void {
    for (const worker of this.workers) void worker.terminate();
  }

  private async acquire(): Promise<void> {
    if (this.running < this.parallel) {
      this.running++;
      return;
    }
    await new Promise<void>((resolve) => this.waiting.push(resolve));
  }

  private release(): void {
    const next = this.waiting.shift();
    if (next) next();
    else this.running--;
  }

  private module(artifact: Artifact, memoryMb: number): Promise<Loaded> {
    const key = `${artifact.name}:${memoryMb}`;
    let loaded = this.modules.get(key);
    if (!loaded) {
      loaded = (async () => {
        const { wasm: interpreter, files } = unpacked(artifact, await load(artifact, this.directory));
        const pages = Math.floor((memoryMb * 1048576) / PAGE_BYTES);
        const compiled = await wasm.compile(capMemory(interpreter, pages));
        checkModule(compiled, artifact);
        // One library per interpreter, whatever the memory limit it is compiled for.
        let library = this.libraries.get(artifact.name);
        if (!library) {
          library = tree(shared(files));
          this.libraries.set(artifact.name, library);
        }
        return { module: compiled, library };
      })();
      this.modules.set(key, loaded);
      loaded.catch(() => this.modules.delete(key));
    }
    return loaded;
  }

  private execute(
    module: WasmModule,
    program: Guest,
    root: TreeDir,
    limits: CodeLimits,
    signal: AbortSignal | undefined,
  ): Promise<CodeResult> {
    const stdout = new SharedArrayBuffer(limits.outputBytes);
    const stderr = new SharedArrayBuffer(limits.outputBytes);
    const meta = new SharedArrayBuffer(12);
    const data: GuestData = {
      module,
      args: program.args,
      environment: program.environment,
      stdin: program.stdin,
      root,
      seconds: limits.seconds,
      stdout,
      stderr,
      meta,
    };
    const worker = new Worker(WORKER_SOURCE, {
      eval: true,
      workerData: data,
      env: {},
      execArgv: [],
      argv: [],
      name: "agentruntime-code",
      resourceLimits: { maxOldGenerationSizeMb: 64, maxYoungGenerationSizeMb: 16 },
    });
    this.workers.add(worker);
    const decoder = new TextDecoder("utf-8", { ignoreBOM: true });
    return new Promise<CodeResult>((resolve, reject) => {
      let settled = false;
      let started = false;
      // The run is over for its caller only once its worker is gone, so its slot never
      // overlaps the next run's.
      const settle = (then: () => void): void => {
        if (settled) return;
        settled = true;
        clearTimeout(timer);
        signal?.removeEventListener("abort", onAbort);
        this.workers.delete(worker);
        void worker.terminate().then(then, then);
      };
      const finish = (status: string, exitCode: number | null, reason = ""): void => {
        settle(() => {
          const [outLength, errLength, truncated] = new Int32Array(meta);
          resolve({
            status,
            exitCode,
            stdout: decoder.decode(new Uint8Array(stdout).slice(0, outLength)),
            // An interpreter that never started: why, in its place.
            stderr:
              status === UNSTARTED ? reason.slice(0, 500) : decoder.decode(new Uint8Array(stderr).slice(0, errLength)),
            truncated: truncated === 1,
          });
        });
      };
      const onAbort = (): void => settle(() => reject(abortReason(signal as AbortSignal)));
      const timer = setTimeout(() => finish(TIMEOUT, null), limits.seconds * 1000 + GRACE_MS);
      worker.once("message", (message: { status: string; exitCode: number | null; reason?: string }) => {
        const status = [EXITED, TIMEOUT, UNSTARTED].includes(message.status) ? message.status : CRASHED;
        finish(status, message.exitCode, String(message.reason ?? ""));
      });
      // A worker that fails before the guest starts (it couldn't be made, say) ran nothing either.
      worker.once("error", (error) => finish(started ? CRASHED : UNSTARTED, null, String(error)));
      worker.once("online", () => (started = true));
      worker.once("exit", () => finish(CRASHED, null));
      signal?.addEventListener("abort", onAbort, { once: true });
    });
  }
}
