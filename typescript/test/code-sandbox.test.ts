import { copyFile, mkdtemp, readFile, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { AIMessage, HumanMessage } from "@langchain/core/messages";
import { describe, expect, it } from "vitest";

import { type Artifact, ArtifactError, defaultDir, PYTHON, QUICKJS } from "../src/code/artifacts.js";
import { check, HELLO, main } from "../src/code/cli.js";
import { CodeLimits, codeModule, type CodeResult, CRASHED, EXITED, formatResult, TIMEOUT } from "../src/code/core.js";
import { tree, type TreeDir, wasiRuntime } from "../src/code/wasi.js";
import { createAgentRuntime, MemoryThreadStore, ModularTools } from "../src/index.js";
import { makeHost, ScriptedChatModel, toolCall } from "../src/testing.js";
import {
  capMemory,
  checkModule,
  guest,
  guestMain,
  MemoryTooSmall,
  WasmSandbox,
  type WasmModule,
} from "../src/code/wasm.js";

interface Vector {
  name: string;
  language: string;
  code: string;
  limits?: Record<string, number>;
  files?: Record<string, string>;
  files_base64?: Record<string, string>;
  expect: { status: string; text: string };
}
interface Guest {
  name: string;
  wasm: string;
  limits?: Record<string, number>;
  files?: Record<string, string>;
  expect: { status: string; exit_code: number | null; stdout?: string };
}
interface Refused {
  name: string;
  error: string;
  wasm: string;
}

const CONFORMANCE = fileURLToPath(new URL("../../conformance/code/", import.meta.url));
const VECTORS = JSON.parse(await readFile(join(CONFORMANCE, "sandbox.json"), "utf8")) as Vector[];
const GUESTS = JSON.parse(await readFile(join(CONFORMANCE, "guests.json"), "utf8")) as {
  guests: Guest[];
  refused: Refused[];
};
const LIMITS = new CodeLimits();
const sandbox = new WasmSandbox();
const ready = await sandbox.available();
if (!ready && process.env.AGENTRUNTIME_CODE_REQUIRED) throw new Error(`the interpreters are not in ${defaultDir()}`);

const wasmApi = (globalThis as unknown as { WebAssembly: { compile(bytes: Uint8Array): Promise<WasmModule> } })
  .WebAssembly;
const decode = (base64: string): Uint8Array => new Uint8Array(Buffer.from(base64, "base64"));

function limitsOf(fields: Record<string, number> = {}): CodeLimits {
  return new CodeLimits({
    seconds: fields.seconds,
    memoryMb: fields.memory_mb,
    outputBytes: fields.output_bytes,
    codeChars: fields.code_chars,
  });
}

/** A sandbox whose "python" is `wasm`: what the host does with any module. */
function withGuest(wasm: Uint8Array): WasmSandbox {
  const box = new WasmSandbox();
  const internals = box as unknown as {
    module(artifact: Artifact, memoryMb: number): Promise<{ module: WasmModule; library: TreeDir }>;
  };
  internals.module = async (artifact, memoryMb) => {
    const compiled = await wasmApi.compile(capMemory(wasm, memoryMb * 16));
    checkModule(compiled, artifact);
    return { module: compiled, library: new Map() };
  };
  return box;
}

const utf8 = new TextEncoder();

function filesOf(given: {
  files?: Record<string, string>;
  files_base64?: Record<string, string>;
}): Record<string, Uint8Array> {
  return {
    ...Object.fromEntries(Object.entries(given.files ?? {}).map(([name, data]) => [name, utf8.encode(data)])),
    ...Object.fromEntries(Object.entries(given.files_base64 ?? {}).map(([name, data]) => [name, decode(data)])),
  };
}

describe.skipIf(!ready)("sandbox vectors", () => {
  it.each(VECTORS.map((vector) => [vector.name, vector] as const))("%s", async (_name, vector) => {
    const limits = limitsOf(vector.limits);

    const result = await sandbox.run(vector.language, vector.code, limits, filesOf(vector));

    expect(result.status).toBe(vector.expect.status);
    expect(formatResult(result, limits)).toBe(vector.expect.text);
  });
});

describe.skipIf(!ready)("fresh state", () => {
  it("keeps nothing of a Python run", async () => {
    const plant =
      "import builtins, sys\nbuiltins.planted = 1\nsys.modules['planted'] = sys\n" +
      "sys.path.insert(0, '/input')\nprint('planted')";
    const look =
      "import builtins, os, sys\n" +
      "print(hasattr(builtins, 'planted'), 'planted' in sys.modules, '/input' in sys.path)";

    const first = await sandbox.run("python", plant, LIMITS);
    const second = await sandbox.run("python", look, LIMITS);

    expect(first.stdout).toBe("planted\n");
    expect([second.exitCode, second.stdout]).toEqual([0, "False False False\n"]);
  });

  it("keeps nothing of a JavaScript run", async () => {
    await sandbox.run(
      "javascript",
      "globalThis.planted = 1; Object.prototype.planted = 1; console.log('planted')",
      LIMITS,
    );

    const second = await sandbox.run("typescript", "console.log(typeof planted, ({}).planted)", LIMITS);

    expect(second.stdout).toBe("undefined undefined\n");
  });
});

describe.skipIf(!ready)("runs together", () => {
  it("lets runs side by side neither see nor stop each other", async () => {
    const box = new WasmSandbox(undefined, { parallel: 3 });

    const results = await Promise.all([
      box.run("python", "while True: pass", new CodeLimits({ seconds: 0.5 })),
      box.run("python", "import time\ntime.sleep(1)\nprint('slow done')", new CodeLimits({ seconds: 5 })),
      box.run("javascript", "console.log('quick done')", LIMITS),
    ]);

    expect(results.map((r) => r.status)).toEqual([TIMEOUT, EXITED, EXITED]);
    expect(results.map((r) => r.stdout)).toEqual(["", "slow done\n", "quick done\n"]);
  });

  it("queues runs past the parallel limit", async () => {
    const box = new WasmSandbox(undefined, { parallel: 1 });
    await box.prepare(LIMITS);
    const started = Date.now();

    const results = await Promise.all([1, 2, 3].map(() => box.run("python", "import time\ntime.sleep(0.3)", LIMITS)));

    expect(results.every((r) => r.exitCode === 0)).toBe(true);
    expect(Date.now() - started).toBeGreaterThanOrEqual(900);
  });

  it("keeps the time limit", async () => {
    const started = Date.now();

    const result = await sandbox.run("javascript", "for (;;) {}", new CodeLimits({ seconds: 0.5 }));

    expect(result.status).toBe(TIMEOUT);
    expect(Date.now() - started).toBeGreaterThanOrEqual(500);
    expect(Date.now() - started).toBeLessThan(1500);
  });

  it("ends inside the guest on runaway recursion", async () => {
    const deep = "import sys\nsys.setrecursionlimit(10**8)\ndef f(n): return f(n + 1)\nf(0)";

    // Python's frames live in its memory, so deep recursion ends when that runs out: keep it small.
    const small = new CodeLimits({ memoryMb: 48 });
    const python = await sandbox.run("python", deep, small);
    const javascript = await sandbox.run("javascript", "function r() { return r() + 1 }\nr()", small);
    const after = await sandbox.run("python", "print('still here')", LIMITS);

    expect(python.status === CRASHED || python.exitCode === 1).toBe(true);
    expect(javascript.status === CRASHED || javascript.exitCode === 1).toBe(true);
    expect(after.stdout).toBe("still here\n");
  });
});

describe.skipIf(!ready)("review fixes", () => {
  it("keeps each run's own outcome when runs end together", async () => {
    const aligned = "import os, time\nt = time.time()\ntime.sleep(0.25 - (t % 0.25))\n";
    const box = new WasmSandbox(undefined, { parallel: 3 });

    for (let round = 0; round < 4; round++) {
      const results = await Promise.all([
        box.run("python", aligned + "os._exit(3)", LIMITS),
        box.run("python", aligned + "os._exit(99)", LIMITS),
        box.run("python", aligned + "raise ValueError('mine')", LIMITS),
      ]);

      expect(results.map((r) => [r.status, r.exitCode])).toEqual([
        [EXITED, 3],
        [EXITED, 99],
        [EXITED, 1],
      ]);
    }
  });

  it("does not run programs aborted while they waited", async () => {
    const box = new WasmSandbox(undefined, { parallel: 1 });
    await box.prepare(LIMITS);
    const controller = new AbortController();
    const runs = [1, 2, 3, 4, 5, 6].map(() =>
      box
        .run("python", "while True: pass", new CodeLimits({ seconds: 1 }), undefined, controller.signal)
        .catch(() => "aborted"),
    );
    setTimeout(() => controller.abort(new Error("stopped")), 200);
    await Promise.all(runs);
    const started = Date.now();

    expect((await box.run("python", "print('next')", LIMITS)).stdout).toBe("next\n");
    expect(Date.now() - started).toBeLessThan(2500);
  });

  it("ends a loop without host calls at its limit", async () => {
    const started = Date.now();

    const result = await sandbox.run("python", "while True: pass", new CodeLimits({ seconds: 3 }));

    expect(result.status).toBe(TIMEOUT);
    expect(Date.now() - started).toBeGreaterThanOrEqual(3000);
    expect(Date.now() - started).toBeLessThan(3600);
  });
});

describe.skipIf(!ready)("input files", () => {
  it("are the run's as they were when it was called, while it waited for a slot", async () => {
    const box = new WasmSandbox(undefined, { parallel: 1 });
    await box.prepare(LIMITS);
    const data = utf8.encode("request A");
    const busy = box.run("python", "import time\ntime.sleep(0.3)", LIMITS);
    const queued = box.run("python", "print(open('/input/a.txt').read())", LIMITS, { "a.txt": data });
    data.set(utf8.encode("request B"));

    await busy;

    expect((await queued).stdout).toBe("request A\n");
  });

  it("take only their own bytes, not the buffer they are a view of", async () => {
    const big = new Uint8Array(64 * 1048576).fill(120);

    const result = await sandbox.run("python", "print(len(open('/input/a.txt').read()))", LIMITS, {
      "a.txt": big.subarray(100, 110),
    });

    expect(result.stdout).toBe("10\n");
  });

  it("are given as a Map or an object, and are each run's own", async () => {
    const box = new WasmSandbox(undefined, { parallel: 4 });
    await box.prepare(LIMITS);
    const look = "import os\nprint(sorted(os.listdir('/input')), open('/input/who.txt').read())";

    const results = await Promise.all(
      [1, 2, 3, 4].map((n) =>
        box.run(
          "python",
          look,
          LIMITS,
          n % 2 ? new Map([["who.txt", utf8.encode(`run ${n}`)]]) : { "who.txt": utf8.encode(`run ${n}`) },
        ),
      ),
    );
    const after = await box.run("python", "import os\nprint(os.listdir('/input'))", LIMITS);

    expect(results.map((r) => r.stdout)).toEqual([1, 2, 3, 4].map((n) => `['who.txt'] run ${n}\n`));
    expect(after.stdout).toBe("[]\n");
  });

  it("keeps one library whatever the memory limit", async () => {
    const box = new WasmSandbox();
    await box.prepare(new CodeLimits({ memoryMb: 64 }));
    await box.prepare(new CodeLimits({ memoryMb: 128 }));
    const internals = box as unknown as { libraries: Map<string, unknown>; modules: Map<string, unknown> };

    expect([...internals.libraries.keys()].sort()).toEqual(["python", "quickjs"]);
    expect(internals.modules.size).toBe(4);
  });
});

describe.skipIf(!ready)("abort", () => {
  it("stops a running program and frees its slot", async () => {
    const box = new WasmSandbox(undefined, { parallel: 1 });
    await box.prepare(LIMITS);
    const controller = new AbortController();
    const started = Date.now();
    const run = box.run("python", "while True: pass", new CodeLimits({ seconds: 30 }), undefined, controller.signal);
    setTimeout(() => controller.abort(new Error("stopped by the user")), 200);

    await expect(run).rejects.toThrow("stopped by the user");
    expect(Date.now() - started).toBeLessThan(5000);
    expect((await box.run("python", "print('next')", LIMITS)).stdout).toBe("next\n");
  });

  it("does not start a program for a signal already aborted", async () => {
    const controller = new AbortController();
    controller.abort(new Error("already stopped"));

    await expect(sandbox.run("python", "print(1)", LIMITS, undefined, controller.signal)).rejects.toThrow(
      "already stopped",
    );
  });

  it("ends running programs on close", async () => {
    const box = new WasmSandbox();
    await box.prepare(LIMITS);
    const run = box.run("javascript", "for (;;) {}", new CodeLimits({ seconds: 30 }));
    setTimeout(() => box.close(), 200);

    expect((await run).status).toBe(CRASHED);
  });
});

describe("guests", () => {
  it.each(GUESTS.guests.map((g) => [g.name, g] as const))("%s", async (_name, g) => {
    const result = await withGuest(decode(g.wasm)).run("python", "", limitsOf(g.limits), filesOf(g));

    expect(result).toEqual<CodeResult>({
      status: g.expect.status,
      exitCode: g.expect.exit_code,
      stdout: g.expect.stdout ?? "",
      stderr: "",
      truncated: false,
    });
  });

  // The same program as the worker runs, called here so that coverage sees it.
  it.each(GUESTS.guests.filter((g) => g.name !== "loops").map((g) => [g.name, g] as const))(
    "%s, on this thread",
    async (_name, g) => {
      const limits = limitsOf(g.limits);
      let module: WasmModule;
      try {
        module = await wasmApi.compile(capMemory(decode(g.wasm), limits.memoryMb * 16));
      } catch (error) {
        expect(error).toBeInstanceOf(MemoryTooSmall);
        expect(g.expect.status).toBe(CRASHED);
        return;
      }
      const stdout = new SharedArrayBuffer(16);
      const meta = new SharedArrayBuffer(12);
      const messages: unknown[] = [];

      guestMain(wasiRuntime(), {
        workerData: {
          module,
          args: [],
          environment: [],
          stdin: new Uint8Array(),
          root: tree(Object.fromEntries(Object.entries(filesOf(g)).map(([name, data]) => [`input/${name}`, data]))),
          seconds: limits.seconds,
          stdout,
          stderr: new SharedArrayBuffer(16),
          meta,
        },
        parentPort: { postMessage: (message) => messages.push(message) },
      });

      expect(messages).toEqual([{ status: g.expect.status, exitCode: g.expect.exit_code }]);
      expect(new TextDecoder().decode(new Uint8Array(stdout).slice(0, new Int32Array(meta)[0]))).toBe(
        g.expect.stdout ?? "",
      );
    },
  );

  it.each(GUESTS.refused.map((g) => [g.name, g] as const))("refuses %s", async (_name, g) => {
    const compiled = await wasmApi.compile(decode(g.wasm));

    expect(() => checkModule(compiled, PYTHON)).toThrow(ArtifactError);
    expect(() => checkModule(compiled, PYTHON)).toThrow(g.error === "imports" ? "imports" : "does not export");
  });

  it("passes a compile error on and compiles again next time", async () => {
    const box = withGuest(Uint8Array.from([0, 0x61, 0x73, 0x6d, 1, 0, 0, 0, 5, 3, 1, 0, 1, 99, 99]));

    await expect(box.run("python", "", LIMITS)).rejects.toThrow();
    await expect(box.run("python", "", LIMITS)).rejects.toThrow();
  });
});

describe("capMemory", () => {
  const HEADER = [0, 0x61, 0x73, 0x6d, 1, 0, 0, 0];
  const TYPE = [1, 4, 1, 0x60, 0, 0];
  const EXPORT = [7, 10, 1, 6, 0x6d, 0x65, 0x6d, 0x6f, 0x72, 0x79, 2, 0];
  const module = (...memory: number[]): Uint8Array => Uint8Array.from([...HEADER, ...TYPE, ...memory, ...EXPORT]);

  it("adds a maximum to a memory without one", () => {
    expect([...capMemory(module(5, 3, 1, 0, 2), 300)]).toEqual([
      ...HEADER,
      ...TYPE,
      ...[5, 5, 1, 1, 2, 0xac, 0x02],
      ...EXPORT,
    ]);
  });

  it("lowers a maximum above the limit and keeps one below it", () => {
    expect([...capMemory(module(5, 6, 1, 1, 2, 0x80, 0x80, 0x04), 16)]).toEqual([
      ...HEADER,
      ...TYPE,
      ...[5, 4, 1, 1, 2, 16],
      ...EXPORT,
    ]);
    expect([...capMemory(module(5, 4, 1, 1, 2, 8), 16)]).toEqual([...module(5, 4, 1, 1, 2, 8)]);
  });

  it("gives a module V8 holds to the limit", async () => {
    const grows = GUESTS.guests.find((g) => g.name === "grows_past_limit") as Guest;

    await expect(wasmApi.compile(capMemory(decode(grows.wasm), 256))).resolves.toBeDefined();
  });

  it("refuses a memory that starts above the limit", () => {
    expect(() => capMemory(module(5, 3, 1, 0, 17), 16)).toThrow(MemoryTooSmall);
  });

  it.each([
    ["no memory", [...HEADER, ...TYPE, ...EXPORT], "declares no memory"],
    ["two memories", [...HEADER, 5, 5, 2, 0, 1, 0, 1], "unsupported memory"],
    ["a shared memory", [...HEADER, 5, 4, 1, 3, 1, 2], "unsupported memory"],
    ["a 64-bit memory", [...HEADER, 5, 3, 1, 4, 1], "unsupported memory"],
    ["an empty memory section", [...HEADER, 5, 1, 1], "unsupported memory"],
    ["not wasm", [1, 2, 3, 4, 5, 6, 7, 8, 9], "not a WebAssembly module"],
    ["too short", [0, 0x61, 0x73], "not a WebAssembly module"],
    ["a section past the end", [...HEADER, 1, 50, 0], "not a WebAssembly module"],
    ["an endless size", [...HEADER, 1, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80], "not a WebAssembly module"],
    ["a cut-off size", [...HEADER, 1, 0x80], "not a WebAssembly module"],
  ])("refuses %s", (_name, bytes, message) => {
    expect(() => capMemory(Uint8Array.from(bytes), 16)).toThrow(ArtifactError);
    expect(() => capMemory(Uint8Array.from(bytes), 16)).toThrow(message);
  });
});

describe.skipIf(!ready)("artifacts", () => {
  it("never runs a changed interpreter", async () => {
    const dir = await mkdtemp(join(tmpdir(), "agentruntime-code-"));
    for (const artifact of [PYTHON, QUICKJS]) {
      await copyFile(join(sandbox.directory, artifact.file), join(dir, artifact.file));
    }
    const quickjs = await readFile(join(dir, QUICKJS.file));
    quickjs[1000] = (quickjs[1000] as number) ^ 1;
    await writeFile(join(dir, QUICKJS.file), quickjs);
    const box = new WasmSandbox(dir);

    expect(await box.available()).toBe(true);
    await expect(box.run("javascript", "console.log(1)", LIMITS)).rejects.toThrow("not the pinned build");
    expect((await box.run("python", "print(1)", LIMITS)).stdout).toBe("1\n");
  });
});

describe("missing interpreters", () => {
  it("says so", async () => {
    const box = new WasmSandbox(await mkdtemp(join(tmpdir(), "agentruntime-code-")));

    expect(await box.available()).toBe(false);
    await expect(box.run("python", "print(1)", LIMITS)).rejects.toThrow("is missing");
    await expect(box.prepare(LIMITS)).rejects.toThrow("is missing");
  });
});

describe("guest setup", () => {
  const text = (bytes: Uint8Array | undefined): string => new TextDecoder().decode(bytes);

  it("gives Python its program on stdin", () => {
    const { artifact, args, environment, stdin } = guest("python", "print('é')");

    expect(artifact).toBe(PYTHON);
    expect(args.map(text)).toEqual(["python", "-I", "-u", "-B", "-"]);
    expect(environment.map(text)).toEqual(["NO_COLOR=1"]);
    expect(text(stdin)).toBe("print('é')");
  });

  it("adds the stripper before the prelude for TypeScript", () => {
    const js = guest("javascript", "1");
    const ts = guest("typescript", "1");

    expect(ts.artifact).toBe(QUICKJS);
    expect(js.args.slice(0, 5).map(text)).toEqual(["qjs", "--std", "--stack-size", "512", "-e"]);
    expect(text(js.args[5])).toContain("__strip");
    expect(js.args[5]?.length).toBeLessThan(3000);
    expect(ts.environment).toEqual([]);
    expect(text(ts.args[5]).endsWith("\n" + text(js.args[5]))).toBe(true);
    expect(ts.args[5]?.length).toBeGreaterThan(200_000);
    expect(text(ts.stdin)).toBe("1");
  });

  it("refuses an unknown language", () => {
    expect(() => guest("ruby", "puts 1")).toThrow("Unknown language ruby");
  });

  it("turns a lone surrogate into the replacement character", () => {
    expect(text(guest("python", "a\ud800b📄").stdin)).toBe("a�b📄");
  });
});

describe("cli", () => {
  function output() {
    const out: string[] = [];
    const err: string[] = [];
    return { out, err, io: { out: (line: string) => out.push(line), err: (line: string) => err.push(line) } };
  }

  it("prints the fetched paths", async () => {
    const { out, io } = output();

    const code = await main(["fetch", "--dir", "/x"], { ...io, fetch: async (dir) => [join(dir as string, "a.wasm")] });

    expect([code, out]).toEqual([0, [join("/x", "a.wasm")]]);
  });

  it("reports a failed fetch", async () => {
    const { err, io } = output();
    const fail = async (): Promise<string[]> => {
      throw new ArtifactError("not the pinned build");
    };

    expect(await main(["fetch"], { ...io, fetch: fail })).toBe(1);
    expect(err).toEqual(["not the pinned build"]);
  });

  it("passes other errors on", async () => {
    const fail = async (): Promise<string[]> => {
      throw new TypeError("network");
    };

    await expect(main(["fetch"], { ...output().io, fetch: fail })).rejects.toThrow("network");
  });

  it.each([[[]], [["run"]], [["fetch", "extra"]], [["--dir"]]])("explains its usage for %j", async (argv) => {
    const { err, io } = output();

    expect(await main(argv, io)).toBe(2);
    expect(err).toEqual(["usage: agentruntime-code fetch|check [--dir DIR]"]);
  });

  it("fails the check without interpreters", async () => {
    const { err, io } = output();

    expect(await main(["check", "--dir", await mkdtemp(join(tmpdir(), "agentruntime-code-"))], io)).toBe(1);
    expect(err[0]).toContain("is missing");
  });

  it.skipIf(!ready)("checks each language", async () => {
    const { out, io } = output();

    expect(await main(["check"], io)).toBe(0);
    expect(out).toEqual(["python: ok", "typescript: ok", "javascript: ok"]);
  });

  it.skipIf(!ready)("reports a wrong answer", async () => {
    const lines: string[] = [];
    const right = HELLO.python as string;
    HELLO.python = "print(41)";
    try {
      expect(await check(sandbox.directory, (line) => lines.push(line))).toBe(false);
    } finally {
      HELLO.python = right;
    }
    expect(lines[0]).toBe("python: 41");
  });
});

describe.skipIf(!ready)("in a turn", () => {
  it("runs real code", async () => {
    const model = new ScriptedChatModel({
      responses: [
        toolCall("run_code", "c1", {
          language: "python",
          code: "import datetime\nprint(datetime.date(2026, 1, 31) + datetime.timedelta(45))",
        }),
        toolCall("run_code", "c2", { language: "typescript", code: "const n: number = 6 * 7;\nn()" }),
        new AIMessage("Done."),
      ],
    });
    const host = makeHost(model, new ModularTools([codeModule(sandbox)]));
    const runtime = createAgentRuntime(new MemoryThreadStore(), { host });

    const values = await runtime.invoke(
      { messages: [new HumanMessage("When?")] },
      { configurable: { thread_id: "t" } },
    );

    expect(values.messages.filter((m) => m.getType() === "tool").map((m) => m.content)).toEqual([
      "2026-03-17",
      "[stderr]\nTypeError: not a function\n    at <eval> (<evalScript>:2:1)\n[exit code 1]",
    ]);
  });

  it("lets a turn's program read the run's files", async () => {
    const model = new ScriptedChatModel({
      responses: [
        toolCall("run_code", "c1", {
          language: "python",
          code: "print(open('/input/who.txt').read(), len(open('/input/rent.csv').readlines()))",
        }),
        toolCall("run_code", "c2", {
          language: "javascript",
          code: "console.log(input.list().join(), input.text('who.txt'))",
        }),
        new AIMessage("Done."),
      ],
    });
    const files = (configurable: Record<string, unknown>) => ({
      "who.txt": configurable.thread_id as string,
      "rent.csv": utf8.encode("month,amount\n2026-01,1200\n"),
    });
    const host = makeHost(model, new ModularTools([codeModule(sandbox, LIMITS, undefined, files)]));
    const runtime = createAgentRuntime(new MemoryThreadStore(), { host });

    const values = await runtime.invoke({ messages: [new HumanMessage("Who?")] }, { configurable: { thread_id: "t" } });

    expect(values.messages.filter((m) => m.getType() === "tool").map((m) => m.content)).toEqual([
      "t 2",
      "rent.csv,who.txt t",
    ]);
  });
});
