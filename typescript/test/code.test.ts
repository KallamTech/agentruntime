import { describe, expect, it } from "vitest";

import {
  checked,
  checkedFiles,
  CodeLimits,
  codeModule,
  type CodeResult,
  CRASHED,
  createRunCodeTool,
  EXITED,
  formatResult,
  formatSeconds,
  LANGUAGES,
  NO_OUTPUT,
  runCodeLabel,
  type Sandbox,
  TIMEOUT,
} from "../src/code/core.js";
import { withScope } from "../src/engine-context.js";
import type { ToolRequest } from "../src/host.js";
import { ModularTools } from "../src/modules.js";

const LIMITS = new CodeLimits();

function result(fields: Partial<CodeResult> = {}): CodeResult {
  return { status: EXITED, exitCode: 0, stdout: "", stderr: "", truncated: false, ...fields };
}

class RecordingSandbox implements Sandbox {
  runs: unknown[][] = [];
  files: unknown[] = [];
  async run(
    language: string,
    code: string,
    limits: CodeLimits,
    files?: ReadonlyMap<string, Uint8Array>,
    signal?: AbortSignal,
  ): Promise<CodeResult> {
    this.runs.push([language, code, limits, signal]);
    this.files.push(files ? Object.fromEntries(files) : files);
    return result({ stdout: "4\n" });
  }
}

const REQUEST = { configurable: {}, store: null, sources: [], effort: "thinking" } as unknown as ToolRequest;

describe("formatResult", () => {
  it("gives stdout alone", () => {
    expect(formatResult(result({ stdout: "a\nb\n" }), LIMITS)).toBe("a\nb");
  });

  it("says when nothing was printed", () => {
    expect(formatResult(result({ stdout: " \n\t\r\n" }), LIMITS)).toBe(NO_OUTPUT);
  });

  it("puts stderr under its heading", () => {
    expect(formatResult(result({ stdout: "out\n", stderr: "warn\n" }), LIMITS)).toBe("out\n[stderr]\nwarn");
  });

  it("drops only trailing whitespace", () => {
    expect(formatResult(result({ stdout: "  indented\n\n" }), LIMITS)).toBe("  indented");
    expect(formatResult(result({ stdout: "a\x0b\n" }), LIMITS)).toBe("a\x0b");
  });

  it("trims a long run of whitespace in one pass", () => {
    const spaces = " ".repeat(200_000);
    const started = Date.now();

    expect(formatResult(result({ stdout: spaces + "x" + spaces, stderr: spaces + "y" }), LIMITS)).toBe(
      spaces + "x\n[stderr]\n" + spaces + "y",
    );
    expect(Date.now() - started).toBeLessThan(500);
  });

  it("reports a nonzero exit", () => {
    expect(formatResult(result({ exitCode: 3, stderr: "Traceback\n" }), LIMITS)).toBe(
      "[stderr]\nTraceback\n[exit code 3]",
    );
  });

  it("reports a timeout", () => {
    const timedOut = result({ status: TIMEOUT, exitCode: null, stdout: "partial\n" });

    expect(formatResult(timedOut, new CodeLimits({ seconds: 2.5 }))).toBe(
      "partial\n[timed out after 2.5 s and was stopped]",
    );
  });

  it("names the memory limit on a crash", () => {
    expect(formatResult(result({ status: CRASHED, exitCode: null }), new CodeLimits({ memoryMb: 64 }))).toBe(
      "[crashed: the interpreter stopped. The usual cause is running out of memory " +
        "(limit 64 MB) or runaway recursion]",
    );
  });

  it("says output was cut before the status", () => {
    const cut = result({ exitCode: 1, stdout: "x", stderr: "y", truncated: true });

    expect(formatResult(cut, new CodeLimits({ outputBytes: 1 }))).toBe(
      "x\n[stderr]\ny\n[output cut: stdout and stderr are limited to 1 bytes each]\n[exit code 1]",
    );
  });

  it.each([
    [10, "10"],
    [0.5, "0.5"],
  ])("formats %s seconds", (seconds, text) => {
    expect(formatSeconds(seconds)).toBe(text);
  });
});

describe("checked", () => {
  it("passes a good call", () => {
    expect(() => checked("python", "print(1)", LIMITS, LANGUAGES)).not.toThrow();
  });

  it("refuses an unknown language", () => {
    expect(() => checked("ruby", "puts 1", LIMITS, LANGUAGES)).toThrow(
      "Unknown language ruby. Use one of: python, typescript, javascript.",
    );
  });

  it("refuses a language the module left out", () => {
    expect(() => checked("javascript", "1", LIMITS, ["python"])).toThrow("Use one of: python.");
  });

  it.each(["", "  \n\t", " 　"])("refuses empty code %j", (code) => {
    expect(() => checked("python", code, LIMITS, LANGUAGES)).toThrow("The code is empty.");
  });

  it("refuses code over the limit, counting code points", () => {
    expect(() => checked("python", "print(", new CodeLimits({ codeChars: 5 }), LANGUAGES)).toThrow(
      "The code is 6 characters; the limit is 5.",
    );
    expect(() => checked("python", "'📄📄'", new CodeLimits({ codeChars: 4 }), LANGUAGES)).not.toThrow();
  });
});

describe("checkedFiles", () => {
  const bytes = (value: string): Uint8Array => new TextEncoder().encode(value);

  it("takes none as no files", () => {
    expect(checkedFiles(null, LIMITS)).toEqual(new Map());
    expect(checkedFiles(undefined, LIMITS)).toEqual(new Map());
  });

  it("gives the files as bytes in name order, from an object or a Map", () => {
    const files = { "b.txt": "héllo", "a.bin": Uint8Array.from([0, 255]), "C.csv": bytes("x") };
    const expected = [
      ["C.csv", bytes("x")],
      ["a.bin", Uint8Array.from([0, 255])],
      ["b.txt", bytes("héllo")],
    ];

    expect([...checkedFiles(files, LIMITS)]).toEqual(expected);
    expect([...checkedFiles(new Map(Object.entries(files)), LIMITS)]).toEqual(expected);
  });

  it("sorts names by code point, whatever they look like", () => {
    const files = Object.fromEntries(["a", "9", "10", "2024", "007", "B"].map((name) => [name, ""]));

    expect([...checkedFiles(files, LIMITS).keys()]).toEqual(["007", "10", "2024", "9", "B", "a"]);
  });

  it("turns a lone surrogate in text into the replacement character", () => {
    expect(checkedFiles({ a: "x\ud800y" }, LIMITS).get("a")).toEqual(bytes("x\ufffdy"));
  });

  it.each([3, null, ["a"], 1.5, new ArrayBuffer(4)])("refuses a value that is neither bytes nor text: %j", (value) => {
    expect(() => checkedFiles({ a: value } as never, LIMITS)).toThrow('The input file "a" is neither bytes nor text.');
  });

  it("gives bytes of the run's own, not a view of the caller's buffer", () => {
    const big = new Uint8Array(4096).fill(120);
    const view = big.subarray(10, 16);

    const given = checkedFiles({ a: view }, LIMITS).get("a") as Uint8Array;
    big.fill(121);

    expect(given).toEqual(bytes("xxxxxx"));
    expect(given.buffer.byteLength).toBe(6);
  });

  it.each(["", ".hidden", "..", "a/b", "/etc/passwd", "a b", "é.txt", "a\n", "-x", "a".repeat(129), "a\0b"])(
    "refuses the name %j",
    (name) => {
      expect(() => checkedFiles({ [name]: "" }, LIMITS)).toThrow("is not allowed: use letters, digits");
    },
  );

  it("shows a refused name cut", () => {
    expect(() => checkedFiles({ ["é".repeat(500)]: "" }, LIMITS)).toThrow(`name "${"é".repeat(64)}" is not allowed`);
    expect(() => checkedFiles(new Map([[3, ""]]) as never, LIMITS)).toThrow('name "3" is not allowed');
  });

  it.each(["a", "A1", "report.final_v2-1.csv", "9", "a".repeat(128)])("allows the name %j", (name) => {
    expect([...checkedFiles({ [name]: "" }, LIMITS).keys()]).toEqual([name]);
  });

  it("refuses too many files", () => {
    expect(() => checkedFiles({ a: "", b: "", c: "" }, new CodeLimits({ inputFiles: 2 }))).toThrow(
      "There are 3 input files; the limit is 2.",
    );
  });

  it("refuses too many bytes in all", () => {
    const limits = new CodeLimits({ inputBytes: 6 });

    expect(() => checkedFiles({ a: bytes("1234"), b: "é1" }, limits)).toThrow(
      "The input files are 7 bytes in all; the limit is 6.",
    );
    expect(checkedFiles({ a: bytes("1234"), b: "56" }, limits).size).toBe(2);
  });
});

describe("run_code", () => {
  it("gives the run's files to the sandbox, asked at each call", async () => {
    const sandbox = new RecordingSandbox();
    let asked = 0;
    const tool = createRunCodeTool(sandbox, LIMITS, LANGUAGES, () => {
      asked++;
      return { "b.txt": "two", "a.txt": new TextEncoder().encode("one") };
    });

    await tool.invoke({ language: "python", code: "1" });
    await tool.invoke({ language: "python", code: "2" });

    const given = { "a.txt": new TextEncoder().encode("one"), "b.txt": new TextEncoder().encode("two") };
    expect(sandbox.files).toEqual([given, given]);
    expect(asked).toBe(2);
  });

  it("awaits the files, and takes none as no files", async () => {
    const sandbox = new RecordingSandbox();

    await createRunCodeTool(sandbox, LIMITS, LANGUAGES, async () => null).invoke({ language: "python", code: "1" });
    await createRunCodeTool(sandbox).invoke({ language: "python", code: "1" });

    expect(sandbox.files).toEqual([{}, {}]);
  });

  it("fails the call for files that can't be given, and doesn't ask for a refused call", async () => {
    const sandbox = new RecordingSandbox();
    const bad = createRunCodeTool(sandbox, LIMITS, LANGUAGES, () => ({ "../x": "" }));
    const unasked = createRunCodeTool(sandbox, LIMITS, LANGUAGES, () => {
      throw new Error("asked");
    });

    await expect(bad.invoke({ language: "python", code: "1" })).rejects.toThrow("is not allowed");
    await expect(unasked.invoke({ language: "bash", code: "ls" })).rejects.toThrow("Unknown language");
    expect(sandbox.runs).toEqual([]);
  });

  it("runs the code and formats the result", async () => {
    const sandbox = new RecordingSandbox();
    const limits = new CodeLimits({ seconds: 3 });
    const tool = createRunCodeTool(sandbox, limits);

    expect(await tool.invoke({ language: "python", code: "print(2 + 2)" })).toBe("4");
    expect(sandbox.runs).toEqual([["python", "print(2 + 2)", limits, undefined]]);
  });

  it("passes the run's abort signal to the sandbox", async () => {
    const sandbox = new RecordingSandbox();
    const controller = new AbortController();

    await withScope({ signal: controller.signal }, () =>
      createRunCodeTool(sandbox).invoke({ language: "python", code: "1" }),
    );

    expect(sandbox.runs[0]?.[3]).toBe(controller.signal);
  });

  it("never hands a refused call to the sandbox", async () => {
    const sandbox = new RecordingSandbox();

    await expect(createRunCodeTool(sandbox).invoke({ language: "bash", code: "ls" })).rejects.toThrow(
      "Unknown language",
    );
    expect(sandbox.runs).toEqual([]);
  });

  it("describes itself", () => {
    const tool = createRunCodeTool(new RecordingSandbox());

    expect(tool.name).toBe("run_code");
    expect(tool.description).toContain("no network");
    expect(tool.description).toContain("/input");
  });
});

describe("codeModule", () => {
  it("offers run_code with no policy", async () => {
    const provider = new ModularTools([codeModule(new RecordingSandbox())]);

    const tools = await provider.tools(REQUEST);

    expect(tools.tools.map((t) => t.name)).toEqual(["run_code"]);
    expect(tools.modules).toEqual({ run_code: "code" });
    expect([...(tools.external ?? [])]).toEqual([]);
    expect(Object.values(provider.policy).every((names) => (names as Set<string>).size === 0)).toBe(true);
  });

  it("asks for files with the run's keys", async () => {
    const sandbox = new RecordingSandbox();
    const module = codeModule(sandbox, LIMITS, LANGUAGES, (configurable) => ({
      "who.txt": configurable.user_id as string,
    }));
    const [tool] = await module.build({ ...REQUEST, configurable: { user_id: "u1" } });

    await tool?.invoke({ language: "python", code: "1" });

    expect(sandbox.files).toEqual([{ "who.txt": new TextEncoder().encode("u1") }]);
  });

  it.each([[["run_code"]], [["calc", "run_code"]]])(
    "refuses input files with a guard that calls run_code content-free: %j",
    async (free) => {
      const host = { guard: { contentFree: new Set(free) } };
      const request = { ...REQUEST, host } as unknown as ToolRequest;
      const withFiles = codeModule(new RecordingSandbox(), LIMITS, LANGUAGES, () => ({}));

      expect(() => withFiles.build(request)).toThrow("take run_code out of the guard's contentFree");
      expect(await codeModule(new RecordingSandbox()).build(request)).toHaveLength(1);
    },
  );

  it.each([{ guard: { contentFree: new Set(["calc"]) } }, { guard: null }, null])(
    "builds with input files beside %j",
    async (host) => {
      const request = { ...REQUEST, host } as unknown as ToolRequest;

      expect(await codeModule(new RecordingSandbox(), LIMITS, LANGUAGES, () => ({})).build(request)).toHaveLength(1);
    },
  );

  it("narrows the tool to its languages", async () => {
    const [tool] = await codeModule(new RecordingSandbox(), LIMITS, ["python"]).build(REQUEST);

    await expect(tool?.invoke({ language: "typescript", code: "1" })).rejects.toThrow("Unknown language typescript");
  });

  it.each([[[]], [["python", "ruby"]]])("refuses languages %j", (languages) => {
    expect(() => codeModule(new RecordingSandbox(), LIMITS, languages)).toThrow("languages must be among");
  });

  it.each([
    [{ language: "python" }, "Running Python code"],
    [{ language: "typescript" }, "Running TypeScript code"],
    [{ language: "javascript" }, "Running JavaScript code"],
    [{ language: "ruby" }, "Running code"],
    [{ language: "constructor" }, "Running code"],
    [{ language: ["python"] }, "Running code"],
    [{}, "Running code"],
    ["python", "Running code"],
    [null, "Running code"],
  ])("labels %j", (args, label) => {
    expect(runCodeLabel(args)).toBe(label);
    expect(new ModularTools([codeModule(new RecordingSandbox())]).label("run_code", args)).toBe(label);
  });
});
