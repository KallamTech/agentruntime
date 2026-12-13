import { AIMessage, HumanMessage, type ToolMessage } from "@langchain/core/messages";
import { describe, expect, it } from "vitest";

import { type CodeLimits, type CodeResult, EXITED, type Sandbox, TIMEOUT, WasmSandbox } from "../src/code/index.js";
import {
  type CapabilityApproval,
  type CapabilityShelf,
  INPUT_FILE,
  MAKE_CAPABILITY,
  MAKE_TOOL,
  type MadeCapability,
  type MadeTool,
  type ToolApproval,
  toolmakerModule,
  type ToolShelf,
} from "../src/code/toolmaker.js";
import type { Configurable } from "../src/context.js";
import { createAgentRuntime } from "../src/graph.js";
import { Guide } from "../src/guidance.js";
import { isTool } from "../src/messages.js";
import { ModularTools } from "../src/modules.js";
import { pendingInterrupt } from "../src/runner.js";
import { Resume, type RunInput } from "../src/runtime.js";
import { makeHost, ScriptedChatModel, toolCall } from "../src/testing.js";
import { MemoryThreadStore } from "../src/threads.js";

const CONFIG = { configurable: { thread_id: "t1" } };
const wasm = new WasmSandbox();
const wasmReady = await wasm.available();
const ADD = "const { a, b } = JSON.parse(input.text('input.json')); console.log(a + b);";

class Shelf implements ToolShelf {
  tools: MadeTool[] = [];
  seen: Configurable[] = [];
  list(configurable: Configurable): MadeTool[] {
    this.seen.push(configurable);
    return [...this.tools];
  }
  save(_configurable: Configurable, made: MadeTool): void {
    this.tools = [...this.tools.filter((t) => t.name !== made.name), made];
  }
}

/** Adds `a` and `b` from the input, or does what `outcome` says. */
class FakeSandbox implements Sandbox {
  inputs: string[] = [];
  outcome: Partial<CodeResult> | null = null;
  run(_language: string, _code: string, _limits: CodeLimits, files?: ReadonlyMap<string, Uint8Array>) {
    const text = new TextDecoder().decode(files!.get(INPUT_FILE));
    this.inputs.push(text);
    const { a, b } = JSON.parse(text) as { a: number; b: number };
    return Promise.resolve({
      status: EXITED,
      exitCode: 0,
      stdout: `${a + b}\n`,
      stderr: "",
      truncated: false,
      ...this.outcome,
    } as CodeResult);
  }
}

const make = (args: Partial<Record<string, string>> = {}, id = "m1") =>
  toolCall(MAKE_TOOL, id, {
    name: "add_up",
    description: "Adds a and b.",
    language: "javascript",
    code: ADD,
    example: '{"a": 2, "b": 3}',
    ...args,
  });

async function drive(model: ScriptedChatModel, shelf: Shelf, sandbox: Sandbox, options = {}) {
  const host = makeHost(model, new ModularTools([toolmakerModule(sandbox, shelf, options)]));
  const runtime = createAgentRuntime(new MemoryThreadStore(), { host });
  const go = async (input: RunInput) => {
    for await (const _ of runtime.stream(input, CONFIG));
  };
  await go({ messages: [new HumanMessage("make me an adder")] });
  return { runtime, go, results: async () => toolResults(runtime) };
}

async function toolResults(runtime: ReturnType<typeof createAgentRuntime>): Promise<string[]> {
  const state = await runtime.getState(CONFIG);
  return (state.values.messages as ToolMessage[]).filter(isTool).map((m) => String(m.content));
}

describe("the toolmaker", () => {
  it("tries the program, asks the owner, keeps the tool and offers it in the same run", async () => {
    const shelf = new Shelf();
    const sandbox = new FakeSandbox();
    const model = new ScriptedChatModel({
      responses: [make(), toolCall("add_up", "u1", { input: '{"a": 40, "b": 2}' }), new AIMessage("It says 42.")],
    });
    const { runtime, go, results } = await drive(model, shelf, sandbox);
    const pause = (await pendingInterrupt(runtime, CONFIG)) as unknown as ToolApproval;
    expect(pause).toMatchObject({
      type: "tool_approval",
      prompt: 'Keep the tool "add_up"?',
      tool: { name: "add_up", description: "Adds a and b.", language: "javascript", code: ADD },
      example: '{"a":2,"b":3}',
      output: "5",
    });
    expect(shelf.tools).toEqual([]);

    await go(new Resume({ accepted: true }));
    expect(shelf.tools.map((t) => t.name)).toEqual(["add_up"]);
    expect(await results()).toEqual(["Made the tool add_up; it is ready to use now. Its trial printed:\n5", "42"]);
    expect(sandbox.inputs).toEqual(['{"a":2,"b":3}', '{"a":2,"b":3}', '{"a":40,"b":2}']);
    const last = (await runtime.getState(CONFIG)).values.messages.at(-1) as AIMessage;
    expect(last.content).toBe("It says 42.");
  });

  it("keeps nothing the owner declines, and passes on why", async () => {
    for (const [reply, said] of [
      [{ accepted: false, notes: "call it sum" }, "Not kept. The owner said: call it sum"],
      ["no thanks", "Not kept. The owner said: no thanks"],
      [null, "Not kept: the owner declined."],
    ] as const) {
      const shelf = new Shelf();
      const model = new ScriptedChatModel({ responses: [make(), new AIMessage("Fine.")] });
      const { go, results } = await drive(model, shelf, new FakeSandbox());
      await go(new Resume(reply));
      expect(shelf.tools).toEqual([]);
      expect(await results()).toEqual([said]);
    }
  });

  it("keeps a tool without asking when told not to ask, and replaces one of the same name", async () => {
    const shelf = new Shelf();
    shelf.tools = [{ name: "add_up", description: "old", language: "python", code: "print(0)" }];
    const model = new ScriptedChatModel({ responses: [make(), new AIMessage("Done.")] });
    const { runtime } = await drive(model, shelf, new FakeSandbox(), { approve: false, maxTools: 1 });
    expect(await pendingInterrupt(runtime, CONFIG)).toBeNull();
    expect(shelf.tools).toEqual([{ name: "add_up", description: "Adds a and b.", language: "javascript", code: ADD }]);
  });

  it("refuses bad names, descriptions, inputs, code and too many tools, and a trial that fails", async () => {
    const cases: [Partial<Record<string, string>>, string][] = [
      [{ name: "Add Up" }, 'The name "Add Up" is not allowed'],
      [{ name: MAKE_TOOL }, "There is already a tool called make_tool."],
      [{ name: "calc" }, "There is already a tool called calc."],
      [{ description: " " }, "Describe what the tool does in 1 to 500 characters."],
      [{ example: "[1]" }, "The input must be a JSON object."],
      [{ example: "{" }, "The input must be a JSON object."],
      [{ language: "ruby" }, "Unknown language ruby."],
      [{ code: " " }, "The code is empty."],
      [{ name: "another" }, "You have made 1 tools; the limit is 1."],
    ];
    for (const [args, error] of cases) {
      const shelf = new Shelf();
      shelf.tools = [{ name: "old_one", description: "x", language: "javascript", code: "1" }];
      const model = new ScriptedChatModel({ responses: [make(args), new AIMessage("Sorry.")] });
      const { results } = await drive(model, shelf, new FakeSandbox(), { reserved: ["calc"], maxTools: 1 });
      expect((await results())[0]).toContain(error);
      expect(shelf.tools.map((t) => t.name)).toEqual(["old_one"]);
    }
    const sandbox = new FakeSandbox();
    sandbox.outcome = { status: TIMEOUT, exitCode: null, stdout: "" };
    const shelf = new Shelf();
    const model = new ScriptedChatModel({ responses: [make(), new AIMessage("It hung.")] });
    const { results } = await drive(model, shelf, sandbox);
    expect((await results())[0]).toBe(
      "The tool was not made: its trial on the example did not end normally.\n[timed out after 10 s and was stopped]",
    );
    expect(shelf.tools).toEqual([]);
  });

  it("offers only the made tools it can run, and refuses a call whose input is not a JSON object", async () => {
    const shelf = new Shelf();
    shelf.tools = [
      { name: "add_up", description: "Adds.", language: "javascript", code: ADD },
      { name: "rubyist", description: "x", language: "ruby", code: "1" },
      { name: "BAD", description: "x", language: "javascript", code: "1" },
    ];
    const module = toolmakerModule(new FakeSandbox(), shelf, { languages: ["javascript"] });
    const tools = await module.build({ configurable: { thread_id: "x" } } as never);
    expect(tools.map((t) => t.name)).toEqual([MAKE_TOOL, "add_up"]);
    expect(tools[1]!.description).toContain("A tool you made with make_tool.");
    const model = new ScriptedChatModel({
      responses: [toolCall("add_up", "u1", { input: "five" }), new AIMessage("Oops.")],
    });
    const { results } = await drive(model, shelf, new FakeSandbox());
    expect((await results())[0]).toContain("The input must be a JSON object.");
    const objects = new ScriptedChatModel({
      responses: [
        toolCall(MAKE_TOOL, "m9", {
          name: "add_two",
          description: "Adds.",
          language: "javascript",
          code: ADD,
          example: { a: 1, b: 1 },
        }),
        toolCall("add_two", "u9", { input: { a: 3, b: 4 } }),
        new AIMessage("7."),
      ],
    });
    const given = await drive(objects, new Shelf(), new FakeSandbox(), { approve: false });
    expect((await given.results()).at(-1)).toBe("7");
    expect(module.labels[MAKE_TOOL]!({ name: "add_up" })).toBe("Making a tool: add_up");
  });

  it.skipIf(!wasmReady)(
    "a made tool runs for real in the WebAssembly sandbox",
    async () => {
      const shelf = new Shelf();
      const model = new ScriptedChatModel({
        responses: [
          make(),
          toolCall("add_up", "u1", { input: '{"a": 40, "b": 2}' }),
          make(
            {
              name: "py_add",
              language: "python",
              code: "import json\nd = json.load(open('/input/input.json'))\nprint(d['a'] * d['b'])",
            },
            "m2",
          ),
          toolCall("py_add", "u2", { input: '{"a": 6, "b": 7}' }),
          new AIMessage("Done."),
        ],
      });
      const { results } = await drive(model, shelf, wasm, { approve: false });
      expect(await results()).toEqual([
        "Made the tool add_up; it is ready to use now. Its trial printed:\n5",
        "42",
        "Made the tool py_add; it is ready to use now. Its trial printed:\n6",
        "42",
      ]);
    },
    60_000,
  );
});

class Capabilities implements CapabilityShelf {
  made: MadeCapability[] = [];
  list(): MadeCapability[] {
    return [...this.made];
  }
  save(_configurable: Configurable, made: MadeCapability): void {
    this.made = [...this.made.filter((c) => c.name !== made.name), made];
  }
}

const CHECK = {
  name: "check_supplier_price",
  description: "When the owner asks whether a supplier's price is fair.",
  instructions: "1. Search the web for the product's market price.\n2. Add up with add_up.",
  tools: ["web_search", "add_up"],
};

const makeCapability = (args: Record<string, unknown> = {}, id = "c1") =>
  toolCall(MAKE_CAPABILITY, id, { ...CHECK, ...args });

describe("capabilities", () => {
  const shelfWithAdder = () => {
    const shelf = new Shelf();
    shelf.tools = [{ name: "add_up", description: "Adds a and b.", language: "javascript", code: ADD }];
    return shelf;
  };

  it("asks the owner, keeps the capability and offers it as a guide in the same run", async () => {
    const capabilities = new Capabilities();
    const model = new ScriptedChatModel({
      responses: [
        makeCapability(),
        toolCall("load_guidance", "g1", { name: "check_supplier_price" }),
        new AIMessage("Ready."),
      ],
    });
    const { runtime, go, results } = await drive(model, shelfWithAdder(), new FakeSandbox(), {
      capabilities,
      reserved: ["web_search"],
    });
    const pause = (await pendingInterrupt(runtime, CONFIG)) as unknown as CapabilityApproval;
    expect(pause).toEqual({
      type: "capability_approval",
      prompt: 'Keep the capability "check_supplier_price"?',
      capability: CHECK,
    });
    expect(capabilities.made).toEqual([]);

    await go(new Resume({ accepted: true }));
    expect(capabilities.made).toEqual([CHECK]);
    expect(await results()).toEqual([
      "Made the capability check_supplier_price. When a job matches it, load it with load_guidance and follow it.",
      `${CHECK.instructions}\n\nTools this uses: web_search, add_up.`,
    ]);
  });

  it("refuses tools the agent doesn't have, bad names, a host guide's name and too many", async () => {
    const cases: [Record<string, unknown>, string][] = [
      [{ tools: ["web_search", "fly"] }, "You have no tool called fly. Make it first, or leave it out."],
      [{ name: "Check" }, 'The name "Check" is not allowed'],
      [{ name: "house_style" }, "There is already a guide called house_style."],
      [{ description: " " }, "Say when the capability applies"],
      [{ instructions: "x".repeat(4001) }, "Write the instructions in 1 to 4000 characters."],
      [{ name: "another_one" }, "You have made 1 capabilities; the limit is 1."],
    ];
    for (const [args, said] of cases) {
      const capabilities = new Capabilities();
      capabilities.made = [{ ...CHECK }];
      const model = new ScriptedChatModel({ responses: [makeCapability(args), new AIMessage("Hm.")] });
      const { results } = await drive(model, shelfWithAdder(), new FakeSandbox(), {
        capabilities,
        reserved: ["web_search"],
        maxCapabilities: 1,
        guides: { house_style: new Guide("Writing letters.", "Sign as the bakery.") },
      });
      expect((await results())[0]).toContain(said);
      expect(capabilities.made).toEqual([CHECK]);
    }
  });

  it("serves the host's guides and made capabilities from one load_guidance, and none without a shelf", async () => {
    const capabilities = new Capabilities();
    capabilities.made = [{ ...CHECK }];
    const tools = new ModularTools([
      toolmakerModule(new FakeSandbox(), new Shelf(), {
        capabilities,
        guides: { house_style: new Guide("Writing letters.", "Sign as the bakery.") },
      }),
    ]);
    const built = await tools.tools({ configurable: {}, store: null } as never);
    const names = built.tools.map((t) => t.name);
    expect(names).toEqual(["make_tool", "make_capability", "load_guidance"]);
    const guidance = built.tools.find((t) => t.name === "load_guidance")!;
    expect(guidance.description).toContain(
      "- check_supplier_price: When the owner asks whether a supplier's price is fair.",
    );
    expect(guidance.description).toContain("- house_style: Writing letters.");

    const bare = await new ModularTools([toolmakerModule(new FakeSandbox(), new Shelf())]).tools({
      configurable: {},
      store: null,
    } as never);
    expect(bare.tools.map((t) => t.name)).toEqual(["make_tool"]);

    const shelf = new Shelf();
    shelf.tools = [{ name: "add_up", description: "Adds a and b.", language: "javascript", code: ADD }];
    const given = await new ModularTools([
      toolmakerModule(new FakeSandbox(), shelf, { capabilities, making: false }),
    ]).tools({ configurable: {}, store: null } as never);
    expect(given.tools.map((t) => t.name)).toEqual(["add_up", "load_guidance"]);
  });

  it("keeps a made tool from taking load_guidance's name beside capabilities", async () => {
    const shelf = new Shelf();
    shelf.tools = [
      { name: "add_up", description: "Adds a and b.", language: "javascript", code: ADD },
      { name: "load_guidance", description: "x", language: "javascript", code: "1" },
    ];
    const capabilities = new Capabilities();
    capabilities.made = [{ ...CHECK }];
    const module = toolmakerModule(new FakeSandbox(), shelf, { capabilities, making: false });
    const tools = await module.build({ configurable: {} } as never);
    expect(tools.map((t) => t.name)).toEqual(["add_up", "load_guidance"]);
    expect(module.labels[MAKE_CAPABILITY]!({ name: true })).toBe("Making a capability: True");
  });
});

describe("the input", () => {
  it("is written as Python's json.dumps writes it", async () => {
    const sandbox = new FakeSandbox();
    const model = new ScriptedChatModel({
      responses: [make({ example: '{"b": 2.0, "a": 1.5, "x": 1e300}' }), new AIMessage("Done.")],
    });
    await drive(model, new Shelf(), sandbox, { approve: false });
    expect(sandbox.inputs).toEqual(['{"b":2,"a":1.5,"x":1e+300}']);
  });
});
