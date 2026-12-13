import { AIMessage, type BaseMessage, HumanMessage, type ToolMessage } from "@langchain/core/messages";
import { tool } from "@langchain/core/tools";
import { describe, expect, it, vi } from "vitest";
import { z } from "zod";

import { CitationFormat } from "../src/citations.js";
import type * as Compaction from "../src/compaction.js";
import { findCutPoint } from "../src/compaction.js";
import { RunContext } from "../src/context.js";
import type * as EngineContext from "../src/engine-context.js";
import { sleep } from "../src/engine-context.js";
import { createAgentRuntime } from "../src/graph.js";
import {
  EngineLimits,
  type EngineHost,
  type EngineTool,
  type Enhancement,
  type Exposure,
  type ToolGuard,
  ToolPolicy,
} from "../src/host.js";
import { isSystem, isTool, toJson } from "../src/messages.js";
import { compactMessages } from "../src/nodes/compact.js";
import { pendingInterrupt } from "../src/runner.js";
import { interrupt, perRun, Resume, type RunInput } from "../src/runtime.js";
import { makeHost, RecordingRunStore, ScriptedChatModel, StaticTools, toolCall } from "../src/testing.js";
import { MemoryThreadStore } from "../src/threads.js";
import { createAskUserTool } from "../src/tools/ask-user.js";
import { createCalcTool } from "../src/tools/calc.js";

vi.mock("../src/engine-context.js", async (importOriginal) => {
  const actual = await importOriginal<typeof EngineContext>();
  return { ...actual, sleep: vi.fn(actual.sleep) };
});

vi.mock("../src/compaction.js", async (importOriginal) => {
  const actual = await importOriginal<typeof Compaction>();
  return { ...actual, findCutPoint: vi.fn(actual.findCutPoint) };
});

type Json = Record<string, unknown>;

function config(thread = "t1", configurable: Json = {}) {
  return { configurable: { thread_id: thread, ...configurable } };
}

function turn(text: string) {
  return { messages: [new HumanMessage(text)] };
}

function makeTool(name: string, schema: z.ZodObject<z.ZodRawShape>, fn: (input: Json) => unknown): EngineTool {
  return tool(async (input: Json) => fn(input) as string, { name, description: name, schema }) as unknown as EngineTool;
}

const lookup = makeTool(
  "lookup",
  z.object({ query: z.string() }),
  ({ query }) => `[Document 7, Page 2] notes about ${String(query)}`,
);

function toolMessages(messages: BaseMessage[]): ToolMessage[] {
  return messages.filter(isTool);
}

async function run(host: EngineHost, state: RunInput, cfg: { configurable: Json }, threads?: MemoryThreadStore) {
  const runtime = createAgentRuntime(threads ?? new MemoryThreadStore(), { host });
  const custom: Json[] = [];
  for await (const [kind, payload] of runtime.stream(state, cfg)) {
    if (kind === "custom") custom.push(payload as Json);
  }
  return { runtime, values: (await runtime.getState(cfg)).values, custom };
}

function messagesOf(values: Json): BaseMessage[] {
  return values.messages as BaseMessage[];
}

describe("the loop", () => {
  it("answer without tools ends the turn", async () => {
    const model = new ScriptedChatModel({ responses: [new AIMessage("Hello there.")] });
    const { values } = await run(makeHost(model), turn("hi"), config());

    expect(messagesOf(values).at(-1)!.content).toBe("Hello there.");
    expect(isSystem(model.calls[0]![0])).toBe(true);
    expect(values.system_prompt_stable).toBe("You are a test agent.");
  });

  it("tool result reaches the next model call", async () => {
    const model = new ScriptedChatModel({
      responses: [toolCall("calc", "c1", { expression: "6*7" }), new AIMessage("42.")],
    });
    const { values } = await run(makeHost(model, [createCalcTool()]), turn("6*7?"), config());

    const results = toolMessages(model.calls[1]!);
    expect(String(results[0]!.content)).toContain("42");
    expect(values.tool_calls).toEqual([{ name: "calc", args: { expression: "6*7" }, status: "complete" }]);
    expect(messagesOf(values).at(-1)!.content).toBe("42.");
  });

  it("untracked tool emits no step events but tracked tool does", async () => {
    const model = new ScriptedChatModel({
      responses: [
        new AIMessage({
          content: "",
          tool_calls: [
            { name: "calc", args: { expression: "1+1" }, id: "c1", type: "tool_call" },
            { name: "lookup", args: { query: "x" }, id: "c2", type: "tool_call" },
          ],
        }),
        new AIMessage("done"),
      ],
    });
    const { custom } = await run(makeHost(model, [createCalcTool(), lookup]), turn("go"), config());

    const steps = custom.filter((e) => e.type === "step_start");
    expect(steps.map((e) => e.stepKey)).toEqual(["lookup"]);
    expect(custom.filter((e) => e.type === "step_end").map((e) => e.status)).toEqual(["completed"]);
  });

  it("run store wraps tracked tools when the run has an id", async () => {
    const runs = new RecordingRunStore();
    const model = new ScriptedChatModel({
      responses: [toolCall("lookup", "c1", { query: "x" }), new AIMessage("done")],
    });
    await run(makeHost(model, [lookup], { runs }), turn("go"), config("t1", { run_id: "r1" }));

    expect(runs.toolSteps).toEqual([{ run_id: "r1", step_key: "lookup", parent_step_id: null, status: "completed" }]);
  });

  it("tools are built once per round and run with fresh closures", async () => {
    const model = new ScriptedChatModel({
      responses: [
        toolCall("lookup", "c1", { query: "a" }),
        toolCall("lookup", "c2", { query: "b" }),
        toolCall("lookup", "c3", { query: "c" }),
        new AIMessage("done"),
      ],
    });
    const tools = new StaticTools({ available: [lookup] });
    await run(makeHost(model, tools), turn("go"), config());

    expect(model.calls).toHaveLength(4);
    expect(tools.requests).toHaveLength(4);
    expect(new Set(tools.requests.map((r) => r.sources)).size).toBe(4);
  });

  it("per-run values are made once per run", async () => {
    const made: object[] = [];
    const clientId = makeTool("client_id", z.object({ query: z.string() }), () => {
      perRun("client", () => {
        made.push({});
        return made.at(-1);
      });
      return "client";
    });
    const calls = () =>
      new ScriptedChatModel({
        responses: [
          toolCall("client_id", "c1", { query: "a" }),
          toolCall("client_id", "c2", { query: "b" }),
          new AIMessage("done"),
        ],
      });

    const threads = new MemoryThreadStore();
    await run(makeHost(calls(), [clientId]), turn("go"), config(), threads);
    await run(makeHost(calls(), [clientId]), turn("again"), config(), threads);

    expect(made).toHaveLength(2);
  });

  it("reasoning is saved in order before the run returns", async () => {
    class SlowFirstWrite extends RecordingRunStore {
      override async appendMessageReasoning(messageId: string, text: string): Promise<void> {
        await new Promise((r) => setTimeout(r, text === "First." ? 50 : 0));
        await super.appendMessageReasoning(messageId, text);
      }
    }
    const runs = new SlowFirstWrite();
    const model = new ScriptedChatModel({
      responses: [
        new AIMessage({
          content: "First.",
          tool_calls: [{ name: "lookup", args: { query: "a" }, id: "c1", type: "tool_call" }],
        }),
        new AIMessage({
          content: "Second.",
          tool_calls: [{ name: "lookup", args: { query: "b" }, id: "c2", type: "tool_call" }],
        }),
        new AIMessage("done"),
      ],
    });
    await run(makeHost(model, [lookup], { runs }), turn("go"), config("t1", { assistant_message_id: "m1" }));

    expect(Object.fromEntries(runs.messageReasoning)).toEqual({ m1: ["First.", "Second."] });
  });

  it("a reasoning owner runs after the queued reasoning is saved", async () => {
    class SlowWrite extends RecordingRunStore {
      override async appendMessageReasoning(messageId: string, text: string): Promise<void> {
        await new Promise((r) => setTimeout(r, 50));
        await super.appendMessageReasoning(messageId, text);
      }
    }
    const runs = new SlowWrite();
    const seen: Json[] = [];
    const proposePlan = makeTool("propose_plan", z.object({ steps: z.string() }), () => {
      seen.push(Object.fromEntries([...runs.messageReasoning].map(([k, v]) => [k, [...v]])));
      return "proposed";
    });
    const model = new ScriptedChatModel({
      responses: [
        new AIMessage({
          content: "First.",
          tool_calls: [{ name: "lookup", args: { query: "a" }, id: "c1", type: "tool_call" }],
        }),
        toolCall("propose_plan", "c2", { steps: "x" }),
        new AIMessage("done"),
      ],
    });
    await run(
      makeHost(model, [lookup, proposePlan], { runs }),
      turn("go"),
      config("t1", { assistant_message_id: "m1" }),
    );

    expect(seen).toEqual([{ m1: ["First."] }]);
  });

  it("unknown tool is reported to the model, not raised", async () => {
    const model = new ScriptedChatModel({ responses: [toolCall("nope", "c1"), new AIMessage("ok")] });
    await run(makeHost(model), turn("go"), config());

    expect(toolMessages(model.calls[1]!)[0]!.content).toBe("Unknown tool: nope");
  });

  it("new user turn resets per-turn state and tells the host", async () => {
    const model = new ScriptedChatModel({ responses: [new AIMessage("one"), new AIMessage("two")] });
    const host = makeHost(model);
    const runtime = createAgentRuntime(new MemoryThreadStore(), { host });
    await runtime.invoke(turn("first"), config());
    await runtime.invoke(turn("second"), config());

    expect((host.tools as StaticTools).newTurns).toBe(2);
    expect(model.calls[1]).toHaveLength(4);
  });
});

describe("prompt cache layout", () => {
  it("system prompt is stable and turn notes trail", async () => {
    const runs = new RecordingRunStore();
    runs.plan = [{ id: "s1", step_key: "read", label: "Read it", status: "running" }];
    const model = new ScriptedChatModel({
      responses: [toolCall("lookup", "c1", { query: "x" }), new AIMessage("done")],
    });
    await run(makeHost(model, [lookup], { runs }), turn("go"), config("t1", { run_id: "r1" }));

    const [first, second] = model.calls as [BaseMessage[], BaseMessage[]];
    expect(toJson(first[0]!)).toEqual(toJson(second[0]!));
    const last = second.at(-1)!;
    expect(isSystem(last)).toBe(true);
    expect(String(last.content)).toContain("[running] Read it");
    expect(second.slice(0, -1).some((m) => String(m.content).includes("Plan:"))).toBe(false);
  });
});

describe("citations", () => {
  it("document references in tool output become sources", async () => {
    const model = new ScriptedChatModel({
      responses: [toolCall("lookup", "c1", { query: "x" }), new AIMessage("See [1].")],
    });
    const { values } = await run(makeHost(model, [lookup]), turn("go"), config());

    expect(values.sources).toEqual([
      { document_id: 7, pages: [2], url: null, title: null, snippet: null, position: 0 },
    ]);
  });

  it("documents outside the known set are dropped", async () => {
    const onlyDocumentOne = { format: new CitationFormat(), knownDocuments: () => new Set([1]) };
    const model = new ScriptedChatModel({ responses: [toolCall("lookup", "c1", { query: "x" }), new AIMessage("ok")] });
    const { values } = await run(makeHost(model, [lookup], { citations: onlyDocumentOne }), turn("go"), config());

    expect(values.sources).toEqual([]);
  });

  it("label drives every pattern", () => {
    const fmt = new CitationFormat("Exhibit");

    expect([..."[Exhibit 3, Pages 1, 2]".matchAll(fmt.withPages)].map((m) => [m[1], m[2]])).toEqual([["3", "1, 2"]]);
    expect([..."[Exhibit 4]".matchAll(fmt.bare)].map((m) => m[1])).toEqual(["4"]);
    expect([..."[Exhibit 4]".matchAll(new CitationFormat().bare)]).toEqual([]);
    expect(fmt.name(9)).toBe("Exhibit 9");
  });
});

describe("human in the loop", () => {
  it("ask_user pauses and resumes with the answer", async () => {
    const model = new ScriptedChatModel({
      responses: [toolCall("ask_user", "q1", { question: "Which contract?" }), new AIMessage("Using the 2023 one.")],
    });
    const { runtime } = await run(makeHost(model, [createAskUserTool()]), turn("check it"), config());

    const payload = (await pendingInterrupt(runtime, config()))!;
    expect(payload.type).toBe("input_request");
    expect(payload.prompt).toBe("Which contract?");
    expect(payload.tool_call_id).toBe("q1");

    await runtime.invoke(new Resume({ response: "the 2023 one" }), config());

    expect(await pendingInterrupt(runtime, config())).toBeNull();
    expect(toolMessages(model.calls[1]!)[0]!.content).toBe("the 2023 one");
  });

  it("pausing tools run after their siblings", async () => {
    const order: string[] = [];
    const record = makeTool("record", z.object({ name: z.string() }), ({ name }) => {
      order.push(String(name));
      return String(name);
    });
    const model = new ScriptedChatModel({
      responses: [
        new AIMessage({
          content: "",
          tool_calls: [
            { name: "ask_user", args: { question: "ok?" }, id: "q1", type: "tool_call" },
            { name: "record", args: { name: "sibling" }, id: "r1", type: "tool_call" },
          ],
        }),
      ],
    });
    const { runtime } = await run(makeHost(model, [createAskUserTool(), record]), turn("go"), config());

    expect(order).toEqual(["sibling"]);
    expect((await pendingInterrupt(runtime, config()))!.tool_call_id).toBe("q1");
  });
});

describe("tracked tool that pauses", () => {
  it("runs once and the pause reaches the runtime", async () => {
    const runs: string[] = [];
    const approve = makeTool("approve", z.object({ item: z.string() }), ({ item }) => {
      runs.push(String(item));
      return String(interrupt({ type: "input_request", prompt: `Act on ${String(item)}?` }));
    });
    const model = new ScriptedChatModel({ responses: [toolCall("approve", "a1", { item: "x" })] });
    const host = makeHost(model, [approve], { runs: new RecordingRunStore() });
    const { runtime } = await run(host, turn("go"), config("t1", { run_id: "r1" }));

    expect(runs).toEqual(["x"]);
    expect((await pendingInterrupt(runtime, config("t1", { run_id: "r1" })))!.prompt).toBe("Act on x?");
  });
});

class TaintedGuard implements ToolGuard {
  confirmations: [string, string][] = [];

  exposure(): Exposure {
    return { tainted: true };
  }

  gated(name: string): boolean {
    return name === "send";
  }

  gate(_name: string, args: Json): [string, string, string] {
    return ["Send it?", `Send ${String(args.text)}?`, "Not sent: declined."];
  }

  confirm(_toolCallId: string, title: string, prompt: string): Promise<[boolean, string]> {
    this.confirmations.push([title, prompt]);
    return Promise.resolve([false, "no"]);
  }

  wrap(_name: string, result: unknown): unknown {
    return `<<data>>${String(result)}<</data>>`;
  }

  isContentTool(name: string): boolean {
    return name === "lookup";
  }
}

describe("guard", () => {
  it("declined gated call does not run", async () => {
    const ran: string[] = [];
    const send = makeTool("send", z.object({ text: z.string() }), ({ text }) => {
      ran.push(String(text));
      return "sent";
    });
    const guard = new TaintedGuard();
    const model = new ScriptedChatModel({
      responses: [toolCall("send", "s1", { text: "secret" }), new AIMessage("ok")],
    });
    await run(makeHost(model, [send], { guard }), turn("go"), config());

    expect(ran).toEqual([]);
    expect(guard.confirmations).toEqual([["Send it?", "Send secret?"]]);
    expect(toolMessages(model.calls[1]!)[0]!.content).toBe("Not sent: declined. Their answer: no");
  });

  it("tool output is wrapped and marks content seen", async () => {
    const model = new ScriptedChatModel({ responses: [toolCall("lookup", "c1", { query: "x" }), new AIMessage("ok")] });
    const { values } = await run(makeHost(model, [lookup], { guard: new TaintedGuard() }), turn("go"), config());

    expect(String(toolMessages(model.calls[1]!)[0]!.content).startsWith("<<data>>")).toBe(true);
    expect(values.content_seen).toBe(true);
  });

  it("a tool error is wrapped too", async () => {
    const broken = makeTool("lookup", z.object({ query: z.string() }), () => {
      throw new Error("offline");
    });
    const model = new ScriptedChatModel({ responses: [toolCall("lookup", "c1", { query: "x" }), new AIMessage("ok")] });
    await run(makeHost(model, [broken], { guard: new TaintedGuard() }), turn("go"), config());

    expect(toolMessages(model.calls[1]!)[0]!.content).toBe("<<data>>Error executing lookup: offline<</data>>");
  });
});

describe("mid-turn messages", () => {
  it("message sent during a tool reaches the next model call", async () => {
    const threads = new MemoryThreadStore();
    const slow = makeTool("slow", z.object({}), async () => {
      const entry = { id: "i1", message: "also check 2023", chat_message_id: "m9" };
      expect(await threads.enqueue("t1", entry)).toBeTruthy();
      return "done";
    });
    const model = new ScriptedChatModel({ responses: [toolCall("slow", "c1"), new AIMessage("ok")] });
    const { custom } = await run(makeHost(model, [slow]), turn("go"), config("t1", { run_id: "r1" }), threads);

    const last = model.calls[1]!.at(-1)!;
    expect(last.getType()).toBe("human");
    expect(last.content).toBe("also check 2023");
    expect(last.additional_kwargs).toEqual({ message_id: "m9" });
    const delivered = custom.filter((e) => e.type === "user_message_delivered");
    expect(delivered[0]!.delivered).toEqual([{ interruptId: "i1", chatMessageId: "m9" }]);
  });
});

describe("wrap-up", () => {
  it("last call has tools off and any tool call is stripped", async () => {
    const model = new ScriptedChatModel({ responses: [toolCall("lookup", "c1", { query: "x" })] });
    const host = makeHost(model, [lookup], { limits: new EngineLimits({ maxToolCalls: 0 }) });
    const runtime = createAgentRuntime(new MemoryThreadStore(), { host });
    const values = await runtime.invoke(turn("go"), config());

    expect(model.bindings.at(-1)!.tool_choice).toBe("none");
    expect((messagesOf(values).at(-1) as AIMessage).tool_calls).toEqual([]);
    expect(String(model.calls.at(-1)!.at(-1)!.content)).toContain("work limit");
  });
});

class APIConnectionError extends Error {}

describe("transport retry", () => {
  it("connection error before any text is retried once", async () => {
    const model = new ScriptedChatModel({ responses: [new AIMessage("ok")] });
    const real = model._generate.bind(model);
    let attempts = 0;
    model._generate = (...args) => {
      attempts += 1;
      if (attempts === 1) throw new APIConnectionError("Connection error.");
      return real(...args);
    };
    vi.mocked(sleep).mockResolvedValueOnce(undefined);
    const { values } = await run(makeHost(model), turn("hi"), config());

    expect(attempts).toBe(2);
    expect(messagesOf(values).at(-1)!.content).toBe("ok");
  });
});

class Enhancer {
  constructor(private readonly proposal: string) {}

  propose(): Promise<Enhancement> {
    return Promise.resolve({ needsEnhancement: true, enhancedPrompt: this.proposal, rationale: "named the contract" });
  }
}

describe("prompt enhancer", () => {
  it("accepted proposal replaces the user message", async () => {
    const model = new ScriptedChatModel({ responses: [new AIMessage("ok")] });
    const host = makeHost(model, null, { enhancer: new Enhancer("Check the 2023 lease.") });
    const cfg = config("t1", { features: { prompt_enhancer: true } });
    const { runtime } = await run(host, turn("check it"), cfg);

    const payload = (await pendingInterrupt(runtime, cfg))!;
    expect(String(payload.prompt)).toContain("Check the 2023 lease.");

    await runtime.invoke(new Resume({ accepted: true }), cfg);
    expect(model.calls[0]![1]!.content).toBe("Check the 2023 lease.");
  });

  it("flag without an enhancer goes straight to the agent", async () => {
    const model = new ScriptedChatModel({ responses: [new AIMessage("ok")] });
    const { runtime } = await run(
      makeHost(model),
      turn("check it"),
      config("t1", { features: { prompt_enhancer: true } }),
    );

    expect(await pendingInterrupt(runtime, config())).toBeNull();
    expect(model.calls).toHaveLength(1);
  });
});

class Memory {
  absorbed: BaseMessage[][] = [];

  constructor(private readonly saved: boolean) {}

  absorb(_configurable: Json, _store: unknown, dropped: BaseMessage[]): Promise<boolean> {
    this.absorbed.push(dropped);
    return Promise.resolve(this.saved);
  }
}

describe("compaction", () => {
  it.each([true, false])("messages only drop once memory has them (saved=%s)", async (saved) => {
    const memory = new Memory(saved);
    const host = makeHost(new ScriptedChatModel({ responses: [] }), null, { memory });
    const messages = [0, 1, 2, 3].map((i) => new HumanMessage({ content: `m${i}`, id: `h${i}` }));
    vi.mocked(findCutPoint).mockReturnValueOnce(2);
    const result = await compactMessages({ messages, retrieved_context: { items: [] } }, config(), {
      host,
      store: null,
    });

    expect(memory.absorbed).toEqual([messages.slice(0, 2)]);
    const removed = (result.messages as BaseMessage[]).map((m) => m.id);
    expect(removed).toEqual(saved ? ["h0", "h1"] : []);
  });
});

describe("run context", () => {
  it("builds engine keys beside host keys", () => {
    const configurable = new RunContext({ threadId: "t", runId: "r", effort: "fast" }).configurable({ case_id: "c" });

    expect(configurable.thread_id).toBe("t");
    expect(configurable.effort).toBe("fast");
    expect(configurable.case_id).toBe("c");
    expect("model" in configurable).toBe(false);
    expect("run_started_at" in configurable).toBe(false);
    expect(new RunContext({ threadId: "t", runStartedAt: 5 }).configurable().run_started_at).toBe(5);
    expect("max_run_usd" in configurable).toBe(false);
    expect(new RunContext({ threadId: "t", maxRunUsd: 0.5 }).configurable().max_run_usd).toBe(0.5);
  });

  it("host keys may not shadow engine keys", () => {
    expect(() => new RunContext({ threadId: "t" }).configurable({ run_id: "other" })).toThrow(/run_id/);
    expect(() => new RunContext({ threadId: "t", runStartedAt: 5 }).configurable({ run_started_at: 1 })).toThrow(
      /run_started_at/,
    );
    expect(() => new RunContext({ threadId: "t", maxRunUsd: 1 }).configurable({ max_run_usd: 2 })).toThrow(
      /max_run_usd/,
    );
  });
});

describe("tool policy defaults", () => {
  it("default policy assumes no tool names", () => {
    const policy = new ToolPolicy();
    expect(ToolPolicy.FIELDS.some((f) => policy[f].size > 0)).toBe(false);
  });
});
