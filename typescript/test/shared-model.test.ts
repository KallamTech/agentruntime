import { AIMessage, type BaseMessage, HumanMessage, SystemMessage, ToolMessage } from "@langchain/core/messages";
import { tool } from "@langchain/core/tools";
import { describe, expect, it } from "vitest";
import { z } from "zod";

import { AuxModel } from "../src/aux-model.js";
import { scope, sleep } from "../src/engine-context.js";
import { createAgentRuntime } from "../src/graph.js";
import { EngineLimits, type FinishedTurn, type TurnHook } from "../src/host.js";
import { EMPTY_REPLY_NOTE } from "../src/nodes/agent.js";
import { MemoryResultStore } from "../src/results.js";
import { ModelGate, Preempted, SideWork } from "../src/side-work.js";
import { makeHost, ScriptedChatModel, StaticModels } from "../src/testing.js";
import { MemoryThreadStore } from "../src/threads.js";
import { Titles } from "../src/titles.js";

const config = (runId: string, threadId = "t") => ({ configurable: { thread_id: threadId, run_id: runId } });
const texts = (messages: BaseMessage[]) => messages.map((m) => m.content);

/** A hook that takes `ms` (cancellable) and logs when it starts and ends. */
class SlowHook implements TurnHook {
  log: string[] = [];
  constructor(
    private readonly ms: number,
    readonly dropWhenSuperseded = false,
  ) {}

  async afterTurn(turn: FinishedTurn): Promise<void> {
    this.log.push(`start ${turn.runId}`);
    await sleep(this.ms, scope().signal);
    this.log.push(`end ${turn.runId}`);
  }
}

describe("empty replies", () => {
  it("are asked again once, with a note", async () => {
    const model = new ScriptedChatModel({ responses: [new AIMessage(""), new AIMessage("The rent is 3,500.")] });
    const runtime = createAgentRuntime(new MemoryThreadStore(), { host: makeHost(model) });
    const values = await runtime.invoke({ messages: [new HumanMessage("Rent?")] }, config("r1"));

    expect(model.calls).toHaveLength(2);
    expect(texts(model.calls[1]!)).toEqual(["You are a test agent.", "Rent?", EMPTY_REPLY_NOTE]);
    expect(texts(values.messages as BaseMessage[])).toEqual(["Rent?", "The rent is 3,500."]);
  });

  it("are not asked again when the turn already showed text", async () => {
    const cite = tool(() => "Cited.", { name: "cite", description: "Cite.", schema: z.object({}) });
    const model = new ScriptedChatModel({
      responses: [
        new AIMessage({
          content: "Rent is 3,500.",
          tool_calls: [{ id: "c1", name: "cite", args: {}, type: "tool_call" }],
        }),
        new AIMessage(""),
      ],
    });
    const runtime = createAgentRuntime(new MemoryThreadStore(), { host: makeHost(model, [cite]) });
    await runtime.invoke({ messages: [new HumanMessage("Rent?")] }, config("r1"));
    expect(model.calls).toHaveLength(2);
  });

  it("stay empty when the second try is empty too", async () => {
    const model = new ScriptedChatModel({ responses: [new AIMessage(" "), new AIMessage("")] });
    const runtime = createAgentRuntime(new MemoryThreadStore(), { host: makeHost(model) });
    const values = await runtime.invoke({ messages: [new HumanMessage("Rent?")] }, config("r1"));
    expect(model.calls).toHaveLength(2);
    expect(texts(values.messages as BaseMessage[])).toEqual(["Rent?", ""]);
  });
});

describe("context window", () => {
  it("caps the compaction threshold and what it keeps", () => {
    const model = new ScriptedChatModel({ responses: [] });
    const models = Object.assign(new StaticModels(model), { contextWindow: () => 32_000 });
    const host = makeHost(model, [], { models });
    const limits = host.limitsFor({});
    expect(limits.compactThresholdTokens).toBe(19_200);
    expect(limits.keepTokens).toBe(12_800);
    expect(limits.restKeepTokens).toBe(12_800);
    const plain = makeHost(model);
    expect(plain.limitsFor({})).toBe(plain.limits);
  });

  it("starts compacting a large window at 200k at the latest", () => {
    const model = new ScriptedChatModel({ responses: [] });
    const models = Object.assign(new StaticModels(model), { contextWindow: () => 1_000_000 });
    const limits = makeHost(model, [], { models }).limitsFor({});
    expect(limits.compactThresholdTokens).toBe(200_000);
    expect(limits.keepTokens).toBe(100_000);
  });

  it("leaves smaller limits alone, and puts away at once from 80% of the window", () => {
    const model = new ScriptedChatModel({ responses: [] });
    const models = Object.assign(new StaticModels(model), { contextWindow: () => 1_000_000 });
    const host = makeHost(model, [], { models, limits: new EngineLimits({ compactThresholdTokens: 50_000 }) });
    const limits = host.limitsFor({});
    expect(limits.compactThresholdTokens).toBe(50_000);
    expect(limits.keepTokens).toBe(host.limits.keepTokens);
    expect(limits.compactNowTokens).toBe(800_000);
  });
});

describe("near the window with nowhere to put messages away", () => {
  it("a failing summary waits out its back-off rather than running every round", async () => {
    const read = tool(() => "ledger ".repeat(400), { name: "read", description: "Read.", schema: z.object({}) });
    const rounds = 12;
    const call = (k: number) =>
      new AIMessage({ content: "", tool_calls: [{ id: `c${k}`, name: "read", args: {}, type: "tool_call" }] });
    const model = new ScriptedChatModel({
      responses: [...Array.from({ length: rounds }, (_, k) => call(k)), new AIMessage("Done.")],
    });
    let summaries = 0;
    const host = makeHost(model, [read], {
      models: Object.assign(new StaticModels(model), { contextWindow: () => 4_000 }),
      summarizer: {
        heading: "Earlier",
        summarize: () => {
          summaries += 1;
          return Promise.reject(new Error("the summary model is down"));
        },
      },
    });
    const runtime = createAgentRuntime(new MemoryThreadStore(), { host });
    await runtime.invoke({ messages: [new HumanMessage("Read the ledger.")] }, config("r1"));
    expect(summaries).toBeGreaterThan(0);
    expect(summaries).toBeLessThanOrEqual(Math.ceil(rounds / 3));
  });
});

class APIConnectionError extends Error {}

describe("a stop asked of a run", () => {
  it("ends a task's waits to try its model again, inside that run", async () => {
    const threads = new MemoryThreadStore();
    const failing = new ScriptedChatModel({ responses: [] });
    failing._generate = () => Promise.reject(new APIConnectionError("Connection error."));
    const inner = createAgentRuntime(threads, { host: makeHost(failing) });
    const delegate = tool(
      async () => {
        await inner.invoke({ messages: [new HumanMessage("Sum the ledger.")] }, config("sub", "t:sub"));
        return "Summed.";
      },
      { name: "delegate", description: "Delegate.", schema: z.object({}) },
    );
    const model = new ScriptedChatModel({
      responses: [
        new AIMessage({ content: "", tool_calls: [{ id: "c1", name: "delegate", args: {}, type: "tool_call" }] }),
        new AIMessage("Done."),
      ],
    });
    const outer = createAgentRuntime(threads, { host: makeHost(model, [delegate]) });
    const started = Date.now();
    const running = outer.invoke({ messages: [new HumanMessage("Sum it.")] }, config("r1")).catch((e: unknown) => e);
    while ((await threads.runOf("t:sub")) === null) await sleep(50);
    await sleep(500);
    expect(await outer.requestStop(config("r1"), "r1")).toBe(true);
    await running;
    expect(Date.now() - started).toBeLessThan(5_000);
  });
});

describe("side work on a shared model", () => {
  const shared = new EngineLimits({ sharedModel: true });

  it("titles after the run, not during it", async () => {
    const main = new ScriptedChatModel({ responses: [new AIMessage("Hi.")] });
    const titler = new ScriptedChatModel({ responses: [new AIMessage("Greeting")] });
    const saved: string[] = [];
    const titles = new Titles({
      model: new AuxModel({ models: new StaticModels(titler), modelId: "aux" }),
      save: async (_c, title) => void saved.push(title),
    });
    const runtime = createAgentRuntime(new MemoryThreadStore(), {
      host: makeHost(main, [], { titles, limits: shared }),
    });

    const events: unknown[] = [];
    for await (const [kind, payload] of runtime.stream({ messages: [new HumanMessage("Hello")] }, config("r1"))) {
      if (kind === "custom") events.push(payload);
    }
    expect(titler.calls).toHaveLength(0);
    expect(events.some((e) => (e as { type: string }).type === "title")).toBe(false);
    expect(await runtime.settled(5)).toBe(true);
    expect(saved).toEqual(["Greeting"]);
  });

  it("digests after the run", async () => {
    const search = tool(() => "x".repeat(3000), { name: "search", description: "Search.", schema: z.object({}) });
    const main = new ScriptedChatModel({
      responses: [
        new AIMessage({ content: "", tool_calls: [{ id: "c1", name: "search", args: {}, type: "tool_call" }] }),
        new AIMessage("Done."),
      ],
    });
    const digested: string[] = [];
    const digester = {
      digest: async () => {
        digested.push(main.calls.length === 2 ? "after" : "during");
        return "short";
      },
    };
    const results = new MemoryResultStore();
    const runtime = createAgentRuntime(new MemoryThreadStore(), {
      host: makeHost(main, [search], { digester, limits: shared }),
      results,
    });
    await runtime.invoke({ messages: [new HumanMessage("Find it")] }, config("r1"));
    await runtime.settled(5);
    expect(digested).toEqual(["after"]);
  });

  it("give way to a new turn and run again after it", async () => {
    const hook = new SlowHook(150);
    const model = new ScriptedChatModel({ responses: [new AIMessage("One."), new AIMessage("Two.")] });
    const runtime = createAgentRuntime(new MemoryThreadStore(), {
      host: makeHost(model, [], { turnHooks: [hook], limits: shared }),
    });
    await runtime.invoke({ messages: [new HumanMessage("1")] }, config("r1"));
    await sleep(30);
    expect(hook.log).toEqual(["start r1"]);
    await runtime.invoke({ messages: [new HumanMessage("2")] }, config("r2"));
    expect(await runtime.settled(5)).toBe(true);
    expect(hook.log).toEqual(["start r1", "start r1", "end r1", "start r2", "end r2"]);
  });

  it("drop follow-ups a later turn of the thread superseded", async () => {
    const hook = new SlowHook(150, true);
    const model = new ScriptedChatModel({ responses: [new AIMessage("One."), new AIMessage("Two.")] });
    const runtime = createAgentRuntime(new MemoryThreadStore(), {
      host: makeHost(model, [], { turnHooks: [hook], limits: shared }),
    });
    await runtime.invoke({ messages: [new HumanMessage("1")] }, config("r1"));
    await sleep(30);
    await runtime.invoke({ messages: [new HumanMessage("2")] }, config("r2"));
    await runtime.settled(5);
    expect(hook.log).toEqual(["start r1", "start r2", "end r2"]);
  });

  it("run one at a time", async () => {
    const hooks = [new SlowHook(40), new SlowHook(40)];
    const model = new ScriptedChatModel({ responses: [new AIMessage("One.")] });
    const runtime = createAgentRuntime(new MemoryThreadStore(), {
      host: makeHost(model, [], { turnHooks: hooks, limits: shared }),
    });
    await runtime.invoke({ messages: [new HumanMessage("1")] }, config("r1"));
    await sleep(20);
    expect([...hooks[0]!.log, ...hooks[1]!.log]).toEqual(["start r1"]);
    await runtime.settled(5);
    expect(hooks[1]!.log).toEqual(["start r1", "end r1"]);
  });
});

describe("model gate", () => {
  it("holds background calls while a foreground call runs, and redoes one it interrupts", async () => {
    const gate = new ModelGate();
    const order: string[] = [];
    let tries = 0;
    const background = gate.asBackground(async (signal) => {
      tries += 1;
      order.push(`bg start ${tries}`);
      await sleep(60, signal);
      order.push(`bg end ${tries}`);
      return tries;
    });
    await sleep(10);
    await gate.asForeground(async () => {
      order.push("fg");
      await sleep(30);
    });
    expect(await background).toBe(2);
    expect(order).toEqual(["bg start 1", "fg", "bg start 2", "bg end 2"]);
  });

  it("passes a caller's cancellation through", async () => {
    const gate = new ModelGate();
    const controller = new AbortController();
    const call = gate.asBackground((signal) => sleep(1000, signal), controller.signal);
    controller.abort(new Error("stop"));
    await expect(call).rejects.toThrow("stop");
    expect(new Preempted()).toBeInstanceOf(Error);
  });
});

describe("prewarm", () => {
  function prewarmModels(model: ScriptedChatModel, sent: { messages: BaseMessage[]; tools: string[] }[]) {
    return Object.assign(new StaticModels(model), {
      prewarm: async (_id: string, _effort: string, messages: BaseMessage[], tools: Record<string, unknown>[]) => {
        sent.push({ messages, tools: tools.map((t) => (t as { function: { name: string } }).function.name) });
      },
    });
  }

  it("sends the system prompt, the history and the tools", async () => {
    const lookup = tool(() => "found", {
      name: "lookup",
      description: "Look up.",
      schema: z.object({ q: z.string() }),
    });
    const model = new ScriptedChatModel({ responses: [new AIMessage("Hi.")] });
    const sent: { messages: BaseMessage[]; tools: string[] }[] = [];
    const runtime = createAgentRuntime(new MemoryThreadStore(), {
      host: makeHost(model, [lookup], { models: prewarmModels(model, sent) }),
    });
    await runtime.invoke({ messages: [new HumanMessage("Hello")] }, config("r1"));

    expect(await runtime.prewarm(config("r2"))).toBe(true);
    expect(sent).toHaveLength(1);
    expect(sent[0]!.messages[0]).toBeInstanceOf(SystemMessage);
    expect(texts(sent[0]!.messages)).toEqual(["You are a test agent.", "Hello", "Hi."]);
    expect(sent[0]!.tools).toEqual(["lookup"]);
  });

  it("is a no-op without the provider's prewarm, or while a pause waits", async () => {
    const model = new ScriptedChatModel({ responses: [new AIMessage("Hi.")] });
    const runtime = createAgentRuntime(new MemoryThreadStore(), { host: makeHost(model) });
    await runtime.invoke({ messages: [new HumanMessage("Hello")] }, config("r1"));
    expect(await runtime.prewarm(config("r2"))).toBe(false);

    const ask = tool(
      async () => {
        const { interrupt } = await import("../src/runtime.js");
        return String(interrupt({ type: "input_request", prompt: "Sure?" }));
      },
      { name: "ask_user", description: "Ask.", schema: z.object({}) },
    );
    const paused = new ScriptedChatModel({
      responses: [
        new AIMessage({ content: "", tool_calls: [{ id: "c1", name: "ask_user", args: {}, type: "tool_call" }] }),
      ],
    });
    const sent: { messages: BaseMessage[]; tools: string[] }[] = [];
    const other = createAgentRuntime(new MemoryThreadStore(), {
      host: makeHost(paused, [ask], { models: prewarmModels(paused, sent) }),
    });
    await other.invoke({ messages: [new HumanMessage("Go")] }, config("r1"));
    expect(await other.prewarm(config("r2"))).toBe(false);
    expect(sent).toEqual([]);
  });

  it("shows earlier results as the cold turn will", async () => {
    const search = tool(() => "y".repeat(3000), { name: "search", description: "Search.", schema: z.object({}) });
    const model = new ScriptedChatModel({
      responses: [
        new AIMessage({ content: "", tool_calls: [{ id: "c1", name: "search", args: {}, type: "tool_call" }] }),
        new AIMessage("Done."),
      ],
    });
    const sent: { messages: BaseMessage[]; tools: string[] }[] = [];
    const runtime = createAgentRuntime(new MemoryThreadStore(), {
      host: makeHost(model, [search], {
        models: prewarmModels(model, sent),
        limits: new EngineLimits({ restAfterSeconds: 0 }),
      }),
      results: new MemoryResultStore(),
    });
    await runtime.invoke({ messages: [new HumanMessage("Find it")] }, config("r1"));
    await runtime.prewarm(config("r2"));
    const result = sent[0]!.messages.find((m): m is ToolMessage => m instanceof ToolMessage)!;
    expect(String(result.content)).toMatch(/^\[Stored result ref='c1'/);
  });
});

describe("the side-work queue", () => {
  const queue = () => new SideWork((job) => job());

  it("drops a job only when a later turn of its thread started", async () => {
    const done: string[] = [];
    const job = (name: string, threadId: string) => ({
      name,
      threadId,
      dropWhenSuperseded: true,
      run: () => {
        done.push(name);
        return Promise.resolve();
      },
    });
    const side = queue();
    side.enter("a");
    side.add(job("a1", "a"));
    side.add(job("b1", "b"));
    side.enter("a");
    side.add(job("a2", "a"));
    side.leave();
    side.leave();
    await side.drained();
    expect(done).toEqual(["b1", "a2"]);
  });

  it("keeps nothing of the threads it has served", () => {
    const side = queue();
    for (let n = 0; n < 50; n++) {
      side.enter(`thread-${n}`);
      side.leave();
    }
    const kept = Object.values(side).filter((v) => v instanceof Map || Array.isArray(v)) as (
      Map<string, unknown> | unknown[]
    )[];
    expect(kept.map((v) => (Array.isArray(v) ? v.length : v.size)).every((size) => size === 0)).toBe(true);
  });
});
