import { AIMessage, type BaseMessage, HumanMessage, type ToolMessage } from "@langchain/core/messages";
import { describe, expect, it, vi } from "vitest";

import type * as Compaction from "../src/compaction.js";
import { countText, findCutPoint, shouldCompact as overBudget } from "../src/compaction.js";
import { withScope } from "../src/engine-context.js";
import { type Enhancement, EngineLimits, type PromptEnhancer } from "../src/host.js";
import { consumePending } from "../src/nodes/consume-pending.js";
import { compactMessages, partBudget } from "../src/nodes/compact.js";
import { promptEnhancerAsk, promptEnhancerPropose } from "../src/nodes/prompt-enhancer.js";
import { MemoryResultStore } from "../src/results.js";
import { resolveEffort, routeAfterConsumePending, shouldCompact } from "../src/routing.js";
import { isPause } from "../src/runtime.js";
import { transcript } from "../src/summary.js";
import { capturedInto, makeHost, ScriptedChatModel, StaticModels } from "../src/testing.js";
import { MemoryThreadStore, RUNNING, RunInfo } from "../src/threads.js";
import { createAskUserTool } from "../src/tools/ask-user.js";

vi.mock("../src/compaction.js", async (importOriginal) => {
  const actual = await importOriginal<typeof Compaction>();
  return { ...actual, findCutPoint: vi.fn(actual.findCutPoint), shouldCompact: vi.fn(actual.shouldCompact) };
});

type Json = Record<string, unknown>;

class Memory {
  absorb(): Promise<boolean> {
    return Promise.resolve(true);
  }
}

function host() {
  return makeHost(new ScriptedChatModel({ responses: [] }), null, { memory: new Memory() });
}

async function compact(messages: BaseMessage[], retrieved: Json, cut: number): Promise<[Json, Json[]]> {
  const events: Json[] = [];
  vi.mocked(findCutPoint).mockReturnValueOnce(cut);
  const result = await capturedInto(events, () =>
    compactMessages(
      { messages, retrieved_context: retrieved, subgraph_research: [{ x: 1 }] },
      {},
      { host: host(), store: null },
    ),
  );
  return [result, events];
}

/** Run `fn` as the step `name`, with `answers` to its pauses; a pause comes back as `{paused}`. */
async function inStep<T>(name: string, answers: unknown[], fn: () => Promise<T>): Promise<T | { paused: unknown }> {
  const step = { name, answers: { [name]: answers }, progress: {}, asked: {}, saveProgress: () => undefined };
  try {
    return await withScope({ step }, fn);
  } catch (error) {
    if (isPause(error)) return { paused: error.value };
    throw error;
  }
}

describe("compaction", () => {
  it("no safe cut changes nothing and shows no chip", async () => {
    const [result, events] = await compact([new HumanMessage({ content: "hi", id: "h0" })], {}, 0);

    expect(result).toEqual({ messages: [] });
    expect(events).toEqual([]);
  });

  it("index keeps only distinctive labels still in view", async () => {
    const labelKept = "[Document 49, Page 6]";
    const labelGone = "[Document 50, Page 1]";
    const retrieved = {
      items: [
        { key: "k1", kind: "page", label: labelKept, refs: [], turn: 1 },
        { key: "k2", kind: "page", label: labelGone, refs: [], turn: 1 },
        { key: "k3", kind: "page", label: "timeline facts", refs: [], turn: 1 },
      ],
    };
    const messages = [
      new HumanMessage({ content: "old", id: "h0" }),
      new AIMessage({ content: `old answer ${labelGone}`, id: "a0" }),
      new HumanMessage({ content: [{ type: "text", text: `still see ${labelKept}` }], id: "h1" }),
      new AIMessage({ content: "timeline facts", id: "a1" }),
      new AIMessage({ content: [{ type: "image_url" }, "raw"] as never, id: "a2" }),
    ];
    const [result, events] = await compact(messages, retrieved, 2);

    expect((result.messages as BaseMessage[]).map((m) => m.id)).toEqual(["h0", "a0"]);
    expect(((result.retrieved_context as Json).items as Json[]).map((i) => i.label)).toEqual([labelKept]);
    expect(result.subgraph_research).toEqual([]);
    expect(events.map((e) => e.type)).toEqual(["live_progress", "live_progress_done"]);
  });

  it("a raising memory backs off instead of failing the turn", async () => {
    const broken = {
      absorb: (): Promise<boolean> => Promise.reject(new Error("store down")),
    };
    const events: Json[] = [];
    const brokenHost = makeHost(new ScriptedChatModel({ responses: [] }), null, { memory: broken });
    vi.mocked(findCutPoint).mockReturnValueOnce(1);
    const result = await capturedInto(events, () =>
      compactMessages(
        { messages: [new HumanMessage({ content: "a", id: "h0" }), new HumanMessage("b")] },
        {},
        { host: brokenHost, store: null },
      ),
    );

    expect(result).toEqual({ messages: [], compact_retry_at: 8, compact_failures: 1 });
    expect(events.at(-1)).toEqual({ type: "live_progress_done" });
  });

  it("giving up keeps the summary made and numbers each batch", async () => {
    const results = new MemoryResultStore();
    const host = makeHost(new ScriptedChatModel({ responses: [] }), null, {
      memory: { absorb: (): Promise<boolean> => Promise.resolve(false) },
      summarizer: { heading: "Earlier", summarize: () => Promise.resolve("The lease runs three years.") },
    });
    vi.mocked(findCutPoint).mockReturnValueOnce(1);
    const result = await capturedInto([], () =>
      compactMessages(
        {
          messages: [new HumanMessage({ content: "a", id: "h0" }), new HumanMessage({ content: "b", id: "h1" })],
          summary: "older",
          compact_failures: 2,
          compacted_kept: 1,
        },
        { configurable: { thread_id: "t" } },
        { host, store: null, results },
      ),
    );

    expect(result.summary).toBe(
      'The lease runs three years.\n\n[1 earlier messages were put away: recall_result(ref="compacted-2") gives them word for word.]',
    );
    expect(result.compacted_kept).toBe(2);
    expect(await results.get("t", "compacted-2")).not.toBeNull();
    expect((result.messages as { id?: string }[]).map((m) => m.id)).toEqual(["h0"]);
  });

  it("giving up partway keeps the parts already summarized", async () => {
    const results = new MemoryResultStore();
    const model = new ScriptedChatModel({ responses: [] });
    let calls = 0;
    const host = makeHost(model, null, {
      memory: new Memory(),
      summarizer: {
        heading: "Earlier",
        summarize: () =>
          ++calls === 1 ? Promise.resolve("The lease runs three years.") : Promise.reject(new Error("timed out")),
      },
      models: Object.assign(new StaticModels(model), { contextWindow: () => 8_000 }),
    });
    const messages = Array.from(
      { length: 8 },
      (_, k) => new HumanMessage({ content: "word ".repeat(900), id: `h${k}` }),
    );
    vi.mocked(findCutPoint).mockReturnValueOnce(7);
    const result = await capturedInto([], () =>
      compactMessages(
        { messages, summary: "older" },
        { configurable: { thread_id: "t" } },
        { host, store: null, results },
      ),
    );

    expect(calls).toBe(2);
    expect(String(result.summary)).toMatch(/^The lease runs three years\.\n\n\[7 earlier messages were put away/);
  });

  it("routing near the window doesn't wait out the backoff", () => {
    const messages = Array.from({ length: 5 }, () => new HumanMessage("word ".repeat(400)));
    const state = { messages, compact_retry_at: 8 };
    const far = new EngineLimits({ compactThresholdTokens: 100, keepTokens: 50 });
    const near = new EngineLimits({ compactThresholdTokens: 100, keepTokens: 50, compactNowTokens: 1000 });
    expect(shouldCompact(state, far)).toBe("agent");
    expect(shouldCompact(state, near)).toBe("compact");
  });

  it("routing waits out the backoff", () => {
    const messages = Array.from({ length: 5 }, () => new HumanMessage("x"));
    const over = vi.mocked(overBudget);
    over.mockClear();
    over.mockReturnValueOnce([true, 2]);
    expect(shouldCompact({ messages, compact_retry_at: 8 })).toBe("agent");
    expect(over).not.toHaveBeenCalled();
    expect(shouldCompact({ messages, compact_retry_at: 5 })).toBe("compact");
  });
});

async function inbox(...entries: Json[]): Promise<MemoryThreadStore> {
  const threads = new MemoryThreadStore();
  await threads.claim("t", new RunInfo({ id: "r1", owner: "me", state: RUNNING, startedAt: 0 }));
  for (const entry of entries) await threads.enqueue("t", entry);
  return threads;
}

describe("consume_pending", () => {
  it("blank and non-text entries are skipped", async () => {
    const threads = await inbox({ message: "  " }, { message: null }, { id: "i1", message: "real" });
    const result = await consumePending(
      { messages: [new AIMessage("working")] },
      { configurable: { run_id: "r1", thread_id: "t" } },
      { host: host(), inbox: threads },
    );

    expect((result.messages as BaseMessage[]).map((m) => m.content)).toEqual(["real"]);
    expect("tool_calls" in result).toBe(false);
    expect(await threads.take("t")).toEqual([]);
  });

  it("only blank entries deliver nothing", async () => {
    const result = await consumePending(
      { messages: [] },
      { configurable: { run_id: "r1", thread_id: "t" } },
      { host: host(), inbox: await inbox({ message: "" }) },
    );

    expect(result).toEqual({ effort: "thinking" });
  });

  it("new turn resets per-turn caches", async () => {
    const result = await consumePending(
      { messages: [new HumanMessage("hi")] },
      { configurable: { effort: "FAST " } },
      { host: host() },
    );

    expect(result).toEqual({
      effort: "fast",
      turn: 1,
      tool_calls: [],
      system_prompt_stable: null,
      memory_context_stable: null,
      scratchpad_stable: null,
      context_line_stable: null,
      prompt_enhancement: {},
      cold_fold: false,
      routed_effort: null,
      turn_idle_seconds: null,
      turn_evicted: 0,
    });
  });
});

describe("routing", () => {
  it.each([
    [{}, "thinking"],
    [{ effort: "fast" }, "fast"],
    [{ reasoning_mode: "fast" }, "thinking"],
    [{ effort: 3 }, "thinking"],
    [{ effort: "deep" }, "thinking"],
  ])("resolve effort %j", (configurable, expected) => {
    expect(resolveEffort(configurable)).toBe(expected);
  });

  it("enhancer needs both the flag and an enhancer", () => {
    const state = { messages: [new HumanMessage("hi")] };
    const on = { configurable: { features: { prompt_enhancer: true } } };

    expect(routeAfterConsumePending(state, on, { canEnhance: true })).toBe("enhance");
    expect(routeAfterConsumePending(state, on, { canEnhance: false })).toBe("agent");
    expect(routeAfterConsumePending(state, {}, { canEnhance: true })).toBe("agent");
  });
});

class Enhancer implements PromptEnhancer {
  calls: [string, string[]][] = [];

  constructor(private readonly result: Enhancement | null) {}

  propose(original: string, recent: string[]): Promise<Enhancement | null> {
    this.calls.push([original, recent]);
    return Promise.resolve(this.result);
  }
}

const ON = { configurable: { features: { prompt_enhancer: true }, run_id: "r1" } };

function proposal(fields: { text?: string; needs?: boolean; rationale?: string } = {}): Enhancement {
  return {
    needsEnhancement: fields.needs ?? true,
    enhancedPrompt: fields.text ?? "Check the 2023 lease.",
    rationale: fields.rationale ?? "named it",
  };
}

describe("enhancer propose", () => {
  it("proposal is stashed against the message", async () => {
    const message = new HumanMessage({ content: "check it", id: "u1" });
    const enhancer = new Enhancer(proposal());
    const result = await promptEnhancerPropose({ messages: [new AIMessage("earlier"), message] }, ON, { enhancer });

    expect(result.prompt_enhancement).toEqual({
      proposal: "Check the 2023 lease.",
      rationale: "named it",
      original: "check it",
      target_id: "u1",
      status: "pending",
    });
    expect(enhancer.calls).toEqual([["check it", ["ai: earlier"]]]);
  });

  it.each([null, proposal({ needs: false }), proposal({ text: "  " }), proposal({ text: "check it" })])(
    "no usable proposal resolves without a pause (%j)",
    async (result) => {
      const out = await promptEnhancerPropose({ messages: [new HumanMessage("check it")] }, ON, {
        enhancer: new Enhancer(result),
      });

      expect((out.prompt_enhancement as Json).status).toBe("resolved");
      expect((out.prompt_enhancement as Json).original).toBe("check it");
    },
  );

  it.each([
    { messages: [] },
    { messages: [new AIMessage("not a user turn")] },
    { messages: [new HumanMessage({ content: [{ type: "text", text: "multimodal" }] })] },
    { messages: [new HumanMessage("   ")] },
    { messages: [new HumanMessage("hi")], prompt_enhancement: { status: "resolved" } },
  ])("skipped without calling the enhancer (%#)", async (state) => {
    const enhancer = new Enhancer(proposal());
    expect(await promptEnhancerPropose(state, ON, { enhancer })).toEqual({});
    expect(enhancer.calls).toEqual([]);
  });
});

function pending(extra: Json = {}): Json {
  return {
    messages: [new HumanMessage({ content: "check it", id: "u1" })],
    prompt_enhancement: {
      proposal: "Check the 2023 lease.",
      rationale: "named it",
      original: "check it",
      target_id: "u1",
      status: "pending",
      ...extra,
    },
  };
}

/** The enhancer's question, then its result once `answer` is given. */
async function ask(state: Json, answer: unknown): Promise<[Json, Json | null]> {
  const first = await inStep("prompt_enhancer_ask", [], () => promptEnhancerAsk(state));
  const payload = "paused" in first ? (first.paused as Json) : null;
  const result = await inStep("prompt_enhancer_ask", [answer], () => promptEnhancerAsk(state));
  return [result as Json, payload];
}

describe("enhancer ask", () => {
  it.each([
    [{ accepted: true }, "Check the 2023 lease."],
    [{ accepted: false, response: "Check the 2021 lease." }, "Check the 2021 lease."],
    ["Check the 2022 lease.", "Check the 2022 lease."],
  ])("answer %j rewrites the message in place", async (answer, expected) => {
    const [result, payload] = await ask(pending(), answer);

    expect((payload!.inputRequest as Json).defaultText).toBe("Check the 2023 lease.");
    expect(String(payload!.prompt)).toContain("named it");
    const message = (result.messages as BaseMessage[])[0]!;
    expect(message.content).toBe(expected);
    expect(message.id).toBe("u1");
    expect((result.prompt_enhancement as Json).status).toBe("resolved");
  });

  it.each([{ accepted: false }, { accepted: "false" }, 42])(
    "dismissed or unreadable answer %j keeps the original",
    async (answer) => {
      const [result] = await ask(pending(), answer);

      expect("messages" in result).toBe(false);
      expect((result.prompt_enhancement as Json).status).toBe("resolved");
    },
  );

  it("a newer message is never overwritten", async () => {
    const state = pending();
    state.messages = [new HumanMessage({ content: "something newer", id: "u2" })];
    const [result] = await ask(state, { accepted: true });

    expect("messages" in result).toBe(false);
  });

  it("nothing pending is a pass-through", async () => {
    expect(await promptEnhancerAsk({ messages: [] })).toEqual({});
  });

  it("empty proposal resolves without a pause", async () => {
    const result = await inStep("prompt_enhancer_ask", [], () => promptEnhancerAsk(pending({ proposal: "" })));

    expect("paused" in result).toBe(false);
    expect(((result as Json).prompt_enhancement as Json).status).toBe("resolved");
  });
});

describe("recent snippets", () => {
  it("skip blank and non-text messages", async () => {
    const messages = [
      new HumanMessage("first"),
      new AIMessage(""),
      new AIMessage({ content: [{ type: "text", text: "blocks" }] }),
      new AIMessage("x".repeat(500)),
      new HumanMessage("current"),
    ];
    const enhancer = new Enhancer(null);
    await promptEnhancerPropose({ messages }, ON, { enhancer });
    await promptEnhancerPropose({ messages: [new HumanMessage("current")] }, ON, { enhancer });

    expect(enhancer.calls.map(([, recent]) => recent)).toEqual([["human: first", "ai: " + "x".repeat(400)], []]);
  });
});

describe("ask_user", () => {
  it.each([
    [{ response: " the 2023 one " }, "the 2023 one"],
    [{ notes: "notes win when alone" }, "notes win when alone"],
    [{ other: "x" }, ""],
    ["  plain text ", "plain text"],
    [null, ""],
  ])("answer %j", async (answer, expected) => {
    const askUser = createAskUserTool();
    const call = { name: "ask_user", args: { question: "  " }, id: "q1", type: "tool_call" as const };
    const first = await inStep("tools", [], () => askUser.invoke(call));
    const payload = (first as { paused: Json }).paused;
    const result = (await inStep("tools", [answer], () => askUser.invoke(call))) as ToolMessage;

    expect(result.content).toBe(expected);
    expect(payload.prompt).toBe("Please clarify.");
    expect(payload.tool_call_id).toBe("q1");
  });
});

describe("summary parts", () => {
  it("leave room for the summary they fold into", () => {
    const summary = "word ".repeat(3000);
    expect(partBudget(undefined, summary)).toBeNull();
    expect(partBudget(32_768, "")).toBe(16_384);
    expect(partBudget(32_768, summary)).toBe(16_384 - countText(summary));
    expect(partBudget(32_768, summary.repeat(10))).toBe(4_096);
  });
});

describe("each summary part", () => {
  it("leaves room for the summary the last one returned", async () => {
    const window = 8_000;
    const calls: [string, BaseMessage[]][] = [];
    const model = new ScriptedChatModel({ responses: [] });
    const host = makeHost(model, null, {
      memory: new Memory(),
      summarizer: {
        heading: "Earlier",
        summarize: (prior: string, dropped: BaseMessage[]) => {
          calls.push([prior, dropped]);
          return Promise.resolve("fact ".repeat(2_500));
        },
      },
      models: Object.assign(new StaticModels(model), { contextWindow: () => window }),
    });
    const messages = Array.from(
      { length: 8 },
      (_, k) => new HumanMessage({ content: "word ".repeat(900), id: `h${k}` }),
    );
    vi.mocked(findCutPoint).mockReturnValueOnce(7);
    await capturedInto([], () => compactMessages({ messages }, {}, { host, store: null }));

    expect(calls.length).toBeGreaterThan(2);
    for (const [prior, part] of calls)
      expect(part.length === 1 || countText(transcript(part)) <= partBudget(window, prior)!).toBe(true);
    expect(calls.reduce((n, [, part]) => n + part.length, 0)).toBe(7);
  });
});
