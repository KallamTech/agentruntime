import { AIMessage, type BaseMessage, HumanMessage, SystemMessage, ToolMessage } from "@langchain/core/messages";
import { describe, expect, it } from "vitest";

import { AuxModel, complete, messageText } from "../src/aux-model.js";
import { DIGEST_INSTRUCTIONS, ModelDigester } from "../src/digest.js";
import { createAgentRuntime, finishedTurn } from "../src/graph.js";
import type { FinishedTurn, TurnHook } from "../src/host.js";
import { DEFAULT_KINDS, MemoryExtractor, memoryKey, parseMemories } from "../src/memory-extract.js";
import { formatRetrievedIndex } from "../src/retrieved-context.js";
import { emitEvent } from "../src/streaming.js";
import { ModelSummarizer, transcript } from "../src/summary.js";
import { capturedInto, makeHost, ScriptedChatModel, StaticModels } from "../src/testing.js";
import { MemoryThreadStore } from "../src/threads.js";
import { makeTitle, Titles } from "../src/titles.js";
import { UsageLedger } from "../src/usage.js";

function aux(replies: (AIMessage | Error)[], fields: { timeoutSeconds?: number; latency?: number } = {}) {
  const model = new ScriptedChatModel({ responses: replies, latency: fields.latency });
  return { model, aux: new AuxModel({ models: new StaticModels(model), modelId: "aux", ...fields }) };
}

function turn(fields: Partial<FinishedTurn> = {}): FinishedTurn {
  return {
    threadId: "t",
    runId: "r1",
    turn: 1,
    question: "I prefer short answers.",
    answer: "Noted.",
    contentSeen: false,
    configurable: { thread_id: "t" },
    ...fields,
  };
}

const content = (messages: BaseMessage[]) => messages.map((m) => m.content);

describe("AuxModel and complete", () => {
  it("sends one system and user message and reports usage", async () => {
    const { model, aux: a } = aux([
      new AIMessage({
        content: [
          { type: "text", text: "  Hello " },
          { type: "thinking", thinking: "x" },
        ],
        usage_metadata: { input_tokens: 5, output_tokens: 2, total_tokens: 7 },
      }),
    ]);
    const events: unknown[] = [];
    const text = await capturedInto(events, () => complete(a, "System.", "User.", { task: "probe" }));

    expect(text).toBe("Hello");
    expect(model.calls).toHaveLength(1);
    expect(model.calls[0]![0]).toBeInstanceOf(SystemMessage);
    expect(content(model.calls[0]!)).toEqual(["System.", "User."]);
    expect(model.callBindings).toEqual([{ tools: [], tool_choice: null }]);
    expect(events).toEqual([
      {
        type: "usage",
        task: "probe",
        model: "aux",
        input_tokens: 5,
        output_tokens: 2,
        cached_tokens: 0,
        reasoning_tokens: 0,
      },
    ]);
  });

  it("gives up after its timeout", async () => {
    const { aux: a } = aux([new AIMessage("late")], { timeoutSeconds: 0.01, latency: 1 });
    await expect(complete(a, "s", "u", { task: "probe" })).rejects.toThrow();
  });

  it("keeps text parts only", () => {
    expect(messageText("plain")).toBe("plain");
    expect(messageText([{ type: "text", text: "a" }, { type: "image_url" }, "b"])).toBe("a");
  });
});

describe("ModelDigester", () => {
  it("wraps its digest and drops an empty one", async () => {
    const { model, aux: a } = aux([new AIMessage("x".repeat(50)), new AIMessage("   ")]);
    const digester = new ModelDigester({
      model: a,
      maxChars: 10,
      wrap: (text, source) => `<${text}|${source.length}>`,
    });

    expect(await digester.digest("read", { doc: "é" }, "body", "Q?")).toBe("<xxxxxxxxxx|4>");
    expect(await digester.digest("read", {}, "body", "Q?")).toBeNull();
    expect(content(model.calls[0]!)).toEqual([
      DIGEST_INSTRUCTIONS,
      'Question: Q?\n\nTool: read({"doc": "\\u00e9"})\n\nResult:\nbody',
    ]);
  });
});

describe("ModelSummarizer", () => {
  it("renders each message kind in the transcript", () => {
    const messages = [
      new HumanMessage("Hi "),
      new AIMessage({ content: "", tool_calls: [{ id: "c1", name: "read", args: { doc: "a" }, type: "tool_call" }] }),
      new ToolMessage({ content: " Body ", tool_call_id: "c1", name: "read" }),
      new AIMessage("Done."),
      new SystemMessage("Note."),
    ];
    expect(transcript(messages)).toBe(
      'USER: Hi\n  → tool_call: read({"doc": "a"})\nTOOL[read]: Body\nASSISTANT: Done.\nNote.',
    );
    expect(transcript([])).toBe("(no messages)");
  });

  it("fills in max_tokens and fails on an empty reply", async () => {
    const { model, aux: a } = aux([new AIMessage("Summary."), new AIMessage("")]);
    const summarizer = new ModelSummarizer({ model: a, instructions: "Under {max_tokens}.", maxTokens: 7 });

    expect(await summarizer.summarize("Before.", [new HumanMessage("x")], {})).toBe("Summary.");
    expect(await summarizer.summarize("", [], {})).toBeNull();
    expect(content(model.calls[0]!)).toEqual([
      "Under 7.",
      "PREVIOUS SUMMARY:\nBefore.\n\nMESSAGES BEING DROPPED (in order):\nUSER: x",
    ]);
    expect(String(model.calls[1]![1]!.content)).toContain("None yet.");
  });
});

describe("MemoryExtractor", () => {
  it("reads only a JSON array of known kinds", () => {
    expect(parseMemories("nothing here", DEFAULT_KINDS)).toEqual([]);
    expect(parseMemories("[not json]", DEFAULT_KINDS)).toEqual([]);
    expect(parseMemories('{"type": "fact"}', DEFAULT_KINDS)).toEqual([]);
    expect(parseMemories('["fact", {"type": 1, "content": "x"}]', DEFAULT_KINDS)).toEqual([]);
    expect(parseMemories('[{"type": "fact", "content": " A. "}]', DEFAULT_KINDS)).toEqual([
      { key: memoryKey("fact", "A."), type: "fact", content: "A." },
    ]);
  });

  it("falls back to objects written one after another", () => {
    const contents = (reply: string) => parseMemories(reply, DEFAULT_KINDS).map((m) => m.content);
    expect(
      contents(
        '{"type": "preference", "content": "Short bullet points."}\n' +
          '{"type": "fact", "content": "The client is the tenant."}',
      ),
    ).toEqual(["Short bullet points.", "The client is the tenant."]);
    expect(
      contents(
        'Memories:\n{"type": "fact", "content": "Clause {4} says \\"rent [1]\\"."},\n{oops}\n' +
          '{"type": "fact", "content": "cut off\n{"type": "decision", "content": "Dispute it."}',
      ),
    ).toEqual(['Clause {4} says "rent [1]".', "Dispute it."]);
    expect(contents('{"type": "fact", "content": "A.", "meta": {"b": 1}} {"type": "fact"')).toEqual(["A."]);
    expect(contents('[{"type": "fact", "content": "A."}]\n{"type": "fact", "content": "B."}')).toEqual(["A."]);
    expect(contents('[]\n{"type": "fact", "content": "A."}\n{"type": "fact", "content": "A."}')).toEqual(["A."]);
    expect(contents("{} {not json} [1, 2]")).toEqual([]);
  });

  it("skips turns it is not asked about and saves nothing from an empty reply", async () => {
    const { model, aux: a } = aux([new AIMessage("[]")]);
    const saved: unknown[] = [];
    const save = (_c: unknown, memories: unknown) => {
      saved.push(memories);
      return Promise.resolve();
    };

    await new MemoryExtractor({ model: a, save, when: () => false }).afterTurn(turn());
    await new MemoryExtractor({ model: a, save }).afterTurn(turn({ question: "  " }));
    expect(model.calls).toEqual([]);
    await new MemoryExtractor({ model: a, save, kinds: { note: "anything" } }).afterTurn(turn());
    expect(saved).toEqual([]);
    expect(String(model.calls[0]![0]!.content)).toContain("- note: anything");
  });
});

describe("titles", () => {
  it("cleans the reply and takes role maps", async () => {
    const { model, aux: a } = aux([new AIMessage('"Rent   of the\tlease"'), new AIMessage("'")]);
    const conversation = [
      { role: "user", content: "Rent?" },
      { role: "assistant", content: "" },
      new ToolMessage({ content: "x", tool_call_id: "c" }),
    ];

    expect(await makeTitle(a, conversation, { maxChars: 11 })).toBe("Rent of the");
    await expect(makeTitle(a, conversation)).rejects.toThrow();
    await expect(makeTitle(a, [])).rejects.toThrow();
    expect(model.calls[0]![1]!.content).toBe("Conversation:\nuser: Rent?\n\nTitle:");
  });

  it("asks wanted first, then emits and saves", async () => {
    const { aux: a } = aux([new AIMessage("Lease rent")]);
    const saved: string[] = [];
    const save = (_c: unknown, title: string) => {
      saved.push(title);
      return Promise.resolve();
    };
    const events: unknown[] = [];
    await capturedInto(events, async () => {
      await new Titles({ model: a, save, wanted: () => Promise.resolve(false) }).run([new HumanMessage("Rent?")], {});
      await new Titles({ model: a, save }).run([new HumanMessage("Rent?")], {});
      await new Titles({ model: a, save }).run([new HumanMessage("Rent?")], {});
    });

    expect(saved).toEqual(["Lease rent"]);
    expect(events).toEqual([{ type: "title", title: "Lease rent" }]);
    expect(new Titles({ model: a, save, turns: 2 }).due(2)).toBe(true);
    expect(new Titles({ model: a, save }).due(0)).toBe(false);
  });
});

describe("UsageLedger", () => {
  it("sums per model", () => {
    const ledger = new UsageLedger();
    ledger.add({ type: "model_call", model: "a", input_tokens: 10, output_tokens: 2 });
    ledger.add({ type: "usage", task: "t", model: "a", input_tokens: 1, cached_tokens: 4 });
    ledger.add({ type: "usage", model: "b", output_tokens: 3, reasoning_tokens: 1 });
    ledger.add({ type: "tool_status", model: "a", input_tokens: 99 });

    expect(ledger.byModel().a).toEqual({
      calls: 2,
      input_tokens: 11,
      output_tokens: 2,
      cached_tokens: 4,
      reasoning_tokens: 0,
    });
    expect(ledger.total()).toEqual({
      calls: 3,
      input_tokens: 11,
      output_tokens: 5,
      cached_tokens: 4,
      reasoning_tokens: 1,
    });
  });
});

describe("retrieved index", () => {
  it("is empty without items", () => {
    expect(formatRetrievedIndex([])).toBe("");
    expect(formatRetrievedIndex(["document: D1"]).endsWith("\n\n- document: D1")).toBe(true);
  });
});

class Hook implements TurnHook {
  turns: FinishedTurn[] = [];

  constructor(
    private readonly gate: Promise<void> | null = null,
    private readonly fail = false,
  ) {}

  async afterTurn(finished: FinishedTurn): Promise<void> {
    if (this.gate) await this.gate;
    emitEvent({ type: "usage", task: "hook", model: "m", input_tokens: 1 });
    emitEvent({ type: "tool_status", text: "ignored" });
    if (this.fail) throw new Error("hook broke");
    this.turns.push(finished);
  }
}

const config = (runId: string) => ({ configurable: { thread_id: "t", run_id: runId } });

describe("turn hooks", () => {
  it("run detached, send usage to onUsage and never after a failure", async () => {
    const usage: [Record<string, unknown>, Record<string, unknown>][] = [];
    const hook = new Hook();
    const broken = new Hook(null, true);
    const model = new ScriptedChatModel({ responses: [new AIMessage("Hi."), new Error("down")] });
    const host = makeHost(model, [], {
      turnHooks: [hook, broken],
      onUsage: (event, conf) => usage.push([event, conf]),
    });
    const runtime = createAgentRuntime(new MemoryThreadStore(), { host });

    await runtime.invoke({ messages: [new HumanMessage("Hello")] }, config("r1"));
    await expect(runtime.invoke({ messages: [new HumanMessage("Again")] }, config("r2"))).rejects.toThrow();
    expect(await runtime.settled()).toBe(true);

    expect(hook.turns.map((t) => [t.question, t.answer, t.turn])).toEqual([["Hello", "Hi.", 1]]);
    expect(usage.map(([e]) => e.task)).toEqual(["hook", "hook"]);
    expect(usage[0]![1].run_id).toBe("r1");
  });

  it("are waited for with a bound", async () => {
    const hook = new Hook(new Promise<void>(() => undefined));
    const host = makeHost(new ScriptedChatModel({ responses: [new AIMessage("Hi.")] }), [], { turnHooks: [hook] });
    const runtime = createAgentRuntime(new MemoryThreadStore(), { host });
    await runtime.invoke({ messages: [new HumanMessage("Hello")] }, config("r1"));

    expect(await runtime.settled(0.01)).toBe(false);
    await runtime.shutdown(0.01);
    expect(runtime.stopping).toBe(true);
    expect(hook.turns).toEqual([]);
  });

  it("don't start for a run without an answer", async () => {
    const hook = new Hook();
    const host = makeHost(new ScriptedChatModel({ responses: [new AIMessage("   "), new AIMessage("")] }), [], {
      turnHooks: [hook],
    });
    const runtime = createAgentRuntime(new MemoryThreadStore(), { host });
    await runtime.invoke({ messages: [new HumanMessage("Hello")] }, config("r1"));
    await runtime.settled();
    expect(hook.turns).toEqual([]);
  });

  it("take the answer written beside the last tool call", () => {
    const host = makeHost(new ScriptedChatModel({ responses: [] }));
    const answer = (messages: BaseMessage[]) => finishedTurn(host, { messages }, config("r1"))?.answer ?? null;
    const cited = (text: string, id: string) => [
      new AIMessage({ content: text, tool_calls: [{ id, name: "cite", args: {}, type: "tool_call" }] }),
      new ToolMessage({ content: "Cited.", tool_call_id: id }),
    ];
    const ask = new HumanMessage("What is the rent?");
    const end = new AIMessage("");
    expect(answer([ask, ...cited("Rent is 3,500.", "c1"), end])).toBe("Rent is 3,500.");
    expect(answer([ask, ...cited("Old.", "c1"), ...cited("New.", "c2"), end])).toBe("New.");
    expect(answer([ask, ...cited("First.", "c1"), ...cited(" ", "c2"), end])).toBe("First.");
    expect(answer([ask, new AIMessage("Old answer."), ask, ...cited("", "c1"), end])).toBeNull();
    expect(answer([ask, ...cited("Rent is 3,500.", "c1")])).toBeNull();
    expect(answer([ask, cited("Rent is 3,500.", "c1")[0]!])).toBeNull();
  });
});

describe("titles in a chat", () => {
  it("reach the stream on the first turn", async () => {
    const main = new ScriptedChatModel({ responses: [new AIMessage("Hi.")] });
    const titler = new ScriptedChatModel({ responses: [new AIMessage("Greeting")] });
    const saved: [unknown, string][] = [];
    const titles = new Titles({
      model: new AuxModel({ models: new StaticModels(titler), modelId: "titler" }),
      save: (configurable, title) => {
        saved.push([configurable.run_id, title]);
        return Promise.resolve();
      },
    });
    const runtime = createAgentRuntime(new MemoryThreadStore(), { host: makeHost(main, [], { titles }) });
    const events: unknown[] = [];
    for await (const [kind, payload] of runtime.stream({ messages: [new HumanMessage("Hello")] }, config("r1"))) {
      if (kind === "custom") events.push(payload);
    }

    expect(events).toContainEqual({ type: "title", title: "Greeting" });
    expect(saved).toEqual([["r1", "Greeting"]]);
  });
});
