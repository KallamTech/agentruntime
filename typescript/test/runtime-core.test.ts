import { AIMessage, type BaseMessage, HumanMessage, RemoveMessage, type ToolMessage } from "@langchain/core/messages";
import { tool } from "@langchain/core/tools";
import { describe, expect, it } from "vitest";
import { z } from "zod";

import { SourceCollector } from "../src/citations.js";
import type { RunConfig } from "../src/context.js";
import { sleep, Signal } from "../src/engine-context.js";
import { createAgentRuntime } from "../src/graph.js";
import { EngineLimits, type EngineTool, ToolPolicy } from "../src/host.js";
import { currentAssistantMessageId, initAssistantMessageRef, REF_KEY } from "../src/message-ref.js";
import { ABANDONED_HITL_PLACEHOLDER, INTERRUPTED_PLACEHOLDER } from "../src/message-sanitize.js";
import { agentToken, astreamTurn, pendingInterrupt } from "../src/runner.js";
import {
  type AgentRuntime,
  interrupt,
  mergeMessages,
  NothingToContinue,
  NothingToResume,
  Resume,
  type RunInput,
  StepLimitReached,
  type ThreadState,
} from "../src/runtime.js";
import { emitEvent, emitLiveProgress, emitLiveProgressDone } from "../src/streaming.js";
import { capturedInto, makeHost, ScriptedChatModel, StaticTools } from "../src/testing.js";
import { MemoryThreadStore, type RunSignals } from "../src/threads.js";
import { createAskUserTool } from "../src/tools/ask-user.js";
import { createSourcesTool } from "../src/tools/cite-sources.js";

const CONFIG: RunConfig = { configurable: { thread_id: "t1" } };

function turn(text = "go"): Record<string, unknown> {
  return { messages: [new HumanMessage(text)] };
}

function batch(...calls: [name: string, id: string, args: Record<string, unknown>][]): AIMessage {
  return new AIMessage({
    content: "",
    tool_calls: calls.map(([name, id, args]) => ({ name, args, id, type: "tool_call" as const })),
  });
}

function results(messages: unknown): Record<string, unknown> {
  return Object.fromEntries(
    (messages as BaseMessage[])
      .filter((m) => m.getType() === "tool")
      .map((m) => [(m as ToolMessage).tool_call_id, m.content]),
  );
}

function messagesOf(values: Record<string, unknown>): BaseMessage[] {
  return values.messages as BaseMessage[];
}

function last(values: Record<string, unknown>): BaseMessage {
  const messages = messagesOf(values);
  return messages[messages.length - 1]!;
}

class ConnectionResetError extends Error {
  constructor(message = "") {
    super(message);
    this.name = "ConnectionResetError";
  }
}

class Crash extends Error {
  constructor() {
    super("crash");
    this.name = "Crash";
  }
}

class Counting {
  runs: string[] = [];
  tools: EngineTool[];

  constructor() {
    const record = tool(
      ({ label }: { label: string }) => {
        this.runs.push(label);
        return `recorded ${label}`;
      },
      { name: "record", description: "Record a side effect.", schema: z.object({ label: z.string() }) },
    ) as unknown as EngineTool;
    const approve = tool(
      ({ item }: { item: string }) => {
        this.runs.push(`approve-start ${item}`);
        return `answer: ${String(interrupt({ type: "input_request", prompt: `ok ${item}?` }))}`;
      },
      { name: "approve", description: "Ask before acting.", schema: z.object({ item: z.string() }) },
    ) as unknown as EngineTool;
    this.tools = [record, approve, createAskUserTool()];
  }
}

describe("merge", () => {
  it("append replace remove and ids", () => {
    const a = new HumanMessage({ content: "a", id: "1" });
    const merged = mergeMessages([a], [new AIMessage("b"), new HumanMessage({ content: "A", id: "1" })]);

    expect(merged.map((m) => m.content)).toEqual(["A", "b"]);
    expect(merged[1]!.id).toBeTruthy();
    expect(mergeMessages(merged, [new RemoveMessage({ id: "1" })])[0]!.content).toBe("b");
  });

  it("removing an unknown message fails loudly", () => {
    expect(() => mergeMessages([], [new RemoveMessage({ id: "nope" })])).toThrow();
  });
});

describe("pause", () => {
  it("interrupt outside a run is an error", () => {
    expect(() => interrupt({ prompt: "?" })).toThrow();
  });
});

describe("exact resume", () => {
  it("finished siblings never run again", async () => {
    const counting = new Counting();
    const model = new ScriptedChatModel({
      responses: [
        batch(
          ["record", "r1", { label: "before" }],
          ["approve", "p1", { item: "x" }],
          ["record", "r2", { label: "after" }],
        ),
        new AIMessage("done"),
      ],
    });
    const policy = new ToolPolicy({ pausing: ["approve", "ask_user"] });
    const runtime = createAgentRuntime(new MemoryThreadStore(), { host: makeHost(model, counting.tools, { policy }) });

    await runtime.invoke(turn(), CONFIG);
    expect(counting.runs).toEqual(["before", "after", "approve-start x"]);
    expect((await pendingInterrupt(runtime, CONFIG))!.prompt).toBe("ok x?");

    const values = await runtime.invoke(new Resume("yes"), CONFIG);
    expect(counting.runs).toEqual(["before", "after", "approve-start x", "approve-start x"]);
    expect(results(values.messages)).toEqual({ r1: "recorded before", r2: "recorded after", p1: "answer: yes" });
    expect(last(values).content).toBe("done");
  });

  it("two questions in one batch get their own answers", async () => {
    const model = new ScriptedChatModel({
      responses: [
        batch(["ask_user", "q1", { question: "first?" }], ["ask_user", "q2", { question: "second?" }]),
        new AIMessage("done"),
      ],
    });
    const runtime = createAgentRuntime(new MemoryThreadStore(), { host: makeHost(model, new Counting().tools) });

    await runtime.invoke(turn(), CONFIG);
    expect((await pendingInterrupt(runtime, CONFIG))!.prompt).toBe("first?");
    await runtime.invoke(new Resume("one"), CONFIG);
    expect((await pendingInterrupt(runtime, CONFIG))!.prompt).toBe("second?");
    const values = await runtime.invoke(new Resume("two"), CONFIG);

    expect(results(values.messages)).toEqual({ q1: "one", q2: "two" });
  });

  it("resuming with nothing pending is an error", async () => {
    const runtime = createAgentRuntime(new MemoryThreadStore(), {
      host: makeHost(new ScriptedChatModel({ responses: [] })),
    });
    await expect(runtime.invoke(new Resume("x"), CONFIG)).rejects.toThrow(NothingToResume);
  });
});

describe("abandoned pause", () => {
  it("a new message keeps real results and seals the question", async () => {
    const counting = new Counting();
    const model = new ScriptedChatModel({
      responses: [
        batch(["record", "r1", { label: "kept" }], ["ask_user", "q1", { question: "which?" }]),
        new AIMessage("moving on"),
      ],
    });
    const runtime = createAgentRuntime(new MemoryThreadStore(), { host: makeHost(model, counting.tools) });
    await runtime.invoke(turn(), CONFIG);

    const values = await runtime.invoke(turn("never mind, do something else"), CONFIG);

    const found = results(values.messages);
    expect(found.r1).toBe("recorded kept");
    expect(found.q1).toBe(ABANDONED_HITL_PLACEHOLDER);
    expect(counting.runs).toEqual(["kept"]);
    expect((await runtime.getState(CONFIG)).pending).toBeNull();
    const lastCall = model.calls[model.calls.length - 1]!;
    expect(lastCall[lastCall.length - 1]!.getType()).toBe("human");
  });
});

/** Stands in for the process dying mid-step: starting call `label` throws past the tool step. */
class CrashingTools extends StaticTools {
  constructor(
    available: EngineTool[],
    private readonly crashOn: Set<string>,
  ) {
    super({ available });
  }

  override label(name: string, args: unknown): string {
    const label = String((args as { label?: unknown } | null)?.label ?? "");
    if (this.crashOn.has(label)) {
      this.crashOn.delete(label);
      throw new Crash();
    }
    return name;
  }
}

describe("crash recovery", () => {
  function crashingRuntime(store: MemoryThreadStore, crashOn: Set<string>): [AgentRuntime, string[]] {
    const runs: string[] = [];
    const work = tool(
      ({ label }: { label: string }) => {
        runs.push(label);
        return `did ${label}`;
      },
      { name: "work", description: "Do some work.", schema: z.object({ label: z.string() }) },
    ) as unknown as EngineTool;
    const model = new ScriptedChatModel({
      responses: [batch(["work", "w1", { label: "a" }], ["work", "w2", { label: "b" }]), new AIMessage("all done")],
    });
    const runtime = createAgentRuntime(store, { host: makeHost(model, new CrashingTools([work], crashOn)) });
    return [runtime, runs];
  }

  it("continuing a dead run skips finished calls", async () => {
    const store = new MemoryThreadStore();
    const [runtime, runs] = crashingRuntime(store, new Set(["b"]));
    await expect(runtime.invoke(turn(), CONFIG)).rejects.toThrow(Crash);
    const state = await runtime.getState(CONFIG);
    expect(state.next).toBe("tools");
    expect(Object.keys(state.progress.done as object)).toEqual(["w1"]);

    const values = await runtime.invoke(null, CONFIG);

    expect(runs).toEqual(["a", "b"]);
    expect(results(values.messages)).toEqual({ w1: "did a", w2: "did b" });
    expect(last(values).content).toBe("all done");
    expect((await runtime.getState(CONFIG)).next).toBe("end");
  });

  it("a new message after a crash closes the dead batch", async () => {
    const store = new MemoryThreadStore();
    const [runtime] = crashingRuntime(store, new Set(["b"]));
    await expect(runtime.invoke(turn(), CONFIG)).rejects.toThrow(Crash);

    const model = new ScriptedChatModel({ responses: [new AIMessage("fresh")] });
    const fresh = createAgentRuntime(store, { host: makeHost(model) });
    const values = await fresh.invoke(turn("start over"), CONFIG);

    expect(results(values.messages)).toEqual({ w1: "did a", w2: INTERRUPTED_PLACEHOLDER });
    expect(last(values).content).toBe("fresh");
  });

  it("continue is a no-op when nothing is unfinished and refused while a pause waits", async () => {
    const model = new ScriptedChatModel({ responses: [new AIMessage("ok")] });
    const runtime = createAgentRuntime(new MemoryThreadStore(), { host: makeHost(model) });
    await runtime.invoke(turn(), CONFIG);
    const before = await runtime.getState(CONFIG);

    await runtime.invoke(null, CONFIG);
    expect((await runtime.getState(CONFIG)).version).toBe(before.version);

    const asking = new ScriptedChatModel({ responses: [batch(["ask_user", "q", { question: "?" }])] });
    const paused = createAgentRuntime(new MemoryThreadStore(), { host: makeHost(asking, new Counting().tools) });
    await paused.invoke(turn(), CONFIG);
    await expect(paused.invoke(null, CONFIG)).rejects.toThrow(NothingToContinue);
    expect((await pendingInterrupt(paused, CONFIG))!.prompt).toBe("?");
    expect((await paused.runOf(CONFIG))!.state).toBe("paused");
  });
});

describe("saving", () => {
  it("progress saves do not resend the history", async () => {
    class CountingStore extends MemoryThreadStore {
      full: number[] = [];
      progress: [string, Record<string, unknown>][] = [];

      override save(
        threadId: string,
        document: string,
        version: number,
        runId?: string | null,
        owner?: string | null,
      ): Promise<RunSignals | null> {
        this.full.push(version);
        return super.save(threadId, document, version, runId, owner);
      }

      override saveProgress(
        threadId: string,
        progress: string,
        nextStep: string,
        version: number,
        runId?: string | null,
        owner?: string | null,
      ): Promise<RunSignals | null> {
        this.progress.push([nextStep, JSON.parse(progress) as Record<string, unknown>]);
        return super.saveProgress(threadId, progress, nextStep, version, runId, owner);
      }
    }

    const look = tool(
      async ({ n }: { n: number }) => {
        await sleep(10);
        return `seen ${n}`;
      },
      { name: "look", description: "Look.", schema: z.object({ n: z.number() }) },
    ) as unknown as EngineTool;
    const store = new CountingStore();
    const model = new ScriptedChatModel({
      responses: [batch(["look", "l1", { n: 1 }], ["look", "l2", { n: 2 }]), new AIMessage("ok")],
    });
    const runtime = createAgentRuntime(store, { host: makeHost(model, [look]) });
    const values = await runtime.invoke(turn(), CONFIG);

    expect(store.progress.length).toBeGreaterThan(0);
    expect(new Set(store.progress.map(([step]) => step))).toEqual(new Set(["tools"]));
    for (const [, payload] of store.progress) {
      expect(payload).not.toHaveProperty("values");
      for (const key of Object.keys(payload.done as object)) expect(["l1", "l2"]).toContain(key);
    }
    expect(store.full.length).toBeLessThanOrEqual(6);
    const state = await runtime.getState(CONFIG);
    expect(state.next).toBe("end");
    expect(state.progress).toEqual({});
    expect(messagesOf(state.values).map((m) => m.id)).toEqual(messagesOf(values).map((m) => m.id));
  });

  it("a failed write fails the run", async () => {
    class Failing extends MemoryThreadStore {
      override save(): Promise<RunSignals | null> {
        return Promise.reject(new ConnectionResetError("db gone"));
      }
    }

    const model = new ScriptedChatModel({ responses: [new AIMessage("ok")] });
    const runtime = createAgentRuntime(new Failing(), { host: makeHost(model) });
    await expect(runtime.invoke(turn(), CONFIG)).rejects.toThrow(ConnectionResetError);
  });

  it("a new turn is saved before its first step runs", async () => {
    const store = new MemoryThreadStore();
    const model = new ScriptedChatModel({ responses: [] });
    const runtime = createAgentRuntime(store, { host: makeHost(model) });
    await expect(runtime.invoke(turn("kept"), CONFIG)).rejects.toThrow(/script exhausted/);

    const [document] = (await store.load("t1"))!;
    const values = document.values as { messages: Record<string, unknown>[] };
    expect(values.messages[0]).toEqual({ role: "user", content: "kept", id: values.messages[0]!.id });
    expect(document.format).toBe(1);
    expect(document.next).toBe("agent");
  });

  it("an older version never overwrites a newer one", async () => {
    const store = new MemoryThreadStore();
    await store.save("t", JSON.stringify({ values: { messages: [] }, n: 2 }), 2);
    await store.save("t", JSON.stringify({ values: { messages: [] }, n: 1 }), 1);

    const [document, version] = (await store.load("t"))!;
    expect([document.n, version]).toEqual([2, 2]);
  });

  it("state that json cannot hold fails loudly", async () => {
    const look = tool(() => "seen", {
      name: "look",
      description: "Look.",
      schema: z.object({}),
    }) as unknown as EngineTool;
    const model = new ScriptedChatModel({ responses: [new AIMessage("ok")] });
    const runtime = createAgentRuntime(new MemoryThreadStore(), { host: makeHost(model, [look]) });
    await expect(runtime.invoke({ messages: [new HumanMessage("hi")], bad: 10n }, CONFIG)).rejects.toThrow(TypeError);
  });

  it("the step limit stops the run and keeps its state", async () => {
    const look = tool(() => "seen", {
      name: "look",
      description: "Look.",
      schema: z.object({}),
    }) as unknown as EngineTool;
    const model = new ScriptedChatModel({
      responses: Array.from({ length: 20 }, (_, i) => batch(["look", `l${i}`, {}])),
      latency: 0,
    });
    const runtime = createAgentRuntime(new MemoryThreadStore(), {
      host: makeHost(model, [look], { limits: new EngineLimits({ maxSteps: 6, wrapUpRemainingSteps: -1 }) }),
    });
    await expect(runtime.invoke(turn(), CONFIG)).rejects.toThrow(StepLimitReached);
    const state = await runtime.getState(CONFIG);
    expect(messagesOf(state.values).length).toBeGreaterThan(1);
  });
});

describe("streaming", () => {
  it("closing the stream cancels the run", async () => {
    const started = new Signal();
    const slow = tool(
      async (_input: Record<string, never>, config) => {
        started.set();
        await sleep(30_000, (config as { signal?: AbortSignal }).signal);
        return "never";
      },
      { name: "slow", description: "Takes forever.", schema: z.object({}) },
    ) as unknown as EngineTool;
    const model = new ScriptedChatModel({ responses: [batch(["slow", "s1", {}])] });
    const runtime = createAgentRuntime(new MemoryThreadStore(), { host: makeHost(model, [slow]) });
    const stream = runtime.stream(turn(), CONFIG);
    for await (const [kind, payload] of stream) {
      if (kind === "custom" && (payload as { type?: string }).type === "step_start") break;
    }
    await within(started.wait(), 2000);
    await within(stream.return(undefined), 2000);
  });

  it("a failing run raises from the stream", async () => {
    const boom = tool(() => "never", {
      name: "boom",
      description: "Fails hard.",
      schema: z.object({ label: z.string() }),
    }) as unknown as EngineTool;
    const model = new ScriptedChatModel({ responses: [batch(["boom", "b1", { label: "x" }])] });
    const runtime = createAgentRuntime(new MemoryThreadStore(), {
      host: makeHost(model, new CrashingTools([boom], new Set(["x"]))),
    });
    await expect(drain(runtime.stream(turn(), CONFIG))).rejects.toThrow(Crash);
  });

  it("a failing load is marked retryable", async () => {
    class Broken extends MemoryThreadStore {
      override load(): Promise<null> {
        return Promise.reject(new ConnectionResetError());
      }
    }

    const runtime = createAgentRuntime(new Broken(), { host: makeHost(new ScriptedChatModel({ responses: [] })) });
    const error = await drain(runtime.stream(turn(), CONFIG)).then(
      () => null,
      (e: unknown) => e,
    );
    expect(error).toBeInstanceOf(ConnectionResetError);
    expect((error as { beforeRun?: boolean }).beforeRun).toBe(true);
  });
});

async function drain<T>(stream: AsyncIterable<T>): Promise<T[]> {
  const items: T[] = [];
  for await (const item of stream) items.push(item);
  return items;
}

function within<T>(promise: Promise<T>, ms: number): Promise<T> {
  let timer: ReturnType<typeof setTimeout> | undefined;
  return Promise.race([
    promise,
    new Promise<never>((_, reject) => {
      timer = setTimeout(() => reject(new Error(`timed out after ${ms} ms`)), ms);
    }),
  ]).finally(() => clearTimeout(timer));
}

describe("message ref", () => {
  it("ref wins over the original id", () => {
    const configurable: Record<string, unknown> = { assistant_message_id: "m1" };
    const ref = initAssistantMessageRef(configurable, "m1");
    ref.id = "m2";

    expect(configurable[REF_KEY]).toBe(ref);
    expect(currentAssistantMessageId(configurable)).toBe("m2");
  });

  it("falls back to the configurable id", () => {
    const configurable: Record<string, unknown> = { assistant_message_id: "m1" };
    initAssistantMessageRef(configurable, null);

    expect(currentAssistantMessageId(configurable)).toBe("m1");
  });

  it("non dict has no id", () => {
    expect(currentAssistantMessageId(null)).toBeNull();
  });
});

describe("stream events", () => {
  it("events go to the stream writer", () => {
    const events: unknown[] = [];
    capturedInto(events, () => {
      emitEvent({ type: "x" });
      emitLiveProgress(1, 3, "Reading 1 of 3", false);
      emitLiveProgressDone();
    });

    expect(events).toEqual([
      { type: "x" },
      { type: "live_progress", current: 1, total: 3, text: "Reading 1 of 3", canCancel: false },
      { type: "live_progress_done" },
    ]);
  });

  it("emitting outside a graph is a no-op", () => {
    expect(() => emitEvent({ type: "x" })).not.toThrow();
  });
});

function loadError(): ConnectionResetError {
  return Object.assign(new ConnectionResetError("stale connection"), { beforeRun: true });
}

class FakeRuntime {
  calls = 0;

  constructor(
    private readonly scripts: unknown[][],
    private readonly state: ThreadState | null = null,
  ) {}

  async *stream(): AsyncGenerator<unknown> {
    this.calls += 1;
    for (const item of this.scripts.shift()!) {
      if (item instanceof Error) throw item;
      yield item;
    }
  }

  getState(): Promise<ThreadState | null> {
    return Promise.resolve(this.state);
  }

  get runtime(): AgentRuntime {
    return this as unknown as AgentRuntime;
  }
}

const retryOn = (error: unknown) => error instanceof ConnectionResetError;

function turnOf(fake: FakeRuntime, withRetry = true): AsyncGenerator<unknown> {
  return astreamTurn(fake.runtime, null as RunInput, {}, withRetry ? { retryOn } : {});
}

describe("runner", () => {
  it("a load failure is retried once", async () => {
    const fake = new FakeRuntime([[loadError()], [["custom", { type: "x" }]]]);
    expect(await drain(turnOf(fake))).toEqual([["custom", { type: "x" }]]);
    expect(fake.calls).toBe(2);
  });

  it("a second load failure is raised", async () => {
    const fake = new FakeRuntime([[loadError()], [loadError()]]);
    await expect(drain(turnOf(fake))).rejects.toThrow(ConnectionResetError);
    expect(fake.calls).toBe(2);
  });

  it("a failure after the run started is never retried", async () => {
    const fake = new FakeRuntime([[new ConnectionResetError("mid-run")]]);
    await expect(drain(turnOf(fake))).rejects.toThrow(ConnectionResetError);
    expect(fake.calls).toBe(1);
  });

  it("failure after a chunk is not retried", async () => {
    const fake = new FakeRuntime([[["custom", {}], loadError()]]);
    const seen: unknown[] = [];
    await expect(
      (async () => {
        for await (const chunk of turnOf(fake)) seen.push(chunk);
      })(),
    ).rejects.toThrow(ConnectionResetError);
    expect(seen).toEqual([["custom", {}]]);
    expect(fake.calls).toBe(1);
  });

  it("other errors are not retried", async () => {
    const error = Object.assign(new Error("bad"), { beforeRun: true });
    await expect(drain(turnOf(new FakeRuntime([[error]])))).rejects.toThrow("bad");
  });

  it("empty stream ends quietly", async () => {
    expect(await drain(turnOf(new FakeRuntime([[]]), false))).toEqual([]);
  });

  it("pending interrupt shapes", async () => {
    const state = (value?: unknown): ThreadState => ({
      values: { messages: [] },
      pending: value === undefined ? null : { step: "tools", scope: "q1", value, answers: {}, progress: {} },
      version: 0,
      next: null,
      progress: {},
      answers: {},
    });

    expect(await pendingInterrupt(new FakeRuntime([], state()).runtime, {})).toBeNull();
    expect(await pendingInterrupt(new FakeRuntime([], state("Pick one")).runtime, {})).toEqual({
      prompt: "Pick one",
    });
    expect(await pendingInterrupt(new FakeRuntime([], state({ type: "input_request" })).runtime, {})).toEqual({
      type: "input_request",
    });
  });

  it("agent token only takes token items", () => {
    expect(agentToken(["token", "hi"])).toBe("hi");
    expect(agentToken(["token", ""])).toBeNull();
    expect(agentToken(["custom", { type: "x" }])).toBeNull();
    expect(agentToken("not a tuple")).toBeNull();
  });
});

describe("cite sources tool", () => {
  function sourcesTool(): [EngineTool, SourceCollector] {
    const collector = new SourceCollector();
    return [createSourcesTool(collector), collector];
  }

  it("records documents and urls", async () => {
    const [sources, collector] = sourcesTool();
    const result = await sources.invoke({
      sources: [
        { document_id: 3, page_numbers: [1, 2] },
        { url: "https://example.com/a?utm_source=x", title: "A" },
        "junk",
      ],
    });

    expect(result).toBe("Recorded 2 source citations. Ignored 1 invalid source entry.");
    expect(collector.getAll().map((s) => [s.document_id, s.url])).toEqual([
      [3, null],
      [null, "https://example.com/a"],
    ]);
  });

  const shapes: [unknown, string][] = [
    [undefined, "No sources to record."],
    [{}, "No sources to record."],
    [[], "Recorded 0 source citations."],
    [["a", "b"], "Recorded 0 source citations. Ignored 2 invalid source entries."],
    [{ document_id: 4 }, "Recorded 1 source citations."],
  ];
  for (const [payload, expected] of shapes) {
    it(`payload shapes: ${JSON.stringify(payload) ?? "none"}`, async () => {
      const [sources] = sourcesTool();
      expect(await sources.invoke(payload === undefined ? {} : { sources: payload })).toBe(expected);
    });
  }

  it("duplicate citation is not recorded twice", async () => {
    const [sources] = sourcesTool();
    await sources.invoke({ sources: [{ document_id: 3, page_numbers: [1] }] });
    expect(await sources.invoke({ sources: [{ document_id: 3, page_numbers: [1] }] })).toBe(
      "Recorded 0 source citations.",
    );
  });
});
