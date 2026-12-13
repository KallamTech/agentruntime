import type { CallbackManagerForLLMRun } from "@langchain/core/callbacks/manager";
import { AIMessage, type BaseMessage, HumanMessage } from "@langchain/core/messages";
import type { ChatResult } from "@langchain/core/outputs";
import { tool } from "@langchain/core/tools";
import { describe, expect, it } from "vitest";
import { z } from "zod";

import type { RunConfig } from "../src/context.js";
import { CancelledError, Signal, sleep } from "../src/engine-context.js";
import { createAgentRuntime } from "../src/graph.js";
import { EngineLimits, type EngineTool } from "../src/host.js";
import { FORMAT, toJson } from "../src/messages.js";
import {
  type AgentRuntime,
  inBackground,
  NothingToResume,
  reportProgress,
  Resume,
  RunLost,
  RunStopRequested,
  RunTimedOut,
  type Step,
  ThreadBusy,
} from "../src/runtime.js";
import { emitEvent } from "../src/streaming.js";
import { makeHost, type MakeHostOptions, ScriptedChatModel } from "../src/testing.js";
import {
  DONE,
  FAILED,
  INBOX_ENTRY_LIMIT,
  INBOX_LIMIT,
  InboxEntryTooLarge,
  InboxFull,
  type InboxEntry,
  MemoryThreadStore,
  PAUSED,
  RUNNING,
  RunInfo,
  type RunSignals,
  STOPPED,
  type ThreadDocument,
  UnknownFormat,
  type ThreadStore,
} from "../src/threads.js";
import { createAskUserTool } from "../src/tools/ask-user.js";

const CONFIG: RunConfig = { configurable: { thread_id: "t" } };

function turn(text = "go"): Record<string, unknown> {
  return { messages: [new HumanMessage(text)] };
}

function batch(labels: string[], callPrefix = "c"): AIMessage {
  return new AIMessage({
    content: "",
    tool_calls: labels.map((label) => ({
      name: "record",
      args: { label },
      id: `${callPrefix}-${label}`,
      type: "tool_call" as const,
    })),
  });
}

function script(): AIMessage[] {
  return [batch(["a", "b"]), batch(["c"], "d"), new AIMessage("done")];
}

function call(name: string, id: string, args: Record<string, unknown> = {}): AIMessage {
  return new AIMessage({ content: "", tool_calls: [{ name, args, id, type: "tool_call" }] });
}

class Boom extends Error {
  constructor(message: string) {
    super(message);
    this.name = "Boom";
  }
}

class ConnectionError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "ConnectionError";
  }
}

function signalOf(config: unknown): AbortSignal | undefined {
  return (config as { signal?: AbortSignal } | undefined)?.signal;
}

function recordTool(body: (label: string, signal: AbortSignal | undefined) => Promise<string>): EngineTool {
  return tool(async ({ label }: { label: string }, config) => body(label, signalOf(config)), {
    name: "record",
    description: "Record a side effect.",
    schema: z.object({ label: z.string() }),
  }) as unknown as EngineTool;
}

class Effects {
  runs: string[] = [];
  tools: EngineTool[] = [
    recordTool(async (label) => {
      this.runs.push(label);
      return `recorded ${label}`;
    }),
    createAskUserTool(),
  ];
}

class AlwaysAnswers extends ScriptedChatModel {
  override _generate(
    messages: BaseMessage[],
    options: this["ParsedCallOptions"],
    runManager?: CallbackManagerForLLMRun,
  ): Promise<ChatResult> {
    this.responses.push(new AIMessage("ok"));
    return super._generate(messages, options, runManager);
  }
}

async function live(store: ThreadStore, ...owners: string[]): Promise<void> {
  for (const owner of owners) await store.renewLease(owner, 60);
}

/** One process's view of a shared store; once killed, none of its writes land. */
class Process implements ThreadStore {
  dead = false;

  constructor(readonly shared: MemoryThreadStore) {}

  private guarded<T>(write: () => Promise<T>): Promise<T> {
    if (this.dead) return Promise.reject(new ConnectionError("the process is gone"));
    return write();
  }

  load(threadId: string): Promise<[ThreadDocument, number] | null> {
    return this.shared.load(threadId);
  }

  save(t: string, d: string, v: number, r?: string | null, o?: string | null): Promise<RunSignals | null> {
    return this.guarded(() => this.shared.save(t, d, v, r, o));
  }

  saveProgress(t: string, p: string, n: string, v: number, r?: string | null, o?: string | null) {
    return this.guarded(() => this.shared.saveProgress(t, p, n, v, r, o));
  }

  delete(threadId: string): Promise<void> {
    return this.shared.delete(threadId);
  }

  runOf(threadId: string): Promise<RunInfo | null> {
    return this.shared.runOf(threadId);
  }

  claim(threadId: string, run: RunInfo, options?: { replacing?: RunInfo | null }): Promise<boolean> {
    return this.guarded(() => this.shared.claim(threadId, run, options));
  }

  end(threadId: string, run: RunInfo): Promise<boolean> {
    return this.guarded(() => this.shared.end(threadId, run));
  }

  enqueue(threadId: string, entry: InboxEntry, runId?: string | null): Promise<RunInfo | null> {
    return this.guarded(() => this.shared.enqueue(threadId, entry, runId));
  }

  take(threadId: string, runId?: string | null, owner?: string | null): Promise<InboxEntry[]> {
    return this.guarded(() => this.shared.take(threadId, runId, owner));
  }

  requestStop(threadId: string, runId: string): Promise<boolean> {
    return this.shared.requestStop(threadId, runId);
  }

  watch(threadId: string): Promise<[RunInfo | null, number]> {
    return this.shared.watch(threadId);
  }

  renewRun(threadId: string, run: RunInfo): Promise<boolean> {
    return this.shared.renewRun(threadId, run);
  }

  renewLease(owner: string, seconds: number): Promise<void> {
    return this.guarded(() => this.shared.renewLease(owner, seconds));
  }

  endLease(owner: string): Promise<void> {
    return this.guarded(() => this.shared.endLease(owner));
  }

  leaseAlive(owner: string): Promise<boolean> {
    return this.shared.leaseAlive(owner);
  }

  orphans(limit?: number): Promise<[string, RunInfo][]> {
    return this.shared.orphans(limit);
  }
}

function makeRuntime(
  model: ScriptedChatModel,
  tools: EngineTool[],
  threads?: ThreadStore | null,
  options: MakeHostOptions & { owner?: string } = {},
): AgentRuntime {
  const { owner, ...hostOptions } = options;
  return createAgentRuntime(threads ?? new MemoryThreadStore(), {
    host: makeHost(model, tools, hostOptions),
    owner: owner ?? null,
  });
}

function stepsOf(runtime: AgentRuntime): Record<string, Step> {
  return (runtime as unknown as { steps: Record<string, Step> }).steps;
}

function human(values: Record<string, unknown>): unknown[] {
  return (values.messages as BaseMessage[]).filter((m) => m.getType() === "human").map((m) => m.content);
}

function last(values: Record<string, unknown>): BaseMessage {
  const messages = values.messages as BaseMessage[];
  return messages[messages.length - 1]!;
}

/** Marks `promise` handled now; await it (or `expect(...).rejects`) later. */
function started<T>(promise: Promise<T>): Promise<T> {
  promise.catch(() => undefined);
  return promise;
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

function mulberry32(seed: number): () => number {
  let a = seed;
  return () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

async function referenceSteps(): Promise<string[]> {
  const names: string[] = [];
  const runtime = makeRuntime(new ScriptedChatModel({ responses: script() }), new Effects().tools);
  const steps = stepsOf(runtime);
  for (const [name, step] of Object.entries(steps)) {
    steps[name] = (state, config) => {
      names.push(name);
      return step(state, config);
    };
  }
  await runtime.invoke(turn(), CONFIG);
  return names;
}

describe("failure and continue", () => {
  it("a failure at any step continues to the same answer without repeats", async () => {
    const steps = await referenceSteps();
    expect(steps.length).toBeGreaterThanOrEqual(8);

    for (const [n, failing] of steps.entries()) {
      const effects = new Effects();
      const model = new ScriptedChatModel({ responses: script() });
      const runtime = makeRuntime(model, effects.tools);
      let seen = 0;
      const table = stepsOf(runtime);
      for (const [name, step] of Object.entries(table)) {
        table[name] = (state, config) => {
          seen += 1;
          if (seen === n + 1) return Promise.reject(new Boom(`step ${n}`));
          return step(state, config);
        };
      }

      await expect(runtime.invoke(turn(), CONFIG)).rejects.toThrow(Boom);
      const run = (await runtime.runOf(CONFIG))!;
      expect([run.state, run.step], String(n)).toEqual([FAILED, failing]);
      expect(run.error).toBe(`Boom: step ${n}`);

      const values = await runtime.invoke(null, CONFIG);

      expect(last(values).content, String(n)).toBe("done");
      expect(effects.runs, String(n)).toEqual(["a", "b", "c"]);
      expect(model.calls.length, String(n)).toBe(3);
      expect((await runtime.runOf(CONFIG))!.state).toBe(DONE);
    }
  });

  it("a model error fails the run and continue makes that call again", async () => {
    class FailsSecondCall extends ScriptedChatModel {
      count = 0;

      override _generate(
        messages: BaseMessage[],
        options: this["ParsedCallOptions"],
        runManager?: CallbackManagerForLLMRun,
      ): Promise<ChatResult> {
        this.count += 1;
        if (this.count === 2) return Promise.reject(new ConnectionError("provider down"));
        return super._generate(messages, options, runManager);
      }
    }

    const effects = new Effects();
    const model = new FailsSecondCall({ responses: script() });
    const runtime = makeRuntime(model, effects.tools);

    await expect(runtime.invoke(turn(), CONFIG)).rejects.toThrow(ConnectionError);
    expect((await runtime.runOf(CONFIG))!.step).toBe("agent");
    expect(effects.runs).toEqual(["a", "b"]);

    const values = await runtime.invoke(null, CONFIG);

    expect(last(values).content).toBe("done");
    expect(effects.runs).toEqual(["a", "b", "c"]);
  });

  it("a new message after a failure starts a turn with the finished work kept", async () => {
    const effects = new Effects();
    const model = new ScriptedChatModel({ responses: [batch(["a", "b"]), new AIMessage("second")] });
    const runtime = makeRuntime(model, effects.tools);
    const steps = stepsOf(runtime);
    const original = steps.check_pending!;
    steps.check_pending = () => Promise.reject(new Boom("after the tools"));
    await expect(runtime.invoke(turn("first"), CONFIG)).rejects.toThrow(Boom);
    steps.check_pending = original;

    const values = await runtime.invoke(turn("never mind"), CONFIG);

    expect(human(values)).toEqual(["first", "never mind"]);
    const results = (values.messages as BaseMessage[]).filter((m) => m.getType() === "tool").map((m) => m.content);
    expect(results).toEqual(["recorded a", "recorded b"]);
    expect(last(values).content).toBe("second");
  });
});

describe("dead process", () => {
  it("a run whose process died mid batch is continued by another", async () => {
    const shared = new MemoryThreadStore();
    const effects = new Effects();
    const processA = new Process(shared);
    const controller = new AbortController();
    const record = recordTool(async (label, signal) => {
      if (label === "b" && !processA.dead) {
        processA.dead = true;
        controller.abort(new CancelledError());
        await sleep(1000, signal);
      }
      effects.runs.push(label);
      return `recorded ${label}`;
    });

    const model = new ScriptedChatModel({ responses: script() });
    const a = makeRuntime(model, [record], processA);
    await expect(a.invoke(turn(), CONFIG, { signal: controller.signal })).rejects.toThrow(CancelledError);
    expect(effects.runs).toEqual(["a"]);
    expect((await shared.runOf("t"))!.state).toBe(RUNNING);

    const b = makeRuntime(model, [record], shared);
    const values = await b.invoke(null, CONFIG);

    expect(last(values).content).toBe("done");
    expect(effects.runs.slice(-2)).toEqual(["b", "c"]);
    expect(effects.runs.filter((r) => r === "a").length).toBeLessThanOrEqual(2);
    expect((await shared.runOf("t"))!.owner).toBe(b.ownerId);
  });

  it("finished calls of a dead run are not run again", async () => {
    const shared = new MemoryThreadStore();
    const processA = new Process(shared);
    const runs: string[] = [];
    const controller = new AbortController();
    const record = recordTool(async (label, signal) => {
      runs.push(label);
      if (label === "b" && !processA.dead) {
        await sleep(10);
        processA.dead = true;
        controller.abort(new CancelledError());
        await sleep(1000, signal);
      }
      return `recorded ${label}`;
    });

    const model = new ScriptedChatModel({ responses: script() });
    const a = makeRuntime(model, [record], processA);
    await expect(a.invoke(turn(), CONFIG, { signal: controller.signal })).rejects.toThrow(CancelledError);

    const b = makeRuntime(model, [record], shared);
    await b.invoke(null, CONFIG);

    expect(runs).toEqual(["a", "b", "b", "c"]);
  });

  it("a live run on another process holds the thread", async () => {
    const shared = new MemoryThreadStore();
    await shared.claim("t", new RunInfo({ id: "r-a", owner: "pod-a", state: RUNNING, startedAt: Date.now() / 1000 }));
    await live(shared, "pod-a");
    const b = makeRuntime(new ScriptedChatModel({ responses: [] }), [], shared, { owner: "pod-b" });

    const busy = await b.invoke(turn(), CONFIG).then(
      () => null,
      (e: unknown) => e,
    );
    expect(busy).toBeInstanceOf(ThreadBusy);
    expect((busy as ThreadBusy).run!.id).toBe("r-a");
    expect(await b.send(CONFIG, { id: "i1", message: "also this" })).not.toBeNull();
    expect(await shared.take("t")).toEqual([{ id: "i1", message: "also this" }]);
  });

  it("a run past the time limit is dead whoever owns it", async () => {
    const shared = new MemoryThreadStore();
    const stale = new RunInfo({ id: "r-a", owner: "pod-a", state: RUNNING, startedAt: Date.now() / 1000 - 7200 });
    await shared.claim("t", stale);
    await live(shared, "pod-a");
    const b = makeRuntime(new ScriptedChatModel({ responses: [new AIMessage("hi")] }), [], shared, {
      owner: "pod-b",
      limits: new EngineLimits({ maxRunSeconds: 3600 }),
    });

    expect(await b.send(CONFIG, { message: "x" })).toBeNull();
    const values = await b.invoke(turn(), CONFIG);

    expect(last(values).content).toBe("hi");
  });

  it("two processes starting at once get one run", async () => {
    const shared = new MemoryThreadStore();
    const runtimes = Array.from({ length: 5 }, (_, i) =>
      makeRuntime(new AlwaysAnswers({ responses: [] }), [], shared, { owner: `pod-${i}` }),
    );
    await live(shared, ...runtimes.map((_, i) => `pod-${i}`));
    const outcomes = await Promise.allSettled(runtimes.map((r, i) => r.invoke(turn(`m${i}`), CONFIG)));

    expect(outcomes.filter((o) => o.status === "fulfilled").length).toBeGreaterThanOrEqual(1);
    for (const outcome of outcomes) {
      if (outcome.status === "fulfilled") expect(outcome.value).toHaveProperty("messages");
      else expect(outcome.reason).toBeInstanceOf(ThreadBusy);
    }
  });
});

describe("inbox", () => {
  for (let seed = 0; seed < 8; seed++) {
    it(`every message sent while running is delivered exactly once (seed ${seed})`, async () => {
      const rng = mulberry32(seed);
      const threads = new MemoryThreadStore();
      const model = new AlwaysAnswers({ responses: [], latency: 0.002 });
      const runtime = makeRuntime(model, [], threads);
      const texts = Array.from({ length: 25 }, (_, i) => `message ${i}`);
      const refused: string[] = [];

      const sender = async () => {
        for (const text of texts) {
          await sleep(rng() * 4);
          if ((await runtime.send(CONFIG, { id: text, message: text })) === null) refused.push(text);
        }
      };

      await Promise.all([runtime.invoke(turn("start"), CONFIG), sender()]);
      for (const text of refused) await runtime.invoke(turn(text), CONFIG);

      const values = (await runtime.getState(CONFIG)).values;
      const delivered = human(values).filter((t) => t !== "start") as string[];
      expect([...delivered].sort()).toEqual([...texts].sort());
      const accepted = texts.filter((t) => !refused.includes(t));
      expect(delivered.filter((t) => accepted.includes(t))).toEqual(accepted);
      expect(await threads.take("t")).toEqual([]);
      expect((await runtime.runOf(CONFIG))!.state).toBe(DONE);
    });
  }

  it("a message arriving as the run ends is taken not spun on", async () => {
    class ArrivesAtTheEnd extends MemoryThreadStore {
      sent = false;

      override async end(threadId: string, run: RunInfo): Promise<boolean> {
        if (run.state === DONE && !this.sent) {
          this.sent = true;
          await this.enqueue(threadId, { id: "late", message: "late" });
        }
        return super.end(threadId, run);
      }
    }

    const threads = new ArrivesAtTheEnd();
    const runtime = makeRuntime(new AlwaysAnswers({ responses: [] }), [], threads);
    const values = await within(runtime.invoke(turn("start"), CONFIG), 5000);

    expect(human(values)).toEqual(["start", "late"]);
    expect((await runtime.runOf(CONFIG))!.state).toBe(DONE);
  });

  it("a message sent during a pause waits for the answer", async () => {
    const effects = new Effects();
    const model = new ScriptedChatModel({
      responses: [call("ask_user", "q", { question: "Which?" }), new AIMessage("answered")],
    });
    const runtime = makeRuntime(model, effects.tools);
    await runtime.invoke(turn(), CONFIG);

    expect((await runtime.runOf(CONFIG))!.state).toBe(PAUSED);
    expect(await runtime.send(CONFIG, { message: "x" })).toBeNull();
  });
});

function hangTool(): EngineTool {
  return tool(
    async (_input: Record<string, never>, config) => {
      await sleep(5000, signalOf(config));
      return "late";
    },
    { name: "hang", description: "Never answers.", schema: z.object({}) },
  ) as unknown as EngineTool;
}

function firstToolResult(values: Record<string, unknown>): BaseMessage {
  return (values.messages as BaseMessage[]).find((m) => m.getType() === "tool")!;
}

describe("stalled tools", () => {
  it("a silent tool is stopped and the model carries on", async () => {
    const model = new ScriptedChatModel({ responses: [call("hang", "h"), new AIMessage("tried another way")] });
    const runtime = makeRuntime(model, [hangTool()], null, { limits: new EngineLimits({ toolStallSeconds: 0.05 }) });
    const values = await runtime.invoke(turn(), CONFIG);

    expect(String(firstToolResult(values).content)).toContain("no progress for 0 s and was stopped");
    expect(last(values).content).toBe("tried another way");
  });

  it("a slow tool that reports progress is left to finish", async () => {
    const research = tool(
      async () => {
        for (let i = 0; i < 8; i++) {
          await sleep(20);
          if (i % 2) reportProgress();
          else emitEvent({ type: "tool_status", text: `step ${i}` });
        }
        return "findings";
      },
      { name: "research", description: "Works for a while, saying so.", schema: z.object({}) },
    ) as unknown as EngineTool;
    const model = new ScriptedChatModel({ responses: [call("research", "r"), new AIMessage("done")] });
    const runtime = makeRuntime(model, [research], null, { limits: new EngineLimits({ toolStallSeconds: 0.05 }) });
    const values = await runtime.invoke(turn(), CONFIG);

    expect(firstToolResult(values).content).toBe("findings");
  });

  it("the status heartbeat is not progress", async () => {
    const model = new ScriptedChatModel({ responses: [call("hang", "h"), new AIMessage("ok")] });
    const limits = new EngineLimits({ toolStallSeconds: 0.1, toolHeartbeatSeconds: 0.01 });
    const runtime = makeRuntime(model, [hangTool()], null, { limits });
    const startedAt = performance.now();
    await runtime.invoke(turn(), CONFIG);

    expect(performance.now() - startedAt).toBeLessThan(1000);
  });
});

describe("stop, time limit and shutdown", () => {
  let toolStarted: Promise<void> = Promise.resolve();

  async function slowTurn(runtime: AgentRuntime): Promise<void> {
    const controller = new AbortController();
    const task = started(runtime.invoke(turn(), CONFIG, { signal: controller.signal }));
    await toolStarted;
    controller.abort(new CancelledError());
    await expect(task).rejects.toThrow(CancelledError);
  }

  function slow(effects: Effects, seconds = 0.5): EngineTool[] {
    const tried: string[] = [];
    let markStarted!: () => void;
    toolStarted = new Promise<void>((resolve) => (markStarted = resolve));
    return [
      recordTool(async (label, signal) => {
        tried.push(label);
        if (tried.length === 1 && tried[0] === "a") {
          markStarted();
          await sleep(seconds * 1000, signal);
        }
        effects.runs.push(label);
        return `recorded ${label}`;
      }),
    ];
  }

  it("a stopped run can be continued", async () => {
    const effects = new Effects();
    const runtime = makeRuntime(new ScriptedChatModel({ responses: script() }), slow(effects));
    await slowTurn(runtime);

    const run = (await runtime.runOf(CONFIG))!;
    expect([run.state, run.step, run.error]).toEqual([STOPPED, "tools", null]);
    const values = await runtime.invoke(null, CONFIG);
    expect(last(values).content).toBe("done");
    expect(effects.runs).toEqual(["a", "b", "c"]);
  });

  it("runs cut by a shutdown are left for another runtime to continue", async () => {
    const shared = new MemoryThreadStore();
    const effects = new Effects();
    const model = new ScriptedChatModel({ responses: script() });
    const tools = slow(effects);
    const a = makeRuntime(model, tools, shared, { owner: "pod-a" });
    await a.start();
    a.shutdown();
    await slowTurn(a);

    const run = (await a.runOf(CONFIG))!;
    expect([run.state, run.owner, run.handedOff, run.step]).toEqual([RUNNING, "pod-a", true, "tools"]);
    await a.stop();
    const b = makeRuntime(model, tools, shared, { owner: "pod-b" });
    const orphans = await b.orphans();
    expect(orphans.length).toBe(1);
    const [threadId, orphan] = orphans[0]!;
    const adopted = await b.adopt(threadId, orphan);
    expect([adopted.takeovers, adopted.startedAt, adopted.handedOff]).toEqual([0, run.startedAt, false]);
    const values = await b.invoke(null, { configurable: { thread_id: threadId, run_id: orphan.id } });

    expect(last(values).content).toBe("done");
    expect((await b.runOf(CONFIG))!.state).toBe(DONE);
  });

  it("a run past its time limit fails and can be continued", async () => {
    const effects = new Effects();
    const runtime = makeRuntime(new ScriptedChatModel({ responses: script() }), slow(effects, 2), null, {
      limits: new EngineLimits({ maxRunSeconds: 0.5, toolStallSeconds: null }),
    });
    await expect(runtime.invoke(turn(), CONFIG)).rejects.toThrow(RunTimedOut);
    expect((await runtime.runOf(CONFIG))!.state).toBe(FAILED);

    const values = await runtime.invoke(null, CONFIG);
    expect(last(values).content).toBe("done");
  });

  it("a resume with nothing paused keeps the run record", async () => {
    const runtime = makeRuntime(new ScriptedChatModel({ responses: [new AIMessage("hi")] }), []);
    await runtime.invoke(turn(), CONFIG);
    await expect(runtime.invoke(new Resume("x"), CONFIG)).rejects.toThrow(NothingToResume);
    expect((await runtime.runOf(CONFIG))!.state).toBe(DONE);
  });
});

function slowRounds(rounds = 6): [EngineTool[], AIMessage[]] {
  const step = tool(
    async ({ n }: { n: number }) => {
      await sleep(50);
      return `step ${n}`;
    },
    { name: "step", description: "One slow step.", schema: z.object({ n: z.number() }) },
  ) as unknown as EngineTool;
  const replies = Array.from({ length: rounds }, (_, i) => call("step", `s${i}`, { n: i }));
  return [[step], [...replies, new AIMessage("done")]];
}

describe("stop from another process", () => {
  it("a stop asked elsewhere stops the run before its next step", async () => {
    const [tools, replies] = slowRounds();
    const shared = new MemoryThreadStore();
    const a = makeRuntime(new ScriptedChatModel({ responses: replies }), tools, shared);
    const b = makeRuntime(new ScriptedChatModel({ responses: [] }), [], shared, { owner: "pod-b" });
    const task = started(a.invoke(turn(), { configurable: { thread_id: "t", run_id: "r1" } }));
    await sleep(120);

    expect(await b.requestStop(CONFIG, "r1")).toBe(true);
    await expect(task).rejects.toThrow(RunStopRequested);
    const run = (await shared.runOf("t"))!;
    expect(run.state).toBe(STOPPED);
    expect(await b.requestStop(CONFIG, "r1")).toBe(false);

    const values = await a.invoke(null, CONFIG);
    expect(last(values).content).toBe("done");
  });

  it("a run whose thread was taken over stops writing", async () => {
    const [tools, replies] = slowRounds();
    const shared = new MemoryThreadStore();
    const a = makeRuntime(new ScriptedChatModel({ responses: replies }), tools, shared);
    const task = started(a.invoke(turn(), { configurable: { thread_id: "t", run_id: "r1" } }));
    await sleep(80);
    const other = new RunInfo({ id: "r2", owner: "pod-b", state: RUNNING, startedAt: Date.now() / 1000 });
    expect(await shared.claim("t", other, { replacing: await shared.runOf("t") })).toBe(true);

    await expect(task).rejects.toThrow(RunLost);
    expect((await shared.runOf("t"))!.id).toBe("r2");
  });
});

describe("review regressions", () => {
  it("a run whose thread is taken during its answer stops and leaves the inbox", async () => {
    const shared = new MemoryThreadStore();

    class SlowAnswer extends ScriptedChatModel {
      override async _generate(
        messages: BaseMessage[],
        options: this["ParsedCallOptions"],
        runManager?: CallbackManagerForLLMRun,
      ): Promise<ChatResult> {
        const other = new RunInfo({ id: "r2", owner: "pod-b", state: RUNNING, startedAt: Date.now() / 1000 });
        expect(await shared.claim("t", other, { replacing: await shared.runOf("t") })).toBe(true);
        expect(await shared.enqueue("t", { id: "m", message: "for r2" }, "r2")).not.toBeNull();
        return super._generate(messages, options, runManager);
      }
    }

    const a = makeRuntime(new SlowAnswer({ responses: [new AIMessage("done")] }), [], shared, { owner: "pod-a" });
    await expect(a.invoke(turn(), { configurable: { thread_id: "t", run_id: "r1" } })).rejects.toThrow(RunLost);

    expect(await shared.take("t")).toEqual([{ id: "m", message: "for r2" }]);
    expect((await shared.runOf("t"))!.id).toBe("r2");
  });

  it("a steps own timeout is reported as itself", async () => {
    class UpstreamTimeout extends Error {
      constructor(message: string) {
        super(message);
        this.name = "TimeoutError";
      }
    }

    class TimesOut extends ScriptedChatModel {
      override _generate(): Promise<ChatResult> {
        return Promise.reject(new UpstreamTimeout("upstream read timed out"));
      }
    }

    for (const limit of [3600, null]) {
      const runtime = makeRuntime(new TimesOut({ responses: [] }), [], null, {
        limits: new EngineLimits({ maxRunSeconds: limit }),
      });
      await expect(runtime.invoke(turn(), CONFIG)).rejects.toThrow("upstream read timed out");
      const run = (await runtime.runOf(CONFIG))!;
      expect(run.state).toBe(FAILED);
      expect(run.error).toContain("upstream read timed out");
      expect(await runtime.alive(run)).toBe(false);
    }
  });

  it("a stray resume or continue keeps a failed runs record", async () => {
    const effects = new Effects();
    const runtime = makeRuntime(new ScriptedChatModel({ responses: script() }), effects.tools);
    const steps = stepsOf(runtime);
    const original = steps.check_pending!;
    steps.check_pending = () => Promise.reject(new Boom("provider 500"));
    await expect(runtime.invoke(turn(), CONFIG)).rejects.toThrow(Boom);
    steps.check_pending = original;

    await expect(runtime.invoke(new Resume("late"), CONFIG)).rejects.toThrow(NothingToResume);
    const run = (await runtime.runOf(CONFIG))!;
    expect([run.state, run.error]).toEqual([FAILED, "Boom: provider 500"]);
    const values = await runtime.invoke(null, CONFIG);
    expect(last(values).content).toBe("done");
  });

  it("continuing a finished thread claims nothing", async () => {
    const runtime = makeRuntime(new ScriptedChatModel({ responses: [new AIMessage("hi")] }), []);
    await runtime.invoke(turn(), CONFIG);
    const before = await runtime.runOf(CONFIG);

    await runtime.invoke(null, CONFIG);

    expect(await runtime.runOf(CONFIG)).toEqual(before);
  });

  it("the run is alive until its background jobs are done", async () => {
    let runtime: AgentRuntime | null = null;
    const seen: string[] = [];
    const look = tool(
      () => {
        void inBackground(async () => {
          await sleep(50);
          seen.push((await runtime!.runOf(CONFIG))!.state);
        });
        return "seen";
      },
      { name: "look", description: "Look.", schema: z.object({}) },
    ) as unknown as EngineTool;
    const model = new ScriptedChatModel({ responses: [call("look", "l"), new AIMessage("done")] });
    runtime = makeRuntime(model, [look]);
    await runtime.invoke(turn(), CONFIG);

    expect(seen).toEqual([RUNNING]);
    expect((await runtime.runOf(CONFIG))!.state).toBe(DONE);
  });

  it("a stop asked before the run began is kept", async () => {
    const threads = new MemoryThreadStore();
    const runtime = makeRuntime(new ScriptedChatModel({ responses: [new AIMessage("never")] }), [], threads);
    const config: RunConfig = { configurable: { thread_id: "t", run_id: "r1" } };
    await runtime.claim(config, "r1");
    expect(await runtime.requestStop(config, "r1")).toBe(true);

    await expect(runtime.invoke(turn(), config)).rejects.toThrow(RunStopRequested);
    expect((await runtime.runOf(config))!.state).toBe(STOPPED);
  });

  it("messages left in the inbox come before the next turns message", async () => {
    const threads = new MemoryThreadStore();
    const runtime = makeRuntime(new AlwaysAnswers({ responses: [] }), [], threads);
    await runtime.claim(CONFIG, "r1");
    await threads.enqueue("t", { id: "a", message: "first" });
    await threads.enqueue("t", { id: "b", message: "second" });
    await runtime.release(CONFIG, "r1");

    const values = await runtime.invoke(turn("third"), CONFIG);

    expect(human(values)).toEqual(["first", "second", "third"]);
  });

  it("an own run with no task here is not alive", async () => {
    const runtime = makeRuntime(new ScriptedChatModel({ responses: [] }), []);
    const own = new RunInfo({ id: "r9", owner: runtime.ownerId, state: RUNNING, startedAt: Date.now() / 1000 });
    await runtime.threads.claim("t", own);

    expect(await runtime.alive(own)).toBe(false);
    const other = makeRuntime(
      new ScriptedChatModel({ responses: [new AIMessage("taken over")] }),
      [],
      runtime.threads,
      {
        owner: runtime.ownerId,
      },
    );
    const values = await other.invoke(turn(), CONFIG);
    expect(last(values).content).toBe("taken over");
  });
});

describe("leases", () => {
  it("a runtime with a lease is alive to others until it stops", async () => {
    const shared = new MemoryThreadStore();
    const a = makeRuntime(new ScriptedChatModel({ responses: [] }), [], shared, { owner: "pod-a" });
    const b = makeRuntime(new ScriptedChatModel({ responses: [] }), [], shared, { owner: "pod-b" });
    await a.start();
    const run = await a.claim(CONFIG, "r1");

    expect(await b.alive(run)).toBe(true);
    expect(await b.orphans()).toEqual([]);
    await a.stop();

    expect(await b.alive(run)).toBe(false);
    expect((await b.orphans()).map(([t]) => t)).toEqual(["t"]);
  });

  it("a run claimed ahead has not begun and keeps its start once it does", async () => {
    const shared = new MemoryThreadStore();
    const runtime = makeRuntime(new ScriptedChatModel({ responses: [new AIMessage("hi")] }), [], shared);
    const config: RunConfig = { configurable: { thread_id: "t", run_id: "r1" } };
    const claimed = await runtime.claim(config, "r1");
    expect((await runtime.runOf(config))!.began).toBe(false);

    await runtime.invoke(turn(), config);

    const run = (await runtime.runOf(config))!;
    expect([run.began, run.startedAt]).toEqual([true, claimed.startedAt]);
  });

  it("ending a run keeps a stop asked meanwhile", async () => {
    const store = new MemoryThreadStore();
    const run = new RunInfo({ id: "r1", owner: "a", state: RUNNING, startedAt: Date.now() / 1000, began: true });
    await store.claim("t", run);
    await store.requestStop("t", "r1");
    await store.end("t", run.with({ handedOff: true }));

    expect((await store.runOf("t"))!.stop).toBe(true);
  });

  it("a handed off run past its time limit times out where it is taken over", async () => {
    const shared = new MemoryThreadStore();
    const limits = new EngineLimits({ maxRunSeconds: 60 });
    const old = new RunInfo({
      id: "r1",
      owner: "pod-a",
      state: RUNNING,
      startedAt: Date.now() / 1000 - 120,
      began: true,
      handedOff: true,
    });
    await shared.claim("t", old);
    const b = makeRuntime(new ScriptedChatModel({ responses: script() }), new Effects().tools, shared, {
      owner: "pod-b",
      limits,
    });
    const document = {
      format: FORMAT,
      values: { messages: [toJson(new HumanMessage("Go"))] },
      next: "agent",
      progress: {},
      pending: null,
    };
    await shared.save("t", JSON.stringify(document), 1);
    await b.adopt("t", old);

    await expect(b.invoke(null, { configurable: { thread_id: "t", run_id: "r1" } })).rejects.toThrow(RunTimedOut);
  });

  it("a runtime that died is found by its expired lease and continued once", async () => {
    const shared = new MemoryThreadStore();
    const processA = new Process(shared);
    const effects = new Effects();
    const controller = new AbortController();
    let a: AgentRuntime | null = null;
    const record = recordTool(async (label, signal) => {
      if (label === "b" && !processA.dead) {
        await sleep(10);
        processA.dead = true;
        clearInterval((a as unknown as { leaseTimer: ReturnType<typeof setInterval> }).leaseTimer);
        controller.abort(new CancelledError());
        await sleep(1000, signal);
      }
      effects.runs.push(label);
      return `recorded ${label}`;
    });

    const model = new ScriptedChatModel({ responses: script() });
    a = createAgentRuntime(processA, { host: makeHost(model, [record]), owner: "pod-a", leaseSeconds: 0.2 });
    await a.start();
    const b = createAgentRuntime(shared, { host: makeHost(model, [record]), owner: "pod-b" });
    const config: RunConfig = { configurable: { thread_id: "t", run_id: "r1" } };
    await expect(a.invoke(turn(), config, { signal: controller.signal })).rejects.toThrow(CancelledError);

    expect(await b.orphans()).toEqual([]);
    await sleep(250);
    const orphans = await b.orphans();
    expect(orphans.length).toBe(1);
    const [threadId, run] = orphans[0]!;
    const adopted = await b.adopt(threadId, run);
    await expect(b.adopt(threadId, run)).rejects.toThrow(ThreadBusy);
    const values = await b.invoke(null, config);

    expect(last(values).content).toBe("done");
    expect(effects.runs).toEqual(["a", "b", "c"]);
    const final = (await b.runOf(config))!;
    expect([adopted.takeovers, final.takeovers, final.state]).toEqual([1, 1, DONE]);
  });

  it("a runtime whose lease lapsed stops once its run is adopted", async () => {
    const [tools, replies] = slowRounds();
    const shared = new MemoryThreadStore();
    const a = makeRuntime(new ScriptedChatModel({ responses: replies }), tools, shared, { owner: "pod-a" });
    const b = makeRuntime(new ScriptedChatModel({ responses: [] }), [], shared, { owner: "pod-b" });
    const config: RunConfig = { configurable: { thread_id: "t", run_id: "r1" } };
    const task = started(a.invoke(turn(), config));
    await sleep(80);
    const orphans = await b.orphans();
    expect(orphans.length).toBe(1);
    const [threadId, run] = orphans[0]!;
    await b.adopt(threadId, run);

    await expect(task).rejects.toThrow(RunLost);
    expect((await shared.runOf("t"))!.owner).toBe("pod-b");
  });
});

describe("takeover races", () => {
  async function orphan(shared: MemoryThreadStore, owner = "pod-x", takeovers = 0): Promise<RunInfo> {
    const run = new RunInfo({ id: "r1", owner, state: RUNNING, startedAt: Date.now() / 1000, takeovers });
    expect(await shared.claim("t", run)).toBe(true);
    return run;
  }

  function pods(shared: MemoryThreadStore, ...names: string[]): AgentRuntime[] {
    return names.map((n) => makeRuntime(new ScriptedChatModel({ responses: [] }), [], shared, { owner: n }));
  }

  function kinds(outcomes: PromiseSettledResult<RunInfo>[]): string[] {
    return outcomes.map((o) => (o.status === "fulfilled" ? o.value.constructor.name : (o.reason as Error).name)).sort();
  }

  it("two runtimes adopting one orphan one wins", async () => {
    const shared = new MemoryThreadStore();
    const dead = await orphan(shared);
    const [b, c] = pods(shared, "pod-b", "pod-c");

    const outcomes = await Promise.allSettled([b!.adopt("t", dead), c!.adopt("t", dead)]);

    expect(kinds(outcomes)).toEqual(["RunInfo", "ThreadBusy"]);
    expect((await shared.runOf("t"))!.takeovers).toBe(1);
  });

  it("one runtime adopting one orphan twice adopts it once", async () => {
    const shared = new MemoryThreadStore();
    const dead = await orphan(shared);
    const [b] = pods(shared, "pod-b");

    const outcomes = await Promise.allSettled([b!.adopt("t", dead), b!.adopt("t", dead)]);

    expect(kinds(outcomes)).toEqual(["RunInfo", "ThreadBusy"]);
  });

  it("a runtime never adopts its own runs", async () => {
    const shared = new MemoryThreadStore();
    const [a] = pods(shared, "pod-a");
    const own = await orphan(shared, "pod-a");

    expect(await a!.orphans()).toEqual([]);
    await expect(a!.adopt("t", own)).rejects.toThrow(ThreadBusy);
  });

  it("a stale runtime cleaning up leaves the adopted run alone", async () => {
    const shared = new MemoryThreadStore();
    const dead = await orphan(shared, "pod-a");
    const [a, b] = pods(shared, "pod-a", "pod-b");
    await b!.adopt("t", dead);

    expect(await a!.release(CONFIG, "r1", { state: STOPPED })).toBe(false);
    const current = (await shared.runOf("t"))!;
    expect([current.owner, current.state]).toEqual(["pod-b", RUNNING]);
  });

  it("failing a twice dead run spares one the user continued", async () => {
    const shared = new MemoryThreadStore();
    const dead = await orphan(shared, "pod-x", 1);
    const [b, c] = pods(shared, "pod-b", "pod-c");
    await c!.claim(CONFIG, "r1");

    expect(await b!.release(CONFIG, "r1", { state: FAILED, owner: dead.owner })).toBe(false);
    const current = (await shared.runOf("t"))!;
    expect([current.owner, current.state, current.takeovers]).toEqual(["pod-c", RUNNING, 1]);
  });

  it("a second driver of a run in one runtime is refused", async () => {
    const [tools, replies] = slowRounds();
    const runtime = makeRuntime(new ScriptedChatModel({ responses: replies }), tools, null, { owner: "pod-a" });
    const config: RunConfig = { configurable: { thread_id: "t", run_id: "r1" } };
    const first = started(runtime.invoke(turn(), config));
    await sleep(80);

    await expect(runtime.claim(config, "r1")).rejects.toThrow(ThreadBusy);
    await expect(runtime.invoke(turn("again"), config)).rejects.toThrow(ThreadBusy);
    expect(await runtime.release(config, "r1", { state: STOPPED })).toBe(false);
    const values = await first;
    expect(last(values).content).toBeTruthy();
    expect((await runtime.runOf(config))!.state).toBe(DONE);
  });
});

describe("review findings", () => {
  it("a stop during a save keeps the step so continue does not redo it", async () => {
    const effects = new Effects();

    class SlowStore extends MemoryThreadStore {
      writing = new Signal();

      override async save(
        threadId: string,
        document: string,
        version: number,
        runId?: string | null,
        owner?: string | null,
      ): Promise<RunSignals | null> {
        if ((JSON.parse(document) as { next?: string }).next === "check_pending" && !this.writing.isSet()) {
          this.writing.set();
          await sleep(300);
        }
        return super.save(threadId, document, version, runId, owner);
      }
    }

    const store = new SlowStore();
    const model = new ScriptedChatModel({ responses: [batch(["a"]), new AIMessage("done")] });
    const runtime = makeRuntime(model, effects.tools, store);
    const controller = new AbortController();
    const task = started(runtime.invoke(turn(), CONFIG, { signal: controller.signal }));
    await within(store.writing.wait(), 10_000);
    await sleep(50);
    controller.abort(new CancelledError());
    await expect(task).rejects.toThrow(CancelledError);
    await sleep(400);

    const values = await runtime.invoke(null, CONFIG);
    expect(last(values).content).toBe("done");
    expect(effects.runs).toEqual(["a"]);
  });

  it("a run claimed here is not claimed twice", async () => {
    const runtime = makeRuntime(new ScriptedChatModel({ responses: [] }), [], null, { owner: "pod-a" });
    await runtime.claim(CONFIG, "r1");

    await expect(runtime.claim(CONFIG, "r1")).rejects.toThrow(ThreadBusy);
  });

  it("a deleted thread is not brought back by its run", async () => {
    const store = new MemoryThreadStore();
    const run = new RunInfo({ id: "r1", owner: "a", state: RUNNING, startedAt: Date.now() / 1000 });
    expect(await store.claim("t", run)).toBe(true);
    await store.save("t", '{"values": {"messages": []}}', 1, "r1", "a");
    await store.delete("t");

    expect(await store.save("t", '{"values": {"messages": []}}', 2, "r1", "a")).toBeNull();
    expect(await store.load("t")).toBeNull();
  });

  it("the inbox holds a bounded number of messages", async () => {
    const store = new MemoryThreadStore();
    expect(
      await store.claim("t", new RunInfo({ id: "r1", owner: "a", state: RUNNING, startedAt: Date.now() / 1000 })),
    ).toBe(true);
    for (let i = 0; i < INBOX_LIMIT; i++) {
      expect(await store.enqueue("t", { id: String(i), message: "m" })).toBeTruthy();
    }
    await expect(store.enqueue("t", { id: "x", message: "m" })).rejects.toThrow(InboxFull);
    expect((await store.take("t")).length).toBe(INBOX_LIMIT);
    expect(await store.enqueue("t", { id: "y", message: "m" })).toBeTruthy();
  });

  it("an inbox entry is bounded in size", async () => {
    const store = new MemoryThreadStore();
    expect(
      await store.claim("t", new RunInfo({ id: "r1", owner: "a", state: RUNNING, startedAt: Date.now() / 1000 })),
    ).toBe(true);
    await expect(store.enqueue("t", { id: "x", message: "m".repeat(INBOX_ENTRY_LIMIT) })).rejects.toThrow(
      InboxEntryTooLarge,
    );
    expect(await store.take("t")).toEqual([]);
    expect(await store.enqueue("t", { id: "y", message: "m" })).toBeTruthy();
  });

  it("a malformed run record is refused", () => {
    expect(RunInfo.of(null)).toBeNull();
    expect(() => RunInfo.of({ id: "r1" })).toThrow(UnknownFormat);
    expect(() => RunInfo.of('{"id": "r1", "owner": "a", "state": "running", "started_at": "soon"}')).toThrow(
      UnknownFormat,
    );
  });
});
