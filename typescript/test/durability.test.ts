/** What a thread keeps when its process dies, its store fails or its text is one Postgres refuses. */
import { randomUUID } from "node:crypto";

import { AIMessage, type BaseMessage, HumanMessage } from "@langchain/core/messages";
import { tool } from "@langchain/core/tools";
import pg from "pg";
import { describe, expect, it, vi } from "vitest";
import { z } from "zod";

import type { RunConfig } from "../src/context.js";
import { PostgresDraftStore } from "../src/drafting.js";
import { after, CancelledError } from "../src/engine-context.js";
import { createAgentRuntime } from "../src/graph.js";
import { type EngineHost, EngineLimits, type EngineTool, ToolPolicy } from "../src/host.js";
import { MemoryResultStore, PostgresResultStore } from "../src/results.js";
import {
  type AgentRuntime,
  currentSpend,
  inBackground,
  interrupt,
  NothingToContinue,
  Resume,
  RunTimedOut,
  ThreadBusy,
} from "../src/runtime.js";
import { makeHost, ScriptedChatModel, type ScriptedChatModelFields, toolCall } from "../src/testing.js";
import {
  DONE,
  FAILED,
  type InboxEntry,
  MemoryThreadStore,
  PAUSED,
  PostgresThreadStore,
  RUNNING,
  RunInfo,
  type RunSignals,
  type ThreadStore,
} from "../src/threads.js";
import { createAskUserTool } from "../src/tools/ask-user.js";

const DSN = process.env.AGENTRUNTIME_TEST_DSN;

type Json = Record<string, unknown>;

function config(thread = "t", configurable: Json = {}): RunConfig {
  return { configurable: { thread_id: thread, ...configurable } };
}

function turn(text = "go"): Json {
  return { messages: [new HumanMessage(text)] };
}

function makeTool(name: string, schema: z.ZodObject<z.ZodRawShape>, fn: (input: Json) => unknown): EngineTool {
  return tool(async (input: Json) => fn(input) as string, { name, description: name, schema }) as unknown as EngineTool;
}

function contents(values: Json): unknown[] {
  return (values.messages as BaseMessage[]).map((m) => m.content);
}

type Internals = { rows: Map<string, unknown>; runs: Map<string, string>; inbox: Map<string, InboxEntry[]> };

/** What a database holds when the process using it dies now. */
function survivorOf(threads: MemoryThreadStore): MemoryThreadStore {
  const { rows, runs, inbox } = threads as unknown as Internals;
  return Object.assign(new MemoryThreadStore(), {
    rows: new Map(rows),
    runs: new Map(runs),
    inbox: new Map([...inbox].map(([id, entries]) => [id, [...entries]])),
  });
}

async function adopted(threads: ThreadStore, host: EngineHost): Promise<AgentRuntime> {
  const runtime = createAgentRuntime(threads, { host, owner: "survivor" });
  const [orphan] = await runtime.orphans();
  await runtime.adopt(...orphan!);
  return runtime;
}

async function markRunning(threads: MemoryThreadStore): Promise<void> {
  const run = (await threads.runOf("t"))!;
  (threads as unknown as Internals).runs.set("t", run.with({ state: RUNNING }).toJson());
}

const crawlPolicy = new ToolPolicy({ background: ["crawl"] });

describe("a process that dies", () => {
  it("in the first step leaves the message to continue from", async () => {
    const left: MemoryThreadStore[] = [];
    const threads = new MemoryThreadStore();
    const host = makeHost(new ScriptedChatModel({ responses: [new AIMessage("ok")] }), [], {
      router: {
        route: () => {
          left.push(survivorOf(threads));
          return Promise.resolve(null);
        },
      },
      limits: new EngineLimits({ routeAhead: false }),
    });
    await createAgentRuntime(threads, { host }).invoke(turn("hello"), config("t", { run_id: "r1" }));

    const model = new ScriptedChatModel({ responses: [new AIMessage("answered")] });
    const runtime = await adopted(left[0]!, makeHost(model));
    const values = await runtime.invoke(null, config("t", { run_id: "r1" }));
    expect(contents(values)).toEqual(["hello", "answered"]);
    expect((await left[0]!.runOf("t"))?.state).toBe(DONE);
  });

  it("while resuming keeps the answer", async () => {
    const left: MemoryThreadStore[] = [];
    const threads = new MemoryThreadStore();
    const pay = makeTool("pay", z.object({ amount: z.number() }), ({ amount }) => {
      const answer = interrupt({ type: "input_request", prompt: "Pay?" });
      left.push(survivorOf(threads));
      return `${String(answer)}: paid ${String(amount)}`;
    });
    const policy = new ToolPolicy({ pausing: ["pay"] });
    const model = new ScriptedChatModel({
      responses: [toolCall("pay", "c1", { amount: 5 }), new AIMessage("done")],
    });
    const runtime = createAgentRuntime(threads, { host: makeHost(model, [pay], { policy }) });
    await runtime.invoke(turn(), config("t", { run_id: "r1" }));
    await runtime.invoke(new Resume("yes"), config("t", { run_id: "r2" }));

    const next = new ScriptedChatModel({ responses: [new AIMessage("continued")] });
    const second = await adopted(left[0]!, makeHost(next, [pay], { policy }));
    const values = await second.invoke(null, config("t", { run_id: "r2" }));
    expect(contents(values)).toEqual(["go", "", "yes: paid 5", "continued"]);
  });

  it("after pausing leaves a run that is recorded paused when continued", async () => {
    const threads = new MemoryThreadStore();
    const model = new ScriptedChatModel({
      responses: [toolCall("ask_user", "q", { question: "Which?" }), new AIMessage("done")],
    });
    const host = makeHost(model, [createAskUserTool()]);
    await createAgentRuntime(threads, { host }).invoke(turn(), config("t", { run_id: "r1" }));
    await markRunning(threads);

    const runtime = await adopted(threads, host);
    await expect(runtime.invoke(null, config("t", { run_id: "r1" }))).rejects.toBeInstanceOf(NothingToContinue);
    expect((await threads.runOf("t"))?.state).toBe(PAUSED);

    const values = await runtime.invoke(new Resume("the lease"), config("t", { run_id: "r2" }));
    expect(contents(values).at(-1)).toBe("done");
  });

  it("after finishing leaves a run that ends when continued", async () => {
    const threads = new MemoryThreadStore();
    const model = new ScriptedChatModel({ responses: [new AIMessage("one"), new AIMessage("two")] });
    const host = makeHost(model);
    await createAgentRuntime(threads, { host }).invoke(turn(), config("t", { run_id: "r1" }));
    await markRunning(threads);

    const runtime = await adopted(threads, host);
    expect(contents(await runtime.invoke(null, config("t", { run_id: "r1" })))).toEqual(["go", "one"]);
    expect((await threads.runOf("t"))?.state).toBe(DONE);
    expect(contents(await runtime.invoke(turn("next"), config("t", { run_id: "r2" }))).at(-1)).toBe("two");
  });
});

it("a turn writes its input once more than its steps", async () => {
  const writes: [unknown, number][] = [];
  class Counting extends MemoryThreadStore {
    override save(t: string, document: string, v: number, r?: string | null, o?: string | null) {
      const saved = JSON.parse(document) as { next: string; values: { messages: unknown[] } };
      writes.push([saved.next, saved.values.messages.length]);
      return super.save(t, document, v, r, o);
    }
  }
  const host = makeHost(new ScriptedChatModel({ responses: [new AIMessage("ok")] }));
  await createAgentRuntime(new Counting(), { host }).invoke(turn(), config());
  expect(writes[0]).toEqual(["consume_pending", 1]);
  expect(writes.filter(([step]) => step === "consume_pending")).toHaveLength(1);
});

describe("a run id after a store error", () => {
  class FailsOnce extends MemoryThreadStore {
    failing: string | null = null;

    override async claim(threadId: string, run: RunInfo, options?: { replacing?: RunInfo | null }): Promise<boolean> {
      this.fail("claim");
      return super.claim(threadId, run, options);
    }

    override async runOf(threadId: string): Promise<RunInfo | null> {
      this.fail("runOf");
      return super.runOf(threadId);
    }

    private fail(name: string): void {
      if (this.failing !== name) return;
      this.failing = null;
      throw new Error("the database is gone");
    }
  }

  it("can be claimed", async () => {
    const threads = new FailsOnce();
    const runtime = createAgentRuntime(threads, { host: makeHost(new ScriptedChatModel({ responses: [] })) });
    threads.failing = "claim";
    await expect(runtime.claim(config(), "r1")).rejects.toThrow("the database is gone");
    expect((await runtime.claim(config(), "r1")).id).toBe("r1");
  });

  it.each(["runOf", "claim"])("can be adopted when %s failed", async (failing) => {
    const threads = new FailsOnce();
    await threads.claim("t", new RunInfo({ id: "r1", owner: "gone", state: RUNNING, startedAt: Date.now() / 1000 }));
    const runtime = createAgentRuntime(threads, { host: makeHost(new ScriptedChatModel({ responses: [] })) });
    const [orphan] = await runtime.orphans();
    threads.failing = failing;
    await expect(runtime.adopt(...orphan!)).rejects.toThrow("the database is gone");
    expect((await runtime.adopt(...orphan!)).owner).toBe(runtime.ownerId);
    await expect(runtime.adopt(...orphan!)).rejects.toBeInstanceOf(ThreadBusy);
  });
});

it("a run handed off while it waits for jobs keeps its renewed start", async () => {
  let renewed = () => {};
  const waiting = new Promise<void>((resolve) => (renewed = resolve));
  class Renewing extends MemoryThreadStore {
    override async renewRun(threadId: string, run: RunInfo): Promise<boolean> {
      await new Promise((resolve) => setTimeout(resolve, 5));
      const kept = await super.renewRun(threadId, run);
      renewed();
      return kept;
    }
  }
  const crawl = makeTool("crawl", z.object({}), () => new Promise(() => undefined));
  const threads = new Renewing();
  const model = new ScriptedChatModel({ responses: [toolCall("crawl", "c1"), new AIMessage("started")] });
  const runtime = createAgentRuntime(threads, { host: makeHost(model, [crawl], { policy: crawlPolicy }) });
  const controller = new AbortController();
  const run = runtime.invoke(turn(), config("t", { run_id: "r1" }), { signal: controller.signal });
  await waiting;
  const started = (await threads.runOf("t"))!.startedAt;
  const settled = runtime.shutdown(0);
  controller.abort(new CancelledError());
  await expect(run).rejects.toBeInstanceOf(CancelledError);
  await settled;

  const handed = (await threads.runOf("t"))!;
  expect(handed.handedOff).toBe(true);
  expect(handed.startedAt).toBe(started);
});

describe("a message read by a run that dies", () => {
  class SendsOnFirstCall extends ScriptedChatModel {
    constructor(
      fields: ScriptedChatModelFields,
      private readonly threads: ThreadStore,
      private readonly entry: InboxEntry,
    ) {
      super(fields);
    }

    override async _generate(
      ...args: Parameters<ScriptedChatModel["_generate"]>
    ): ReturnType<ScriptedChatModel["_generate"]> {
      if (!this.calls.length) await this.threads.enqueue("t", this.entry);
      return super._generate(...args);
    }
  }

  const twoReplies = () => ({ responses: [new AIMessage("first"), new AIMessage("second")] });

  class Dying extends MemoryThreadStore {
    left: MemoryThreadStore | null = null;

    constructor(private readonly at: "save" | "dropFromInbox") {
      super();
    }

    override save(
      t: string,
      document: string,
      v: number,
      r?: string | null,
      o?: string | null,
    ): Promise<RunSignals | null> {
      if (this.at === "save" && document.includes("and this?")) this.left ??= survivorOf(this);
      return super.save(t, document, v, r, o);
    }

    override dropFromInbox(t: string, keys: string[], r?: string | null, o?: string | null): Promise<boolean> {
      if (this.at === "dropFromInbox") this.left ??= survivorOf(this);
      return super.dropFromInbox(t, keys, r, o);
    }
  }

  it.each(["save", "dropFromInbox"] as const)("before %s is delivered once", async (at) => {
    const threads = new Dying(at);
    const model = new SendsOnFirstCall(twoReplies(), threads, { id: "i1", message: "and this?" });
    const values = await createAgentRuntime(threads, { host: makeHost(model) }).invoke(
      turn(),
      config("t", { run_id: "r1" }),
    );
    expect(contents(values)).toEqual(["go", "first", "and this?", "second"]);
    expect(await threads.take("t")).toEqual([]);

    const next = new ScriptedChatModel({ responses: [new AIMessage("continued"), new AIMessage("extra")] });
    const runtime = await adopted(threads.left!, makeHost(next));
    const continued = await runtime.invoke(null, config("t", { run_id: "r1" }));
    expect(contents(continued)).toEqual(["go", "first", "and this?", "continued"]);
    expect(await threads.left!.take("t")).toEqual([]);
  });

  it("is not repeated in the next turn", async () => {
    const threads = new Dying("dropFromInbox");
    const model = new SendsOnFirstCall(twoReplies(), threads, { message: "and this?" });
    await createAgentRuntime(threads, { host: makeHost(model) }).invoke(turn(), config("t", { run_id: "r1" }));

    const next = new ScriptedChatModel({ responses: [new AIMessage("answered")] });
    const runtime = createAgentRuntime(threads.left!, { host: makeHost(next), owner: "survivor" });
    const values = await runtime.invoke(turn("new"), config("t", { run_id: "r2" }));
    expect(contents(values).filter((c) => c === "and this?")).toHaveLength(1);
  });

  it("is still delivered by a store with only take", async () => {
    const threads: ThreadStore = Object.assign(new MemoryThreadStore(), {
      peekInbox: undefined,
      dropFromInbox: undefined,
    });
    const model = new SendsOnFirstCall(twoReplies(), threads, { message: "and this?" });
    const values = await createAgentRuntime(threads, { host: makeHost(model) }).invoke(turn(), config());
    expect(contents(values)).toEqual(["go", "first", "and this?", "second"]);
  });
});

it("a job's result survives a failure of the step that took it", async () => {
  class FailsToRead extends MemoryThreadStore {
    waited = false;
    failed = false;

    override async peekInbox(t: string, r?: string | null, o?: string | null): Promise<[string, InboxEntry][]> {
      if (this.waited && !this.failed) {
        this.failed = true;
        throw new Error("the database is gone");
      }
      return super.peekInbox(t, r, o);
    }

    override renewRun(threadId: string, run: RunInfo): Promise<boolean> {
      this.waited = true;
      return super.renewRun(threadId, run);
    }
  }
  const threads = new FailsToRead();
  const crawl = makeTool("crawl", z.object({}), () => "crawled the site");
  const model = new ScriptedChatModel({
    responses: [toolCall("crawl", "c1"), new AIMessage("started"), new AIMessage("told")],
  });
  const runtime = createAgentRuntime(threads, { host: makeHost(model, [crawl], { policy: crawlPolicy }) });
  await expect(runtime.invoke(turn(), config("t", { run_id: "r1" }))).rejects.toThrow("the database is gone");
  expect((await threads.runOf("t"))?.state).toBe(FAILED);

  const values = await runtime.invoke(null, config("t", { run_id: "r2" }));
  expect(contents(values).some((c) => String(c).includes("crawled the site"))).toBe(true);
});

it("a run whose end cannot be recorded waits before it tries again", async () => {
  const attempts: number[] = [];
  class NeverEnds extends MemoryThreadStore {
    override async end(threadId: string, run: RunInfo): Promise<boolean> {
      if (run.state === DONE && attempts.length < 4) {
        attempts.push(performance.now());
        throw new Error("read-only");
      }
      return super.end(threadId, run);
    }
  }
  const threads = new NeverEnds();
  const host = makeHost(new ScriptedChatModel({ responses: [new AIMessage("ok")] }));
  const values = await createAgentRuntime(threads, { host }).invoke(turn(), config());

  expect(contents(values)).toEqual(["go", "ok"]);
  expect((await threads.runOf("t"))?.state).toBe(DONE);
  const gaps = attempts.slice(1).map((at, i) => at - attempts[i]!);
  expect(gaps[0]).toBeGreaterThan(45);
  expect(gaps[1]).toBeGreaterThan(95);
  expect(gaps[2]).toBeGreaterThan(195);
});

it("a turn hook starts without the finished run's budget", async () => {
  const seen: unknown[] = [];
  const host = makeHost(new ScriptedChatModel({ responses: [new AIMessage("ok")] }), [], {
    turnHooks: [
      {
        afterTurn: () => {
          seen.push(currentSpend());
          return Promise.resolve();
        },
      },
    ],
    limits: new EngineLimits({ maxRunUsd: 0.5 }),
  });
  const runtime = createAgentRuntime(new MemoryThreadStore(), { host });
  await runtime.invoke(turn(), config());
  expect(await runtime.settled(5)).toBe(true);
  expect(seen).toEqual([null]);
});

it("a condensed result stays condensed after a pause", async () => {
  const rows = JSON.stringify(Array.from({ length: 600 }, (_, id) => ({ id, status: "paid" })));
  const calls = new AIMessage({
    content: "",
    tool_calls: [
      { name: "export", args: {}, id: "c1", type: "tool_call" },
      { name: "ask_user", args: { question: "Which?" }, id: "c2", type: "tool_call" },
    ],
  });
  const model = new ScriptedChatModel({ responses: [calls, new AIMessage("done")] });
  const host = makeHost(model, [makeTool("export", z.object({}), () => rows), createAskUserTool()], {
    limits: new EngineLimits({ storeResultsFromChars: 1000, condenseResultsFromChars: 1000 }),
  });
  const results = new MemoryResultStore();
  const runtime = createAgentRuntime(new MemoryThreadStore(), { host, results });
  await runtime.invoke(turn(), config("t", { run_id: "r1" }));
  const values = await runtime.invoke(new Resume("all"), config("t", { run_id: "r2" }));

  expect(String(contents(values)[2])).toMatch(/^\[Condensed:/);
  expect((await results.get("t", "c1"))?.content).toBe(rows);
});

it("calls that share an id each run and keep their own result", async () => {
  const paid: unknown[] = [];
  const pay = makeTool("pay", z.object({ amount: z.number() }), ({ amount }) => {
    paid.push(amount);
    return `paid ${String(amount)}`;
  });
  const call = (...amounts: number[]) =>
    new AIMessage({
      content: "",
      tool_calls: amounts.map((amount) => ({
        name: "pay",
        args: { amount },
        id: "call_0",
        type: "tool_call" as const,
      })),
    });
  const model = new ScriptedChatModel({ responses: [call(1, 2), call(3), new AIMessage("done")] });
  const runtime = createAgentRuntime(new MemoryThreadStore(), { host: makeHost(model, [pay]) });
  const values = await runtime.invoke(turn(), config());

  expect(paid).toEqual([1, 2, 3]);
  expect(contents(values)).toEqual(["go", "", "paid 1", "paid 2", "", "paid 3", "done"]);
  const messages = values.messages as BaseMessage[];
  const ids = messages.flatMap((m) => ((m as AIMessage).tool_calls ?? []).map((c) => c.id));
  expect(ids[0]).toBe("call_0");
  expect(new Set(ids).size).toBe(3);
  expect(messages.map((m) => (m as { tool_call_id?: string }).tool_call_id).filter(Boolean)).toEqual(ids);
});

describe("time limits", () => {
  it("of a month do not fire at once", async () => {
    const wait = makeTool(
      "wait",
      z.object({}),
      () => new Promise((resolve) => setTimeout(() => resolve("waited"), 30)),
    );
    const model = new ScriptedChatModel({
      responses: [toolCall("wait", "c1"), new AIMessage("started"), new AIMessage("done")],
    });
    const month = 30 * 86_400;
    const host = makeHost(model, [wait], {
      policy: new ToolPolicy({ background: ["wait"] }),
      limits: new EngineLimits({ maxRunSeconds: month, jobSeconds: month }),
    });
    const values = await createAgentRuntime(new MemoryThreadStore(), { host }).invoke(turn(), config());
    expect(contents(values).some((c) => String(c).includes("waited"))).toBe(true);
    expect(contents(values).at(-1)).toBe("done");
  });

  it("longer than a timer holds still fire", () => {
    vi.useFakeTimers();
    try {
      const fired = vi.fn();
      const cancelled = vi.fn();
      after(30 * 86_400_000, fired);
      after(30 * 86_400_000, cancelled)();
      vi.advanceTimersByTime(30 * 86_400_000 - 1);
      expect(fired).not.toHaveBeenCalled();
      vi.advanceTimersByTime(1);
      expect(fired).toHaveBeenCalledOnce();
      expect(cancelled).not.toHaveBeenCalled();
    } finally {
      vi.useRealTimers();
    }
  });

  it("hold while a run waits for background work that ignores its signal", async () => {
    const save = makeTool("save", z.object({}), () => {
      void inBackground(() => new Promise(() => undefined));
      return "saving";
    });
    const model = new ScriptedChatModel({ responses: [toolCall("save", "c1"), new AIMessage("ok")] });
    const host = makeHost(model, [save], { limits: new EngineLimits({ maxRunSeconds: 0.3 }) });
    const runtime = createAgentRuntime(new MemoryThreadStore(), { host });
    await expect(runtime.invoke(turn(), config())).rejects.toBeInstanceOf(RunTimedOut);
  }, 5000);
});

describe.skipIf(!DSN)("on Postgres", () => {
  async function withPool(work: (pool: pg.Pool) => Promise<void>): Promise<void> {
    const pool = new pg.Pool({ connectionString: DSN });
    try {
      await work(pool);
    } finally {
      await pool.end();
    }
  }

  it("a thread keeps text holding NUL and lone surrogates", async () => {
    await withPool(async (pool) => {
      const runs: unknown[] = [];
      const readFile = makeTool("read_file", z.object({ path: z.string() }), ({ path }) => {
        runs.push(path);
        return "a\0b \ud800 \\u0000 \u{1f680}";
      });
      const model = new ScriptedChatModel({
        responses: [toolCall("read_file", "c1", { path: "x\0\udfff" }), new AIMessage("done")],
      });
      const threads = new PostgresThreadStore(pool);
      await threads.setup();
      const runtime = createAgentRuntime(threads, {
        host: makeHost(model, [readFile]),
        results: new PostgresResultStore(pool),
      });
      const thread = `text-${randomUUID()}`;
      try {
        await runtime.invoke(turn("read\0 it \udc00"), config(thread, { run_id: "r1" }));

        const kept = (await runtime.getState(config(thread))).values.messages as BaseMessage[];
        expect(kept.map((m) => m.content)).toEqual(["read it \ufffd", "", "ab \ufffd \\u0000 \u{1f680}", "done"]);
        expect((kept[1] as AIMessage).tool_calls![0]!.args).toEqual({ path: "x\ufffd" });
        expect(runs).toHaveLength(1);
        expect((await threads.runOf(thread))?.state).toBe(DONE);
      } finally {
        await threads.delete(thread);
      }
    });
  });

  it("the inbox, the run record and results keep text holding NUL and lone surrogates", async () => {
    await withPool(async (pool) => {
      const threads = new PostgresThreadStore(pool);
      const results = new PostgresResultStore(pool);
      await threads.setup();
      const thread = `text-${randomUUID()}`;
      const run = new RunInfo({ id: "r1", owner: "a", state: RUNNING, startedAt: 1, error: "bad\0 \ud800" });
      try {
        expect(await threads.claim(thread, run)).toBe(true);
        expect((await threads.runOf(thread))?.error).toBe("bad \ufffd");

        expect(await threads.enqueue(thread, { message: "hi\0 \ud800 \u{1f680}" })).toBeTruthy();
        expect(await threads.take(thread)).toEqual([{ message: "hi \ufffd \u{1f680}" }]);

        await results.save(thread, {
          ref: "c\0",
          tool: "read",
          args: { q: "a\0" },
          content: "one\0 \ud800",
          digest: null,
          createdAt: new Date(),
          parts: [{ type: "text", text: "p\0\udfff" }],
        });
        await results.setDigest(thread, "c\0", "short\0 \ud800");
        expect(await results.get(thread, "c\0")).toMatchObject({
          args: { q: "a" },
          content: "one \ufffd",
          digest: "short \ufffd",
          parts: [{ type: "text", text: "p\ufffd" }],
        });
      } finally {
        await results.deleteThread(thread);
        await threads.delete(thread);
      }
    });
  });

  it("inbox entries are dropped once each, by the run that read them", async () => {
    await withPool(async (pool) => {
      const threads = new PostgresThreadStore(pool);
      await threads.setup();
      const thread = `inbox-${randomUUID()}`;
      try {
        const run = new RunInfo({ id: "r1", owner: "a", state: RUNNING, startedAt: Date.now() / 1000 });
        expect(await threads.claim(thread, run)).toBe(true);
        const sent = [{ message: "yes" }, { message: "two" }];
        for (const entry of sent) await threads.enqueue(thread, entry);
        await pool.query(
          "UPDATE agent_threads SET inbox = inbox || '[{\"n\": 1152921504606846977}]' WHERE thread_id = $1",
          [thread],
        );
        const read = await threads.peekInbox(thread, "r1", "a");
        expect(read.slice(0, 2).map(([, entry]) => entry)).toEqual(sent);
        expect(await threads.peekInbox(thread, "r2", "a")).toEqual([]);
        await threads.enqueue(thread, { message: "yes" });

        const keys = read.map(([key]) => key);
        expect(await threads.dropFromInbox(thread, keys, "r1", "b")).toBe(false);
        expect((await threads.watch(thread))[1]).toBe(4);
        expect(await threads.dropFromInbox(thread, keys, "r1", "a")).toBe(true);
        expect(await threads.take(thread)).toEqual([{ message: "yes" }]);
        expect(await threads.dropFromInbox(thread, keys, "r1", "a")).toBe(false);
      } finally {
        await threads.delete(thread);
      }
    });
  });

  it("removing a draft being edited leaves nothing of it", async () => {
    await withPool(async (pool) => {
      const store = new PostgresDraftStore(pool);
      await store.setup();
      for (let i = 0; i < 20; i++) {
        const made = await store.create("Memo", "One.", "a");
        const [, removed] = await Promise.allSettled([
          store.apply(made.draft, { operation: "append", content: "Two." }, "a"),
          store.remove(made.draft),
        ]);
        expect(removed).toEqual({ status: "fulfilled", value: true });
        expect(await store.get(made.draft)).toBeNull();
        const { rows } = await pool.query("SELECT 1 FROM kare_draft_versions WHERE draft = $1", [made.draft]);
        expect(rows).toEqual([]);
      }
    });
  });
});
