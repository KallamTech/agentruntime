import { randomUUID } from "node:crypto";

import { AIMessage, type BaseMessage, HumanMessage, type ToolMessage } from "@langchain/core/messages";
import { tool } from "@langchain/core/tools";
import pg from "pg";
import { describe, expect, it } from "vitest";
import { z } from "zod";

import { Signal, yieldNow } from "../src/engine-context.js";
import { createAgentRuntime } from "../src/graph.js";
import { EngineLimits, type EngineTool } from "../src/host.js";
import { Jobs, STARTED } from "../src/jobs.js";
import { isAI, isHuman, isTool } from "../src/messages.js";
import { type AgentRuntime, Resume, RunStopRequested } from "../src/runtime.js";
import { emitEvent } from "../src/streaming.js";
import { CHAT_POLICY, capturedInto, makeHost, RecordingRunStore, ScriptedChatModel } from "../src/testing.js";
import { DONE, MemoryThreadStore, PostgresThreadStore, RUNNING, RunInfo, STOPPED } from "../src/threads.js";
import { createAskUserTool } from "../src/tools/ask-user.js";
import { createStopJobTool } from "../src/tools/stop-job.js";

type Json = Record<string, unknown>;

const CONFIG = { configurable: { thread_id: "t" } };

function turn(text = "go") {
  return { messages: [new HumanMessage(text)] };
}

function call(name: string, callId: string, args: Json = {}): AIMessage {
  return new AIMessage({ content: "", tool_calls: [{ name, args, id: callId, type: "tool_call" }] });
}

function policy(...background: string[]) {
  return CHAT_POLICY.with({ background });
}

function makeTool(name: string, schema: z.ZodObject<z.ZodRawShape>, fn: (input: Json) => unknown): EngineTool {
  return tool(async (input: Json) => fn(input) as string, { name, description: name, schema }) as unknown as EngineTool;
}

/** A background tool that ends when the test opens it. */
class Gate {
  readonly opened = new Signal();
  started = 0;
  readonly tool: EngineTool;

  constructor(readonly result = "the report") {
    this.tool = makeTool("research", z.object({ topic: z.string() }), async ({ topic }) => {
      this.started += 1;
      emitEvent({ type: "tool_status", text: "inside the job" });
      emitEvent({ type: "usage", task: "research", model: "m", input_tokens: 3 });
      await this.opened.wait();
      return `${this.result} on ${String(topic)}`;
    });
  }
}

function runtimeFor(
  model: ScriptedChatModel,
  tools: EngineTool[],
  background: string[],
  options: { threads?: MemoryThreadStore; limits?: EngineLimits; owner?: string } = {},
): AgentRuntime {
  const host = makeHost(model, tools, {
    policy: policy(...background),
    ...(options.limits ? { limits: options.limits } : {}),
  });
  return createAgentRuntime(options.threads ?? new MemoryThreadStore(), { host, owner: options.owner ?? null });
}

function messagesOf(values: Json): BaseMessage[] {
  return values.messages as BaseMessage[];
}

function texts(messages: BaseMessage[]): unknown[] {
  return messages.filter(isHuman).map((m) => m.content);
}

/** The delivered job results, in order. */
function reports(values: Json): string[] {
  return messagesOf(values)
    .filter((m) => isTool(m) && (m.additional_kwargs as Json).job_id)
    .map((m) => String(m.content));
}

function jobId(values: Json): string {
  return messagesOf(values).find((m) => (m.additional_kwargs as Json).job_id)!.additional_kwargs.job_id as string;
}

async function until(predicate: () => boolean, timeout = 5000): Promise<void> {
  const deadline = Date.now() + timeout;
  while (!predicate()) {
    if (Date.now() > deadline) throw new Error("timed out waiting");
    await new Promise((r) => setTimeout(r, 10));
  }
}

function jobsOf(runtime: AgentRuntime): Map<string, Jobs> {
  return (runtime as unknown as { jobsByThread: Map<string, Jobs> }).jobsByThread;
}

function waitingEvent(events: Json[]): () => boolean {
  return () => events.some((e) => e.type === "jobs_waiting");
}

describe("background jobs", () => {
  it("the run waits for its job and answers with the result", async () => {
    const gate = new Gate();
    const model = new ScriptedChatModel({
      responses: [
        call("research", "c1", { topic: "liens" }),
        new AIMessage("I started the research."),
        new AIMessage("Here is what it found."),
      ],
    });
    const runtime = runtimeFor(model, [gate.tool], ["research"]);
    const events: Json[] = [];
    const run = capturedInto(events, () => runtime.invoke(turn(), CONFIG));
    let done = false;
    void run.then(
      () => (done = true),
      () => (done = true),
    );
    await until(waitingEvent(events));
    expect(done).toBe(false);
    expect((await runtime.waitingFor(CONFIG)).map((j) => j.id)).toEqual(["c1"]);
    gate.opened.set();
    const values = await run;

    expect(await runtime.waitingFor(CONFIG)).toEqual([]);
    const messages = messagesOf(values);
    expect(messages[2]!.content).toBe(STARTED.replace("{id}", jobId(values)));
    expect(messages[3]!.content).toBe("I started the research.");
    const [callMessage, delivered] = [messages[4] as AIMessage, messages[5] as ToolMessage];
    expect(callMessage.tool_calls).toEqual([
      { name: "research", args: { job: "c1" }, id: "c1_result", type: "tool_call" },
    ]);
    expect(isTool(delivered)).toBe(true);
    expect(delivered.tool_call_id).toBe("c1_result");
    const content = String(delivered.content);
    expect(content.startsWith(`[Background job ${jobId(values)} (research) finished]`)).toBe(true);
    expect(content).toContain("The job: research\nThe user can't see this result.");
    expect(content).toContain("the report on liens");
    expect(messages.at(-1)!.content).toBe("Here is what it found.");
    expect(values.jobs).toEqual([]);
    expect((await runtime.runOf(CONFIG))!.state).toBe(DONE);

    const kinds = events.map((e) => e.type);
    expect(kinds.indexOf("jobs_waiting")).toBeLessThan(kinds.indexOf("job_delivered"));
    expect(events).toContainEqual({ type: "model_start", phase: "job" });
    expect(events.some((e) => e.text === "inside the job")).toBe(false);
    expect(events.some((e) => e.type === "usage")).toBe(true);
  });

  it("a message sent while it waits is answered before the job ends", async () => {
    const gate = new Gate();
    const model = new ScriptedChatModel({
      responses: [
        call("research", "c1", { topic: "liens" }),
        new AIMessage("Started."),
        new AIMessage("Still on it; the hearing is on Monday."),
        new AIMessage("The research is done."),
      ],
    });
    const runtime = runtimeFor(model, [gate.tool], ["research"]);
    const events: Json[] = [];
    const run = capturedInto(events, () => runtime.invoke(turn(), CONFIG));
    let done = false;
    void run.then(
      () => (done = true),
      () => (done = true),
    );
    await until(waitingEvent(events));
    expect(await runtime.send(CONFIG, { id: "i1", message: "When is the hearing?" })).toBeTruthy();
    await until(() => model.calls.length === 3);
    expect(done).toBe(false);
    gate.opened.set();
    const values = await run;

    const replies = messagesOf(values)
      .filter((m) => isAI(m) && m.content)
      .map((m) => m.content);
    expect(replies).toEqual(["Started.", "Still on it; the hearing is on Monday.", "The research is done."]);
    expect(events.filter((e) => e.type === "jobs_waiting")).toHaveLength(2);
  });

  it("stop while waiting cancels the job and the next turn hears of it", async () => {
    const gate = new Gate();
    const model = new ScriptedChatModel({
      responses: [call("research", "c1", { topic: "liens" }), new AIMessage("Started."), new AIMessage("Understood.")],
    });
    const runtime = runtimeFor(model, [gate.tool], ["research"]);
    const events: Json[] = [];
    const run = capturedInto(events, () => runtime.invoke(turn(), CONFIG));
    run.catch(() => undefined);
    await until(waitingEvent(events));
    expect(await runtime.requestStop(CONFIG, (await runtime.runOf(CONFIG))!.id)).toBe(true);
    await expect(run).rejects.toBeInstanceOf(RunStopRequested);
    expect((await runtime.runOf(CONFIG))!.state).toBe(STOPPED);

    const values = await runtime.invoke(turn("next"), CONFIG);
    expect(reports(values)[0]).toContain("The user stopped it.");
    expect(texts(messagesOf(values)).at(-1)).toBe("next");
    expect(values.jobs).toEqual([]);
  });

  it("a job the thread lists but no process holds is reported lost", async () => {
    const gate = new Gate();
    const threads = new MemoryThreadStore();
    const model = new ScriptedChatModel({
      responses: [call("research", "c1", { topic: "liens" }), new AIMessage("Started.")],
    });
    const first = runtimeFor(model, [gate.tool], ["research"], { threads, owner: "pod-a" });
    const events: Json[] = [];
    const controller = new AbortController();
    const run = capturedInto(events, () => first.invoke(turn(), CONFIG, { signal: controller.signal }));
    run.catch(() => undefined);
    await until(waitingEvent(events));
    first.shutdown();
    controller.abort();
    await expect(run).rejects.toThrow();

    model.responses.push(new AIMessage("It was cut off; starting again would help."));
    const second = runtimeFor(model, [gate.tool], ["research"], { threads, owner: "pod-b" });
    const values = await second.invoke(null, CONFIG);
    const delivered = reports(values).at(-1)!;
    expect(delivered).toContain("failed]");
    expect(delivered).toContain("when the run it belonged to ended");
    expect(messagesOf(values).at(-1)!.content).toBe("It was cut off; starting again would help.");
    expect(values.jobs).toEqual([]);
  });

  it("a tool with a background argument runs in the background only when asked", async () => {
    const calls: boolean[] = [];
    const delegate = makeTool(
      "delegate",
      z.object({ request: z.string(), background: z.boolean().default(false) }),
      ({ request, background }) => {
        calls.push(Boolean(background));
        return `did ${String(request)}`;
      },
    );
    const model = new ScriptedChatModel({
      responses: [call("delegate", "c1", { request: "a" }), new AIMessage("first")],
    });
    const runtime = runtimeFor(model, [delegate], ["delegate"]);
    let values = await runtime.invoke(turn(), CONFIG);
    expect(messagesOf(values)[2]!.content).toBe("did a");
    expect((values.jobs as unknown[] | undefined)?.length ?? 0).toBe(0);

    model.responses.push(
      call("delegate", "c2", { request: "b", background: true }),
      new AIMessage("done"),
      new AIMessage("reported"),
    );
    values = await runtime.invoke(turn("again"), CONFIG);
    const started = messagesOf(values).find((m) => isTool(m) && m.tool_call_id === "c2")!;
    expect(String(started.content).startsWith("Started as background job")).toBe(true);
    expect(reports(values).at(-1)).toContain("did b");
    expect(calls).toEqual([false, true]);
  });

  it("jobs past the limit are refused", async () => {
    const gate = new Gate();
    const model = new ScriptedChatModel({
      responses: [
        new AIMessage({
          content: "",
          tool_calls: ["a", "b"].map((t) => ({
            name: "research",
            args: { topic: t },
            id: `c${t}`,
            type: "tool_call" as const,
          })),
        }),
        new AIMessage("One started."),
        new AIMessage("Done."),
      ],
    });
    const runtime = runtimeFor(model, [gate.tool], ["research"], { limits: new EngineLimits({ maxJobs: 1 }) });
    const events: Json[] = [];
    const run = capturedInto(events, () => runtime.invoke(turn(), CONFIG));
    run.catch(() => undefined);
    await until(waitingEvent(events));
    gate.opened.set();
    const values = await run;

    expect(String(messagesOf(values)[2]!.content).startsWith("Started as background job")).toBe(true);
    expect(String(messagesOf(values)[3]!.content).startsWith("Not started: 1 background jobs are open")).toBe(true);
    expect(gate.started).toBe(1);
  });

  it("a pause stops the jobs and the resumed run hears why", async () => {
    const gate = new Gate();
    const model = new ScriptedChatModel({
      responses: [
        call("research", "c1", { topic: "liens" }),
        call("ask_user", "q1", { question: "Which year?" }),
        new AIMessage("Noted; I'll start the research again."),
      ],
    });
    const runtime = runtimeFor(model, [gate.tool, createAskUserTool()], ["research"]);
    await runtime.invoke(turn(), CONFIG);
    expect((await runtime.getState(CONFIG)).pending).not.toBeNull();
    await until(() => !jobsOf(runtime).get("t")!.running.size);

    const values = await runtime.invoke(new Resume({ response: "2023" }), CONFIG);
    expect(reports(values).at(-1)).toContain("paused for the user's answer");
    expect(messagesOf(values).at(-1)!.content).toBe("Noted; I'll start the research again.");
    expect(values.jobs).toEqual([]);
    expect(jobsOf(runtime).has("t")).toBe(false);
  });

  it("a job started beside a pause is reported when a new message answers", async () => {
    const gate = new Gate();
    const model = new ScriptedChatModel({
      responses: [
        new AIMessage({
          content: "",
          tool_calls: [
            { name: "research", args: { topic: "liens" }, id: "c1", type: "tool_call" },
            { name: "ask_user", args: { question: "Which year?" }, id: "q1", type: "tool_call" },
          ],
        }),
        new AIMessage("Understood."),
      ],
    });
    const runtime = runtimeFor(model, [gate.tool, createAskUserTool()], ["research"]);
    await runtime.invoke(turn(), CONFIG);
    expect((await runtime.getState(CONFIG)).pending).not.toBeNull();

    const values = await runtime.invoke(turn("Never mind, use 2024."), CONFIG);
    const delivered = reports(values);
    expect(delivered).toHaveLength(1);
    expect(delivered[0]).toContain("paused for the user's answer");
    expect(messagesOf(values).at(-1)!.content).toBe("Understood.");
    expect(values.jobs).toEqual([]);
  });

  it("resuming on another process reports the jobs stopped and does not hang", async () => {
    const gate = new Gate();
    const threads = new MemoryThreadStore();
    const model = new ScriptedChatModel({
      responses: [
        call("research", "c1", { topic: "liens" }),
        call("ask_user", "q1", { question: "Which year?" }),
        new AIMessage("Starting it again would help."),
      ],
    });
    const tools = [gate.tool, createAskUserTool()];
    const first = runtimeFor(model, tools, ["research"], { threads, owner: "pod-a" });
    await first.invoke(turn(), CONFIG);
    await until(() => !jobsOf(first).get("t")!.running.size);

    const second = runtimeFor(model, tools, ["research"], { threads, owner: "pod-b" });
    const values = await Promise.race([
      second.invoke(new Resume("2023"), CONFIG),
      new Promise<never>((_, reject) => setTimeout(() => reject(new Error("hung")), 5000)),
    ]);
    expect(reports(values).at(-1)).toContain("when the run it belonged to ended");
    expect(values.jobs).toEqual([]);
  });

  it("a job that ignores its cancellation ends once", async () => {
    const jobs = new Jobs();
    const release = new Signal();
    const stubborn = async (signal: AbortSignal) => {
      await new Promise<void>((resolve) => {
        const timer = setTimeout(resolve, 10_000);
        signal.addEventListener("abort", () => {
          clearTimeout(timer);
          resolve();
        });
      });
      await release.wait();
      return "finished anyway";
    };

    jobs.start("j1", "stubborn", stubborn, { seconds: 60, stallSeconds: null, sources: () => [], tainted: false });
    await yieldNow();
    jobs.stop("The user stopped it.");
    release.set();
    await new Promise((r) => setTimeout(r, 50));
    expect(jobs.finished.map((f) => [f.id, f.content])).toEqual([["j1", "The user stopped it."]]);
  });

  it("a job that runs too long is stopped", async () => {
    const gate = new Gate();
    const model = new ScriptedChatModel({
      responses: [
        call("research", "c1", { topic: "liens" }),
        new AIMessage("Started."),
        new AIMessage("It took too long."),
      ],
    });
    const runtime = runtimeFor(model, [gate.tool], ["research"], { limits: new EngineLimits({ jobSeconds: 0.05 }) });
    const values = await runtime.invoke(turn(), CONFIG);

    expect(reports(values).at(-1)).toContain("ran longer than");
    expect(messagesOf(values).at(-1)!.content).toBe("It took too long.");
  });

  it.skipIf(!process.env.AGENTRUNTIME_TEST_DSN)("postgres watch and renew run", async () => {
    const schema = `ts_jobs_${randomUUID().replace(/-/g, "").slice(0, 10)}`;
    const admin = new pg.Pool({ connectionString: process.env.AGENTRUNTIME_TEST_DSN, max: 1 });
    await admin.query(`CREATE SCHEMA ${schema}`);
    const pool = new pg.Pool({
      connectionString: process.env.AGENTRUNTIME_TEST_DSN,
      options: `-c search_path=${schema}`,
    });
    try {
      const store = new PostgresThreadStore(pool);
      await store.setup();
      const thread = `engine-jobs-test-${process.pid}`;
      const run = new RunInfo({ id: "r1", owner: "pod-a", state: RUNNING, startedAt: 1 });
      expect(await store.claim(thread, run)).toBe(true);
      await store.enqueue(thread, { id: "i1", message: "hi" }, "r1");
      const [current, waiting] = await store.watch(thread);
      expect([current!.id, waiting]).toEqual(["r1", 1]);

      expect(
        await store.renewRun(thread, new RunInfo({ id: "r1", owner: "pod-a", state: RUNNING, startedAt: 99 })),
      ).toBe(true);
      expect((await store.runOf(thread))!.startedAt).toBe(99);
      expect(
        await store.renewRun(thread, new RunInfo({ id: "r1", owner: "pod-b", state: RUNNING, startedAt: 5 })),
      ).toBe(false);
      await store.requestStop(thread, "r1");
      expect((await store.watch(thread))[0]!.stop).toBe(true);
      await store.delete(thread);
      expect(await store.watch(thread)).toEqual([null, 0]);
    } finally {
      await pool.end();
      await admin.query(`DROP SCHEMA ${schema} CASCADE`);
      await admin.end();
    }
  });

  it("a wait longer than the run limit keeps the run alive", async () => {
    const research = makeTool("research", z.object({ topic: z.string() }), async () => {
      await new Promise((r) => setTimeout(r, 1000));
      return "found it";
    });
    const model = new ScriptedChatModel({
      responses: [call("research", "c1", { topic: "liens" }), new AIMessage("Started."), new AIMessage("Done.")],
    });
    const runtime = runtimeFor(model, [research], ["research"], { limits: new EngineLimits({ maxRunSeconds: 0.4 }) });
    const values = await runtime.invoke(turn(), CONFIG);

    expect(messagesOf(values).at(-1)!.content).toBe("Done.");
    expect((await runtime.runOf(CONFIG))!.state).toBe(DONE);
  });

  it("a job that shows no progress is stopped", async () => {
    const gate = new Gate();
    const model = new ScriptedChatModel({
      responses: [call("research", "c1", { topic: "liens" }), new AIMessage("Started."), new AIMessage("It stalled.")],
    });
    const runtime = runtimeFor(model, [gate.tool], ["research"], {
      limits: new EngineLimits({ toolStallSeconds: 0.05 }),
    });
    const values = await runtime.invoke(turn(), CONFIG);

    expect(reports(values).at(-1)).toContain("showed no progress");
    expect(messagesOf(values).at(-1)!.content).toBe("It stalled.");
  });

  it("a job that keeps reporting progress runs past the stall limit", async () => {
    const research = makeTool("research", z.object({ topic: z.string() }), async ({ topic }) => {
      for (let i = 0; i < 20; i++) {
        await new Promise((r) => setTimeout(r, 20));
        emitEvent({ type: "tool_status", text: "still reading" });
      }
      return `the report on ${String(topic)}`;
    });
    const model = new ScriptedChatModel({
      responses: [call("research", "c1", { topic: "liens" }), new AIMessage("Started."), new AIMessage("Here it is.")],
    });
    const runtime = runtimeFor(model, [research], ["research"], {
      limits: new EngineLimits({ toolStallSeconds: 0.15 }),
    });
    const values = await runtime.invoke(turn(), CONFIG);

    expect(reports(values).at(-1)).toContain("the report on liens");
  });

  it("stop_job ends the job without a report and the run ends", async () => {
    const gate = new Gate();
    const model = new ScriptedChatModel({
      responses: [
        call("research", "c1", { topic: "liens" }),
        new AIMessage("I started the research."),
        call("stop_job", "s1", { job: "c1" }),
        new AIMessage("Stopped it."),
      ],
    });
    const runtime = runtimeFor(model, [gate.tool, createStopJobTool()], ["research"]);
    const events: Json[] = [];
    const run = capturedInto(events, () => runtime.invoke(turn(), CONFIG));
    run.catch(() => undefined);
    await until(waitingEvent(events));
    await runtime.send(CONFIG, { id: "m2", message: "Never mind the research." });
    const values = await Promise.race([
      run,
      new Promise<never>((_, reject) => setTimeout(() => reject(new Error("hung")), 5000)),
    ]);

    expect(reports(values)).toEqual([]);
    expect(messagesOf(values).at(-2)!.content).toBe("Stopped background job c1.");
    expect(messagesOf(values).at(-1)!.content).toBe("Stopped it.");
    expect(values.jobs).toEqual([]);
    expect((await runtime.runOf(CONFIG))!.state).toBe(DONE);
    expect(gate.started).toBe(1);
  });

  it("stop_job of an unknown job says so", async () => {
    const model = new ScriptedChatModel({ responses: [call("stop_job", "s1", { job: "nope" }), new AIMessage("ok")] });
    const runtime = runtimeFor(model, [createStopJobTool()], ["research"]);
    const values = await runtime.invoke(turn(), CONFIG);

    expect(messagesOf(values)[2]!.content).toBe("No background job nope is open.");
  });

  it("a job keeps its step row running until it ends", async () => {
    const gate = new Gate();
    const model = new ScriptedChatModel({
      responses: [
        call("research", "c1", { topic: "liens" }),
        new AIMessage("I started the research."),
        new AIMessage("Here is what it found."),
      ],
    });
    const runs = new RecordingRunStore();
    const host = makeHost(model, [gate.tool], { policy: policy("research"), runs });
    const runtime = createAgentRuntime(new MemoryThreadStore(), { host });
    const config = { configurable: { thread_id: "t", run_id: "r1" } };
    const events: Json[] = [];
    const run = capturedInto(events, () => runtime.invoke(turn(), config));
    run.catch(() => undefined);
    await until(waitingEvent(events));
    expect(runs.toolSteps.map((s) => s.status)).toEqual(["running"]);
    gate.opened.set();
    await run;

    expect(runs.toolSteps.map((s) => s.status)).toEqual(["completed"]);
  });
});
