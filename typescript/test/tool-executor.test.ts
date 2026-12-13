import { AIMessage, type BaseMessage, HumanMessage } from "@langchain/core/messages";
import { tool } from "@langchain/core/tools";
import { describe, expect, it } from "vitest";
import { z } from "zod";

import type { RunConfig } from "../src/context.js";
import { callTools } from "../src/graph.js";
import { EngineLimits, type EngineTool, type ToolStep, ToolPolicy } from "../src/host.js";
import { MAX_TOOL_CALLS_PER_TURN } from "../src/state.js";
import { capturedInto, makeHost, type MakeHostOptions, RecordingRunStore, ScriptedChatModel } from "../src/testing.js";

type Json = Record<string, unknown>;

function makeTool(name: string, schema: z.ZodObject<z.ZodRawShape>, fn: (input: Json) => unknown): EngineTool {
  return tool(async (input: Json) => fn(input) as string, { name, description: name, schema }) as unknown as EngineTool;
}

function host(tools: EngineTool[], components: MakeHostOptions = {}) {
  return makeHost(new ScriptedChatModel({ responses: [] }), tools, components);
}

function call(name: string, id: string, args: Json = {}) {
  return { name, args, id, type: "tool_call" as const };
}

function state(calls: ReturnType<typeof call>[], fields: { log?: Json[] } & Json = {}): Json {
  const { log, ...extra } = fields;
  const message = new AIMessage({ content: "", tool_calls: calls });
  return { messages: [new HumanMessage("go"), message], tool_calls: log ?? [], ...extra };
}

const echo = makeTool("echo", z.object({ text: z.string() }), ({ text }) => text);
const boom = makeTool("boom", z.object({}), () => {
  throw new Error("disk full");
});
const picture = makeTool("picture", z.object({}), () => [
  { type: "text", text: "[Document 4, Page 1] a chart" },
  { type: "image_url", image_url: { url: "data:image/png;base64,AA" } },
]);
const fetchPage = makeTool(
  "fetch",
  z.object({ url: z.string() }),
  ({ url }) => `Read https://example.com/${String(url)} and [Document 2]`,
);

async function withEvents(fn: () => Promise<Json>): Promise<[Json, Json[]]> {
  const events: Json[] = [];
  const result = await capturedInto(events, fn);
  return [result, events];
}

function messages(result: Json): BaseMessage[] {
  return result.messages as BaseMessage[];
}

describe("guards", () => {
  it("same-tool streak injects a finalize message", async () => {
    const log = Array.from({ length: 15 }, () => ({ name: "echo", args: {}, status: "complete" }));
    const result = await callTools(state([call("echo", "e1", { text: "x" })], { log }), {}, { host: host([echo]) });

    expect(Object.keys(result)).toHaveLength(1);
    expect(String(messages(result)[0]!.content)).toContain("15 times in a row");
    expect((messages(result)[0] as unknown as { tool_call_id: string }).tool_call_id).toBe("e1");
  });

  it("budget exhaustion injects a finalize message", async () => {
    const log = Array.from({ length: MAX_TOOL_CALLS_PER_TURN }, (_, i) => ({
      name: `t${i % 7}`,
      args: {},
      status: "complete",
    }));
    const result = await callTools(state([call("echo", "e1", { text: "x" })], { log }), {}, { host: host([echo]) });

    expect(String(messages(result)[0]!.content).startsWith("Tool budget exhausted")).toBe(true);
  });

  it("repeated pattern prefixes the status line", async () => {
    const log = Array.from({ length: 30 }, (_, i) => ({ name: i % 2 ? "b" : "a", args: {}, status: "complete" }));
    const [result, events] = await withEvents(() =>
      callTools(state([call("echo", "e1", { text: "x" })], { log }), {}, { host: host([echo]) }),
    );

    const statuses = events.filter((e) => e.type === "tool_status").map((e) => e.text);
    expect(statuses[0]).toBe("⏳ Still working: echo");
    expect(messages(result)[0]!.content).toBe("x");
  });
});

describe("results", () => {
  it("tool errors are returned to the model and logged as failed", async () => {
    const [result, events] = await withEvents(() => callTools(state([call("boom", "b1")]), {}, { host: host([boom]) }));

    expect(messages(result)[0]!.content).toBe("Error executing boom: disk full");
    expect((result.tool_calls as Json[]).at(-1)!.status).toBe("failed");
    expect(events.filter((e) => e.type === "step_end").map((e) => e.status)).toEqual(["failed"]);
  });

  it("content parts reach the model as a list and still cite", async () => {
    const result = await callTools(state([call("picture", "p1")]), {}, { host: host([picture]) });

    expect(Array.isArray(messages(result)[0]!.content)).toBe(true);
    expect((result.sources as Json[]).map((s) => s.document_id)).toEqual([4]);
  });

  it("urls are only harvested from web-source tools", async () => {
    const plain = await callTools(state([call("fetch", "f1", { url: "a" })]), {}, { host: host([fetchPage]) });
    const web = await callTools(
      state([call("fetch", "f1", { url: "a" })]),
      {},
      { host: host([fetchPage], { policy: new ToolPolicy({ webSources: ["fetch"] }) }) },
    );

    expect((plain.sources as Json[]).map((s) => s.url)).toEqual([null]);
    expect((web.sources as Json[]).map((s) => s.url)).toEqual([null, "https://example.com/a"]);
  });

  it("earlier sources are kept", async () => {
    const prior = [{ document_id: 9, pages: [1], url: null, title: null, snippet: null, position: 0 }];
    const result = await callTools(
      state([call("echo", "e1", { text: "x" })], { sources: prior }),
      {},
      {
        host: host([echo]),
      },
    );

    expect((result.sources as Json[]).map((s) => s.document_id)).toEqual([9]);
  });

  it("external tools count as content seen", async () => {
    const result = await callTools(
      state([call("echo", "e1", { text: "x" })]),
      {},
      {
        host: host([echo], { external: ["echo"] }),
      },
    );

    expect(result.content_seen).toBe(true);
  });
});

describe("step tracking", () => {
  it("step events carry plan parent and message", async () => {
    const plan = [
      { id: "s1", status: "completed" },
      { id: "s2", status: "running" },
      { id: null, status: "pending" },
    ];
    const config = { configurable: { assistant_message_id: "m1" } };
    const [, events] = await withEvents(() =>
      callTools(state([call("echo", "e1", { text: "x" })], { plan }), config, { host: host([echo]) }),
    );

    const start = events.find((e) => e.type === "step_start")!;
    expect(start.parentStepId).toBe("s2");
    expect(start.messageId).toBe("m1");
    expect(start.label).toBe("echo");
  });

  it("without a running row the last plan row is the parent", async () => {
    const plan = [
      { id: "s1", status: "completed" },
      { id: "s2", status: "pending" },
    ];
    const [, events] = await withEvents(() =>
      callTools(state([call("echo", "e1", { text: "x" })], { plan }), {}, { host: host([echo]) }),
    );

    expect(events.find((e) => e.type === "step_start")!.parentStepId).toBe("s2");
  });

  function counter(ran: string[]): EngineTool {
    return makeTool("count", z.object({}), () => {
      ran.push("x");
      return "ok";
    });
  }

  it("a broken step wrapper still runs the tool once", async () => {
    const ran: string[] = [];
    class BrokenStore extends RecordingRunStore {
      override toolStep(): ToolStep {
        return () => Promise.reject(new Error("db down"));
      }
    }
    const result = await callTools(
      state([call("count", "c1")]),
      { configurable: { run_id: "r1" } },
      {
        host: host([counter(ran)], { runs: new BrokenStore() }),
      },
    );

    expect(ran).toEqual(["x"]);
    expect(messages(result)[0]!.content).toBe("ok");
  });

  it("a wrapper failure after the tool ran does not rerun it", async () => {
    const ran: string[] = [];
    class FailsOnExit extends RecordingRunStore {
      override toolStep(): ToolStep {
        return async <T>(body: () => Promise<T>): Promise<T> => {
          await body();
          throw new Error("finalize failed");
        };
      }
    }
    await callTools(
      state([call("count", "c1")]),
      { configurable: { run_id: "r1" } },
      {
        host: host([counter(ran)], { runs: new FailsOnExit() }),
      },
    );

    expect(ran).toEqual(["x"]);
  });
});

describe("helpers", () => {
  it("heartbeat repeats the status while a tool runs", async () => {
    const slow = makeTool("slow", z.object({}), async () => {
      await new Promise((r) => setTimeout(r, 50));
      return "done";
    });
    const config: RunConfig = { configurable: { assistant_message_id: "m1" } };
    const [result, events] = await withEvents(() =>
      callTools(state([call("slow", "s")], { plan: [{ id: "s1", status: "running" }] }), config, {
        host: host([slow], { limits: new EngineLimits({ toolHeartbeatSeconds: 0.01 }) }),
      }),
    );

    expect(messages(result)[0]!.content).toBe("done");
    const statuses = events.filter((e) => e.type === "tool_status");
    expect(statuses.length).toBeGreaterThanOrEqual(2);
    expect(statuses.at(-1)).toEqual({ type: "tool_status", text: "⏳ slow", stepId: "s1", messageId: "m1" });
  });

  it("pausing tools run last, keeping their order within each group", async () => {
    const order: string[] = [];
    const record = (name: string) =>
      makeTool(name, z.object({}), () => {
        order.push(name);
        return name;
      });
    const policy = new ToolPolicy({ pausing: ["ask_a", "ask_b"] });
    const calls = [call("ask_a", "q1"), call("a", "1"), call("ask_b", "q2"), call("b", "2")];
    const result = await callTools(
      state(calls),
      {},
      {
        host: host(["ask_a", "a", "ask_b", "b"].map(record), { policy }),
      },
    );

    expect(order).toEqual(["a", "b", "ask_a", "ask_b"]);
    expect(messages(result).map((m) => (m as unknown as { tool_call_id: string }).tool_call_id)).toEqual([
      "1",
      "2",
      "q1",
      "q2",
    ]);
  });
});
