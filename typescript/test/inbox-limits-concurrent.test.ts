import { performance } from "node:perf_hooks";

import { AIMessage, type BaseMessage, HumanMessage, ToolMessage } from "@langchain/core/messages";
import { tool } from "@langchain/core/tools";
import { describe, expect, it } from "vitest";
import { z } from "zod";

import type { RunConfig } from "../src/context.js";
import { sleep } from "../src/engine-context.js";
import { callTools, createAgentRuntime } from "../src/graph.js";
import { EngineLimits, type EngineTool, type ToolRequest, type ToolSet, ToolPolicy } from "../src/host.js";
import { routeAfterCheckPending, shouldCompact } from "../src/routing.js";
import type { AgentRuntime } from "../src/runtime.js";
import { capturedInto, CHAT_POLICY, makeHost, ScriptedChatModel, StaticTools } from "../src/testing.js";
import { MemoryThreadStore } from "../src/threads.js";

function call(name: string, id: string, args: Record<string, unknown>): AIMessage {
  return new AIMessage({ content: "", tool_calls: [{ name, args, id, type: "tool_call" }] });
}

function lastOf(values: Record<string, unknown>, back = 1): BaseMessage {
  const messages = values.messages as BaseMessage[];
  return messages[messages.length - back]!;
}

describe("inbox settings", () => {
  it("a message with host keys changes them for the rest of the run", async () => {
    let runtime: AgentRuntime | null = null;
    const config: RunConfig = { configurable: { thread_id: "t", draft: "v1", features: { a: true } } };
    const lookup = tool(
      async () => {
        await runtime!.send(config, {
          id: "m2",
          message: "Use the new draft.",
          configurable: { draft: "v2", features: { a: false }, run_id: "x", run_started_at: 1 },
        });
        return "found";
      },
      { name: "lookup", description: "Look something up.", schema: z.object({ query: z.string() }) },
    ) as unknown as EngineTool;

    const seen: [unknown, Record<string, unknown>][] = [];
    class Recording extends StaticTools {
      override tools(request: ToolRequest): ToolSet {
        seen.push([request.configurable.draft, { ...(request.configurable.features as Record<string, unknown>) }]);
        return super.tools(request);
      }
    }

    const tools = new Recording({ available: [lookup] });
    const model = new ScriptedChatModel({
      responses: [call("lookup", "c1", { query: "q" }), new AIMessage("Done with the new draft.")],
    });
    runtime = createAgentRuntime(new MemoryThreadStore(), { host: makeHost(model, tools) });
    const values = await runtime.invoke({ messages: [new HumanMessage("Go.")] }, config);

    expect(lastOf(values, 2).content).toBe("Use the new draft.");
    expect(seen[0]).toEqual(["v1", { a: true }]);
    expect(seen[seen.length - 1]).toEqual(["v2", { a: true }]);
    expect(config.configurable!.run_id).not.toBe("x");
    expect("run_started_at" in config.configurable!).toBe(false);
  });

  it("a pausing tool that did not ask is read as results", async () => {
    const propose = tool(async () => "Plan accepted.", {
      name: "propose",
      description: "Propose a plan; small plans need no approval.",
      schema: z.object({ steps: z.string() }),
    }) as unknown as EngineTool;
    const model = new ScriptedChatModel({
      responses: [call("propose", "p1", { steps: "a" }), new AIMessage("Done.")],
    });
    const host = makeHost(model, [propose], { policy: new ToolPolicy({ pausing: ["propose"] }) });
    const runtime = createAgentRuntime(new MemoryThreadStore(), { host });
    const events: Record<string, unknown>[] = [];
    await capturedInto(events, () =>
      runtime.invoke({ messages: [new HumanMessage("Go.")] }, { configurable: { thread_id: "t" } }),
    );
    const phases = events.filter((e) => e.type === "model_start").map((e) => e.phase);
    expect(phases).toEqual(["question", "results"]);
  });

  it("saved keys go with the thread and follow an inbox message", async () => {
    let runtime: AgentRuntime | null = null;
    const config: RunConfig = { configurable: { thread_id: "t", draft: "v1", secret: "s" } };
    const lookup = tool(
      async () => {
        await runtime!.send(config, { id: "m2", message: "Use v2.", configurable: { draft: "v2" } });
        return "found";
      },
      { name: "lookup", description: "Look something up.", schema: z.object({ query: z.string() }) },
    ) as unknown as EngineTool;
    const model = new ScriptedChatModel({
      responses: [call("lookup", "c1", { query: "q" }), new AIMessage("Done.")],
    });
    runtime = createAgentRuntime(new MemoryThreadStore(), {
      host: makeHost(model, [lookup], { savedKeys: ["draft"] }),
    });
    await runtime.invoke({ messages: [new HumanMessage("Go.")] }, config);

    const state = await runtime.getState(config);
    expect(state.values.host_keys).toEqual({ draft: "v2" });
  });
});

describe("limits", () => {
  const echo = tool(({ text }: { text: string }) => text, {
    name: "echo",
    description: "Echo.",
    schema: z.object({ text: z.string() }),
  }) as unknown as EngineTool;

  function echoBatch(log: Record<string, unknown>[]): Record<string, unknown> {
    return { messages: [new HumanMessage("go"), call("echo", "e1", { text: "x" })], tool_calls: log };
  }

  function first(update: Record<string, unknown>): string {
    return String((update.messages as BaseMessage[])[0]!.content);
  }

  it("streak and budget follow the host", async () => {
    let host = makeHost(new ScriptedChatModel({ responses: [] }), [echo], {
      limits: new EngineLimits({ sameToolStreak: 2 }),
    });
    const log = Array.from({ length: 2 }, () => ({ name: "echo", args: {}, status: "complete" }));
    const streak = await callTools(echoBatch(log), {}, { host });
    expect(first(streak)).toContain("2 times in a row");

    host = makeHost(new ScriptedChatModel({ responses: [] }), [echo], {
      limits: new EngineLimits({ maxToolCalls: 1 }),
    });
    const budget = await callTools(echoBatch([{ name: "other", args: {}, status: "complete" }]), {}, { host });
    expect(first(budget).startsWith("Tool budget exhausted")).toBe(true);
  });

  it("heartbeat interval follows the host", async () => {
    const slowEcho = tool(
      async ({ text }: { text: string }) => {
        await sleep(80);
        return text;
      },
      { name: "echo", description: "Echo.", schema: z.object({ text: z.string() }) },
    ) as unknown as EngineTool;
    const beats = async (limits: EngineLimits) => {
      const host = makeHost(new ScriptedChatModel({ responses: [] }), [slowEcho], { limits });
      const events: Record<string, unknown>[] = [];
      await capturedInto(events, () => callTools(echoBatch([]), {}, { host }));
      return events.filter((e) => e.type === "tool_status").length;
    };

    expect(await beats(new EngineLimits())).toBe(1);
    expect(await beats(new EngineLimits({ toolHeartbeatSeconds: 0.02 }))).toBeGreaterThanOrEqual(3);
  });

  it("compaction threshold follows the host", () => {
    const messages = Array.from(
      { length: 6 },
      (_, i) => new HumanMessage({ content: "word ".repeat(400), id: `h${i}` }),
    );
    const small = new EngineLimits({ compactThresholdTokens: 500, keepTokens: 300 });

    expect(shouldCompact({ messages })).toBe("agent");
    expect(shouldCompact({ messages }, small)).toBe("compact");
    const tail = [call("e", "1", {}), new ToolMessage({ content: "x", tool_call_id: "1" })];
    expect(routeAfterCheckPending({ messages: [...messages, ...tail] }, small)).toBe("compact");
  });
});

describe("concurrent", () => {
  const order: string[] = [];

  const fetchTool = tool(
    async ({ url }: { url: string }) => {
      order.push(`start ${url}`);
      await sleep(url === "slow" ? 200 : 50);
      order.push(`end ${url}`);
      if (url === "bad") throw new Error("404");
      return `Page ${url}.`;
    },
    { name: "fetch", description: "Fetch a page.", schema: z.object({ url: z.string() }) },
  ) as unknown as EngineTool;

  const note = tool(
    ({ text }: { text: string }) => {
      order.push(`note ${text}`);
      return "ok";
    },
    { name: "note", description: "Write a note.", schema: z.object({ text: z.string() }) },
  ) as unknown as EngineTool;

  function concurrentBatch(...calls: [id: string, name: string, args: Record<string, unknown>][]): AIMessage {
    return new AIMessage({
      content: "",
      tool_calls: calls.map(([id, name, args]) => ({ name, args, id, type: "tool_call" as const })),
    });
  }

  async function run(batch: AIMessage, concurrent: string[] = ["fetch"]): Promise<[ToolMessage[], number]> {
    order.length = 0;
    const model = new ScriptedChatModel({ responses: [batch, new AIMessage("done")] });
    const policy = CHAT_POLICY.with({ concurrent });
    const runtime = createAgentRuntime(new MemoryThreadStore(), {
      host: makeHost(model, [fetchTool, note], { policy }),
    });
    const t0 = performance.now();
    const values = await runtime.invoke({ messages: [new HumanMessage("Q")] }, { configurable: { thread_id: "t" } });
    const replies = (values.messages as BaseMessage[]).filter((m): m is ToolMessage => m.getType() === "tool");
    return [replies, (performance.now() - t0) / 1000];
  }

  it("concurrent calls overlap and keep the models order", async () => {
    const [replies, took] = await run(
      concurrentBatch(["a", "fetch", { url: "slow" }], ["b", "fetch", { url: "x" }], ["c", "fetch", { url: "y" }]),
    );

    expect(replies.map((r) => r.tool_call_id)).toEqual(["a", "b", "c"]);
    expect(replies.map((r) => r.content)).toEqual(["Page slow.", "Page x.", "Page y."]);
    expect(order.slice(0, 3)).toEqual(["start slow", "start x", "start y"]);
    expect(took).toBeLessThan(0.35);
  });

  it("without the policy calls run in turn", async () => {
    const [, took] = await run(concurrentBatch(["a", "fetch", { url: "slow" }], ["b", "fetch", { url: "x" }]), []);

    expect(order).toEqual(["start slow", "end slow", "start x", "end x"]);
    expect(took).toBeGreaterThanOrEqual(0.25);
  });

  it("a failure stays with its call", async () => {
    const [replies] = await run(concurrentBatch(["a", "fetch", { url: "bad" }], ["b", "fetch", { url: "x" }]));

    expect(replies[0]!.content).toBe("Error executing fetch: 404");
    expect(replies[1]!.content).toBe("Page x.");
  });

  it("other tools and duplicates still run in turn", async () => {
    const [replies] = await run(
      concurrentBatch(["a", "fetch", { url: "x" }], ["b", "note", { text: "n" }], ["c", "fetch", { url: "x" }]),
    );

    expect(replies.map((r) => r.tool_call_id)).toEqual(["a", "b", "c"]);
    expect(order.filter((o) => o === "start x").length).toBe(2);
    expect(order.indexOf("note n")).toBeGreaterThan(order.indexOf("end x"));
  });
});
