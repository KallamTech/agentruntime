import { AIMessage, HumanMessage } from "@langchain/core/messages";
import { tool } from "@langchain/core/tools";
import { describe, expect, it } from "vitest";
import { z } from "zod";

import { createAgentRuntime, interrupt, MemoryThreadStore, Resume, STOPPED, ToolPolicy } from "../src/index.js";
import { makeHost, ScriptedChatModel, toolCall } from "../src/testing.js";

const lookup = tool(({ term }: { term: string }) => `${term}: found`, {
  name: "lookup",
  description: "Look a term up.",
  schema: z.object({ term: z.string() }),
});

describe("the TypeScript reference's examples", () => {
  it("quick start: a host with a model and one tool", async () => {
    const model = new ScriptedChatModel({
      responses: [toolCall("lookup", "c1", { term: "lease" }), new AIMessage("The lease: found.")],
    });
    const runtime = createAgentRuntime(new MemoryThreadStore(), { host: makeHost(model, [lookup]) });
    const config = { configurable: { thread_id: "demo" } };
    const values = await runtime.invoke({ messages: [new HumanMessage("Look up 'lease'.")] }, config);
    expect(values.messages.at(-1)?.content).toBe("The lease: found.");
    expect(values.messages[2]?.content).toBe("lease: found");
  });

  it("streaming yields tokens and events", async () => {
    const model = new ScriptedChatModel({ responses: [new AIMessage("Hello.")] });
    const runtime = createAgentRuntime(new MemoryThreadStore(), { host: makeHost(model, []) });
    const items: [string, unknown][] = [];
    for await (const item of runtime.stream(
      { messages: [new HumanMessage("Hi")] },
      { configurable: { thread_id: "s" } },
    )) {
      items.push(item);
    }
    expect(items).toContainEqual(["token", "Hello."]);
    expect(items).toContainEqual(["custom", { type: "model_start", phase: "question" }]);
  });

  it("pausing and resuming", async () => {
    const confirm = tool(
      ({ action }: { action: string }) => {
        const answer = interrupt({ type: "input_request", prompt: `Go ahead with ${action}?` });
        return answer === "yes" ? `${action}: done` : `${action}: cancelled`;
      },
      { name: "confirm", description: "Ask before acting.", schema: z.object({ action: z.string() }) },
    );
    const model = new ScriptedChatModel({
      responses: [toolCall("confirm", "c1", { action: "delete" }), new AIMessage("Deleted.")],
    });
    const host = makeHost(model, [confirm], {
      policy: new ToolPolicy({ pausing: ["confirm"], untracked: ["confirm"] }),
    });
    const runtime = createAgentRuntime(new MemoryThreadStore(), { host });
    const config = { configurable: { thread_id: "p" } };
    await runtime.invoke({ messages: [new HumanMessage("Delete the draft.")] }, config);
    expect((await runtime.getState(config)).pending?.value).toEqual({
      type: "input_request",
      prompt: "Go ahead with delete?",
    });
    const values = await runtime.invoke(new Resume("yes"), config);
    expect(values.messages.map((m) => m.content)).toEqual(["Delete the draft.", "", "delete: done", "Deleted."]);
  });

  it("closing the stream early cancels the run, which ends stopped", async () => {
    const slow = tool(() => new Promise<string>((resolve) => setTimeout(() => resolve("late"), 200)), {
      name: "slow",
      description: "Takes a while.",
      schema: z.object({}),
    });
    const model = new ScriptedChatModel({ responses: [toolCall("slow", "c1"), new AIMessage("never")] });
    const runtime = createAgentRuntime(new MemoryThreadStore(), { host: makeHost(model, [slow]) });
    const config = { configurable: { thread_id: "c", run_id: "r1" } };
    for await (const [kind, payload] of runtime.stream({ messages: [new HumanMessage("Go")] }, config)) {
      if (kind === "custom" && (payload as { type: string }).type === "tool_status") break;
    }
    expect((await runtime.runOf(config))?.state).toBe(STOPPED);
    expect(model.calls).toHaveLength(1);
  });

  it("an aborted signal cancels the run, which ends stopped", async () => {
    const slow = tool(() => new Promise<string>((resolve) => setTimeout(() => resolve("late"), 200)), {
      name: "slow",
      description: "Takes a while.",
      schema: z.object({}),
    });
    const model = new ScriptedChatModel({ responses: [toolCall("slow", "c1"), new AIMessage("never")] });
    const runtime = createAgentRuntime(new MemoryThreadStore(), { host: makeHost(model, [slow]) });
    const config = { configurable: { thread_id: "a", run_id: "r1" } };
    const controller = new AbortController();
    setTimeout(() => controller.abort(), 50);
    await expect(
      runtime.invoke({ messages: [new HumanMessage("Go")] }, config, { signal: controller.signal }),
    ).rejects.toThrow();
    expect((await runtime.runOf(config))?.state).toBe(STOPPED);
    await new Promise((resolve) => setTimeout(resolve, 250));
    expect(model.calls).toHaveLength(1);
    const state = await runtime.getState(config);
    expect(state.values.messages).toHaveLength(2);
  });
});
