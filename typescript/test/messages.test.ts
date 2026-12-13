import { AIMessage, type BaseMessage, HumanMessage, SystemMessage, ToolMessage } from "@langchain/core/messages";
import { describe, expect, it } from "vitest";

import { createAgentRuntime } from "../src/graph.js";
import { fromJson, type MessageJson, toJson, UnknownMessage } from "../src/messages.js";
import { makeHost, ScriptedChatModel } from "../src/testing.js";
import { MemoryThreadStore, UnknownFormat } from "../src/threads.js";

function roundTrip(message: BaseMessage): [MessageJson, BaseMessage] {
  const data = JSON.parse(JSON.stringify(toJson(message))) as MessageJson;
  return [data, fromJson(data)];
}

function same(a: BaseMessage, b: BaseMessage): void {
  expect(a.getType()).toBe(b.getType());
  expect(a.content).toEqual(b.content);
  expect(a.id).toEqual(b.id);
  expect(a.name).toEqual(b.name);
  expect(a.additional_kwargs).toEqual(b.additional_kwargs);
  if (a instanceof ToolMessage && b instanceof ToolMessage) {
    expect(a.tool_call_id).toBe(b.tool_call_id);
    expect(a.status).toEqual(b.status);
  }
}

describe("thread document message JSON", () => {
  it("a user message keeps its id, parts and host keys", () => {
    const message = new HumanMessage({
      id: "u1",
      content: [
        { type: "text", text: "Look" },
        { type: "image_url", image_url: { url: "data:image/png;base64,AA==" } },
      ],
      additional_kwargs: { message_id: "m-9" },
    });
    const [data, back] = roundTrip(message);
    expect(data).toEqual({ role: "user", id: "u1", content: message.content, meta: { message_id: "m-9" } });
    same(back, message);
  });

  it("an assistant message keeps calls, usage and model", () => {
    const usage = {
      input_tokens: 10,
      output_tokens: 2,
      total_tokens: 12,
      input_token_details: { cache_read: 8 },
    };
    const message = new AIMessage({
      id: "a1",
      content: [{ type: "thinking", thinking: "hm", signature: "s" }, "Here."] as never,
      tool_calls: [{ id: "c1", name: "search", args: { q: "lease" }, type: "tool_call" }],
      invalid_tool_calls: [{ id: "c2", name: "read", args: "{bad", error: "not JSON", type: "invalid_tool_call" }],
      usage_metadata: usage,
      response_metadata: { model_name: "model-a", finish_reason: "tool_calls", id: "x" },
      additional_kwargs: { tool_calls: [{ raw: true }] as never, refusal: null },
    });
    const [data, back] = roundTrip(message);
    expect(data).toEqual({
      role: "assistant",
      id: "a1",
      content: message.content,
      tool_calls: [{ id: "c1", name: "search", args: { q: "lease" } }],
      invalid_tool_calls: [{ id: "c2", name: "read", args: "{bad", error: "not JSON" }],
      usage,
      model: "model-a",
      finish_reason: "tool_calls",
    });
    const ai = back as AIMessage;
    expect(ai.tool_calls).toEqual(message.tool_calls);
    expect(ai.invalid_tool_calls).toEqual(message.invalid_tool_calls);
    expect(ai.usage_metadata).toEqual(message.usage_metadata);
    expect(ai.response_metadata).toEqual({ model_name: "model-a", finish_reason: "tool_calls" });
    expect(ai.additional_kwargs).toEqual({});
  });

  it("a tool result keeps its call and error status", () => {
    const ok = new ToolMessage({ id: "t1", content: "Found.", tool_call_id: "c1", name: "search" });
    const failed = new ToolMessage({ content: "Error", tool_call_id: "c2", name: "read", status: "error" });
    const job = new ToolMessage({
      content: "[Background job c3 (research) finished]",
      tool_call_id: "c3_result",
      name: "research",
      additional_kwargs: { job_id: "c3" },
    });
    expect(roundTrip(ok)[0]).toEqual({
      role: "tool",
      id: "t1",
      content: "Found.",
      name: "search",
      tool_call_id: "c1",
    });
    expect(roundTrip(failed)[0].status).toBe("error");
    expect((roundTrip(failed)[1] as ToolMessage).status).toBe("error");
    expect(roundTrip(job)[1].additional_kwargs).toEqual({ job_id: "c3" });
    same(roundTrip(ok)[1], ok);
  });

  it("a system message round trips", () => {
    same(roundTrip(new SystemMessage({ content: "Rules." }))[1], new SystemMessage({ content: "Rules." }));
  });

  it("unknown roles fail loudly", () => {
    expect(() => fromJson({ type: "human", data: { content: "old" } })).toThrow(UnknownMessage);
  });

  it("malformed messages fail loudly", () => {
    expect(() => fromJson({ role: "tool", content: "x", name: "search" })).toThrow(UnknownMessage);
    expect(() => fromJson({ role: "assistant", content: "", tool_calls: [{ name: "search" }] })).toThrow(
      UnknownMessage,
    );
    expect(() => fromJson({ role: "assistant", content: "", invalid_tool_calls: ["bad"] })).toThrow(UnknownMessage);
    expect(() => fromJson({ role: "user", content: 7 })).toThrow(UnknownMessage);
    expect(() => fromJson(["user", "x"] as unknown as Record<string, unknown>)).toThrow(UnknownMessage);
  });

  it("a thread saved in another format is refused", async () => {
    const store = new MemoryThreadStore();
    await store.save("t", JSON.stringify({ values: { messages: [] }, next: "end" }), 1);
    const runtime = createAgentRuntime(store, { host: makeHost(new ScriptedChatModel({ responses: [] })) });
    await expect(runtime.getState({ configurable: { thread_id: "t" } })).rejects.toThrow(UnknownFormat);
  });
});
