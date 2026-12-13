import type { CallbackManagerForLLMRun } from "@langchain/core/callbacks/manager";
import { AIMessage, AIMessageChunk, type BaseMessage, HumanMessage } from "@langchain/core/messages";
import { ChatGenerationChunk } from "@langchain/core/outputs";
import { tool } from "@langchain/core/tools";
import { FakeListChatModel } from "@langchain/core/utils/testing";
import { describe, expect, it, vi } from "vitest";
import { z } from "zod";

import type * as EngineContext from "../src/engine-context.js";
import { sleep } from "../src/engine-context.js";
import { conforms, EVENT_TYPES, type EventShape } from "../src/events.js";
import { createAgentRuntime } from "../src/graph.js";
import type { EngineTool, Enhancement } from "../src/host.js";
import { agentNode } from "../src/nodes/agent.js";
import { isOpenAITransportError } from "../src/retry.js";
import { pendingInterrupt } from "../src/runner.js";
import { Resume } from "../src/runtime.js";
import {
  makeHost,
  RecordingRunStore,
  ScriptedChatModel,
  StaticModels,
  StaticPrompts,
  toolCall,
} from "../src/testing.js";
import { THINKING_KEY, thinkingOf, withoutThinking } from "../src/thinking.js";
import { MemoryThreadStore, type RunInfo } from "../src/threads.js";
import { createAskUserTool } from "../src/tools/ask-user.js";

vi.mock("../src/engine-context.js", async (importOriginal) => {
  const actual = await importOriginal<typeof EngineContext>();
  return { ...actual, sleep: vi.fn(actual.sleep) };
});

type Json = Record<string, unknown>;

function makeTool(name: string, schema: z.ZodObject<z.ZodRawShape>, fn: (input: Json) => unknown): EngineTool {
  return tool(async (input: Json) => fn(input) as string, { name, description: name, schema }) as unknown as EngineTool;
}

describe("events", () => {
  const lookup = makeTool(
    "lookup",
    z.object({ query: z.string() }),
    ({ query }) => `[Document 3, Page 1] ${String(query)} 1,234.56`,
  );
  const broken = makeTool("broken", z.object({}), () => {
    throw new Error("x");
  });

  class Enhancer {
    propose(): Promise<Enhancement> {
      return Promise.resolve({
        needsEnhancement: true,
        enhancedPrompt: "Look up the 2023 lease.",
        rationale: "named it",
      });
    }
  }

  const INPUT_REQUEST: EventShape = {
    required: ["type", "prompt"],
    optional: ["title", "tool_call_id", "inputRequest"],
  };
  const INPUT_REQUEST_SPEC: EventShape = {
    required: ["type", "field"],
    optional: ["prompt", "confirmLabel", "modifyLabel", "modifyPlaceholder", "defaultText"],
  };

  function check(events: Json[]): string[] {
    const problems: string[] = [];
    for (const event of events) {
      const shape = EVENT_TYPES[event.type as string];
      if (shape === undefined) problems.push(`undeclared event ${JSON.stringify(event.type)}`);
      else problems.push(...conforms(event, shape).map((p) => `${String(event.type)}: ${p}`));
    }
    return problems;
  }

  it("every emitted event is declared", async () => {
    const threads = new MemoryThreadStore();
    const narrated = new AIMessage({
      content: "Checking the lease.",
      tool_calls: [
        { name: "lookup", args: { query: "lease" }, id: "c1", type: "tool_call" },
        { name: "broken", args: {}, id: "c2", type: "tool_call" },
      ],
    });
    const model = new ScriptedChatModel({ responses: [narrated, new AIMessage("It was 9,999.00 EUR.")] });
    const runs = new RecordingRunStore();
    runs.plan = [{ id: "s1", label: "Read", status: "running" }];
    const host = makeHost(model, [lookup, broken], { prompts: new StaticPrompts(), runs });
    const runtime = createAgentRuntime(threads, { host });
    const config = { configurable: { thread_id: "t", assistant_message_id: "m1" } };
    const original = threads.claim.bind(threads);
    threads.claim = async (threadId: string, run: RunInfo, options?: { replacing?: RunInfo | null }) => {
      const claimed = await original(threadId, run, options);
      await threads.enqueue(threadId, { id: "i1", message: "also 2022", chat_message_id: "m2" });
      return claimed;
    };
    const events: Json[] = [];
    for await (const [kind, payload] of runtime.stream({ messages: [new HumanMessage("go")] }, config)) {
      if (kind === "custom") events.push(payload as Json);
    }

    const seen = new Set(events.map((e) => e.type));
    for (const type of [
      "tool_status",
      "step_start",
      "step_end",
      "reasoning",
      "number_verify",
      "user_message_delivered",
    ]) {
      expect(seen).toContain(type);
    }
    expect(check(events)).toEqual([]);
  });

  it("interrupt payloads are input requests", async () => {
    const model = new ScriptedChatModel({
      responses: [toolCall("ask_user", "q1", { question: "Which one?" }), new AIMessage("ok")],
    });
    const host = makeHost(model, [createAskUserTool()], { enhancer: new Enhancer() });
    const runtime = createAgentRuntime(new MemoryThreadStore(), { host });
    const config = { configurable: { thread_id: "t", features: { prompt_enhancer: true } } };

    await runtime.invoke({ messages: [new HumanMessage("check it")] }, config);
    const enhancerPause = (await pendingInterrupt(runtime, config))!;
    await runtime.invoke(new Resume({ accepted: true }), config);
    const askPause = (await pendingInterrupt(runtime, config))!;

    for (const payload of [enhancerPause, askPause]) {
      expect(conforms(payload, INPUT_REQUEST)).toEqual([]);
      expect(conforms(payload.inputRequest as Json, INPUT_REQUEST_SPEC)).toEqual([]);
    }
    expect(askPause.tool_call_id).toBe("q1");
  });

  it("conforms reports missing and unknown keys", () => {
    expect(conforms({ type: "tool_status", extra: 1 }, EVENT_TYPES.tool_status!)).toEqual([
      "missing text",
      "unknown extra",
    ]);
  });
});

/** Streams the scripted reply: its thinking, then its text, one piece per chunk. */
class StreamingModel extends ScriptedChatModel {
  override async *_streamResponseChunks(
    messages: BaseMessage[],
    _options: this["ParsedCallOptions"],
    runManager?: CallbackManagerForLLMRun,
  ): AsyncGenerator<ChatGenerationChunk> {
    this.calls.push([...messages]);
    const reply = this.responses.shift() as AIMessage;
    const thinking = String((reply.additional_kwargs as Json)[THINKING_KEY] ?? "");
    const pieces = [
      ...[...thinking].map((t) => new AIMessageChunk({ content: "", additional_kwargs: { [THINKING_KEY]: t } })),
      ...[...String(reply.content)].map((c) => new AIMessageChunk({ content: c })),
    ];
    for (const piece of pieces) {
      const chunk = new ChatGenerationChunk({ message: piece, text: String(piece.content) });
      await runManager?.handleLLMNewToken(String(piece.content), undefined, undefined, undefined, undefined, {
        chunk,
      });
      yield chunk;
    }
  }
}

const CONFIG = { configurable: { thread_id: "t" } };

async function thinkingTurn(model: ScriptedChatModel): Promise<[Json[], BaseMessage]> {
  const events: Json[] = [];
  const runtime = createAgentRuntime(new MemoryThreadStore(), { host: makeHost(model) });
  for await (const [kind, payload] of runtime.stream({ messages: [new HumanMessage("Q")] }, CONFIG)) {
    if (kind === "custom" && (payload as Json).type === "thinking") events.push(payload as Json);
  }
  const state = await runtime.getState(CONFIG);
  return [events, (state.values.messages as BaseMessage[]).at(-1)!];
}

describe("thinking", () => {
  it("streamed thinking becomes events and leaves the saved answer", async () => {
    const model = new StreamingModel({
      responses: [new AIMessage({ content: "ok", additional_kwargs: { [THINKING_KEY]: "abc" } })],
    });

    const [events, answer] = await thinkingTurn(model);

    expect(events.map((e) => e.delta)).toEqual(["a", "b", "c"]);
    expect(events.every((e) => conforms(e, EVENT_TYPES.thinking!).length === 0)).toBe(true);
    expect(answer.content).toBe("ok");
    expect(THINKING_KEY in answer.additional_kwargs).toBe(false);
  });

  it("a model that does not stream sends its thinking at once", async () => {
    const model = new ScriptedChatModel({
      responses: [new AIMessage({ content: "ok", additional_kwargs: { [THINKING_KEY]: "hm" } })],
    });

    const [events, answer] = await thinkingTurn(model);

    expect(events.map((e) => e.delta)).toEqual(["hm"]);
    expect(THINKING_KEY in answer.additional_kwargs).toBe(false);
  });

  it("thinking blocks from each provider shape", () => {
    const message = new AIMessage({
      content: [
        { type: "thinking", thinking: "A." },
        { type: "reasoning", summary: [{ type: "summary_text", text: "B." }] },
        { type: "reasoning_content", reasoning_content: { text: "C." } },
        { type: "text", text: "answer" },
      ] as never,
    });

    expect(thinkingOf(message)).toBe("A.B.C.");
    expect(withoutThinking(message)).toBe(message);
  });

  it("the thinking is kept on the assistant message for a reload", async () => {
    const runs = new RecordingRunStore();
    const model = new StreamingModel({
      responses: [new AIMessage({ content: "ok", additional_kwargs: { [THINKING_KEY]: "abc" } })],
    });
    const runtime = createAgentRuntime(new MemoryThreadStore(), { host: makeHost(model, null, { runs }) });

    await runtime.invoke(
      { messages: [new HumanMessage("Q")] },
      { configurable: { thread_id: "t", assistant_message_id: "m1" } },
    );

    expect(Object.fromEntries(runs.messageReasoning)).toEqual({ m1: ["abc"] });
  });
});

class APIError extends Error {
  constructor(
    message: string,
    readonly status?: number,
  ) {
    super(message);
  }
}
class APIConnectionError extends APIError {}
class APITimeoutError extends APIConnectionError {}
class APIStatusError extends APIError {}
class BadRequestError extends APIStatusError {}
class RateLimitError extends APIStatusError {}

describe("transport retry", () => {
  it("connection and timeout errors are retried", () => {
    expect(isOpenAITransportError(new APIConnectionError("Connection error."))).toBe(true);
    expect(isOpenAITransportError(new APITimeoutError("Request timed out."))).toBe(true);
  });

  it("an error reported inside an open stream is retried", () => {
    const error = new APIError("litellm.APIConnectionError: Timeout on reading data from socket");
    expect(isOpenAITransportError(error)).toBe(true);
  });

  it("a refused request is not retried, a busy or failing service is", () => {
    expect(isOpenAITransportError(new BadRequestError("bad request", 400))).toBe(false);
    expect(isOpenAITransportError(new APIStatusError("bad key", 401))).toBe(false);
    expect(isOpenAITransportError(new RateLimitError("slow down", 429))).toBe(true);
    const outOfCredit = Object.assign(new RateLimitError("You exceeded your current quota.", 429), {
      code: "insufficient_quota",
    });
    expect(isOpenAITransportError(outOfCredit)).toBe(false);
    const typedOnly = Object.assign(new RateLimitError("Out of credit.", 429), {
      code: 429,
      type: "insufficient_quota",
    });
    expect(isOpenAITransportError(typedOnly)).toBe(false);
    expect(isOpenAITransportError(new APIStatusError("unavailable", 503))).toBe(true);
  });

  it("streamed tokens reach the stream", async () => {
    const model = new FakeListChatModel({ responses: ["hello there"] });
    const runtime = createAgentRuntime(new MemoryThreadStore(), { host: makeHost(model) });
    const tokens: string[] = [];
    for await (const [kind, payload] of runtime.stream({ messages: [new HumanMessage("hi")] }, CONFIG)) {
      if (kind === "token") tokens.push(payload as string);
    }

    expect(tokens.length).toBeGreaterThan(1);
    expect(tokens.join("")).toBe("hello there");
  });

  it("non-OpenAI errors are not transport errors", () => {
    expect(isOpenAITransportError(new TypeError("bad"))).toBe(false);
  });

  it("the host decides what is retried", async () => {
    class RetriesTypeErrors extends StaticModels {
      override isRetryable(error: unknown): boolean {
        return error instanceof TypeError;
      }
    }
    const model = new ScriptedChatModel({ responses: [new AIMessage("ok")] });
    const real = model._generate.bind(model);
    let attempts = 0;
    model._generate = (...args) => {
      attempts += 1;
      if (attempts === 1) throw new TypeError("provider hiccup");
      return real(...args);
    };
    const host = makeHost(model).with({ models: new RetriesTypeErrors(model) });
    vi.mocked(sleep).mockResolvedValueOnce(undefined);
    const result = await agentNode({ messages: [new HumanMessage("hi")] }, {}, { host });

    expect(attempts).toBe(2);
    expect((result.messages as BaseMessage[])[0]!.content).toBe("ok");
  });

  it("a failing call is tried ten times with growing waits, each announced", async () => {
    class RetriesTypeErrors extends StaticModels {
      override isRetryable(error: unknown): boolean {
        return error instanceof TypeError;
      }
    }
    const model = new ScriptedChatModel({ responses: [] });
    let attempts = 0;
    model._generate = () => {
      attempts += 1;
      throw new TypeError("Can't reach the API server (ENOTFOUND)");
    };
    const host = makeHost(model).with({ models: new RetriesTypeErrors(model) });
    const waits: number[] = [];
    const real = vi.mocked(sleep).getMockImplementation();
    vi.mocked(sleep).mockImplementation((ms: number) => {
      waits.push(ms / 1000);
      return Promise.resolve();
    });
    const events: Json[] = [];
    const runtime = createAgentRuntime(new MemoryThreadStore(), { host });
    try {
      for await (const [kind, payload] of runtime.stream({ messages: [new HumanMessage("hi")] }, CONFIG)) {
        if (kind === "custom") events.push(payload as Json);
      }
    } catch {
      // The tenth failure fails the run.
    } finally {
      if (real) vi.mocked(sleep).mockImplementation(real);
    }
    expect(attempts).toBe(10);
    const retries = events.filter((e) => e.type === "model_retry");
    expect(retries.map((e) => e.seconds)).toEqual([2, 4, 8, 16, 32, 60, 60, 60, 60]);
    expect(waits.reduce((sum, w) => sum + w, 0)).toBe(302);
    expect(Math.max(...waits)).toBeLessThanOrEqual(1);
    expect(retries.slice(0, 2).map((e) => [e.attempt, e.attempts, e.seconds])).toEqual([
      [1, 10, 2],
      [2, 10, 4],
    ]);
    expect(retries[0]!.error).toBe("Can't reach the API server (ENOTFOUND)");
  });
});
