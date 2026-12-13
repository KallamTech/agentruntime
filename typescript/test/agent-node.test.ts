import { AIMessage, AIMessageChunk, type BaseMessage, HumanMessage, ToolMessage } from "@langchain/core/messages";
import { ChatGenerationChunk } from "@langchain/core/outputs";
import { describe, expect, it, vi } from "vitest";

import type * as EngineContext from "../src/engine-context.js";
import { sleep } from "../src/engine-context.js";
import { type CallTags, type EngineHost, EngineLimits } from "../src/host.js";
import { isSystem } from "../src/messages.js";
import { agentNode, wrapUpReason } from "../src/nodes/agent.js";
import type * as NumberVerify from "../src/number-verify.js";
import { verifyResponse } from "../src/number-verify.js";
import { capturedInto, makeHost, RecordingRunStore, ScriptedChatModel, StaticPrompts } from "../src/testing.js";

vi.mock("../src/engine-context.js", async (importOriginal) => {
  const actual = await importOriginal<typeof EngineContext>();
  return { ...actual, sleep: vi.fn(actual.sleep) };
});

vi.mock("../src/number-verify.js", async (importOriginal) => {
  const actual = await importOriginal<typeof NumberVerify>();
  return { ...actual, verifyResponse: vi.fn(actual.verifyResponse) };
});

type Json = Record<string, unknown>;

const PLAN = [{ id: "s1", step_key: "read", label: "Read it", status: "running" }];

function state(messages: BaseMessage[] = [], extra: Json = {}): Json {
  return { messages: messages.length ? messages : [new HumanMessage("go")], ...extra };
}

async function run(host: EngineHost, s: Json, configurable: Json = {}): Promise<[Json, Json[]]> {
  const events: Json[] = [];
  const result = await capturedInto(events, () => agentNode(s, { configurable }, { host }));
  return [result, events];
}

function runStore(plan: Json[] = []): RecordingRunStore {
  const runs = new RecordingRunStore();
  runs.plan = plan;
  return runs;
}

class FailingRunStore extends RecordingRunStore {
  override loadPlan(): Promise<Json[] | null> {
    return Promise.reject(new Error("db down"));
  }

  override appendStepReasoning(): Promise<void> {
    return Promise.reject(new Error("db down"));
  }

  override appendMessageReasoning(): Promise<void> {
    return Promise.reject(new Error("db down"));
  }
}

function call(name: string, id: string): { name: string; args: Json; id: string; type: "tool_call" } {
  return { name, args: {}, id, type: "tool_call" };
}

describe("plan refresh", () => {
  it("first pass loads the plan", async () => {
    const model = new ScriptedChatModel({ responses: [new AIMessage("ok")] });
    const [result] = await run(makeHost(model, null, { runs: runStore(PLAN) }), state(), { run_id: "r1" });

    expect(result.plan).toEqual(PLAN);
  });

  it("without a run the plan is empty", async () => {
    const model = new ScriptedChatModel({ responses: [new AIMessage("ok")] });
    const [result] = await run(makeHost(model, null, { runs: runStore(PLAN) }), state());

    expect(result.plan).toEqual([]);
  });

  it("a failed read keeps the previous plan", async () => {
    const model = new ScriptedChatModel({ responses: [new AIMessage("ok")] });
    const [result] = await run(makeHost(model, null, { runs: new FailingRunStore() }), state([], { plan: PLAN }), {
      run_id: "r1",
    });

    expect("plan" in result).toBe(false);
  });

  it("a plan-less later pass skips the read", async () => {
    let reads = 0;
    class Counting extends RecordingRunStore {
      override loadPlan(): Promise<Json[] | null> {
        reads += 1;
        return Promise.resolve([]);
      }
    }
    const history = [
      new HumanMessage("go"),
      new AIMessage({ content: "", tool_calls: [call("calc", "c1")] }),
      new ToolMessage({ content: "2", tool_call_id: "c1", name: "calc" }),
    ];
    const model = new ScriptedChatModel({ responses: [new AIMessage("ok")] });
    const [result] = await run(makeHost(model, null, { runs: new Counting() }), state(history), { run_id: "r1" });

    expect(reads).toBe(0);
    expect(result.plan).toEqual([]);
  });

  it("after a plan tool the plan is read again", async () => {
    const history = [
      new HumanMessage("go"),
      new AIMessage({ content: "", tool_calls: [call("add_step", "p1")] }),
      new ToolMessage({ content: "added", tool_call_id: "p1", name: "add_step" }),
    ];
    const model = new ScriptedChatModel({ responses: [new AIMessage("ok")] });
    const [result] = await run(makeHost(model, null, { runs: runStore(PLAN) }), state(history), { run_id: "r1" });

    expect(result.plan).toEqual(PLAN);
  });

  it("fast mode never has a plan block", async () => {
    const model = new ScriptedChatModel({ responses: [new AIMessage("ok")] });
    const [result] = await run(makeHost(model, null, { runs: runStore(PLAN) }), state([], { effort: "fast" }), {
      run_id: "r1",
    });

    expect(result.plan).toEqual([]);
    expect(model.calls[0]!.some((m) => String(m.content).includes("Plan:"))).toBe(false);
  });
});

describe("prompt stash", () => {
  it("stashed prompt and memory are reused", async () => {
    const model = new ScriptedChatModel({ responses: [new AIMessage("ok")] });
    const host = makeHost(model, null, { prompts: new StaticPrompts({ system: "NEW", memory: "NEW MEMORY" }) });
    const [result] = await run(host, state([], { system_prompt_stable: "OLD", memory_context_stable: "OLD MEMORY" }));

    const first = model.calls[0]![0]!;
    expect(isSystem(first)).toBe(true);
    expect(first.content).toBe("OLD");
    expect(String(model.calls[0]!.at(-1)!.content)).toContain("OLD MEMORY");
    expect("system_prompt_stable" in result).toBe(false);
    expect("memory_context_stable" in result).toBe(false);
  });

  it("memory is fetched once and stashed even when empty", async () => {
    const model = new ScriptedChatModel({ responses: [new AIMessage("ok")] });
    const [result] = await run(makeHost(model), state());

    expect(result.memory_context_stable).toBe("");
    expect(model.calls[0]).toHaveLength(2);
  });

  it("loop warning and attachment manifest join the trailing note", async () => {
    class Prompts extends StaticPrompts {
      override attachmentManifest(): string {
        return "ATTACHMENTS";
      }

      override loopWarning(): string {
        return "STOP LOOPING";
      }
    }
    const model = new ScriptedChatModel({ responses: [new AIMessage("ok")] });
    await run(makeHost(model, null, { prompts: new Prompts() }), state());

    const note = String(model.calls[0]!.at(-1)!.content);
    expect(note.indexOf("ATTACHMENTS")).toBeGreaterThanOrEqual(0);
    expect(note.indexOf("ATTACHMENTS")).toBeLessThan(note.indexOf("STOP LOOPING"));
  });
});

function narrating(tool = "lookup"): AIMessage {
  return new AIMessage({ content: "Let me check the lease first.", tool_calls: [call(tool, "t1")] });
}

const REASONING = { type: "reasoning", content: "Let me check the lease first.", messageId: "m1", stepId: "s1" };

describe("reasoning", () => {
  it("narration goes to the running step and the message", async () => {
    const runs = runStore(PLAN);
    const model = new ScriptedChatModel({ responses: [narrating()] });
    const [, events] = await run(makeHost(model, null, { runs }), state(), {
      run_id: "r1",
      assistant_message_id: "m1",
    });

    expect(Object.fromEntries(runs.stepReasoning)).toEqual({ s1: ["Let me check the lease first."] });
    expect(Object.fromEntries(runs.messageReasoning)).toEqual({ m1: ["Let me check the lease first."] });
    expect(events.at(-1)).toEqual(REASONING);
  });

  it("pending row is used when nothing runs", async () => {
    const runs = runStore([{ ...PLAN[0], status: "pending" }]);
    const model = new ScriptedChatModel({ responses: [narrating()] });
    await run(makeHost(model, null, { runs }), state(), { run_id: "r1", assistant_message_id: "m1" });

    expect(Object.fromEntries(runs.stepReasoning)).toEqual({ s1: ["Let me check the lease first."] });
  });

  it("the event is shown even when saving it fails", async () => {
    const model = new ScriptedChatModel({ responses: [narrating()] });
    const host = makeHost(model, null, { runs: new FailingRunStore() });
    const [, events] = await run(host, state([], { plan: PLAN }), { run_id: "r1", assistant_message_id: "m1" });

    expect(events.at(-1)).toEqual(REASONING);
  });

  it.each([
    ["a final answer", new AIMessage("Final answer."), { assistant_message_id: "m1" }],
    ["no narration", new AIMessage({ content: "", tool_calls: [call("x", "t")] }), { assistant_message_id: "m1" }],
    [
      "a reasoning owner",
      new AIMessage({ content: "Planning.", tool_calls: [call("propose_plan", "t")] }),
      { assistant_message_id: "m1" },
    ],
    ["no message id", new AIMessage({ content: "Narration.", tool_calls: [call("x", "t")] }), {}],
  ])("no reasoning event: %s", async (_name, response, configurable) => {
    const runs = new RecordingRunStore();
    const model = new ScriptedChatModel({ responses: [response] });
    const [, events] = await run(makeHost(model, null, { runs }), state(), configurable);

    expect(events.filter((e) => e.type === "reasoning")).toEqual([]);
    expect(runs.messageReasoning.size).toBe(0);
  });

  it("content blocks are joined", async () => {
    const runs = new RecordingRunStore();
    const response = new AIMessage({
      content: [
        { type: "text", text: "Part one. " },
        { type: "text", text: "Part two." },
      ],
      tool_calls: [call("x", "t")],
    });
    const model = new ScriptedChatModel({ responses: [response] });
    await run(makeHost(model, null, { runs }), state(), { assistant_message_id: "m1" });

    expect(Object.fromEntries(runs.messageReasoning)).toEqual({ m1: ["Part one. Part two."] });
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
class BadRequestError extends APIError {}

function flaky(model: ScriptedChatModel, error: Error): { attempts: number } {
  const real = model._generate.bind(model);
  const counter = { attempts: 0 };
  model._generate = (...args) => {
    counter.attempts += 1;
    if (counter.attempts === 1) throw error;
    return real(...args);
  };
  return counter;
}

describe("model call", () => {
  it("http errors are not retried", async () => {
    const model = new ScriptedChatModel({ responses: [new AIMessage("ok")] });
    const counter = flaky(model, new BadRequestError("bad", 400));

    await expect(run(makeHost(model), state())).rejects.toBeInstanceOf(BadRequestError);
    expect(counter.attempts).toBe(1);
  });

  it("the last try's transport failure is raised", async () => {
    const model = new ScriptedChatModel({ responses: [] });
    let attempts = 0;
    model._generate = () => {
      attempts += 1;
      return Promise.reject(new APIConnectionError("Connection error."));
    };
    const real = vi.mocked(sleep).getMockImplementation();
    vi.mocked(sleep).mockResolvedValue(undefined);
    try {
      await expect(run(makeHost(model), state())).rejects.toBeInstanceOf(APIConnectionError);
    } finally {
      if (real) vi.mocked(sleep).mockImplementation(real);
    }
    expect(attempts).toBe(10);
  });

  it("a call is tried again only before any of its reply streamed", async () => {
    const tried = async (opening: AIMessageChunk) => {
      const model = new ScriptedChatModel({ responses: [] });
      let attempts = 0;
      model._generate = async (_messages, _options, runManager) => {
        attempts += 1;
        await runManager?.handleLLMNewToken("", undefined, undefined, undefined, undefined, {
          chunk: new ChatGenerationChunk({ text: "", message: opening }),
        });
        throw new APIConnectionError("Connection error.");
      };
      const real = vi.mocked(sleep).getMockImplementation();
      vi.mocked(sleep).mockResolvedValue(undefined);
      try {
        await expect(run(makeHost(model), state())).rejects.toBeInstanceOf(APIConnectionError);
      } finally {
        if (real) vi.mocked(sleep).mockImplementation(real);
      }
      return attempts;
    };
    const part = [{ name: "read", args: "", id: "c1", index: 0, type: "tool_call_chunk" as const }];
    expect(await tried(new AIMessageChunk({ content: "", tool_call_chunks: part }))).toBe(1);
    expect(await tried(new AIMessageChunk({ content: "" }))).toBe(10);
  });

  it("tool calls without ids get one", async () => {
    const response = new AIMessage({ content: "", tool_calls: [call("x", "a")] });
    response.tool_calls![0]!.id = undefined;
    const model = new ScriptedChatModel({ responses: [response] });
    const [result] = await run(makeHost(model), state());

    const message = (result.messages as AIMessage[])[0]!;
    expect(message.tool_calls![0]!.id!.startsWith("synth_")).toBe(true);
  });

  it("unbacked numbers in the answer are reported", async () => {
    const history = [
      new HumanMessage("What did it cost?"),
      new AIMessage({ content: "", tool_calls: [call("lookup", "l1")] }),
      new ToolMessage({ content: "The invoice total was 1,250.00 EUR.", tool_call_id: "l1", name: "lookup" }),
    ];
    const model = new ScriptedChatModel({
      responses: [new AIMessage("It cost 1,250.00 EUR plus 9,999.00 EUR in fees.")],
    });
    const [, events] = await run(makeHost(model), state(history));

    const report = events.find((e) => e.type === "number_verify")!;
    expect(report.unverified).toContain("9,999.00");
    expect(report.unverified).not.toContain("1,250.00");
  });

  it("a failing number check does not fail the turn", async () => {
    const model = new ScriptedChatModel({ responses: [new AIMessage("ok")] });
    vi.mocked(verifyResponse).mockImplementationOnce(() => {
      throw new Error("bug");
    });
    const [result] = await run(makeHost(model), state());

    expect((result.messages as BaseMessage[])[0]!.content).toBe("ok");
  });
});

describe("wrap-up reason", () => {
  it("reasons", () => {
    const limits = new EngineLimits();
    expect(wrapUpReason({ remaining_steps: 8 }, {}, 0, limits)).toBe("8 graph steps left");
    expect(wrapUpReason({ remaining_steps: 50 }, {}, 0, limits)).toBeNull();
    const started = Date.now() / 1000 - 26 * 60;
    expect(wrapUpReason({}, { run_started_at: started }, 0, limits)!.endsWith("s elapsed")).toBe(true);
    expect(wrapUpReason({}, { run_started_at: Date.now() / 1000 }, 0, limits)).toBeNull();
    expect(wrapUpReason({}, {}, 300, limits)).toBe("300 tool calls");
  });
});

describe("helpers", () => {
  it("call index and new tool results reach the call tags", async () => {
    const tagged: Json[] = [];
    const callTags: CallTags = (_configurable, fields, fn) => {
      if ("call" in fields) tagged.push(fields);
      return fn();
    };
    const history = [
      new HumanMessage("go"),
      new AIMessage({ content: "", tool_calls: [call("a", "1")] }),
      new ToolMessage({ content: "x".repeat(40), tool_call_id: "1", name: "a" }),
      new AIMessage({ content: "", tool_calls: [call("b", "2")] }),
      new ToolMessage({ content: "y", tool_call_id: "2", name: "b" }),
    ];
    const model = new ScriptedChatModel({ responses: [new AIMessage("ok"), new AIMessage("ok")] });
    const host = makeHost(model, null, { callTags });
    await run(host, state(history));
    await run(host, state(history.slice(0, 1)));

    expect(tagged[0]!.call).toBe(3);
    expect(String(tagged[0]!.new_tool_results).startsWith("b:")).toBe(true);
    expect(tagged[1]!.new_tool_results).toBe("");
  });
});
