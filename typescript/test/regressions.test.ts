import type { CallbackManagerForLLMRun } from "@langchain/core/callbacks/manager";
import { AIMessage, type BaseMessage, HumanMessage, ToolMessage } from "@langchain/core/messages";
import type { ChatResult } from "@langchain/core/outputs";
import { tool } from "@langchain/core/tools";
import { describe, expect, it, vi } from "vitest";
import { z } from "zod";

import { CitationFormat, finalizeInlineCitations, SourceCollector } from "../src/citations.js";
import type * as Compaction from "../src/compaction.js";
import { findCutPoint, turnStart } from "../src/compaction.js";
import { createAgentRuntime } from "../src/graph.js";
import { EngineLimits, type EngineTool, type Exposure, type ToolGuard, ToolPolicy } from "../src/host.js";
import { sanitizeToolPairs } from "../src/message-sanitize.js";
import { isTool } from "../src/messages.js";
import { agentNode } from "../src/nodes/agent.js";
import { compactMessages } from "../src/nodes/compact.js";
import { interrupt } from "../src/runtime.js";
import {
  makeHost,
  RecordingRunStore,
  ScriptedChatModel,
  type ScriptedChatModelFields,
  StaticPrompts,
  toolCall,
} from "../src/testing.js";
import { MemoryThreadStore } from "../src/threads.js";
import { createCalcTool } from "../src/tools/calc.js";
import { canonicalize } from "../src/url-canonical.js";

vi.mock("../src/compaction.js", async (importOriginal) => {
  const actual = await importOriginal<typeof Compaction>();
  return { ...actual, findCutPoint: vi.fn(actual.findCutPoint) };
});

type Json = Record<string, unknown>;

function config(configurable: Json = {}) {
  return { configurable: { thread_id: "t", ...configurable } };
}

function turn(text: string) {
  return { messages: [new HumanMessage(text)] };
}

function makeTool(name: string, schema: z.ZodObject<z.ZodRawShape>, fn: (input: Json) => unknown): EngineTool {
  return tool(async (input: Json) => fn(input) as string, { name, description: name, schema }) as unknown as EngineTool;
}

function toolMessages(messages: BaseMessage[]): ToolMessage[] {
  return messages.filter(isTool);
}

/** Sends `entry` to the thread's inbox during its first reply, like a user typing mid-answer. */
class QueueOnAnswer extends ScriptedChatModel {
  constructor(
    fields: ScriptedChatModelFields,
    private readonly threads: MemoryThreadStore,
    private readonly entry: Json,
  ) {
    super(fields);
  }

  override async _generate(
    messages: BaseMessage[],
    options: this["ParsedCallOptions"],
    runManager?: CallbackManagerForLLMRun,
  ): Promise<ChatResult> {
    if (!this.calls.length) expect(await this.threads.enqueue("t", this.entry)).toBeTruthy();
    return super._generate(messages, options, runManager);
  }
}

describe("mid-turn queue", () => {
  it("message during the answer is delivered without a run id", async () => {
    const threads = new MemoryThreadStore();
    const model = new QueueOnAnswer({ responses: [new AIMessage("first"), new AIMessage("second")] }, threads, {
      message: "and the 2023 one?",
    });
    const runtime = createAgentRuntime(threads, { host: makeHost(model) });
    const values = await runtime.invoke(turn("hi"), config());

    expect(model.calls).toHaveLength(2);
    expect(model.calls[1]!.at(-1)!.content).toBe("and the 2023 one?");
    expect((values.messages as BaseMessage[]).at(-1)!.content).toBe("second");
  });

  it("a blank queued entry does not make the agent answer itself", async () => {
    const threads = new MemoryThreadStore();
    const model = new QueueOnAnswer({ responses: [new AIMessage("only answer")] }, threads, { message: "  " });
    const runtime = createAgentRuntime(threads, { host: makeHost(model) });
    const values = await runtime.invoke(turn("hi"), config({ run_id: "r1" }));

    expect(model.calls).toHaveLength(1);
    expect((values.messages as BaseMessage[]).at(-1)!.content).toBe("only answer");
  });
});

describe("compaction keeps the question", () => {
  function messages(): BaseMessage[] {
    return [
      new HumanMessage({ content: "old", id: "h0" }),
      new AIMessage({ content: "old answer", id: "a0" }),
      new HumanMessage({ content: "the question", id: "h1" }),
      new AIMessage({ content: "", id: "a1", tool_calls: [{ name: "x", args: {}, id: "c1", type: "tool_call" }] }),
      new ToolMessage({ content: "r1", tool_call_id: "c1", id: "t1" }),
      new AIMessage({ content: "", id: "a2", tool_calls: [{ name: "x", args: {}, id: "c2", type: "tool_call" }] }),
      new ToolMessage({ content: "r2", tool_call_id: "c2", id: "t2" }),
    ];
  }

  it("turn start", () => {
    const all = messages();

    expect(turnStart(all, 5)).toBe(2);
    expect(turnStart(all, 2)).toBeNull();
    expect(turnStart(all, 0)).toBeNull();
    expect(turnStart(all.slice(3), 2)).toBeNull();
  });

  it("a mid-turn cut keeps the question", async () => {
    const absorbed: BaseMessage[] = [];
    const memory = {
      absorb: (_c: Json, _s: unknown, dropped: BaseMessage[]) => {
        absorbed.push(...dropped);
        return Promise.resolve(true);
      },
    };
    const host = makeHost(new ScriptedChatModel({ responses: [] }), null, { memory });
    vi.mocked(findCutPoint).mockReturnValueOnce(5);
    const result = await compactMessages({ messages: messages() }, {}, { host, store: null });

    expect((result.messages as BaseMessage[]).map((m) => m.id)).toEqual(["h0", "a0", "a1", "t1"]);
    expect(absorbed.map((m) => m.id)).toEqual(["h0", "a0", "a1", "t1"]);
  });
});

describe("invalid tool calls", () => {
  function invalid(callId: string | null = "c9"): AIMessage {
    return new AIMessage({
      content: "",
      invalid_tool_calls: [
        { name: "lookup", args: '{"q": ', id: callId ?? undefined, error: "bad json", type: "invalid_tool_call" },
      ],
    });
  }

  it("the model gets an error and the turn continues", async () => {
    const model = new ScriptedChatModel({ responses: [invalid(), new AIMessage("fixed it")] });
    const runtime = createAgentRuntime(new MemoryThreadStore(), { host: makeHost(model) });
    const values = await runtime.invoke(turn("go"), config());

    const reply = toolMessages(model.calls[1]!)[0]!;
    expect(reply.tool_call_id).toBe("c9");
    expect(String(reply.content)).toContain("not valid JSON");
    expect((values.messages as BaseMessage[]).at(-1)!.content).toBe("fixed it");
  });

  it("an id-less invalid call gets an id", async () => {
    const model = new ScriptedChatModel({ responses: [invalid(null), new AIMessage("ok")] });
    const runtime = createAgentRuntime(new MemoryThreadStore(), { host: makeHost(model) });
    await runtime.invoke(turn("go"), config());

    expect(toolMessages(model.calls[1]!)[0]!.tool_call_id.startsWith("synth_")).toBe(true);
  });

  it("pairing layers see invalid calls", () => {
    const history = [new HumanMessage("go"), invalid(), new HumanMessage("next")];

    const sanitized = sanitizeToolPairs(history);
    expect(isTool(sanitized[2])).toBe(true);
    expect((sanitized[2] as ToolMessage).tool_call_id).toBe("c9");
    expect((sanitized[2] as ToolMessage).name).toBe("lookup");
  });
});

describe("tool steps", () => {
  it("a failing tracked tool marks its step failed", async () => {
    const flaky = makeTool("flaky", z.object({}), () => {
      throw new Error("nope");
    });
    const runs = new RecordingRunStore();
    const model = new ScriptedChatModel({ responses: [toolCall("flaky", "f1"), new AIMessage("ok")] });
    const runtime = createAgentRuntime(new MemoryThreadStore(), { host: makeHost(model, [flaky], { runs }) });
    await runtime.invoke(turn("go"), config({ run_id: "r1" }));

    expect(runs.toolSteps.map((s) => s.status)).toEqual(["failed"]);
    expect(String(model.calls[1]!.at(-1)!.content)).toContain("Error executing flaky");
  });

  it("pausing tools never get a step row", async () => {
    const approve = makeTool("approve", z.object({}), () =>
      String(interrupt({ type: "input_request", prompt: "ok?" })),
    );
    const runs = new RecordingRunStore();
    const policy = new ToolPolicy({ pausing: ["approve"], untracked: [] });
    const model = new ScriptedChatModel({ responses: [toolCall("approve", "a1")] });
    const runtime = createAgentRuntime(new MemoryThreadStore(), {
      host: makeHost(model, [approve], { runs, policy }),
    });
    await runtime.invoke(turn("go"), config({ run_id: "r1" }));

    expect(runs.toolSteps).toEqual([]);
  });
});

describe("citation fixes", () => {
  it("markdown links survive", () => {
    const sources = [{ document_id: null, pages: [], url: "https://a.com/x", title: null, snippet: null, position: 0 }];
    const [rewritten] = finalizeInlineCitations("See [the docs](https://a.com/x).", sources);

    expect(rewritten).toBe("See [the docs](https://a.com/x).");
  });

  it("string ids and pages from the model are kept", () => {
    const collector = new SourceCollector(new Set([5]), new CitationFormat("Exhibit"));
    collector.addExplicitSources([{ document_id: "5", page_numbers: ["2", 3, "x", true] }]);

    expect(collector.getDocumentSources()).toEqual([{ document_id: 5, page_numbers: [2, 3] }]);
  });

  it("reasoning owner comes from the policy", async () => {
    const runs = new RecordingRunStore();
    const narrated = new AIMessage({
      content: "Planning.",
      tool_calls: [{ name: "make_plan", args: {}, id: "p", type: "tool_call" }],
    });
    const model = new ScriptedChatModel({ responses: [narrated] });
    const host = makeHost(model, null, { runs, policy: new ToolPolicy({ reasoningOwners: ["make_plan"] }) });
    await agentNode({ messages: [new HumanMessage("go")] }, { configurable: { assistant_message_id: "m" } }, { host });

    expect(runs.messageReasoning.size).toBe(0);
  });
});

describe("calc bounds", () => {
  async function calc(expression: string): Promise<Json> {
    return (await createCalcTool().invoke({ expression })) as Json;
  }

  it.each([
    ["inf", "inf"],
    ["-inf", "-inf"],
    ["inf-inf", "nan"],
    ["sum([1, 2, 3])", "6"],
    ["max((4, 9))", "9"],
  ])("%s gives %s", async (expression, formatted) => {
    expect((await calc(expression)).formatted).toBe(formatted);
  });

  it.each([
    ["[0]*10**9", "not allowed: List"],
    ["(1, 2)", "not allowed: Tuple"],
    ["-[1]", "not allowed: List"],
    ["sum([[1]])", "not allowed: List"],
    ["7**7**8", "result too large"],
    ["True + 1", "arithmetic needs numbers"],
    ["10**4000 * 10**4000", "evaluation failed"],
  ])("%s is refused quickly", async (expression, error) => {
    const start = performance.now();
    const result = await calc(expression);

    expect(String(result.error)).toContain(error);
    expect(performance.now() - start).toBeLessThan(500);
  });
});

describe("canonicalize", () => {
  it.each([
    ["http://a.com:abc/x", "http://a.com:abc/x"],
    ["http://[::1]:8080/x/", "http://[::1]:8080/x"],
    ["https://[2001:db8::1]/", "https://[2001:db8::1]/"],
    ["HTTPS://Ex.com:443/a?utm_x=1&b=2#frag", "https://ex.com/a?b=2"],
    ["http://ex.com:8080", "http://ex.com:8080/"],
  ])("%s", (url, expected) => {
    expect(canonicalize(url)).toBe(expected);
  });
});

describe("more runtime paths", () => {
  it("two gated calls share one confirmation", async () => {
    const confirmations: [string, string, string][] = [];
    class Guard implements ToolGuard {
      exposure(): Exposure {
        return { tainted: true };
      }
      gated(): boolean {
        return true;
      }
      gate(name: string): [string, string, string] {
        return [`${name}?`, `run ${name}`, `${name} declined.`];
      }
      confirm(toolCallId: string, title: string, prompt: string): Promise<[boolean, string]> {
        confirmations.push([toolCallId, title, prompt]);
        return Promise.resolve([false, ""]);
      }
      wrap(_name: string, result: unknown): unknown {
        return result;
      }
      isContentTool(): boolean {
        return false;
      }
    }
    const a = makeTool("a", z.object({}), () => "a");
    const b = makeTool("b", z.object({}), () => "b");
    const both = new AIMessage({
      content: "",
      tool_calls: [
        { name: "a", args: {}, id: "1", type: "tool_call" },
        { name: "b", args: {}, id: "2", type: "tool_call" },
      ],
    });
    const model = new ScriptedChatModel({ responses: [both, new AIMessage("ok")] });
    const runtime = createAgentRuntime(new MemoryThreadStore(), {
      host: makeHost(model, [a, b], { guard: new Guard() }),
    });
    await runtime.invoke(turn("go"), config());

    expect(confirmations).toEqual([["1", "Allow these actions?", "1. run a\n\n2. run b"]]);
    const replies = toolMessages(model.calls[1]!)
      .map((m) => String(m.content))
      .sort();
    expect(replies).toEqual(["a declined.", "b declined."]);
  });

  it("long-running turn wraps up with tools off", async () => {
    const look = makeTool("look", z.object({}), () => "x");
    const model = new ScriptedChatModel({ responses: [new AIMessage("done")] });
    const runtime = createAgentRuntime(new MemoryThreadStore(), { host: makeHost(model, [look]) });
    await runtime.invoke(turn("go"), config({ run_started_at: Date.now() / 1000 - 3600 }));

    expect(model.bindings.at(-1)!.tool_choice).toBe("none");
  });
});

it("a compaction mid-turn shows the new memory to the next call", async () => {
  const read = makeTool("read", z.object({ page: z.number() }), () => "Page text. ".repeat(400));
  const prompts = new StaticPrompts();
  const notes = {
    absorb: (_c: Json, _s: unknown, dropped: BaseMessage[]) => {
      prompts.memory = `Folded ${dropped.length} messages.`;
      return Promise.resolve(true);
    },
  };
  const model = new ScriptedChatModel({
    responses: [...[0, 1, 2, 3].map((n) => toolCall("read", `r${n}`, { page: n })), new AIMessage("Done.")],
  });
  const host = makeHost(model, [read], {
    prompts,
    memory: notes,
    limits: new EngineLimits({ compactThresholdTokens: 2_500, keepTokens: 1_000 }),
  });

  await createAgentRuntime(new MemoryThreadStore(), { host }).invoke(turn("Read it all."), config());

  expect(String(model.calls.at(-1)!.at(-1)!.content)).toContain("Folded");
});
