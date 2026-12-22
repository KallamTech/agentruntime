import type { BaseChatModel } from "@langchain/core/language_models/chat_models";
import { AIMessage, type BaseMessage, HumanMessage, SystemMessage, ToolMessage } from "@langchain/core/messages";
import { tool } from "@langchain/core/tools";
import { describe, expect, it } from "vitest";
import { z } from "zod";

import { SourceCollector } from "../src/citations.js";
import type { Configurable } from "../src/context.js";
import { createAgentRuntime } from "../src/graph.js";
import { EngineLimits, type EngineTool, ToolPolicy, type ToolRequest, type ToolSet } from "../src/host.js";
import { ModularTools, moduleOf, ToolModule, ToolSelection } from "../src/modules.js";
import { MemoryResultStore } from "../src/results.js";
import { SubAgent, subagent } from "../src/subagents.js";
import { runTask, SUBMIT_TOOL, Task, TaskSession } from "../src/task.js";
import { capturedInto, makeHost, ScriptedChatModel, StaticModels, toolCall } from "../src/testing.js";
import { MemoryThreadStore } from "../src/threads.js";
import { ASK_USER, CALC, CITATIONS } from "../src/tools/index.js";

const asTool = (t: unknown) => t as EngineTool;

const search = asTool(
  tool(({ query }: { query: string }) => `Found ${query}.`, {
    name: "search",
    description: "Search the documents.",
    schema: z.object({ query: z.string() }),
  }),
);

const fetchUrl = asTool(
  tool(({ url }: { url: string }) => `Page ${url}.`, {
    name: "fetch_url",
    description: "Fetch a web page.",
    schema: z.object({ url: z.string() }),
  }),
);

const DOCS = moduleOf("docs", [search], new ToolPolicy({ trimmable: ["search"] }));
const WEB = moduleOf("web", [fetchUrl], undefined, { external: true });

function request(configurable: Configurable = {}): ToolRequest {
  return { configurable, store: null, sources: new SourceCollector(), effort: "thinking" };
}

const names = (toolset: ToolSet) => toolset.tools.map((t) => t.name);

describe("tool modules", () => {
  it("merge their tools, policies and external marks", async () => {
    const provider = new ModularTools([ASK_USER, CALC, CITATIONS, DOCS, WEB]);
    const toolset = await provider.tools(request());
    expect(names(toolset)).toEqual(["ask_user", "calc", "cite_sources", "search", "fetch_url"]);
    expect(toolset.external).toEqual(new Set(["fetch_url"]));
    expect(toolset.modules!.cite_sources).toBe("citations");
    expect(provider.policy.pausing).toEqual(new Set(["ask_user"]));
    expect(provider.policy.untracked).toEqual(new Set(["ask_user", "calc", "cite_sources"]));
    expect(provider.policy.trimmable).toEqual(new Set(["search"]));
    expect(provider.policy.plan).toEqual(new Set());
  });

  it("a dropped module is not even built", async () => {
    const built: number[] = [];
    const counted = new ToolModule({
      name: "counted",
      build: () => {
        built.push(1);
        return [search];
      },
    });
    const provider = new ModularTools([counted, WEB]);
    const toolset = await provider.tools(request({ tool_selection: { without: ["counted"] } }));
    expect(names(toolset)).toEqual(["fetch_url"]);
    expect(built).toEqual([]);
  });

  it("when gates a module per request", async () => {
    const provider = new ModularTools([DOCS, CALC.with({ when: (r) => r.effort === "fast" })]);
    expect(names(await provider.tools(request()))).toEqual(["search"]);
  });

  it("a selection accepts module or tool names", () => {
    const onlyDocs = new ToolSelection({ only: ["docs", "calc"] });
    expect(onlyDocs.allows("search", "docs")).toBe(true);
    expect(onlyDocs.allows("calc", "calc")).toBe(true);
    expect(onlyDocs.allows("fetch_url", "web")).toBe(false);
    expect(new ToolSelection({ without: ["search"] }).allows("search", "docs")).toBe(false);
    expect(ToolSelection.of({ tool_selection: onlyDocs.toConfig() })).toEqual(onlyDocs);
  });

  it("rejects duplicate names", () => {
    expect(() => new ModularTools([DOCS, DOCS])).toThrow(/duplicate module/);
  });

  it("rejects a tool in two modules", async () => {
    await expect(new ModularTools([DOCS, moduleOf("again", [search])]).tools(request())).rejects.toThrow(/in both/);
  });

  it("merge is a union", () => {
    const merged = ToolPolicy.merge(new ToolPolicy({ pausing: ["a"] }), new ToolPolicy({ pausing: ["b"] }));
    expect(merged.pausing).toEqual(new Set(["a", "b"]));
  });

  it("the engine applies a selection to any provider", async () => {
    const model = new ScriptedChatModel({
      responses: [toolCall("fetch_url", "c1", { url: "x" }), new AIMessage("ok")],
    });
    const runtime = createAgentRuntime(new MemoryThreadStore(), {
      host: makeHost(model, [search, fetchUrl]),
      results: new MemoryResultStore(),
    });
    const config = { configurable: { thread_id: "t", tool_selection: { without: ["fetch_url", "results"] } } };
    const values = await runtime.invoke({ messages: [new HumanMessage("Q")] }, config);
    expect(model.bindings[0]!.tools).toEqual(["search"]);
    const reply = (values.messages as BaseMessage[]).find((m) => m instanceof ToolMessage)!;
    expect(reply.content).toBe("Unknown tool: fetch_url");
  });

  it("a modular host runs a turn", async () => {
    const model = new ScriptedChatModel({
      responses: [toolCall("search", "c1", { query: "lease" }), new AIMessage("The lease.")],
    });
    const host = makeHost(model, new ModularTools([CALC, DOCS]));
    const values = await createAgentRuntime(new MemoryThreadStore(), { host }).invoke(
      { messages: [new HumanMessage("Q")] },
      { configurable: { thread_id: "t" } },
    );
    expect(model.bindings[0]!.tools).toEqual(["calc", "search"]);
    const messages = values.messages as BaseMessage[];
    expect(messages[messages.length - 1]!.content).toBe("The lease.");
  });
});

const TASK_DOCS = moduleOf("docs", [search]);
const Dates = z.object({ start: z.string(), end: z.string().nullable().optional() });

function scripted(...responses: (AIMessage | Error)[]) {
  const model = new ScriptedChatModel({ responses });
  return { model, host: makeHost(model) };
}

const last = <T>(items: readonly T[]): T => items[items.length - 1]!;

describe("tasks", () => {
  it("a task runs with its instructions and only its modules", async () => {
    const { model, host } = scripted(toolCall("search", "c1", { query: "lease" }), new AIMessage("A lease."));
    const result = await runTask(host, new Task({ instructions: "Summarize.", modules: [TASK_DOCS] }), "The doc.");
    expect(result.text).toBe("A lease.");
    expect(model.bindings[0]!.tools).toEqual(["search"]);
    const system = model.calls[0]![0]!;
    expect(system).toBeInstanceOf(SystemMessage);
    expect(system.content).toBe("Summarize.");
    expect(result.messages.map((m) => m.getType())).toEqual(["human", "ai", "tool", "ai"]);
  });

  it("a task without modules is a plain call", async () => {
    const { model, host } = scripted(new AIMessage("Short."));
    const result = await runTask(host, new Task({ instructions: "Summarize." }), "The doc.");
    expect(result.text).toBe("Short.");
    expect(model.bindings).toEqual([]);
    expect(model.calls.length).toBe(1);
  });

  it("a task with moduleContext shows its modules' context for each prompt; without it, none", async () => {
    const echo = new ToolModule({
      name: "echo",
      build: () => [],
      context: (configurable, store, prompt) => (store === "kept" ? ` About: ${prompt} ` : ""),
    });
    const { model, host } = scripted(new AIMessage("1"), new AIMessage("2"), new AIMessage("3"));
    const session = new TaskSession(host, new Task({ instructions: "Do.", modules: [echo], moduleContext: true }), {
      store: "kept",
    });
    await session.ask("first");
    await session.ask("second");
    await runTask(host, new Task({ instructions: "Do.", modules: [echo] }), "third");
    expect(model.calls.map((call) => call.at(-1)!.content)).toEqual(["About: first", "About: second", "third"]);
  });

  it("follow-up asks extend the same conversation", async () => {
    const { model, host } = scripted(new AIMessage("Short."), new AIMessage("Long."));
    const session = new TaskSession(host, new Task({ instructions: "Summarize." }));
    const first = await session.ask("The doc.");
    const second = await session.ask("Now longer.");
    expect([first.text, second.text]).toEqual(["Short.", "Long."]);
    const [sentFirst, sentSecond] = model.calls.map((call) =>
      call.filter((m) => !(m instanceof SystemMessage)).map((m) => m.content),
    );
    expect(sentSecond!.slice(0, sentFirst!.length)).toEqual(sentFirst);
    expect(sentSecond!.slice(sentFirst!.length)).toEqual(["Short.", "Now longer."]);
    expect((await session.messages()).length).toBe(4);
  });

  it("structured output ends on the submit call", async () => {
    const { model, host } = scripted(toolCall(SUBMIT_TOOL, "s1", { start: "2024-01-02", end: null }));
    const result = await runTask(host, new Task({ instructions: "Find the dates.", output: Dates }), "Doc.");
    expect(result.output).toEqual({ start: "2024-01-02", end: null });
    expect(model.calls.length).toBe(1);
    expect(model.bindings[0]!.tools).toEqual([SUBMIT_TOOL]);
    expect(model.calls[0]![0]!.content).toContain("call `submit_result`");
  });

  it("an invalid submit is reported and retried", async () => {
    const { model, host } = scripted(
      toolCall(SUBMIT_TOOL, "s1", { end: "2024" }),
      toolCall(SUBMIT_TOOL, "s2", { start: "2023" }),
    );
    const result = await runTask(host, new Task({ instructions: "Dates.", output: Dates }), "Doc.");
    expect(result.output).toEqual({ start: "2023" });
    expect(result.output!.end ?? null).toBeNull();
    expect(last(model.calls[1]!).content).toContain("start");
  });

  it("a task that answers in prose is nudged to submit", async () => {
    const { model, host } = scripted(
      new AIMessage("It starts in 2023."),
      toolCall(SUBMIT_TOOL, "s1", { start: "2023" }),
    );
    const result = await runTask(host, new Task({ instructions: "Dates.", output: Dates }), "Doc.");
    expect(result.output).toEqual({ start: "2023" });
    expect(last(model.calls[1]!)).toBeInstanceOf(HumanMessage);
    expect(last(model.calls[1]!).content).toContain(SUBMIT_TOOL);
  });

  it("a pinned model overrides the host choice", async () => {
    const chosen: [string, string][] = [];
    class Recording extends StaticModels {
      override chatModel(modelId: string, effort: string): BaseChatModel {
        chosen.push([modelId, effort]);
        return super.chatModel(modelId, effort);
      }
    }
    const model = new ScriptedChatModel({ responses: [new AIMessage("ok")] });
    const host = makeHost(model, null, { models: new Recording(model) });
    await runTask(host, new Task({ instructions: "x", model: "cheap", effort: "fast" }), "Doc.");
    expect(chosen).toEqual([["cheap", "fast"]]);
  });

  it("a task may pause and resume", async () => {
    const { host } = scripted(
      toolCall("ask_user", "q1", { question: "Which lease?" }),
      new AIMessage("The 2023 lease."),
    );
    const session = new TaskSession(host, new Task({ instructions: "x", modules: [ASK_USER, CALC] }));
    const paused = await session.ask("Doc.");
    const done = await session.resume("2023");
    expect(paused.pause).not.toBeNull();
    expect(paused.text).toBe("");
    expect(done.text).toBe("The 2023 lease.");
    expect(done.pause).toBeNull();
  });

  it("usage is summed over the ask's messages", async () => {
    const reply = new AIMessage({
      content: "ok",
      usage_metadata: {
        input_tokens: 100,
        output_tokens: 5,
        total_tokens: 105,
        input_token_details: { cache_read: 80 },
      },
    });
    const { host } = scripted(reply);
    const result = await runTask(host, new Task({ instructions: "x" }), "Doc.");
    expect(result.usage).toEqual({ input_tokens: 100, output_tokens: 5, total_tokens: 105, cached_tokens: 80 });
  });

  it("compaction folds into a running summary shown later", async () => {
    const folded: [string, unknown[]][] = [];
    const summarize = (prior: string, dropped: BaseMessage[]) => {
      folded.push([prior, dropped.map((m) => m.content)]);
      return Promise.resolve(`${prior}+${dropped.length}`);
    };
    const long = "x".repeat(4_000);
    const { model, host } = scripted(
      toolCall("search", "c1", { query: long }),
      toolCall("search", "c2", { query: long }),
      toolCall("search", "c3", { query: "short" }),
      new AIMessage("Report."),
    );
    const task = new Task({
      instructions: "Investigate.",
      modules: [TASK_DOCS],
      summarize,
      limits: new EngineLimits({ compactThresholdTokens: 2_000, keepTokens: 500 }),
    });
    const result = await runTask(host, task, "Objective.");
    expect(result.text).toBe("Report.");
    expect(folded.length).toBeGreaterThan(0);
    expect(folded[0]![0]).toBe("");
    const lastCall = last(model.calls);
    expect(lastCall[1]!.content).toBe("Objective.");
    expect(last(lastCall).content).toContain("## Findings so far");
  });

  it("the task's model calls are reported as usage events", async () => {
    const reply = new AIMessage({
      content: "ok",
      usage_metadata: { input_tokens: 10, output_tokens: 2, total_tokens: 12 },
      response_metadata: { model_name: "cheap-1" },
    });
    const { host } = scripted(reply);
    const events: unknown[] = [];
    await capturedInto(events, () => runTask(host, new Task({ instructions: "x", name: "reader" }), "Doc."));
    expect(events).toEqual([
      {
        type: "usage",
        task: "reader",
        model: "cheap-1",
        input_tokens: 10,
        output_tokens: 2,
        cached_tokens: 0,
        reasoning_tokens: 0,
      },
    ]);
  });

  it("a failed run's calls are still reported", async () => {
    const first = new AIMessage({
      content: "",
      tool_calls: [{ name: "search", args: { query: "q" }, id: "s1", type: "tool_call" }],
      usage_metadata: { input_tokens: 7, output_tokens: 1, total_tokens: 8 },
      response_metadata: { model_name: "cheap-1" },
    });
    const { host } = scripted(first);
    const events: Record<string, unknown>[] = [];
    await expect(
      capturedInto(events, () =>
        runTask(host, new Task({ instructions: "x", modules: [moduleOf("s", [search])], name: "r" }), "Q."),
      ),
    ).rejects.toThrow(/script exhausted/);
    expect(events.filter((e) => e.type === "usage").map((e) => e.input_tokens)).toEqual([7]);
  });
});

const longSearch = asTool(
  tool(({ query }: { query: string }) => `Long result for ${query}. `.repeat(50), {
    name: "search",
    description: "Search the documents.",
    schema: z.object({ query: z.string() }),
  }),
);

class ByModel extends StaticModels {
  constructor(
    model: BaseChatModel,
    readonly others: Record<string, BaseChatModel> = {},
  ) {
    super(model);
  }

  override chatModel(modelId: string): BaseChatModel {
    return this.others[modelId] ?? this.model;
  }
}

const RESEARCHER = new SubAgent({
  name: "researcher",
  description: "Reads the documents and reports what they say.",
  task: new Task({
    instructions: "Research, then answer in one line.",
    modules: [moduleOf("docs", [longSearch])],
    model: "cheap",
  }),
});

const Found = z.object({ answer: z.string() });

const parentModel = (...responses: AIMessage[]) => new ScriptedChatModel({ responses });

function run(
  parent: ScriptedChatModel,
  cheap: ScriptedChatModel,
  agent: SubAgent = RESEARCHER,
  configurable: Configurable = {},
  signal?: AbortSignal,
): Promise<Record<string, unknown>> {
  const host = makeHost(parent, new ModularTools([subagent(agent)]), {
    models: new ByModel(parent, { cheap }),
  });
  const config = { configurable: { thread_id: "chat", case_id: "c9", ...configurable } };
  return createAgentRuntime(new MemoryThreadStore(), { host }).invoke(
    { messages: [new HumanMessage("What does the lease say?")] },
    config,
    signal ? { signal } : {},
  );
}

const toolMessages = (values: Record<string, unknown>) =>
  (values.messages as BaseMessage[]).filter((m): m is ToolMessage => m instanceof ToolMessage);

describe("sub-agents", () => {
  it("the caller sees only the sub-agent's answer", async () => {
    const parent = parentModel(
      toolCall("researcher", "r1", { request: "Find the rent clause." }),
      new AIMessage("Rent is 5k."),
    );
    const cheap = new ScriptedChatModel({
      responses: [toolCall("search", "s1", { query: "rent" }), new AIMessage("Rent: 5k a month.")],
    });
    const values = await run(parent, cheap);
    expect(toolMessages(values)[0]!.content).toBe("Rent: 5k a month.");
    expect((values.messages as BaseMessage[]).every((m) => !JSON.stringify(m.content).includes("Long result"))).toBe(
      true,
    );
    expect(last(cheap.calls[0]!).content).toBe("Find the rent clause.");
    expect(cheap.bindings[0]!.tools).toEqual(["search"]);
    expect(parent.bindings[0]!.tools).toEqual(["researcher"]);
  });

  it("the sub-agent inherits the caller's host keys", async () => {
    const captured: Configurable[] = [];
    const agent = new SubAgent({
      name: "helper",
      description: "Helps.",
      task: new Task({
        instructions: "Help.",
        modules: [
          new ToolModule({
            name: "ctx",
            build: (r) => {
              captured.push(r.configurable);
              return [];
            },
          }),
        ],
      }),
    });
    const parent = parentModel(
      toolCall("helper", "h1", { request: "Go." }),
      new AIMessage("Helped."),
      new AIMessage("Done."),
    );
    await run(parent, new ScriptedChatModel({ responses: [] }), agent, { user_id: "u1" });
    const sub = last(captured);
    expect([sub.case_id, sub.user_id, sub.task]).toEqual(["c9", "u1", "task"]);
    expect(sub.thread_id).toBe("chat:helper:h1");
  });

  it("a structured sub-agent returns JSON", async () => {
    const agent = new SubAgent({
      name: "finder",
      description: "Finds.",
      task: new Task({ instructions: "Find.", output: Found, model: "cheap" }),
    });
    const parent = parentModel(toolCall("finder", "f1", { request: "Rent?" }), new AIMessage("5k."));
    const cheap = new ScriptedChatModel({ responses: [toolCall(SUBMIT_TOOL, "s1", { answer: "5k" })] });
    const values = await run(parent, cheap, agent);
    expect(toolMessages(values)[0]!.content).toBe('{"answer": "5k"}');
  });

  it("sources, status and outside content reach the caller", async () => {
    const citePage = asTool(
      tool(({ page }: { page: number }) => `[Document 3, Page ${page}]\nThe rent is 5k.`, {
        name: "cite_page",
        description: "Read a page.",
        schema: z.object({ page: z.number().int() }),
      }),
    );
    const reader = new SubAgent({
      name: "reader",
      label: "Reader",
      description: "Reads pages.",
      task: new Task({
        instructions: "Read.",
        modules: [moduleOf("pages", [citePage], undefined, { external: true })],
        model: "cheap",
      }),
    });
    const parent = parentModel(toolCall("reader", "r1", { request: "Rent?" }), new AIMessage("5k [1]."));
    const cheap = new ScriptedChatModel({
      responses: [toolCall("cite_page", "p1", { page: 4 }), new AIMessage("5k, Document 3 p.4.")],
    });
    const host = makeHost(parent, new ModularTools([subagent(reader)], { policy: new ToolPolicy() }), {
      models: new ByModel(parent, { cheap }),
    });
    const runtime = createAgentRuntime(new MemoryThreadStore(), { host });
    const config = { configurable: { thread_id: "chat" } };
    const statuses: string[] = [];
    for await (const [kind, payload] of runtime.stream({ messages: [new HumanMessage("Rent?")] }, config)) {
      const event = payload as Record<string, unknown>;
      if (kind === "custom" && event.type === "tool_status") statuses.push(event.text as string);
    }
    const values = (await runtime.getState(config)).values;
    expect(statuses).toContain("⏳ Reader: cite_page");
    expect((values.sources as { document_id: number; pages: number[] }[]).map((s) => [s.document_id, s.pages])).toEqual(
      [[3, [4]]],
    );
    expect(values.content_seen).toBe(true);
  });

  it("cancelling the caller stops the sub-agent", async () => {
    let markStarted!: () => void;
    const started = new Promise<void>((resolve) => (markStarted = resolve));
    const slow = asTool(
      tool(
        async () => {
          markStarted();
          await new Promise((resolve) => setTimeout(resolve, 30_000).unref());
          return "late";
        },
        { name: "slow", description: "Takes long.", schema: z.object({ query: z.string() }) },
      ),
    );
    const agent = new SubAgent({
      name: "slowpoke",
      description: "Slow.",
      task: new Task({ instructions: "x", modules: [moduleOf("s", [slow])], model: "cheap" }),
    });
    const parent = parentModel(toolCall("slowpoke", "s1", { request: "Go." }), new AIMessage("never"));
    const cheap = new ScriptedChatModel({
      responses: [toolCall("slow", "q1", { query: "a" }), new AIMessage("late")],
    });
    const controller = new AbortController();
    const running = run(parent, cheap, agent, {}, controller.signal);
    await started;
    controller.abort();
    await running.catch(() => undefined);
    expect(cheap.calls.length).toBe(1);
    expect(parent.calls.length).toBe(1);
  }, 10_000);

  it("a sub-agent in the background reports as a message", async () => {
    const agent = new SubAgent({ ...RESEARCHER, background: true });
    const parent = parentModel(
      toolCall("researcher", "r1", { request: "Find the rent clause.", background: true }),
      new AIMessage("I asked the researcher."),
      new AIMessage("Rent is 5k."),
    );
    const cheap = new ScriptedChatModel({
      responses: [toolCall("search", "s1", { query: "rent" }), new AIMessage("Rent: 5k a month.")],
      latency: 0.05,
    });
    const values = await run(parent, cheap, agent);
    const startedMsg = toolMessages(values)[0]!;
    expect((startedMsg.content as string).startsWith("Started as background job r1.")).toBe(true);
    const report = toolMessages(values).filter((m) => m.tool_call_id === "r1_result");
    const content = report[0]!.content as string;
    const split = content.indexOf("\n\n");
    const head = content.slice(0, split);
    const body = content.slice(split + 2);
    expect(head.startsWith("[Background job r1 (researcher) finished]\nThe job: ")).toBe(true);
    expect(
      head.endsWith("Use it as it is: search or read again only for what it says is missing or what looks wrong."),
    ).toBe(true);
    expect(body).toBe("Rent: 5k a month.");
    expect(
      (values.messages as BaseMessage[]).filter((m) => m instanceof AIMessage && m.content).map((m) => m.content),
    ).toEqual(["I asked the researcher.", "Rent is 5k."]);
  });
});

describe("a task on the host's models", () => {
  it("returns the answer of an ask that compacted the conversation", async () => {
    const model = new ScriptedChatModel({
      responses: Array.from({ length: 6 }, (_, n) => new AIMessage(`answer ${n} ${"word ".repeat(400)}`)),
    });
    const host = makeHost(model, [], {
      limits: new EngineLimits({ compactThresholdTokens: 1200, keepTokens: 300 }),
      summarizer: { heading: "Before", summarize: () => Promise.resolve("What came before.") },
    });
    const session = new TaskSession(host, new Task({ instructions: "Answer." }));

    const texts: string[] = [];
    for (let n = 0; n < 6; n++) texts.push((await session.ask(`question ${n} ${"word ".repeat(400)}`)).text);

    expect(texts.map((t) => t.split(" word")[0])).toEqual([0, 1, 2, 3, 4, 5].map((n) => `answer ${n}`));
    expect((await session.messages()).length).toBeLessThan(12);
  });

  it("stays within the model's context window as the host does", () => {
    const model = new ScriptedChatModel({ responses: [] });
    const models = Object.assign(new StaticModels(model, "local"), {
      contextWindow: () => 32_000,
      prewarm: () => Promise.resolve(),
    });
    const host = makeHost(model, [], { models });
    const session = new TaskSession(host, new Task({ instructions: "Answer." }));

    expect(session.host.limitsFor({}).compactThresholdTokens).toBe(host.limitsFor({}).compactThresholdTokens);
    expect(session.host.models.prewarm).toBeDefined();
  });
});
