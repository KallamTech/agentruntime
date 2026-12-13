import { performance } from "node:perf_hooks";

import { AIMessage, type BaseMessage, HumanMessage } from "@langchain/core/messages";
import { describe, expect, it } from "vitest";

import { AuxModel } from "../src/aux-model.js";
import { createAgentRuntime } from "../src/graph.js";
import { type Enhancement, EngineLimits, type Route } from "../src/host.js";
import { pendingInterrupt } from "../src/runner.js";
import { Resume } from "../src/runtime.js";
import { makeHost, ScriptedChatModel, StaticModels } from "../src/testing.js";
import { MemoryThreadStore } from "../src/threads.js";
import { Titles } from "../src/titles.js";

class SlowRouter {
  answeredAt = 0;

  constructor(
    private readonly effort: string | null,
    private readonly ms: number,
    private readonly rewrite?: Route["rewrite"],
  ) {}

  async route(): Promise<Route | null> {
    await new Promise((resolve) => setTimeout(resolve, this.ms));
    this.answeredAt = performance.now();
    if (!this.effort) return null;
    return this.rewrite ? { effort: this.effort, rewrite: this.rewrite } : { effort: this.effort };
  }
}

class SlowEnhancer {
  asked = 0;
  answeredAt = 0;

  constructor(
    private readonly proposal: string | null,
    private readonly ms: number,
  ) {}

  async propose(): Promise<Enhancement> {
    this.asked += 1;
    await new Promise((resolve) => setTimeout(resolve, this.ms));
    this.answeredAt = performance.now();
    return this.proposal
      ? { needsEnhancement: true, enhancedPrompt: this.proposal, rationale: "named the lease" }
      : { needsEnhancement: false, enhancedPrompt: "", rationale: "" };
  }
}

class TimedModel extends ScriptedChatModel {
  startedAt: number[] = [];

  override async _generate(...args: Parameters<ScriptedChatModel["_generate"]>) {
    this.startedAt.push(performance.now());
    return super._generate(...args);
  }
}

async function run(host: ReturnType<typeof makeHost>, effort = "fast", features: Record<string, unknown> = {}) {
  const runtime = createAgentRuntime(new MemoryThreadStore(), { host });
  const seen: { kind: string; payload: unknown; at: number }[] = [];
  const config = { configurable: { thread_id: "t", run_id: "r1", effort, features } };
  for await (const [kind, payload] of runtime.stream({ messages: [new HumanMessage("What is the rent?")] }, config))
    seen.push({ kind, payload, at: performance.now() });
  await runtime.settled(5);
  return { seen, values: (await runtime.getState(config)).values };
}

const custom = (seen: { kind: string; payload: unknown }[], type: string) =>
  seen.filter((e) => e.kind === "custom" && (e.payload as { type?: string }).type === type);

describe("route ahead", () => {
  it("starts the first call before the router answers and shows its answer after", async () => {
    const model = new TimedModel({ responses: [new AIMessage("4,250 a month.")], latency: 0.01 });
    const router = new SlowRouter("fast", 60);
    const host = makeHost(model, [], { router, limits: new EngineLimits({ routeAhead: true }) });

    const { seen, values } = await run(host);

    expect(model.calls).toHaveLength(1);
    expect(model.startedAt[0]).toBeLessThan(router.answeredAt);
    const tokens = seen.filter((e) => e.kind === "token");
    expect(tokens.map((e) => e.payload).join("")).toBe("4,250 a month.");
    expect(tokens[0]!.at).toBeGreaterThanOrEqual(router.answeredAt);
    expect(values.effort).toBe("fast");
    expect(values.routed_effort).toBe("fast");
    expect(custom(seen, "effort_routed")).toEqual([]);
  });

  it("cancels the first call and starts again when the router changes the effort", async () => {
    const model = new TimedModel({
      responses: [new AIMessage("A fast answer."), new AIMessage("A thought-through answer.")],
      latency: 0.05,
    });
    const router = new SlowRouter("thinking", 10);
    const auxModel = new ScriptedChatModel({ responses: [new AIMessage("Monthly rent")] });
    const titles = new Titles({
      model: new AuxModel({ models: new StaticModels(auxModel), modelId: "aux" }),
      save: () => Promise.resolve(),
    });
    const host = makeHost(model, [], { router, titles, limits: new EngineLimits({ routeAhead: true }) });

    const { seen, values } = await run(host);

    const text = seen.filter((e) => e.kind === "token").map((e) => e.payload);
    expect(text.join("")).toBe("A thought-through answer.");
    expect(custom(seen, "effort_routed").map((e) => e.payload)).toEqual([
      { type: "effort_routed", requested: "fast", effort: "thinking" },
    ]);
    expect(custom(seen, "model_start")).toHaveLength(1);
    expect(values.effort).toBe("thinking");
    expect(values.routed_effort).toBe("thinking");
    expect(auxModel.calls).toHaveLength(1);
    expect(custom(seen, "title")).toHaveLength(1);
  });

  it("keeps the requested effort when the router gives no answer", async () => {
    const model = new TimedModel({ responses: [new AIMessage("Hi.")] });
    const host = makeHost(model, [], {
      router: new SlowRouter(null, 20),
      limits: new EngineLimits({ routeAhead: true }),
    });
    const { seen, values } = await run(host);
    expect(seen.filter((e) => e.kind === "token").map((e) => e.payload)).toEqual(["Hi."]);
    expect(values.effort).toBe("fast");
    expect(values.routed_effort ?? null).toBeNull();
  });

  it("holds the first call for the enhancer too, and keeps it when it proposes nothing", async () => {
    const model = new TimedModel({ responses: [new AIMessage("4,250 a month.")], latency: 0.01 });
    const router = new SlowRouter("fast", 20);
    const enhancer = new SlowEnhancer(null, 40);
    const host = makeHost(model, [], { router, limits: new EngineLimits({ routeAhead: true }), enhancer });

    const { seen, values } = await run(host, "fast", { prompt_enhancer: true });

    expect(model.calls).toHaveLength(1);
    expect(model.startedAt[0]).toBeLessThan(router.answeredAt);
    expect(enhancer.asked).toBe(1);
    const tokens = seen.filter((e) => e.kind === "token");
    expect(tokens.map((e) => e.payload).join("")).toBe("4,250 a month.");
    expect(tokens[0]!.at).toBeGreaterThanOrEqual(enhancer.answeredAt);
    expect((values.prompt_enhancement as Record<string, unknown>).status).toBe("resolved");
  });

  it("cancels the first call when the enhancer proposes a rewrite, and answers the accepted one", async () => {
    const model = new TimedModel({
      responses: [new AIMessage("An answer to the old prompt."), new AIMessage("4,250 a month.")],
      latency: 0.05,
    });
    const auxModel = new ScriptedChatModel({ responses: [new AIMessage("Monthly rent")] });
    const titles = new Titles({
      model: new AuxModel({ models: new StaticModels(auxModel), modelId: "aux" }),
      save: () => Promise.resolve(),
    });
    const host = makeHost(model, [], {
      router: new SlowRouter("fast", 10),
      limits: new EngineLimits({ routeAhead: true }),
      enhancer: new SlowEnhancer("What is the monthly rent under the 2023 lease?", 10),
      titles,
    });
    const runtime = createAgentRuntime(new MemoryThreadStore(), { host });
    const config = {
      configurable: { thread_id: "t", run_id: "r1", effort: "fast", features: { prompt_enhancer: true } },
    };
    const seen: [string, unknown][] = [];
    for await (const event of runtime.stream({ messages: [new HumanMessage("What is the rent?")] }, config))
      seen.push(event);

    expect(seen.filter(([kind]) => kind === "token")).toEqual([]);
    expect(String((await pendingInterrupt(runtime, config))!.prompt)).toContain("2023 lease");

    await runtime.invoke(new Resume({ accepted: true }), config);
    await runtime.settled(5);
    expect(model.calls).toHaveLength(2);
    expect(model.calls[1]![1]!.content).toBe("What is the monthly rent under the 2023 lease?");
    const values = (await runtime.getState(config)).values;
    expect((values.messages as BaseMessage[]).at(-1)!.content).toBe("4,250 a month.");
    expect(auxModel.calls).toHaveLength(1);
  });

  it("skips the enhancer when the router says the prompt needs no rewrite", async () => {
    const model = new TimedModel({ responses: [new AIMessage("Hi.")] });
    const enhancer = new SlowEnhancer("Hello there", 10);
    const host = makeHost(model, [], {
      router: new SlowRouter("fast", 10, "no"),
      limits: new EngineLimits({ routeAhead: true }),
      enhancer,
    });
    const { seen } = await run(host, "fast", { prompt_enhancer: true });
    expect(enhancer.asked).toBe(0);
    expect(seen.filter((e) => e.kind === "token").map((e) => e.payload)).toEqual(["Hi."]);
  });
});
