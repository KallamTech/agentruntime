import { AIMessage, type BaseMessage, HumanMessage, SystemMessage } from "@langchain/core/messages";
import { tool } from "@langchain/core/tools";
import { describe, expect, it } from "vitest";
import { z } from "zod";

import { DEFAULT_SYSTEM_PROMPT } from "../src/agent.js";
import {
  createAgent,
  EngineLimits,
  type EngineTool,
  makeHost,
  MemoryResultStore,
  StaticPrompts,
  StaticTools,
} from "../src/index.js";
import { ScriptedChatModel, toolCall } from "../src/testing.js";

const config = { configurable: { thread_id: "t1" } };

const lookupOrder = tool(async ({ order_id }: { order_id: string }) => `order ${order_id}: shipped`, {
  name: "lookup_order",
  description: "Look up an order.",
  schema: z.object({ order_id: z.string() }),
}) as unknown as EngineTool;

function scripted(...responses: AIMessage[]) {
  return new ScriptedChatModel({ responses });
}

function contents(messages: BaseMessage[]) {
  return messages.map((m) => m.content);
}

describe("createAgent", () => {
  it("calls its tools and answers", async () => {
    const model = scripted(toolCall("lookup_order", "c1", { order_id: "1042" }), new AIMessage("It shipped."));
    const agent = createAgent(model, [lookupOrder]);

    const values = await agent.invoke({ messages: [new HumanMessage("Where is 1042?")] }, config);

    const messages = values.messages as BaseMessage[];
    expect(messages.at(-1)!.content).toBe("It shipped.");
    expect(contents(messages)).toContain("order 1042: shipped");
    expect(model.bindings[0]!.tools).toEqual(["lookup_order"]);
  });

  it("takes its own prompts and a result store", async () => {
    const exportRows = tool(async () => "row ".repeat(500), {
      name: "export",
      description: "Export.",
      schema: z.object({}),
    }) as unknown as EngineTool;
    const model = scripted(toolCall("export", "c1"), new AIMessage("done"));
    const results = new MemoryResultStore();
    const agent = createAgent(model, [exportRows], {
      prompts: new StaticPrompts({ system: "You audit." }),
      results,
      limits: new EngineLimits({ storeResultsFromChars: 1000 }),
    });

    await agent.invoke({ messages: [new HumanMessage("go")] }, config);

    expect(model.calls[0]![0]!.content).toBe("You audit.");
    expect((await results.get("t1", "c1"))?.content).toBe("row ".repeat(500));
  });

  it("uses the system prompt given, or a helpful assistant's", async () => {
    const byDefault = scripted(new AIMessage("hi"));
    const given = scripted(new AIMessage("hi"));

    await createAgent(byDefault).invoke({ messages: [new HumanMessage("hello")] }, config);
    await createAgent(given, null, { systemPrompt: "You sell shoes." }).invoke(
      { messages: [new HumanMessage("hello")] },
      config,
    );

    for (const [model, text] of [
      [byDefault, DEFAULT_SYSTEM_PROMPT],
      [given, "You sell shoes."],
    ] as const) {
      const system = model.calls[0]![0]!;
      expect(system).toBeInstanceOf(SystemMessage);
      expect(String(system.content)).toContain(text);
    }
  });

  it("continues a thread from its earlier turns", async () => {
    const model = scripted(new AIMessage("Nice to meet you, Sam."), new AIMessage("You are Sam."));
    const agent = createAgent(model);

    await agent.invoke({ messages: [new HumanMessage("I am Sam.")] }, config);
    const values = await agent.invoke({ messages: [new HumanMessage("Who am I?")] }, config);

    expect(contents(values.messages as BaseMessage[])).toEqual([
      "I am Sam.",
      "Nice to meet you, Sam.",
      "Who am I?",
      "You are Sam.",
    ]);
    expect(contents(model.calls[1]!)).toContain("I am Sam.");
  });
});

describe("makeHost", () => {
  it("names the model it was made for", () => {
    const named = scripted();
    Object.assign(named, { model: "gpt-4.1-mini" });

    expect(makeHost(named).models.modelId({})).toBe("gpt-4.1-mini");
    expect(makeHost(scripted()).models.modelId({})).toBe("scripted");
    expect(makeHost(named).models.modelId({ model: "other" })).toBe("other");
  });
});

describe("StaticTools", () => {
  it("keeps no record of the requests", () => {
    expect("requests" in new StaticTools({ available: [lookupOrder] })).toBe(false);
  });
});
