import { AIMessage, type BaseMessage, HumanMessage, ToolMessage } from "@langchain/core/messages";
import { tool } from "@langchain/core/tools";
import { describe, expect, it } from "vitest";
import { z } from "zod";

import { SourceCollector } from "../src/citations.js";
import type { Configurable } from "../src/context.js";
import { toolDefinition } from "../src/context-window.js";
import { createAgentRuntime } from "../src/graph.js";
import type { EngineTool, ToolRequest, ToolSet } from "../src/host.js";
import { ModularTools, moduleOf, OPEN_TOOLS, selected, stillOpen, ToolModule } from "../src/modules.js";
import { makeHost, ScriptedChatModel, toolCall } from "../src/testing.js";
import { MemoryThreadStore } from "../src/threads.js";

const asTool = (t: unknown) => t as EngineTool;

const search = asTool(
  tool(({ query }: { query: string }) => `Found ${query}.`, {
    name: "search",
    description: "Search the documents.",
    schema: z.object({ query: z.string() }),
  }),
);

const buildSheet = asTool(
  tool(({ title }: { title: string }) => `Built ${title}.`, {
    name: "build_sheet",
    description: "Build a spreadsheet.",
    schema: z.object({ title: z.string() }),
  }),
);

const DOCS = moduleOf("docs", [search]);

function sheets(builds?: ToolRequest[]): ToolModule {
  return new ToolModule({
    name: "sheets",
    build: (request) => {
      builds?.push(request);
      return [buildSheet];
    },
    deferred: true,
    summary: "Spreadsheets.",
  });
}

function request(configurable: Configurable = {}, openModules: Record<string, string[]> = {}): ToolRequest {
  return { configurable, store: null, sources: new SourceCollector(), effort: "thinking", openModules };
}

const names = (toolset: ToolSet) => toolset.tools.map((t) => t.name);

describe("deferred modules", () => {
  it("a closed deferred module is listed, not built", async () => {
    const builds: ToolRequest[] = [];
    const provider = new ModularTools([DOCS, sheets(builds)]);
    const toolset = await provider.tools(request());
    expect(names(toolset)).toEqual(["search", OPEN_TOOLS]);
    expect(builds).toEqual([]);
    expect(toolset.modules![OPEN_TOOLS]).toBe("open_tools");
    expect(toolset.tools.at(-1)!.description).toContain("- sheets: Spreadsheets.");
    expect(provider.policy.untracked.has(OPEN_TOOLS)).toBe(true);
  });

  it("an open deferred module is built and open_tools stays last", async () => {
    const provider = new ModularTools([DOCS, sheets()]);
    const toolset = await provider.tools(request({}, { sheets: ["build_sheet"] }));
    expect(names(toolset)).toEqual(["search", "build_sheet", OPEN_TOOLS]);
  });

  it("a selection with only builds deferred modules without open_tools", async () => {
    const provider = new ModularTools([DOCS, sheets()]);
    const configurable = { tool_selection: { only: ["sheets"] } };
    const toolset = await provider.tools(request(configurable));
    expect(names(toolset)).toEqual(["search", "build_sheet"]);
    expect(selected(toolset.tools, toolset.modules!, configurable).map((t) => t.name)).toEqual(["build_sheet"]);
  });

  it("no deferred module means no open_tools", async () => {
    const provider = new ModularTools([DOCS]);
    expect(names(await provider.tools(request()))).toEqual(["search"]);
    expect(provider.policy.untracked.has(OPEN_TOOLS)).toBe(false);
  });

  it("a host tool named open_tools is rejected beside deferred modules", async () => {
    const clash = asTool(tool(() => "", { name: OPEN_TOOLS, description: "x", schema: z.object({}) }));
    const provider = new ModularTools([moduleOf("mine", [clash]), sheets()]);
    await expect(provider.tools(request())).rejects.toThrow("open_tools");
  });

  it("deferredModule names the closed module offering a tool", async () => {
    const provider = new ModularTools([DOCS, sheets()]);
    expect(await provider.deferredModule("build_sheet", request())).toEqual(["sheets", ["build_sheet"]]);
    expect(await provider.deferredModule("search", request())).toBeNull();
    expect(await provider.deferredModule("build_sheet", request({}, { sheets: ["build_sheet"] }))).toBeNull();
  });

  it("compaction keeps modules used or opened in the turn", () => {
    const opened = { sheets: ["build_sheet"], graph: ["graph_find"], web: ["fetch"] };
    const kept = [new AIMessage({ content: "", tool_calls: [{ name: "build_sheet", args: {}, id: "b1" }] })];
    const turn = [
      new HumanMessage("Q"),
      new AIMessage({ content: "", tool_calls: [{ name: OPEN_TOOLS, args: { groups: [" graph "] }, id: "o1" }] }),
    ];
    expect(stillOpen(opened, kept, turn)).toEqual({ sheets: ["build_sheet"], graph: ["graph_find"] });
    expect(stillOpen(opened, [], [new HumanMessage("Q")])).toEqual({});
  });

  it("an opened module is offered from the next call and stays open", async () => {
    const model = new ScriptedChatModel({
      responses: [
        toolCall(OPEN_TOOLS, "o1", { groups: ["sheets"] }),
        toolCall("build_sheet", "b1", { title: "Costs" }),
        new AIMessage("Built."),
        new AIMessage("Yes."),
      ],
    });
    const runtime = createAgentRuntime(new MemoryThreadStore(), {
      host: makeHost(model, new ModularTools([DOCS, sheets()])),
    });
    const config = { configurable: { thread_id: "t" } };
    await runtime.invoke({ messages: [new HumanMessage("Make a sheet.")] }, config);
    const values = await runtime.invoke({ messages: [new HumanMessage("Still there?")] }, config);
    expect(model.bindings.map((b) => b.tools)).toEqual([
      ["search", OPEN_TOOLS],
      ["search", "build_sheet", OPEN_TOOLS],
      ["search", "build_sheet", OPEN_TOOLS],
      ["search", "build_sheet", OPEN_TOOLS],
    ]);
    const results = (values.messages as BaseMessage[]).filter((m) => ToolMessage.isInstance(m)).map((m) => m.content);
    expect(results).toEqual(["Opened sheets: build_sheet.", "Built Costs."]);
    expect(values.open_modules).toEqual({ sheets: ["build_sheet"] });
  });
});

describe("bound schemas", () => {
  it("drop what tells the model nothing", () => {
    const row = z.object({
      title: z.string().nullable().optional().describe("The row's title."),
      cells: z.array(z.string()),
    });
    const sheet = asTool(
      tool(() => "", {
        name: "sheet",
        description: "Make one.",
        schema: z.object({
          title: z.string().describe("The sheet's title."),
          limit: z.number().int().nullable().optional().describe("How many."),
          must: z.string().nullable(),
          rows: z.array(row).nullable().optional(),
        }),
      }),
    );
    type Schema = { type?: unknown; required?: string[]; properties: Record<string, Schema>; items: Schema };
    const parameters = toolDefinition(sheet)!.function.parameters as Schema;
    const properties = parameters.properties;
    expect(properties.title).toEqual({ type: "string", description: "The sheet's title." });
    expect(properties.limit).toMatchObject({ type: "integer", description: "How many." });
    expect(properties.must).toEqual({ type: ["string", "null"] });
    expect(properties.rows!.type).toBe("array");
    expect(properties.rows!.items.properties.title).toEqual({ type: "string", description: "The row's title." });
    expect(parameters.required).toEqual(["title", "must"]);
  });
});
