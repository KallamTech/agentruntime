import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

import { AIMessage } from "@langchain/core/messages";
import { afterEach, beforeEach, describe, expect, it } from "vitest";

import { AuxModel } from "../src/aux-model.js";
import { CitationFormat, SourceCollector } from "../src/citations.js";
import {
  ENTITY_KINDS,
  entityKey,
  EXPLORE_TOOL,
  GRAPH_INSTRUCTIONS,
  GraphExtractor,
  SqliteGraphStore,
  knowledgeModule,
  MAX_PAGE_CHARS,
  parseExtraction,
  RELATE_TOOL,
} from "../src/knowledge.js";
import { setLogger } from "../src/log.js";
import { PageIndex } from "../src/search.js";
import { ScriptedChatModel, StaticModels } from "../src/testing.js";

let dir: string;
beforeEach(() => {
  dir = mkdtempSync(join(tmpdir(), "agentruntime-knowledge-"));
});
afterEach(() => {
  setLogger(null);
  rmSync(dir, { recursive: true, force: true });
});

function aux(...replies: (string | Error)[]) {
  const model = new ScriptedChatModel({ responses: replies.map((r) => (r instanceof Error ? r : new AIMessage(r))) });
  return { model, aux: new AuxModel({ models: new StaticModels(model), modelId: "aux" }) };
}

const page = {
  entities: [
    { name: "Acme Corp", kind: "organization" },
    { name: "Jane Doe", kind: "person" },
  ],
  relations: [{ source: "Jane Doe", relation: "works for", target: "Acme Corp" }],
};

describe("GraphExtractor", () => {
  it("sends the fixed prompt with the kinds and caps, and the page cut to MAX_PAGE_CHARS", async () => {
    const { model, aux: side } = aux('{"entities": [{"name": "Acme", "kind": "organization"}], "relations": []}');
    const found = await new GraphExtractor(side, { maxEntities: 3, maxRelations: 2 }).extract(
      " T ",
      "x".repeat(MAX_PAGE_CHARS + 5),
    );
    expect(found).toEqual({ entities: [{ name: "Acme", kind: "organization" }], relations: [] });
    const [system, user] = model.calls[0]!;
    expect(system!.content).toContain("At most 3 entities and 2 relations");
    for (const kind of Object.keys(ENTITY_KINDS)) expect(system!.content).toContain(`- ${kind}: `);
    expect(user!.content).toBe(`Title: T\n\nPage:\n${"x".repeat(MAX_PAGE_CHARS)}`);
    expect(GRAPH_INSTRUCTIONS).toContain("{kinds}");
  });

  it("logs a reply it can't read and gives nothing; raises what the call raises", async () => {
    const lines: string[] = [];
    setLogger({ debug() {}, info() {}, warn: (m: string) => lines.push(m), error() {} });
    const { aux: side } = aux("no idea", new Error("down"));
    const extractor = new GraphExtractor(side);
    expect(await extractor.extract("Notes", "text")).toEqual({ entities: [], relations: [] });
    expect(lines[0]).toContain('"Notes"');
    await expect(extractor.extract("Notes", "text")).rejects.toThrow("down");
  });

  it("parses leniently", () => {
    expect(parseExtraction('{"entities": "x", "relations": null}')).toEqual({ entities: [], relations: [] });
    expect(parseExtraction("[1, 2]")).toBeNull();
    expect(entityKey("  Acme \n Corp ")).toBe("acme corp");
  });
});

describe("SqliteGraphStore", () => {
  it("keeps the graph in a file, beside a PageIndex, across reopening", async () => {
    const path = join(dir, "agentruntime.db");
    const index = new PageIndex(path);
    await index.put("1", "Staff", ["Jane Doe works for Acme Corp.", "Lunch menu."]);
    let graph = new SqliteGraphStore(path);
    graph.put("1", 1, page);
    graph.close();
    graph = new SqliteGraphStore(path);
    expect(graph.extracted("1", 1)).toBe(true);
    expect(graph.pending([{ doc: "1", pages: 2 }])).toEqual([{ doc: "1", page: 2 }]);
    expect(graph.about("jane doe")?.relations[0]?.target).toBe("Acme Corp");
    const names = graph.named("Where does jane doe work?");
    const ranking = graph.mentioning(names);
    expect(await index.search("lunch jane", 2, { rankings: [ranking] })).toMatchObject([{ page: 1 }, { page: 2 }]);
    graph.close();
    index.close();
  });

  it("takes the allowed documents as any iterable, read once", () => {
    const graph = new SqliteGraphStore(":memory:");
    graph.put("1", 1, page);
    graph.put("2", 1, page);
    function* only() {
      yield "2";
    }
    expect(graph.about("Acme Corp", { docs: only() })?.mentions).toEqual([{ doc: "2", page: 1 }]);
    expect(graph.mentioning(["Acme Corp"], { docs: new Set(["1"]) })).toEqual([{ doc: "1", page: 1 }]);
    expect(graph.named("acme corp", { docs: [] })).toEqual([]);
    graph.close();
  });

  it("removes only what the document contributed", () => {
    const graph = new SqliteGraphStore(":memory:");
    graph.put("1", 1, page);
    graph.add({ source: "Jane Doe", relation: "knows", target: "John Doe" }, "agent");
    expect(graph.remove("1")).toBe(1);
    const view = graph.about("Jane Doe")!;
    expect(view.relations.map((r) => r.relation)).toEqual(["knows"]);
    expect(view.mentions).toEqual([]);
    expect(graph.about("Acme Corp")).toBeNull();
    graph.close();
  });

  it("gives an overview of the top entities and the relations among them, by visibility", () => {
    const graph = new SqliteGraphStore(":memory:");
    graph.put("1", 1, page);
    graph.put("1", 2, { entities: [{ name: "Acme Corp", kind: "organization" }], relations: [] });
    graph.add({ source: "Jane Doe", relation: "knows", target: "John Doe" }, "agent");
    expect(graph.overview({ limit: 2 })).toEqual({
      entities: [
        { name: "Acme Corp", kind: "organization", mentions: 2 },
        { name: "Jane Doe", kind: "person", mentions: 1 },
      ],
      relations: [{ source: "Jane Doe", relation: "works for", target: "Acme Corp", support: 1 }],
    });
    expect(graph.overview({ docs: new Set<string>() })).toEqual({
      entities: [
        { name: "Jane Doe", kind: "other", mentions: 0 },
        { name: "John Doe", kind: "other", mentions: 0 },
      ],
      relations: [{ source: "Jane Doe", relation: "knows", target: "John Doe", support: 1 }],
    });
    expect(graph.overview().entities).toHaveLength(3);
    graph.close();
  });
});

describe("knowledgeModule", () => {
  const request = (configurable: Record<string, unknown>) => ({
    configurable,
    store: null,
    sources: new SourceCollector(),
    effort: "fast",
  });

  it("offers explore_knowledge with the host's citation label, relate when writable", async () => {
    const graph = new SqliteGraphStore(":memory:");
    graph.put("7", 3, page);
    const module = knowledgeModule(graph, {
      docs: (c) => c.docs as string[] | null,
      writable: (c) => c.writable === true,
      by: () => "lawyer",
      format: new CitationFormat("Exhibit"),
    });
    expect(module.policy.repeatFree.has(EXPLORE_TOOL)).toBe(true);
    expect(module.policy.concurrent.has(EXPLORE_TOOL)).toBe(true);
    expect(module.policy.repeatFree.has(RELATE_TOOL)).toBe(false);
    expect((await module.build(request({ docs: null }))).map((t) => t.name)).toEqual([EXPLORE_TOOL]);
    const [explore, relate] = await module.build(request({ docs: ["7"], writable: true }));
    expect(await explore!.invoke({ name: "Jane Doe" })).toContain("[Exhibit 7, Page 3]");
    expect(await relate!.invoke({ source: "Jane Doe", relation: "advises", target: "Globex" })).toBe(
      "Noted: Jane Doe advises Globex.",
    );
    expect(graph.about("Globex", { docs: [] })?.relations[0]?.by).toEqual(["lawyer"]);
    graph.close();
  });
});
