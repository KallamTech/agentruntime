import { randomUUID } from "node:crypto";

import pg from "pg";
import { describe, expect, it } from "vitest";

import { SourceCollector } from "../src/citations.js";
import type { Configurable } from "../src/context.js";
import { DraftError, draftingModule, PostgresDraftStore, SqliteDraftStore } from "../src/drafting.js";
import type { EngineTool } from "../src/host.js";
import * as agentruntime from "../src/index.js";
import { knowledgeModule, PostgresGraphStore, SqliteGraphStore } from "../src/knowledge.js";
import type { ToolModule } from "../src/modules.js";
import { PageReader, PostgresVisualStore, SqliteVisualStore, visionModule } from "../src/vision.js";

const DSN = process.env.AGENTRUNTIME_TEST_DSN;

type Methods = Record<string, (...args: unknown[]) => unknown>;

function asynced<T extends object>(store: T, calls: string[] = []): T {
  return new Proxy(store, {
    get(target, name) {
      const method = (target as unknown as Methods)[name as string];
      if (typeof method !== "function") return method;
      return async (...args: unknown[]) => {
        calls.push(String(name));
        await Promise.resolve();
        return method.apply(target, args);
      };
    },
  });
}

async function tools(module: ToolModule, configurable: Configurable = {}) {
  const built = await module.build({ configurable, store: null, sources: new SourceCollector(), effort: "fast" });
  return Object.fromEntries(built.map((t) => [t.name, t])) as Record<string, EngineTool>;
}

async function withPool<T>(run: (pool: pg.Pool) => Promise<T>): Promise<T> {
  const admin = new pg.Pool({ connectionString: DSN, max: 1 });
  const schema = `ts_stores_${randomUUID().replace(/-/g, "").slice(0, 12)}`;
  await admin.query(`CREATE SCHEMA ${schema}`);
  const pool = new pg.Pool({ connectionString: DSN, options: `-c search_path=${schema}`, max: 6 });
  try {
    return await run(pool);
  } finally {
    await pool.end();
    await admin.query(`DROP SCHEMA ${schema} CASCADE`);
    await admin.end();
  }
}

describe("stores behind interfaces", () => {
  it("exports the store classes", () => {
    for (const name of [
      "SqliteDraftStore",
      "PostgresDraftStore",
      "SqliteVisualStore",
      "PostgresVisualStore",
      "SqliteGraphStore",
      "PostgresGraphStore",
    ]) {
      expect(typeof (agentruntime as Record<string, unknown>)[name]).toBe("function");
    }
  });

  it("drafting tools await an async store", async () => {
    const calls: string[] = [];
    const store = asynced(new SqliteDraftStore(":memory:"), calls);
    const plain = await tools(draftingModule(store));

    expect(await plain.write_draft!.invoke({ title: "Memo", content: "One." })).toBe(
      "Draft 1 created: Memo (version 1).",
    );
    const edit = { draft: "1", operation: "append", content: "Two." };
    expect(await plain.edit_draft!.invoke(edit)).toBe("Draft 1 updated to version 2 (added at the end).");
    const composing = await tools(draftingModule(store, { compose: () => ({ draft: "1" }) }));
    expect(await composing.edit_draft!.invoke(edit)).toMatch(/^Proposal 1 on draft 1/);
    expect(await plain.read_draft!.invoke({ draft: "1", version: 1 })).toBe("Draft 1: Memo (version 1 of 2)\n\nOne.");
    expect(await plain.list_drafts!.invoke({})).toBe("1: Memo (version 2)");
    expect(new Set(calls)).toEqual(new Set(["create", "get", "apply", "propose", "list"]));
  });

  it("vision tools await an async store", async () => {
    const store = new SqliteVisualStore(":memory:");
    store.put("d1", 2, { caption: "A table.", model: "m" });
    const module = visionModule({
      reader: new PageReader(null as never),
      store: asynced(store),
      images: () => [],
      document: () => ({ title: "Lease", pages: 3 }),
    });
    const built = await tools(module);

    expect(await built.read_page_visuals!.invoke({ document: "d1" })).toBe(
      '"Lease", 3 pages:\n[Document d1, Page 2]: A table.',
    );
    const picked = (await built.read_page_visuals!.invoke({ document: "d1", pages: [1, 2] })) as string;
    expect(picked.split("\n").slice(1)).toEqual([
      "[Document d1, Page 1]: not described yet",
      "[Document d1, Page 2]: A table.",
    ]);
  });

  it("knowledge tools await an async store", async () => {
    const graph = new SqliteGraphStore(":memory:");
    graph.put("d1", 1, {
      entities: [
        { name: "Ada", kind: "person" },
        { name: "Acme", kind: "organization" },
      ],
      relations: [],
    });
    const built = await tools(knowledgeModule(asynced(graph)));

    expect(await built.relate!.invoke({ source: "Ada", relation: "Works for", target: "Acme" })).toBe(
      "Noted: Ada works for Acme.",
    );
    const found = (await built.explore_knowledge!.invoke({ name: "ada" })) as string;
    expect(found.split("\n").slice(0, 3)).toEqual(["Ada (person)", "", "Relations:"]);
    expect(found).toContain("- Ada works for Acme (added by agent)");
  });

  it("a draft id past the safe integers names nothing", () => {
    const store = new SqliteDraftStore(":memory:");
    store.create("T", "C", "a");
    expect(store.get(String(2 ** 53 + 2))).toBeNull();
    expect(store.remove("99999999999999999999")).toBe(false);
  });
});

describe.skipIf(!DSN)("postgres stores", () => {
  it("take concurrent edits to one draft one after another", async () => {
    await withPool(async (pool) => {
      const store = new PostgresDraftStore(pool);
      await store.setup();
      await store.setup();
      const made = await store.create("Memo", "One.", "a");

      const done = await Promise.all(
        [0, 1, 2, 3, 4].map((i) => store.apply(made.draft, { operation: "append", content: `Part ${i}.` }, "a")),
      );

      expect(done.map((v) => v.version).sort()).toEqual([2, 3, 4, 5, 6]);
      const latest = (await store.get(made.draft))!;
      expect(latest.version).toBe(6);
      expect((latest.content as string).match(/Part/g)).toHaveLength(5);
      expect((await store.versions(made.draft)).map((v) => v.version)).toEqual([1, 2, 3, 4, 5, 6]);
    });
  });

  it("decide a proposal once", async () => {
    await withPool(async (pool) => {
      const store = new PostgresDraftStore(pool);
      await store.setup();
      const made = await store.create("Memo", "One.", "a");
      const proposal = await store.propose(made.draft, { operation: "append", content: "Two." }, "agent");

      const outcomes = await Promise.allSettled([
        store.decide(proposal.id, true, "u"),
        store.decide(proposal.id, true, "u"),
      ]);

      expect(outcomes.map((o) => o.status).sort()).toEqual(["fulfilled", "rejected"]);
      const failed = outcomes.find((o) => o.status === "rejected")!;
      expect(failed.reason).toBeInstanceOf(DraftError);
      expect((await store.get(made.draft))!.version).toBe(2);
      expect(await store.pending(made.draft)).toEqual([]);
    });
  });

  it("drop NUL, which Postgres text can't hold", async () => {
    await withPool(async (pool) => {
      const drafts = new PostgresDraftStore(pool);
      const visuals = new PostgresVisualStore(pool);
      const graph = new PostgresGraphStore(pool);
      for (const store of [drafts, visuals, graph]) await store.setup();

      const made = await drafts.create("Me\0mo", "One\0.", "a\0");
      expect([made.title, made.content, made.by]).toEqual(["Memo", "One.", "a"]);
      expect(await drafts.get(made.draft)).toEqual(made);
      await expect(drafts.create("T", "\0", "a")).rejects.toThrow("The content is empty.");

      await visuals.put("d\x001", 1, { text: "Te\0xt", model: "m" });
      expect((await visuals.get("d1", 1))!.text).toBe("Text");

      await graph.put("d1", 1, { entities: [{ name: "A\0da", kind: "person" }], relations: [] });
      expect((await graph.about("Ada"))!.name).toBe("Ada");
    });
  });

  it("order text by code point whatever the database's collation", async () => {
    await withPool(async (pool) => {
      const graph = new PostgresGraphStore(pool);
      await graph.setup();
      const sqlite = new SqliteGraphStore(":memory:");
      for (const doc of ["b", "B", "a", "Ä", "A"]) {
        const extraction = { entities: [{ name: "Ada", kind: "person" }], relations: [] };
        await graph.put(doc, 1, extraction);
        sqlite.put(doc, 1, extraction);
      }

      const onPostgres = (await graph.about("Ada"))!;
      expect(onPostgres).toEqual(sqlite.about("Ada"));
      expect(onPostgres.mentions.map((m) => m.doc)).toEqual(["A", "B", "a", "b", "Ä"]);
      expect(await graph.mentioning(["Ada"])).toEqual(sqlite.mentioning(["Ada"]));
      expect(
        await graph.pending([
          { doc: "A", pages: 2 },
          { doc: "z", pages: 1 },
        ]),
      ).toEqual([
        { doc: "A", page: 2 },
        { doc: "z", page: 1 },
      ]);
    });
  });

  it("keep every entity when graph writes run at once", async () => {
    await withPool(async (pool) => {
      const graph = new PostgresGraphStore(pool);
      await graph.setup();
      await graph.put("d0", 1, { entities: [{ name: "Ada", kind: "person" }], relations: [] });

      await Promise.all([
        graph.remove("d0"),
        ...[1, 2, 3, 4, 5].map((i) =>
          graph.put(`d${i}`, 1, {
            entities: [
              { name: "Ada", kind: "person" },
              { name: `Org ${i}`, kind: "organization" },
            ],
            relations: [{ source: "Ada", relation: "works for", target: `Org ${i}` }],
          }),
        ),
        graph.add({ source: "Ada", relation: "knows", target: "Bo" }, "agent"),
      ]);

      const view = (await graph.about("Ada"))!;
      expect(view.name).toBe("Ada");
      expect(view.mentions).toHaveLength(5);
      expect(new Set(view.relations.map((r) => r.target))).toEqual(
        new Set(["Bo", "Org 1", "Org 2", "Org 3", "Org 4", "Org 5"]),
      );
    });
  });
});
