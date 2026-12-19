import { randomUUID } from "node:crypto";

import pg from "pg";
import { describe, expect, it } from "vitest";

import { SourceCollector } from "../src/citations.js";
import type { ToolRequest } from "../src/host.js";
import {
  InMemoryMemoryStore,
  MEMORY_TABLE,
  memoryContextBlock,
  memoryModule,
  type NewMemory,
  PostgresMemoryStore,
  saveMemories,
} from "../src/memories.js";

const DSN = process.env.AGENTRUNTIME_TEST_DSN;

function memory(type: string, content: string, key?: string): NewMemory {
  return { key: key ?? content, type, content };
}

function request(configurable: Record<string, unknown>, store: unknown = null): ToolRequest {
  return { configurable, store, sources: new SourceCollector(), effort: "thinking" };
}

describe("memoryContextBlock", () => {
  it("shows the best matches, or the newest for a blank query", async () => {
    const store = new InMemoryMemoryStore();
    for (const entry of [memory("fact", "The lease ends in June."), memory("fact", " Rent is due. ")]) {
      await store.put("s", [entry]);
    }
    expect(await memoryContextBlock(store, "s", "lease")).toBe(
      "## What you remember\n\n- [fact] The lease ends in June.",
    );
    expect(await memoryContextBlock(store, "s", "", 1)).toBe("## What you remember\n\n- [fact] Rent is due.");
    expect(await memoryContextBlock(store, "s", "deed")).toBe("");
    expect(await memoryContextBlock(store, null, "lease")).toBe("");
    expect(await memoryContextBlock(null, "s", "lease")).toBe("");
  });
});

describe("InMemoryMemoryStore", () => {
  it("replaces a key and keeps when it was created", async () => {
    const store = new InMemoryMemoryStore();
    await store.put("s", [memory("fact", "first", "k"), memory("fact", "other")]);
    const created = (await store.get("s", "k"))!.created_at;
    await store.put("s", [memory("decision", "second", "k")]);

    const entry = (await store.get("s", "k"))!;
    expect([entry.type, entry.content, entry.created_at]).toEqual(["decision", "second", created]);
    expect((await store.list("s")).map((e) => e.key)).toEqual(["k", "other"]);
  });

  it("ranks by shared words, then newest, and filters types", async () => {
    const store = new InMemoryMemoryStore();
    for (const entry of [
      memory("fact", "The lease ends in June."),
      memory("decision", "The lease is not renewed."),
      memory("fact", "Nothing related."),
    ]) {
      await store.put("s", [entry]);
    }

    expect((await store.search("s", "lease June")).map((e) => e.content)).toEqual([
      "The lease ends in June.",
      "The lease is not renewed.",
    ]);
    expect((await store.search("s", "lease", { types: ["decision"] })).map((e) => e.type)).toEqual(["decision"]);
    expect((await store.search("s", " ", { limit: 1 })).map((e) => e.content)).toEqual(["Nothing related."]);
    expect(await store.search("other", "lease")).toEqual([]);
  });

  it("lists, gets and deletes", async () => {
    const store = new InMemoryMemoryStore();
    await store.put("s", [memory("fact", "a"), memory("fact", "b"), memory("fact", "c")]);
    expect((await store.list("s", { limit: 1, offset: 1 })).map((e) => e.key)).toEqual(["b"]);
    expect(await store.delete("s", "a")).toBe(true);
    expect(await store.delete("s", "a")).toBe(false);
    expect(await store.get("s", "a")).toBeNull();
    expect(await store.deleteScope("s")).toBe(2);
    expect(await store.list("s")).toEqual([]);
  });
});

describe("the memory module", () => {
  it("saveMemories writes to the run's scope only", async () => {
    const store = new InMemoryMemoryStore();
    const save = saveMemories(store, (configurable) => (configurable.case as string | undefined) ?? null);
    await save({ case: "c1" }, [memory("fact", "kept")]);
    await save({}, [memory("fact", "dropped")]);
    expect((await store.list("c1")).map((e) => e.content)).toEqual(["kept"]);
  });

  it("follows the store, the scope and writable", async () => {
    const store = new InMemoryMemoryStore();
    const module = memoryModule((configurable) => (configurable.case as string | undefined) ?? null, {
      writable: (configurable) => !configurable.incognito,
    });
    expect(module.when!(request({}, store))).toBe(false);
    expect(module.when!(request({ case: "c" }))).toBe(false);
    expect(module.when!(request({ case: "c" }, store))).toBe(true);
    expect((await module.build(request({ case: "c" }, store))).map((t) => t.name)).toEqual([
      "recall_memory",
      "store_memory",
    ]);
    expect((await module.build(request({ case: "c", incognito: true }, store))).map((t) => t.name)).toEqual([
      "recall_memory",
    ]);
  });
});

function embedder(dims = 4) {
  const vocabulary = ["lease", "rent", "deed"].slice(0, dims - 1);
  return (texts: string[]) =>
    Promise.resolve(texts.map((t) => [...vocabulary.map((w) => (t.toLowerCase().includes(w) ? 1 : 0)), 0.1]));
}

describe.skipIf(!DSN)("PostgresMemoryStore", () => {
  it("writes, searches by embedding, lists and deletes", async () => {
    const pool = new pg.Pool({ connectionString: DSN, max: 2 });
    const store = new PostgresMemoryStore(pool, embedder());
    await store.setup();
    await store.setup();
    const scope = `test-${randomUUID()}`;
    try {
      await store.put(scope, [memory("fact", "The lease ends in June.", "a")]);
      await store.put(scope, [memory("decision", "Rent goes up.", "b")]);
      await store.put(scope, [memory("fact", "The deed is lost.", "c")]);
      await store.put(scope, [memory("fact", "The deed is on page 2.", "c")]);
      await store.put(scope, []);

      const keys = async (found: Promise<{ key: string }[]>) => (await found).map((e) => e.key);
      expect(await keys(store.search(scope, "rent", { limit: 1 }))).toEqual(["b"]);
      expect(await keys(store.search(scope, "deed", { limit: 1 }))).toEqual(["c"]);
      expect(await keys(store.search(scope, "rent", { types: ["fact"] }))).toEqual(["a", "c"]);
      expect(await keys(store.search(scope, ""))).toEqual(["c", "b", "a"]);
      expect(await keys(store.list(scope, { limit: 1, offset: 1 }))).toEqual(["b"]);
      const entry = (await store.get(scope, "c"))!;
      expect([entry.type, entry.content]).toEqual(["fact", "The deed is on page 2."]);
      expect(entry.created_at <= entry.updated_at).toBe(true);
      expect(await store.get(scope, "missing")).toBeNull();

      const other = new PostgresMemoryStore(pool, embedder(2));
      await other.put(scope, [memory("fact", "Lease notes.", "d")]);
      expect(await keys(other.search(scope, "lease"))).toEqual(["d"]);
      expect(await keys(store.search(scope, "lease"))).not.toContain("d");

      expect(await store.delete(scope, "a")).toBe(true);
      expect(await store.delete(scope, "a")).toBe(false);
      expect(await store.deleteScope(scope)).toBe(3);
    } finally {
      await pool.query(`DELETE FROM ${MEMORY_TABLE} WHERE scope = $1`, [scope]);
      await pool.end();
    }
  });
});
