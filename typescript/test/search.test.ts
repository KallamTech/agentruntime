import { mkdtempSync, rmSync } from "node:fs";
import { createRequire } from "node:module";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { DatabaseSync } from "node:sqlite";

import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { setLogger } from "../src/log.js";
import {
  EMBED_BATCH,
  type Embedder,
  EmbeddingError,
  fuseRankings,
  HttpEmbedder,
  HttpReranker,
  PageIndex,
  type Reranker,
  RerankError,
  type RerankResult,
  searchWords,
  SqliteMemoryStore,
} from "../src/search.js";

class Letters implements Embedder {
  calls: string[][] = [];
  failing = false;
  constructor(public model = "letters") {}
  embed = (texts: string[]) => {
    this.calls.push(texts);
    if (this.failing) return Promise.reject(new Error("down"));
    return Promise.resolve(
      texts.map((t) =>
        Array.from({ length: 26 }, (_, i) => t.toLowerCase().split(String.fromCharCode(97 + i)).length - 1),
      ),
    );
  };
}

let dir: string;
beforeEach(() => {
  dir = mkdtempSync(join(tmpdir(), "agentruntime-search-"));
});
afterEach(() => {
  setLogger(null);
  rmSync(dir, { recursive: true, force: true });
});

describe("fuseRankings and words", () => {
  it("fuses by reciprocal rank", () => {
    expect(
      fuseRankings([
        ["a", "b"],
        ["b", "c"],
      ]),
    ).toEqual(["b", "a", "c"]);
    expect(fuseRankings([["a"], ["b"]])).toEqual(["a", "b"]);
  });

  it("reads letters and digits, lower-cased, once each", () => {
    expect(searchWords("Rent_due: RENT 12 Éte")).toEqual(["rent", "due", "12", "éte"]);
    expect(searchWords(" ?! ")).toEqual([]);
  });
});

describe("PageIndex", () => {
  it("keeps pages in the file across opens and shares it with the memory store", async () => {
    const path = join(dir, "search.db");
    const index = new PageIndex(path);
    await index.put("d1", "Notes", ["alpha beta", "gamma"]);
    const memories = new SqliteMemoryStore(path);
    await memories.put("s", [{ key: "k", type: "fact", content: "alpha memory" }]);
    index.close();
    memories.close();
    const again = new PageIndex(path);
    expect(await again.search("gamma")).toEqual([{ doc: "d1", title: "Notes", page: 2, text: "gamma" }]);
    again.close();
    const store = new SqliteMemoryStore(path);
    expect((await store.search("s", "alpha")).map((e) => e.key)).toEqual(["k"]);
    store.close();
  });

  it("logs a failed embedding and keeps the pages stale", async () => {
    const warnings: string[] = [];
    setLogger({ debug() {}, info() {}, warn: (m: string) => warnings.push(m), error() {} });
    const embedder = new Letters();
    embedder.failing = true;
    const index = new PageIndex(":memory:", { embedder });
    await index.put("d", "T", ["one", "two"]);
    expect(index.stale()).toBe(2);
    expect(warnings[0]).toContain("embedding the pages of d failed");
    expect((await index.search("two")).map((h) => h.page)).toEqual([2]);
    await expect(index.reembed()).rejects.toThrow("down");
    embedder.failing = false;
    expect(await index.reembed(1)).toBe(2);
    expect(embedder.calls.slice(-2)).toEqual([["one"], ["two"]]);
    index.close();
  });

  it("embeds a page at most EMBED_BATCH at a time and skips vectors of another length", async () => {
    const embedder = new Letters();
    const index = new PageIndex(":memory:", { embedder });
    await index.put(
      "d",
      "T",
      Array.from({ length: EMBED_BATCH + 1 }, (_, i) => `page ${i}`),
    );
    expect(embedder.calls.map((c) => c.length)).toEqual([EMBED_BATCH, 1]);
    const short: Embedder = {
      model: "letters",
      embed: (t) => Promise.resolve(t.map((x) => (x === "page" ? [1, 2] : [1, 2, 3]))),
    };
    const other = new PageIndex(":memory:", { embedder: short });
    await other.put("d", "T", ["page"]);
    expect(await other.search("zzz")).toEqual([]);
    index.close();
    other.close();
  });

  it("treats a wrong number of vectors as a failed embedding", async () => {
    const bad: Embedder = { model: "m", embed: () => Promise.resolve([]) };
    const index = new PageIndex(":memory:", { embedder: bad });
    await index.put("d", "T", ["x"]);
    expect(index.stale()).toBe(1);
    await expect(index.reembed()).rejects.toThrow("the embedder returned 0 vectors for 1 texts");
    index.close();
  });
});

describe("SqliteMemoryStore", () => {
  it("keeps created_at when a key is written again", async () => {
    const store = new SqliteMemoryStore(":memory:", { embedder: new Letters() });
    await store.put("s", [{ key: "k", type: "fact", content: "first" }]);
    const first = (await store.get("s", "k"))!;
    await new Promise((r) => setTimeout(r, 5));
    await store.put("s", [{ key: "k", type: "fact", content: "second" }]);
    const second = (await store.get("s", "k"))!;
    expect(second.created_at).toBe(first.created_at);
    expect(second.updated_at > first.updated_at).toBe(true);
    expect(await store.search("s", "x", { limit: 0 })).toEqual([]);
    await store.put("s", []);
    store.close();
    const words = new SqliteMemoryStore(":memory:");
    await words.put("s", [{ key: "k", type: "fact", content: "first" }]);
    await words.put("s", [{ key: "k", type: "fact", content: "second" }]);
    expect(await words.search("s", "first")).toEqual([]);
    expect((await words.search("s", "second")).map((e) => e.content)).toEqual(["second"]);
    words.close();
  });
});

function fakeFetch(status: number, body: unknown, raw = false) {
  const calls: { url: string; init: RequestInit }[] = [];
  const fetch = (url: string | URL | Request, init?: RequestInit) => {
    calls.push({ url: String(url), init: init! });
    return Promise.resolve(new Response(raw ? (body as string) : JSON.stringify(body), { status }));
  };
  return { calls, fetch: fetch as typeof globalThis.fetch };
}

describe("HttpEmbedder", () => {
  it("posts model and input, with dimensions and a key only when set", async () => {
    const { calls, fetch } = fakeFetch(200, {
      data: [
        { index: 1, embedding: [3, 4] },
        { index: 0, embedding: [1, 2] },
      ],
    });
    const embedder = new HttpEmbedder({ url: "http://ollama:11434/v1/", model: "nomic", fetch });
    expect(embedder.model).toBe("nomic");
    expect(await embedder.embed(["a", "b"])).toEqual([
      [1, 2],
      [3, 4],
    ]);
    expect(calls[0]!.url).toBe("http://ollama:11434/v1/embeddings");
    expect(JSON.parse(calls[0]!.init.body as string)).toEqual({ model: "nomic", input: ["a", "b"] });
    expect(calls[0]!.init.headers).toEqual({ "content-type": "application/json" });

    const keyed = fakeFetch(200, { data: [{ embedding: [1] }] });
    const withKey = new HttpEmbedder({
      url: "https://x/v1",
      model: "m",
      apiKey: "k",
      dimensions: 8,
      fetch: keyed.fetch,
    });
    await withKey.embed(["a"]);
    expect(JSON.parse(keyed.calls[0]!.init.body as string)).toEqual({ model: "m", input: ["a"], dimensions: 8 });
    expect((keyed.calls[0]!.init.headers as Record<string, string>).authorization).toBe("Bearer k");
    expect(await withKey.embed([])).toEqual([]);
    expect(keyed.calls).toHaveLength(1);
  });

  it("fails clearly", async () => {
    const make = (status: number, body: unknown, raw = false) =>
      new HttpEmbedder({ url: "https://x", model: "m", fetch: fakeFetch(status, body, raw).fetch });
    await expect(make(500, "boom", true).embed(["a"])).rejects.toThrow("the embedding service answered 500: boom");
    await expect(make(401, "", true).embed(["a"])).rejects.toThrow(/^the embedding service answered 401$/);
    await expect(make(200, "not json", true).embed(["a"])).rejects.toThrow("unreadable reply");
    await expect(make(200, { data: [] }).embed(["a"])).rejects.toThrow("returned 0 vectors for 1 texts");
    await expect(make(200, { data: [{ embedding: ["x"] }] }).embed(["a"])).rejects.toThrow(EmbeddingError);
    const down = new HttpEmbedder({
      url: "https://x",
      model: "m",
      fetch: () => Promise.reject(new Error("refused")),
    });
    await expect(down.embed(["a"])).rejects.toThrow("could not reach the embedding service");
    const slow = new HttpEmbedder({
      url: "https://x",
      model: "m",
      timeoutSeconds: 0.01,
      fetch: (_url, init) =>
        new Promise((_resolve, reject) => init!.signal!.addEventListener("abort", () => reject(init!.signal!.reason))),
    });
    await expect(slow.embed(["a"])).rejects.toThrow("took longer than 0.01 seconds");
  });
});

describe("HttpReranker", () => {
  const one = [{ doc: "1", page: 1, text: "a" }];

  it("sends Azure OpenAI its key as api-key, for embeddings and reranking", async () => {
    const azure = "https://acme.openai.azure.com/openai/v1";
    const embedded = fakeFetch(200, { data: [{ embedding: [1] }] });
    await new HttpEmbedder({ url: azure, model: "m", apiKey: "k", fetch: embedded.fetch }).embed(["a"]);
    expect(embedded.calls[0]!.init.headers).toEqual({ "content-type": "application/json", "api-key": "k" });
    const reranked = fakeFetch(200, { results: [] });
    await new HttpReranker({ url: azure, model: "m", apiKey: "k", fetch: reranked.fetch }).rerank("q", one, 1);
    expect(reranked.calls[0]!.init.headers).toEqual({ "content-type": "application/json", "api-key": "k" });
  });

  it("posts the common rerank shape and reads results or data", async () => {
    const { calls, fetch } = fakeFetch(200, {
      results: [
        { index: 1, relevance_score: 0.9 },
        { index: 0, relevance_score: 0.1 },
      ],
    });
    const reranker = new HttpReranker({ url: "https://api.cohere.com/v2/", model: "rerank-v4", fetch });
    expect(await reranker.rerank("q", [...one, { doc: "1", page: 2, text: "b" }], 2)).toEqual([
      { index: 1, score: 0.9 },
      { index: 0, score: 0.1 },
    ]);
    expect(calls[0]!.url).toBe("https://api.cohere.com/v2/rerank");
    expect(JSON.parse(calls[0]!.init.body as string)).toEqual({
      model: "rerank-v4",
      query: "q",
      documents: ["a", "b"],
      top_n: 2,
    });
    expect(calls[0]!.init.headers).toEqual({ "content-type": "application/json" });

    const keyed = fakeFetch(200, { data: [{ index: 0, score: 2 }, "junk"] });
    const withKey = new HttpReranker({ url: "http://tei", model: "m", apiKey: "k", fetch: keyed.fetch });
    expect(await withKey.rerank("q", one, 1)).toEqual([
      { index: 0, score: 2 },
      { index: null, score: null },
    ]);
    expect((keyed.calls[0]!.init.headers as Record<string, string>).authorization).toBe("Bearer k");
    expect(await withKey.rerank("q", [], 1)).toEqual([]);
    expect(keyed.calls).toHaveLength(1);
  });

  it("fails clearly", async () => {
    const make = (status: number, body: unknown, raw = false) =>
      new HttpReranker({ url: "https://x", model: "m", fetch: fakeFetch(status, body, raw).fetch });
    await expect(make(500, "boom", true).rerank("q", one, 1)).rejects.toThrow(
      /^the rerank service answered 500: boom$/,
    );
    await expect(make(401, "", true).rerank("q", one, 1)).rejects.toThrow(/^the rerank service answered 401$/);
    await expect(make(200, "not json", true).rerank("q", one, 1)).rejects.toThrow("unreadable reply");
    await expect(make(200, { results: "no" }).rerank("q", one, 1)).rejects.toThrow(RerankError);
    const down = new HttpReranker({ url: "https://x", model: "m", fetch: () => Promise.reject(new Error("refused")) });
    await expect(down.rerank("q", one, 1)).rejects.toThrow("could not reach the rerank service");
    const slow = new HttpReranker({
      url: "https://x",
      model: "m",
      timeoutSeconds: 0.01,
      fetch: (_url, init) =>
        new Promise((_resolve, reject) => init!.signal!.addEventListener("abort", () => reject(init!.signal!.reason))),
    });
    await expect(slow.rerank("q", one, 1)).rejects.toThrow("took longer than 0.01 seconds");
  });

  it("keeps the fused order, with one log line, when the reranker's reply can't be used", async () => {
    const warnings: string[] = [];
    setLogger({ debug() {}, info() {}, warn: (m: string) => warnings.push(m), error() {} });
    const scripted = (results: unknown): Reranker => ({ rerank: () => Promise.resolve(results as RerankResult[]) });
    const index = new PageIndex(":memory:");
    await index.put("d", "T", ["rent rent", "rent and more words"]);
    const fused = await index.search("rent", 2);
    for (const [results, error] of [
      ["nope", "no list of results"],
      [[{ index: true, score: 1 }], "not one of the candidates"],
      [[{ index: 1.5, score: 1 }], "not one of the candidates"],
      [[{ index: 0, score: Number.NaN }], "score that is not a number"],
      [[{ index: 0, score: "1" }], "score that is not a number"],
    ] as const) {
      warnings.length = 0;
      expect(await index.search("rent", 2, { reranker: scripted(results) })).toEqual(fused);
      expect(warnings).toHaveLength(1);
      expect(warnings[0]).toContain(error);
    }
    const both = [
      { index: 1, score: 3 },
      { index: 1, score: 2 },
      { index: 0, score: 2.5 },
    ];
    expect(await index.search("rent", 2, { reranker: scripted(both) })).toEqual([...fused].reverse());
    index.close();
  });
});

const hasSqliteVec = (() => {
  try {
    (createRequire(import.meta.url)("sqlite-vec") as { getLoadablePath(): string }).getLoadablePath();
    return true;
  } catch {
    return false;
  }
})();

/** Vectors from a text's first word, so texts that share it tie; `zero` is all zeros. */
class Seeded implements Embedder {
  constructor(
    public model = "seeded",
    private readonly dim = 8,
  ) {}
  embed = (texts: string[]) =>
    Promise.resolve(
      texts.map((t) => {
        const word = t.split(" ")[0]!;
        if (word === "zero") return Array.from({ length: this.dim }, () => 0);
        let seed = [...word].reduce((h, c) => (h * 31 + c.charCodeAt(0)) >>> 0, 7);
        return Array.from({ length: this.dim }, () => {
          seed = (seed * 1103515245 + 12345) >>> 0;
          return seed / 2 ** 31 - 1;
        });
      }),
    );
}

describe.skipIf(!hasSqliteVec)("sqlite-vec index", () => {
  const pages = (doc: number) =>
    Array.from({ length: 30 }, (_, i) => (i % 7 === 0 ? `same ${doc}` : i === 3 ? "zero" : `p${doc}x${i} text`));
  const queries = ["q1 zz", "q2 zz", "same zz", "p3x5 zz", "zero zz"];

  async function expectSame(a: PageIndex, b: PageIndex): Promise<void> {
    for (const q of queries) {
      for (const limit of [1, 5, 12, 60]) expect(await a.search(q, limit)).toEqual(await b.search(q, limit));
    }
  }

  it("ranks pages as brute force does, through the index, and catches up with other writers", async () => {
    const path = join(dir, "vec.db");
    const embedder = new Seeded();
    const plain = new PageIndex(path, { embedder });
    for (let d = 1; d <= 6; d++) await plain.put(`d${d}`, "T", pages(d));
    const indexed = new PageIndex(path, { embedder, vectorIndex: "sqlite-vec" });
    expect(indexed.vectorIndex).toBe("sqlite-vec");
    expect(plain.vectorIndex).toBe("none");
    const prepare = vi.spyOn(DatabaseSync.prototype, "prepare");
    expect(await indexed.search("q1 zz", 3)).toHaveLength(3);
    const sql = prepare.mock.calls.map(([s]) => s);
    prepare.mockRestore();
    expect(sql.some((s) => s.includes("embedding MATCH"))).toBe(true);
    expect(sql.filter((s) => s.includes("SELECT id, vector")).every((s) => s.includes("json_each"))).toBe(true);
    await expectSame(indexed, plain);
    await plain.put("d2", "T", ["fresh text", "zero"]);
    plain.remove("d3");
    await indexed.put("d7", "T", pages(7));
    await expectSame(indexed, plain);
    const other = new PageIndex(path, { embedder: new Seeded("other", 4), vectorIndex: "sqlite-vec" });
    await other.put("d8", "T", ["p8 text", "q1 text"]);
    expect((await other.search("q1 zz", 2)).map((h) => h.page)).toEqual([2, 1]);
    await expectSame(indexed, plain);
    expect(await other.reembed()).toBeGreaterThan(0);
    const otherPlain = new PageIndex(path, { embedder: new Seeded("other", 4) });
    await expectSame(other, otherPlain);
    for (const s of [plain, indexed, other, otherPlain]) s.close();
  });

  it("ranks memories as brute force does, by scope and type", async () => {
    const path = join(dir, "mem.db");
    const embedder = new Seeded();
    const plain = new SqliteMemoryStore(path, { embedder });
    const indexed = new SqliteMemoryStore(path, { embedder, vectorIndex: "sqlite-vec" });
    for (const scope of ["a", "b"]) {
      await indexed.put(
        scope,
        Array.from({ length: 40 }, (_, i) => ({
          key: `k${i}`,
          type: ["fact", "pref", "task"][i % 3]!,
          content: i % 9 === 0 ? `same ${i}` : `m${i}${scope} note`,
        })),
      );
    }
    await plain.put("a", [{ key: "k1", type: "task", content: "same again" }]);
    await plain.delete("b", "k2");
    for (const scope of ["a", "b"]) {
      for (const types of [undefined, ["fact"], ["pref", "task"]]) {
        for (const limit of [1, 6, 30]) {
          for (const q of ["q1 zz", "same zz", "m4a zz"]) {
            const options = { types, limit };
            expect(await indexed.search(scope, q, options)).toEqual(await plain.search(scope, q, options));
          }
        }
      }
    }
    plain.close();
    indexed.close();
  });
});

describe("vectorIndex", () => {
  it("refuses an unknown index", () => {
    expect(() => new PageIndex(":memory:", { vectorIndex: "faiss" as never })).toThrow('unknown vector index: "faiss"');
  });

  it("falls back to brute force with one log line when the extension can't load", async () => {
    const warnings: string[] = [];
    setLogger({ debug() {}, info() {}, warn: (m: string) => warnings.push(m), error() {} });
    const load = vi.spyOn(DatabaseSync.prototype, "loadExtension").mockImplementation(() => {
      throw new Error("no extensions here");
    });
    const index = new PageIndex(":memory:", { embedder: new Seeded(), vectorIndex: "sqlite-vec" });
    load.mockRestore();
    expect(index.vectorIndex).toBe("none");
    expect(warnings).toEqual([
      "search: the sqlite-vec index is unavailable; ranking by brute force: Error: no extensions here",
    ]);
    await index.put("d", "T", ["p1 a", "p2 b"]);
    expect((await index.search("p1 zz", 1)).map((h) => h.page)).toEqual([1]);
    index.close();
  });
});
