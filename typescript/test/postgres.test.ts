import { randomUUID } from "node:crypto";
import { resolve } from "node:path";

import { AIMessage, type BaseMessage, HumanMessage } from "@langchain/core/messages";
import pg from "pg";
import { afterAll, beforeAll, describe, expect, it } from "vitest";

import { loadCases, runCase } from "../src/conformance/index.js";
import { createAgentRuntime } from "../src/graph.js";
import { FORMAT, toJson } from "../src/messages.js";
import { PostgresResultStore, type StoredResult } from "../src/results.js";
import { Resume } from "../src/runtime.js";
import { SCHEMA_VERSION, SchemaTooNew, setupSchema } from "../src/schema.js";
import {
  DONE,
  INBOX_ENTRY_LIMIT,
  INBOX_LIMIT,
  InboxEntryTooLarge,
  InboxFull,
  PostgresThreadStore,
  RUNNING,
  RunInfo,
} from "../src/threads.js";
import { askHost, askReply, PYTHON, PYTHON_SCRIPT, python } from "./support/python.js";

const DSN = process.env.AGENTRUNTIME_TEST_DSN;

function schemaName(prefix: string): string {
  return `${prefix}_${randomUUID().replace(/-/g, "").slice(0, 10)}`;
}

function scopedPool(schema: string, max = 10): pg.Pool {
  return new pg.Pool({ connectionString: DSN, options: `-c search_path=${schema}`, max });
}

async function withFreshSchema<T>(run: (pool: pg.Pool, schema: string) => Promise<T>): Promise<T> {
  const admin = new pg.Pool({ connectionString: DSN, max: 1 });
  const schema = schemaName("ts_fresh");
  await admin.query(`CREATE SCHEMA ${schema}`);
  const pool = scopedPool(schema);
  try {
    return await run(pool, schema);
  } finally {
    await pool.end();
    await admin.query(`DROP SCHEMA ${schema} CASCADE`);
    await admin.end();
  }
}

async function columns(pool: pg.Pool, table: string): Promise<Set<string>> {
  const { rows } = await pool.query(
    "SELECT column_name FROM information_schema.columns WHERE table_name = $1 AND table_schema = current_schema()",
    [table],
  );
  return new Set(rows.map((r: { column_name: string }) => r.column_name));
}

function stored(fields: Partial<StoredResult> & Pick<StoredResult, "ref" | "tool" | "content">): StoredResult {
  return { args: {}, digest: null, createdAt: new Date(), parts: null, ...fields };
}

function running(id: string, owner: string, extra: Partial<ConstructorParameters<typeof RunInfo>[0]> = {}) {
  return new RunInfo({ id, owner, state: RUNNING, startedAt: Date.now() / 1000, ...extra });
}

describe.skipIf(!DSN)("Postgres stores", () => {
  const schema = schemaName("ts_engine");
  let admin: pg.Pool;
  let pool: pg.Pool;
  let store: PostgresThreadStore;
  let results: PostgresResultStore;

  beforeAll(async () => {
    admin = new pg.Pool({ connectionString: DSN, max: 1 });
    await admin.query(`CREATE SCHEMA ${schema}`);
    pool = scopedPool(schema, 20);
    store = new PostgresThreadStore(pool);
    results = new PostgresResultStore(pool);
    await store.setup();
    await results.setup();
  });

  afterAll(async () => {
    await pool?.end();
    await admin?.query(`DROP SCHEMA IF EXISTS ${schema} CASCADE`);
    await admin?.end();
  });

  describe("schema", () => {
    it("a fresh database gets every table once", async () => {
      await withFreshSchema(async (fresh) => {
        expect(await setupSchema(fresh)).toBe(SCHEMA_VERSION);
        expect(await setupSchema(fresh)).toBe(SCHEMA_VERSION);
        const { rows } = await fresh.query("SELECT version FROM agent_engine_schema ORDER BY version");
        expect(rows.map((r: { version: number }) => r.version)).toEqual(
          Array.from({ length: SCHEMA_VERSION }, (_, i) => i + 1),
        );
        const threads = await columns(fresh, "agent_threads");
        for (const c of ["thread_id", "version", "document", "run", "inbox"]) expect(threads.has(c)).toBe(true);
        expect(await columns(fresh, "agent_runtimes")).toEqual(new Set(["owner", "expires_at"]));
        expect((await columns(fresh, "agent_tool_results")).has("parts")).toBe(true);
      });
    });

    it("tables from before the schema steps are brought up to date", async () => {
      await withFreshSchema(async (fresh) => {
        await fresh.query(`
          CREATE TABLE agent_threads (
              thread_id text PRIMARY KEY, version bigint NOT NULL,
              document jsonb NOT NULL, updated_at timestamptz NOT NULL DEFAULT now()
          );
          INSERT INTO agent_threads (thread_id, version, document) VALUES ('t', 3, '{}');
          CREATE TABLE agent_tool_results (
              thread_id text NOT NULL, ref text NOT NULL, tool text NOT NULL,
              args jsonb NOT NULL, content text NOT NULL, digest text,
              created_at timestamptz NOT NULL DEFAULT now(), PRIMARY KEY (thread_id, ref)
          );
        `);
        await setupSchema(fresh);
        const threads = await columns(fresh, "agent_threads");
        expect(threads.has("run") && threads.has("inbox")).toBe(true);
        expect((await columns(fresh, "agent_tool_results")).has("parts")).toBe(true);
        const { rows } = await fresh.query("SELECT version, inbox FROM agent_threads");
        expect(rows.map((r: { version: string; inbox: unknown }) => [Number(r.version), r.inbox])).toEqual([[3, []]]);
      });
    });

    it("an older engine runs on a database a newer one extended", async () => {
      await withFreshSchema(async (fresh) => {
        await setupSchema(fresh);
        await fresh.query("INSERT INTO agent_engine_schema (version) VALUES ($1)", [SCHEMA_VERSION + 1]);
        expect(await setupSchema(fresh)).toBe(SCHEMA_VERSION + 1);
      });
    });

    it("an older engine refuses a database it cannot run on", async () => {
      await withFreshSchema(async (fresh) => {
        await setupSchema(fresh);
        const newer = SCHEMA_VERSION + 1;
        await fresh.query("INSERT INTO agent_engine_schema (version, needs) VALUES ($1, $2)", [newer, newer]);
        await expect(setupSchema(fresh)).rejects.toBeInstanceOf(SchemaTooNew);
      });
    });

    it("processes starting together set up a fresh database once", async () => {
      await withFreshSchema(async (_fresh, fresh) => {
        const pools = Array.from({ length: 5 }, () => scopedPool(fresh, 2));
        try {
          await Promise.all(
            pools.map(async (p) => {
              await new PostgresThreadStore(p).setup();
              await new PostgresResultStore(p).setup();
            }),
          );
        } finally {
          await Promise.all(pools.map((p) => p.end()));
        }
      });
    });
  });

  describe("result store", () => {
    it("saves, gets, digests and deletes", async () => {
      const thread = `test-${randomUUID()}`;
      await store.save(thread, '{"values": {"messages": []}}', 1);
      try {
        await results.save(thread, stored({ ref: "c1", tool: "search", args: { q: "x" }, content: "text" }));
        await results.save(thread, stored({ ref: "c1", tool: "search", args: { q: "x" }, content: "newer" }));
        await results.setDigest(thread, "c1", "a digest");
        const got = await results.get(thread, "c1");
        expect([got?.tool, got?.args, got?.content, got?.digest]).toEqual(["search", { q: "x" }, "newer", "a digest"]);
        expect(await results.digests(thread, ["c1", "missing"])).toEqual(new Map([["c1", "a digest"]]));
        expect(await results.get(thread, "missing")).toBeNull();
      } finally {
        await results.deleteThread(thread);
        await store.delete(thread);
      }
      expect(await results.get(thread, "c1")).toBeNull();
    });

    it("content parts with images round trip", async () => {
      const parts = [
        { type: "text", text: "[Document 2, Page 1]\nSite photo." },
        { type: "image_url", image_url: { url: "data:image/png;base64,iVBORw0KGgo=" } },
      ];
      const thread = `test-${randomUUID()}`;
      await store.save(thread, '{"values": {"messages": []}}', 1);
      try {
        await results.save(thread, stored({ ref: "p1", tool: "read_page_images", content: "x", parts }));
        expect((await results.get(thread, "p1"))?.parts).toEqual(parts);
      } finally {
        await results.deleteThread(thread);
        await store.delete(thread);
      }
    });
  });

  describe("thread store", () => {
    it("claims and the inbox hold under concurrency", async () => {
      const thread = `lifecycle-${randomUUID()}`;
      try {
        const runs = Array.from({ length: 10 }, (_, i) => running(`r${i}`, `p${i}`));
        const claimed = await Promise.all(runs.map((r) => store.claim(thread, r)));
        expect(claimed.filter(Boolean)).toHaveLength(1);
        const holder = runs[claimed.indexOf(true)]!;
        expect((await store.runOf(thread))?.id).toBe(holder.id);
        expect(await store.load(thread)).toEqual([{ format: FORMAT, values: { messages: [] } }, 0]);

        const taken: Record<string, unknown>[] = [];
        const takeSome = async () => {
          for (let i = 0; i < 20; i++) {
            taken.push(...(await store.take(thread)));
            await new Promise((r) => setImmediate(r));
          }
        };
        const send = async (n: number) => {
          try {
            return (await store.enqueue(thread, { n })) ? n : null;
          } catch (error) {
            if (error instanceof InboxFull) return null;
            throw error;
          }
        };
        const [sent] = await Promise.all([
          Promise.all(Array.from({ length: 100 }, (_, n) => send(n))),
          takeSome(),
          takeSome(),
        ]);
        taken.push(...(await store.take(thread)));
        const accepted = sent.filter((n): n is number => n !== null);
        expect(taken.map((e) => e.n as number).sort((a, b) => a - b)).toEqual(accepted);
        expect(accepted.length).toBeGreaterThanOrEqual(INBOX_LIMIT);

        await store.enqueue(thread, { n: "late" });
        const done = holder.with({ state: DONE });
        expect(await store.end(thread, done)).toBe(false);
        expect(await store.take(thread)).toEqual([{ n: "late" }]);
        expect(await store.end(thread, done)).toBe(true);
        expect(await store.enqueue(thread, { n: "after" })).toBeNull();
        expect(await store.end(thread, holder.with({ id: "other" }))).toBe(false);

        const dead = running("r-new", "p-new");
        expect(await store.claim(thread, dead)).toBe(true);
        const replacement = running("r-next", "p-next");
        expect(await store.claim(thread, replacement)).toBe(false);
        const stale = running("r-new", "p-old");
        expect(await store.claim(thread, replacement, { replacing: stale })).toBe(false);
        expect(await store.claim(thread, replacement, { replacing: dead })).toBe(true);
      } finally {
        await store.delete(thread);
      }
    });

    it("fences a superseded run's writes and keeps a stop", async () => {
      const thread = `fence-${randomUUID()}`;
      try {
        const r1 = running("r1", "a");
        expect(await store.claim(thread, r1)).toBe(true);
        expect(await store.requestStop(thread, "r1")).toBe(true);
        expect(await store.claim(thread, r1)).toBe(true);
        expect((await store.runOf(thread))?.stop).toBe(true);

        await store.save(thread, '{"values": {"messages": []}, "n": 1}', 1, "r1");
        const r2 = running("r2", "b");
        expect(await store.claim(thread, r2, { replacing: await store.runOf(thread) })).toBe(true);
        await store.save(thread, '{"values": {"messages": []}, "n": 2}', 2, "r1");
        await store.saveProgress(thread, '{"done": {}}', "tools", 3, "r1");
        expect(await store.load(thread)).toEqual([{ values: { messages: [] }, n: 1 }, 1]);
        await store.enqueue(thread, { m: 1 }, "r2");
        expect(await store.enqueue(thread, { m: 2 }, "r1")).toBeNull();
        expect(await store.take(thread, "r1")).toEqual([]);
        expect(await store.take(thread, "r2")).toEqual([{ m: 1 }]);
      } finally {
        await store.delete(thread);
      }
    });

    it("keeps a stop when a run is handed off", async () => {
      const thread = `handoff-${randomUUID()}`;
      try {
        const run = running("r1", "a", { began: true });
        expect(await store.claim(thread, run)).toBe(true);
        expect(await store.requestStop(thread, "r1")).toBe(true);
        expect(await store.end(thread, run.with({ handedOff: true }))).toBe(true);
        const after = await store.runOf(thread);
        expect([after?.stop, after?.handedOff, after?.began]).toEqual([true, true, true]);
      } finally {
        await store.delete(thread);
      }
    });

    it("leases expire and their runs become orphans", async () => {
      const thread = `lease-${randomUUID()}`;
      const owner = `pod-${randomUUID()}`;
      try {
        await store.claim(thread, running("r1", owner));
        expect((await store.orphans(1000)).map(([t]) => t)).toContain(thread);
        await store.renewLease(owner, 0.3);
        expect(await store.leaseAlive(owner)).toBe(true);
        expect((await store.orphans(1000)).map(([t]) => t)).not.toContain(thread);
        await new Promise((r) => setTimeout(r, 400));
        expect(await store.leaseAlive(owner)).toBe(false);
        const orphaned = new Map(await store.orphans(1000));
        expect(orphaned.get(thread)?.id).toBe("r1");

        const adopted = running("r1", "pod-b", { takeovers: 1 });
        expect(await store.claim(thread, adopted)).toBe(false);
        expect(await store.claim(thread, adopted, { replacing: orphaned.get(thread)! })).toBe(true);
        expect(await store.claim(thread, adopted.with({ owner: "pod-c" }), { replacing: orphaned.get(thread)! })).toBe(
          false,
        );
        expect(await store.claim(thread, running("r1", "pod-b"))).toBe(true);
        expect((await store.runOf(thread))?.takeovers).toBe(1);
      } finally {
        await store.endLease(owner);
        await store.delete(thread);
      }
    });

    it("deleted threads stay deleted and inboxes are bounded", async () => {
      const thread = `review-${randomUUID()}`;
      try {
        expect(await store.claim(thread, running("r1", "a"))).toBe(true);
        await expect(
          store.enqueue(thread, { id: "big", message: "m".repeat(INBOX_ENTRY_LIMIT) }),
        ).rejects.toBeInstanceOf(InboxEntryTooLarge);
        for (let i = 0; i < INBOX_LIMIT; i++)
          expect(await store.enqueue(thread, { id: String(i), message: "m" })).not.toBeNull();
        await expect(store.enqueue(thread, { id: "x", message: "m" })).rejects.toBeInstanceOf(InboxFull);
        expect(await store.save(thread, '{"values": {"messages": []}}', 1, "r1", "a")).not.toBeNull();

        await store.delete(thread);
        expect(await store.save(thread, '{"values": {"messages": []}}', 2, "r1", "a")).toBeNull();
        expect(await store.load(thread)).toBeNull();
        await results.save(thread, stored({ ref: "x", tool: "search", content: "case text" }));
        expect(await results.get(thread, "x")).toBeNull();
      } finally {
        await store.delete(thread);
        await results.deleteThread(thread);
      }
    });

    it("watches and renews a run", async () => {
      const thread = `engine-jobs-${randomUUID()}`;
      try {
        expect(await store.claim(thread, new RunInfo({ id: "r1", owner: "pod-a", state: RUNNING, startedAt: 1 }))).toBe(
          true,
        );
        await store.enqueue(thread, { id: "i1", message: "hi" }, "r1");
        const [current, waiting] = await store.watch(thread);
        expect([current?.id, waiting]).toEqual(["r1", 1]);
        expect(
          await store.renewRun(thread, new RunInfo({ id: "r1", owner: "pod-a", state: RUNNING, startedAt: 99 })),
        ).toBe(true);
        expect((await store.runOf(thread))?.startedAt).toBe(99);
        expect(
          await store.renewRun(thread, new RunInfo({ id: "r1", owner: "pod-b", state: RUNNING, startedAt: 5 })),
        ).toBe(false);
        await store.requestStop(thread, "r1");
        expect((await store.watch(thread))[0]?.stop).toBe(true);
        await store.delete(thread);
        expect(await store.watch(thread)).toEqual([null, 0]);
      } finally {
        await store.delete(thread);
      }
    });

    it("runs a turn that pauses, and its resume, on Postgres", async () => {
      const thread = `engine-${randomUUID()}`;
      try {
        const { host } = askHost([askReply(), new AIMessage("ok")]);
        const runtime = createAgentRuntime(store, { host });
        const config = { configurable: { thread_id: thread } };
        await runtime.invoke({ messages: [new HumanMessage("Q")] }, config);
        expect((await runtime.getState(config)).pending?.value).toEqual({
          type: "input_request",
          prompt: "Which lease?",
        });
        const values = await runtime.invoke(new Resume("fine"), config);
        expect((values.messages as BaseMessage[]).at(-1)?.content).toBe("ok");
        expect((await runtime.getState(config)).version).toBeGreaterThanOrEqual(5);
        await store.delete(thread);
        expect(await store.load(thread)).toBeNull();
      } finally {
        await store.delete(thread);
      }
    });
  });

  describe("conformance cases on Postgres", () => {
    const dir = process.env.AGENTRUNTIME_CASES ?? resolve(import.meta.dirname, "../../conformance/cases");
    for (const [name, c] of loadCases(dir)) {
      it(name, async () => {
        await store.delete("t");
        await results.deleteThread("t");
        expect(await runCase(c, { threads: store, results })).toEqual(c.expect);
      });
    }
  });

  describe.skipIf(!PYTHON)("threads shared with the Python engine on Postgres", () => {
    const messagesOf = (rows: Record<string, unknown>[]) => rows.map(({ id: _id, ...rest }) => rest);
    const expected = [
      { role: "user", content: "Q" },
      { role: "assistant", content: "", tool_calls: [{ id: "q1", name: "ask", args: { question: "Which lease?" } }] },
      { role: "tool", content: "User said: 2023", name: "ask", tool_call_id: "q1" },
      { role: "assistant", content: "The 2023 lease." },
    ];

    it("TypeScript resumes a thread Python paused", async () => {
      const thread = `py-to-ts-${randomUUID()}`;
      try {
        const pause = JSON.parse(python(PYTHON_SCRIPT, "pg-pause", DSN!, schema, thread)) as unknown;
        expect(pause).toEqual({ type: "input_request", prompt: "Which lease?" });
        const { host } = askHost([new AIMessage("The 2023 lease.")]);
        const runtime = createAgentRuntime(store, { host, owner: "typescript-runtime" });
        const config = { configurable: { thread_id: thread, run_id: "ts-resume" } };
        const values = await runtime.invoke(new Resume("2023"), config);
        expect(messagesOf((values.messages as BaseMessage[]).map((m) => ({ ...toJson(m) })))).toEqual(expected);
        expect((await store.runOf(thread))?.state).toBe(DONE);
      } finally {
        await store.delete(thread);
      }
    });

    it("Python resumes a thread TypeScript paused", async () => {
      const thread = `ts-to-py-${randomUUID()}`;
      try {
        const { host } = askHost([askReply()]);
        const runtime = createAgentRuntime(store, { host, owner: "typescript-runtime" });
        const config = { configurable: { thread_id: thread, run_id: "ts-pause" } };
        await runtime.invoke({ messages: [new HumanMessage("Q")] }, config);
        expect((await store.runOf(thread))?.state).toBe("paused");
        const written = JSON.parse(python(PYTHON_SCRIPT, "pg-resume", DSN!, schema, thread)) as Record<
          string,
          unknown
        >[];
        expect(messagesOf(written)).toEqual(expected);
        const after = await runtime.getState(config);
        expect(messagesOf((after.values.messages as BaseMessage[]).map((m) => ({ ...toJson(m) })))).toEqual(expected);
        expect((await store.runOf(thread))?.state).toBe(DONE);
      } finally {
        await store.delete(thread);
      }
    });
  });
});
