// Long-term memories: a store kept per scope, and the tools that read and write it (SPEC §26).

import { tool } from "@langchain/core/tools";
import { z } from "zod";

import type { Configurable } from "./context.js";
import { type EngineTool, type FinishedTurn, ToolPolicy, type ToolRequest } from "./host.js";
import { log } from "./log.js";
import { DEFAULT_KINDS, memoryKey } from "./memory-extract.js";
import { ToolModule } from "./modules.js";
import { inTransaction, type PgPool, query } from "./pg.js";
import { pyLen, pyStrip } from "./py.js";

export const MEMORY_MODULE = "memory";
export const RECALL_TOOL = "recall_memory";
export const STORE_TOOL = "store_memory";
export const MAX_RECALL = 20;
export const MAX_MEMORY_CHARS = 2000;
export const NO_MEMORIES = "No relevant memories found.";
export const MEMORY_CONTEXT_HEADING = "## What you remember";
export const MEMORY_CONTEXT_LIMIT = 30;
export const MEMORY_TABLE = "agent_memory_entries";
/** Cosine similarity from which a new memory counts as one already kept. */
export const DUPLICATE_SIMILARITY = 0.9;
/** How many of the closest kept memories a new one is compared with. */
export const DUPLICATE_CANDIDATES = 5;

export type Scope = (configurable: Configurable) => string | null | undefined;
export type Embed = (texts: string[]) => Promise<number[][]>;
export type Kinds = Readonly<Record<string, string>>;

export interface NewMemory {
  key: string;
  type: string;
  content: string;
}

/** Times as ISO 8601 text. */
export interface MemoryEntry extends NewMemory {
  created_at: string;
  updated_at: string;
}

export interface SearchOptions {
  types?: readonly string[] | null;
  limit?: number;
}

export interface MemoryStore {
  /** A key already there gets the new type and content. */
  put(scope: string, memories: readonly NewMemory[]): Promise<void>;
  /** The entries that best match `query`, best first; a blank query lists the newest. */
  search(scope: string, query: string, options?: SearchOptions): Promise<MemoryEntry[]>;
  /** Newest first. */
  list(scope: string, options?: { limit?: number; offset?: number }): Promise<MemoryEntry[]>;
  get(scope: string, key: string): Promise<MemoryEntry | null>;
  delete(scope: string, key: string): Promise<boolean>;
  deleteScope(scope: string): Promise<number>;
}

export function words(text: string): Set<string> {
  return new Set(text.toLowerCase().match(/[\p{L}\p{N}_]+/gu) ?? []);
}

interface Held extends MemoryEntry {
  order: number;
}

function publicEntry(entry: Held): MemoryEntry {
  const { order: _order, ...rest } = entry;
  return rest;
}

/** Memories in this process. Search ranks by how many of the query's words an entry has. */
export class InMemoryMemoryStore implements MemoryStore {
  private readonly scopes = new Map<string, Map<string, Held>>();
  private order = 0;

  put(scope: string, memories: readonly NewMemory[]): Promise<void> {
    let entries = this.scopes.get(scope);
    if (!entries) {
      entries = new Map();
      this.scopes.set(scope, entries);
    }
    for (const memory of memories) {
      const now = new Date().toISOString();
      const old = entries.get(memory.key);
      entries.delete(memory.key);
      entries.set(memory.key, {
        key: memory.key,
        type: memory.type,
        content: memory.content,
        created_at: old ? old.created_at : now,
        updated_at: now,
        order: this.order++,
      });
    }
    return Promise.resolve();
  }

  private newest(scope: string): Held[] {
    return [...(this.scopes.get(scope)?.values() ?? [])].sort((a, b) => b.order - a.order);
  }

  search(scope: string, text: string, options: SearchOptions = {}): Promise<MemoryEntry[]> {
    const types = options.types?.length ? new Set(options.types) : null;
    let entries = this.newest(scope).filter((e) => !types || types.has(e.type));
    const wanted = words(text);
    if (wanted.size) {
      entries = entries
        .map((e) => {
          const have = words(e.content);
          return { e, score: [...wanted].filter((w) => have.has(w)).length };
        })
        .filter((s) => s.score > 0)
        .sort((a, b) => b.score - a.score)
        .map((s) => s.e);
    }
    return Promise.resolve(entries.slice(0, options.limit ?? 5).map(publicEntry));
  }

  list(scope: string, options: { limit?: number; offset?: number } = {}): Promise<MemoryEntry[]> {
    const offset = options.offset ?? 0;
    return Promise.resolve(
      this.newest(scope)
        .slice(offset, offset + (options.limit ?? 100))
        .map(publicEntry),
    );
  }

  get(scope: string, key: string): Promise<MemoryEntry | null> {
    const entry = this.scopes.get(scope)?.get(key);
    return Promise.resolve(entry ? publicEntry(entry) : null);
  }

  delete(scope: string, key: string): Promise<boolean> {
    return Promise.resolve(this.scopes.get(scope)?.delete(key) ?? false);
  }

  deleteScope(scope: string): Promise<number> {
    const count = this.scopes.get(scope)?.size ?? 0;
    this.scopes.delete(scope);
    return Promise.resolve(count);
  }
}

function vectorText(values: readonly number[]): string {
  return `[${values.map((x) => String(Number(x))).join(",")}]`;
}

const COLUMNS = "key, type, content, created_at, updated_at";

function iso(value: unknown): string {
  return value instanceof Date ? value.toISOString() : String(value);
}

function row(r: Record<string, unknown>): MemoryEntry {
  return {
    key: r.key as string,
    type: r.type as string,
    content: r.content as string,
    created_at: iso(r.created_at),
    updated_at: iso(r.updated_at),
  };
}

/**
 * Memories in Postgres with pgvector; a query is ranked by embedding distance. `embed(texts)` returns one
 * vector per text. Rows embedded with vectors of another length (another embedding model) are left out of
 * searches until they are written again.
 */
export class PostgresMemoryStore implements MemoryStore {
  constructor(
    private readonly pool: PgPool,
    private readonly embed: Embed,
  ) {}

  async setup(): Promise<void> {
    await inTransaction(this.pool, async (client) => {
      await client.query("SELECT pg_advisory_xact_lock(hashtext('agent_engine.setup'))");
      const { rows } = await client.query("SELECT to_regtype('vector') AS found");
      if (rows[0]!.found === null) await client.query("CREATE EXTENSION IF NOT EXISTS vector");
      await client.query(`
        CREATE TABLE IF NOT EXISTS ${MEMORY_TABLE} (
            scope text NOT NULL,
            key text NOT NULL,
            type text NOT NULL,
            content text NOT NULL,
            embedding vector,
            created_at timestamptz NOT NULL DEFAULT now(),
            updated_at timestamptz NOT NULL DEFAULT now(),
            PRIMARY KEY (scope, key)
        )
        `);
    });
  }

  async put(scope: string, memories: readonly NewMemory[]): Promise<void> {
    if (!memories.length) return;
    const vectors = await this.embed(memories.map((m) => m.content));
    for (const [i, m] of memories.entries()) {
      await query(
        this.pool,
        `INSERT INTO ${MEMORY_TABLE} (scope, key, type, content, embedding)
         VALUES (%(scope)s, %(key)s, %(type)s, %(content)s, %(embedding)s::vector)
         ON CONFLICT (scope, key) DO UPDATE
         SET type = EXCLUDED.type, content = EXCLUDED.content,
             embedding = EXCLUDED.embedding, updated_at = now()`,
        { scope, key: m.key, type: m.type, content: m.content, embedding: vectorText(vectors[i]!) },
      );
    }
  }

  async search(scope: string, text: string, options: SearchOptions = {}): Promise<MemoryEntry[]> {
    const types = options.types?.length ? [...options.types] : null;
    const limit = options.limit ?? 5;
    const filter = "scope = %(scope)s AND (%(types)s::text[] IS NULL OR type = ANY(%(types)s::text[]))";
    if (!pyStrip(text)) {
      const rows = await query(
        this.pool,
        `SELECT ${COLUMNS} FROM ${MEMORY_TABLE} WHERE ${filter} ORDER BY updated_at DESC, key LIMIT %(limit)s`,
        { scope, types, limit },
      );
      return rows.map(row);
    }
    const vector = (await this.embed([text]))[0]!;
    const rows = await query(
      this.pool,
      `SELECT ${COLUMNS} FROM ${MEMORY_TABLE} WHERE ${filter}
       AND embedding IS NOT NULL AND vector_dims(embedding) = %(dims)s
       ORDER BY embedding <=> %(vector)s::vector, key LIMIT %(limit)s`,
      { scope, types, dims: vector.length, vector: vectorText(vector), limit },
    );
    return rows.map(row);
  }

  async list(scope: string, options: { limit?: number; offset?: number } = {}): Promise<MemoryEntry[]> {
    const rows = await query(
      this.pool,
      `SELECT ${COLUMNS} FROM ${MEMORY_TABLE} WHERE scope = %(scope)s
       ORDER BY updated_at DESC, key LIMIT %(limit)s OFFSET %(offset)s`,
      { scope, limit: options.limit ?? 100, offset: options.offset ?? 0 },
    );
    return rows.map(row);
  }

  async get(scope: string, key: string): Promise<MemoryEntry | null> {
    const rows = await query(
      this.pool,
      `SELECT ${COLUMNS} FROM ${MEMORY_TABLE} WHERE scope = %(scope)s AND key = %(key)s`,
      { scope, key },
    );
    return rows.length ? row(rows[0]!) : null;
  }

  async delete(scope: string, key: string): Promise<boolean> {
    const rows = await query(
      this.pool,
      `DELETE FROM ${MEMORY_TABLE} WHERE scope = %(scope)s AND key = %(key)s RETURNING key`,
      { scope, key },
    );
    return rows.length > 0;
  }

  async deleteScope(scope: string): Promise<number> {
    const rows = await query(this.pool, `DELETE FROM ${MEMORY_TABLE} WHERE scope = %(scope)s RETURNING key`, {
      scope,
    });
    return rows.length;
  }
}

function kindsText(kinds: Kinds): string {
  return Object.entries(kinds)
    .map(([name, about]) => `- ${name}: ${about}`)
    .join("\n");
}

export function recallDescription(kinds: Kinds): string {
  return (
    "Search the memories kept from earlier conversations. Search them when the user refers " +
    "to earlier work or to something they told you before, and before asking the user for " +
    "something they may already have said. memory_types narrows the search to some of " +
    "these types:\n" +
    kindsText(kinds)
  );
}

export function storeDescription(kinds: Kinds): string {
  return (
    "Keep a memory for later conversations: one thing worth keeping, written so that it " +
    "makes sense on its own. Keep what took work to establish or what the user told you, " +
    "not what a document already says plainly. Types:\n" +
    kindsText(kinds)
  );
}

export function formatMemories(entries: readonly { type: string; content: string }[]): string {
  if (!entries.length) return NO_MEMORIES;
  return entries.map((e) => `[${e.type}]\n${e.content}`).join("\n\n---\n\n");
}

/** The memories as a turn's memory context shows them; empty for none. */
export function formatMemoryContext(entries: readonly { type: string; content: string }[]): string {
  if (!entries.length) return "";
  return [MEMORY_CONTEXT_HEADING, "", ...entries.map((e) => `- [${e.type}] ${pyStrip(e.content)}`)].join("\n");
}

/** `formatMemoryContext` of the scope's memories that best match `query` (blank: the newest). */
export async function memoryContextBlock(
  store: MemoryStore | null | undefined,
  scope: string | null | undefined,
  query: string,
  limit = MEMORY_CONTEXT_LIMIT,
): Promise<string> {
  if (!store || scope === null || scope === undefined) return "";
  return formatMemoryContext(await store.search(scope, query, { limit }));
}

interface RecallArgs {
  query: string;
  memory_types?: string[] | null;
  limit?: number | null;
}

export function createRecallTool(store: MemoryStore, scope: string, kinds: Kinds): EngineTool {
  return tool(
    async ({ query: text, memory_types, limit }: RecallArgs) => {
      const types = [...new Set((memory_types ?? []).map((t) => pyStrip(t).toLowerCase()).filter(Boolean))].sort();
      const count = Math.min(Math.max(Math.trunc(limit ?? 5), 1), MAX_RECALL);
      return formatMemories(await store.search(scope, text, { types: types.length ? types : null, limit: count }));
    },
    {
      name: RECALL_TOOL,
      description: recallDescription(kinds),
      schema: z.object({
        query: z.string().describe("What to look for."),
        memory_types: z.array(z.string()).nullish().describe("Only these types."),
        limit: z.number().int().nullish().describe(`How many memories, at most ${MAX_RECALL}.`),
      }),
    },
  ) as unknown as EngineTool;
}

export function createStoreTool(store: MemoryStore, scope: string, kinds: Kinds): EngineTool {
  return tool(
    async ({ content, memory_type }: { content: string; memory_type?: string | null }) => {
      const kind = pyStrip(memory_type ?? "fact").toLowerCase();
      if (!Object.hasOwn(kinds, kind)) {
        throw new Error(`Unknown memory type "${kind}". The types are: ${Object.keys(kinds).join(", ")}.`);
      }
      const text = pyStrip(content);
      if (!text) throw new Error("The memory is empty.");
      if (pyLen(text) > MAX_MEMORY_CHARS) {
        throw new Error(`A memory is limited to ${MAX_MEMORY_CHARS} characters; this one has ${pyLen(text)}.`);
      }
      await store.put(scope, [{ key: memoryKey(kind, text), type: kind, content: text }]);
      return `Stored the ${kind}.`;
    },
    {
      name: STORE_TOOL,
      description: storeDescription(kinds),
      schema: z.object({
        content: z.string().describe("The memory, on its own."),
        memory_type: z.string().nullish().describe("Its type."),
      }),
    },
  ) as unknown as EngineTool;
}

export interface MemoryModuleOptions {
  writable?: (configurable: Configurable) => boolean;
  kinds?: Kinds;
}

function storeOf(request: ToolRequest): MemoryStore | null {
  return (request.store as MemoryStore | null | undefined) ?? null;
}

/**
 * The `memory` module over the runtime's store (`ToolRequest.store`): `recall_memory`, and `store_memory`
 * when `writable`; off for a run without a store or a scope.
 */
export function memoryModule(scope: Scope, options: MemoryModuleOptions = {}): ToolModule {
  const writable = options.writable ?? (() => true);
  const kinds = options.kinds ?? DEFAULT_KINDS;
  return new ToolModule({
    name: MEMORY_MODULE,
    build: (request) => {
      const store = storeOf(request)!;
      const name = scope(request.configurable)!;
      const tools = [createRecallTool(store, name, kinds)];
      if (writable(request.configurable)) tools.push(createStoreTool(store, name, kinds));
      return tools;
    },
    policy: new ToolPolicy({ repeatFree: [RECALL_TOOL] }),
    when: (request) => storeOf(request) !== null && (scope(request.configurable) ?? null) !== null,
    context: (configurable, store, prompt) =>
      memoryContextBlock(store as MemoryStore | null | undefined, scope(configurable), prompt),
  });
}

export interface SaveOptions {
  /** With it, a new memory too close in meaning to a kept one is not written. */
  embed?: Embed | null;
  similarity?: number;
}

function cosine(a: readonly number[], b: readonly number[]): number {
  if (a.length !== b.length) return 0;
  let dot = 0;
  let na = 0;
  let nb = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i]! * b[i]!;
    na += a[i]! * a[i]!;
    nb += b[i]! * b[i]!;
  }
  return na && nb ? dot / (Math.sqrt(na) * Math.sqrt(nb)) : 0;
}

/** Whether `memory`, not yet kept under its key, means what a kept memory of `scope` already says. */
async function duplicate(
  store: MemoryStore,
  scope: string,
  memory: NewMemory,
  embed: Embed,
  similarity: number,
): Promise<boolean> {
  const near = (await store.search(scope, memory.content, { limit: DUPLICATE_CANDIDATES })).filter(
    (entry) => entry.key !== memory.key,
  );
  if (!near.length) return false;
  let vectors: number[][];
  try {
    vectors = await embed([memory.content, ...near.map((entry) => entry.content)]);
  } catch (error) {
    log.warn(`memories: embedding for the duplicate check failed: ${String(error)}`);
    return false;
  }
  const [mine, ...theirs] = vectors;
  return !!mine && theirs.some((vector) => cosine(mine, vector) >= similarity);
}

/**
 * A `MemoryExtractor` `save` that writes to `store`; nothing for a run without a scope. With
 * `embed`, a memory whose key isn't kept yet is skipped when it is a near-duplicate of a kept one.
 */
export function saveMemories(
  store: MemoryStore,
  scope: Scope,
  options: SaveOptions = {},
): (configurable: Configurable, memories: NewMemory[]) => Promise<void> {
  const similarity = options.similarity ?? DUPLICATE_SIMILARITY;
  return async (configurable, memories) => {
    const name = scope(configurable) ?? null;
    if (name === null) return;
    const embed = options.embed;
    if (!embed) return store.put(name, memories);
    for (const memory of memories) {
      if (!(await store.get(name, memory.key)) && (await duplicate(store, name, memory, embed, similarity))) continue;
      await store.put(name, [memory]);
    }
  };
}

/**
 * A `MemoryExtractor` `known`: the scope's memories that best match the turn (the question and,
 * unless the turn read outside content, the answer).
 */
export function knownMemories(
  store: MemoryStore,
  scope: Scope,
): (turn: FinishedTurn, limit: number) => Promise<NewMemory[]> {
  return async (turn, limit) => {
    const name = scope(turn.configurable) ?? null;
    if (name === null) return [];
    const query = turn.contentSeen ? turn.question : `${turn.question}\n${turn.answer}`;
    return (await store.search(name, query, { limit })).map(({ key, type, content }) => ({ key, type, content }));
  };
}
