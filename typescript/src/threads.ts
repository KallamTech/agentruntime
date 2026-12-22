import { createHash } from "node:crypto";

import { FORMAT, fromJson, toJson } from "./messages.js";
import type { BaseMessage } from "@langchain/core/messages";
import { inTransaction, pgJson, query, type PgPool } from "./pg.js";
import { setupSchema } from "./schema.js";

/** Messages that may wait in a running run's inbox; one more raises InboxFull. */
export const INBOX_LIMIT = 20;
/** Bytes of an inbox entry as JSON; a larger one raises InboxEntryTooLarge. */
export const INBOX_ENTRY_LIMIT = 64 * 1024;

export class InboxFull extends Error {
  constructor(message: string) {
    super(message);
    this.name = "InboxFull";
  }
}

export class InboxEntryTooLarge extends Error {
  constructor(message: string) {
    super(message);
    this.name = "InboxEntryTooLarge";
  }
}

/** A thread document or run record in a shape this engine doesn't read. */
export class UnknownFormat extends Error {
  constructor(message: string) {
    super(message);
    this.name = "UnknownFormat";
  }
}

function encodedEntry(entry: InboxEntry): string {
  const encoded = JSON.stringify(entry);
  const size = Buffer.byteLength(encoded);
  if (size > INBOX_ENTRY_LIMIT) {
    throw new InboxEntryTooLarge(`inbox entry of ${size} bytes; the limit is ${INBOX_ENTRY_LIMIT}`);
  }
  return encoded;
}

function entryKey(entry: InboxEntry): string {
  return createHash("sha256").update(JSON.stringify(entry)).digest("hex");
}

export const RUNNING = "running";
export const PAUSED = "paused";
export const FAILED = "failed";
export const STOPPED = "stopped";
export const DONE = "done";

export type RunState = typeof RUNNING | typeof PAUSED | typeof FAILED | typeof STOPPED | typeof DONE;

export interface RunInfoFields {
  id: string;
  owner: string;
  state: string;
  startedAt: number;
  endedAt?: number | null;
  step?: string | null;
  error?: string | null;
  stop?: boolean;
  takeovers?: number;
  handedOff?: boolean;
  began?: boolean;
}

/**
 * The run that holds a thread, or how the last one ended (SPEC §6.1). Stored as the JSON the
 * Python engine writes: `{id, owner, state, started_at, ended_at, step, error, stop, takeovers,
 * handed_off, began}`, times in epoch seconds.
 */
export class RunInfo {
  id: string;
  owner: string;
  state: string;
  startedAt: number;
  endedAt: number | null;
  step: string | null;
  error: string | null;
  stop: boolean;
  takeovers: number;
  handedOff: boolean;
  began: boolean;

  constructor(fields: RunInfoFields) {
    this.id = fields.id;
    this.owner = fields.owner;
    this.state = fields.state;
    this.startedAt = fields.startedAt;
    this.endedAt = fields.endedAt ?? null;
    this.step = fields.step ?? null;
    this.error = fields.error ?? null;
    this.stop = fields.stop ?? false;
    this.takeovers = fields.takeovers ?? 0;
    this.handedOff = fields.handedOff ?? false;
    this.began = fields.began ?? false;
  }

  /** A copy with `update` applied (`dataclasses.replace`). */
  with(update: Partial<RunInfoFields>): RunInfo {
    return new RunInfo({ ...this.fields(), ...update });
  }

  fields(): RunInfoFields {
    return {
      id: this.id,
      owner: this.owner,
      state: this.state,
      startedAt: this.startedAt,
      endedAt: this.endedAt,
      step: this.step,
      error: this.error,
      stop: this.stop,
      takeovers: this.takeovers,
      handedOff: this.handedOff,
      began: this.began,
    };
  }

  toRecord(): Record<string, unknown> {
    return {
      id: this.id,
      owner: this.owner,
      state: this.state,
      started_at: this.startedAt,
      ended_at: this.endedAt,
      step: this.step,
      error: this.error,
      stop: this.stop,
      takeovers: this.takeovers,
      handed_off: this.handedOff,
      began: this.began,
    };
  }

  toJson(): string {
    return JSON.stringify(this.toRecord());
  }

  static of(data: unknown): RunInfo | null {
    if (!data) return null;
    const d = (typeof data === "string" ? JSON.parse(data) : data) as Record<string, unknown> | null;
    if (
      !d ||
      typeof d !== "object" ||
      typeof d.id !== "string" ||
      typeof d.owner !== "string" ||
      typeof d.state !== "string" ||
      typeof d.started_at !== "number"
    ) {
      throw new UnknownFormat(
        `run record without id, owner, state and started_at: ${JSON.stringify(d ?? null).slice(0, 200)}`,
      );
    }
    return new RunInfo({
      id: d.id,
      owner: d.owner,
      state: d.state,
      startedAt: d.started_at,
      endedAt: d.ended_at === null || d.ended_at === undefined ? null : Number(d.ended_at),
      step: (d.step as string | null | undefined) ?? null,
      error: (d.error as string | null | undefined) ?? null,
      stop: Boolean(d.stop),
      takeovers: Number(d.takeovers ?? 0),
      handedOff: Boolean(d.handed_off),
      began: Boolean(d.began),
    });
  }
}

/** What a save learned on the way: messages wait in the inbox, a stop was asked for. */
export interface RunSignals {
  inbox: boolean;
  stop: boolean;
}

/** An inbox entry: `{id, message, configurable?, ...}`. */
export type InboxEntry = Record<string, unknown>;

/** A thread document (SPEC §6.3). */
export type ThreadDocument = Record<string, unknown>;

export interface ThreadStore {
  /** `[document, version]` of the thread, or null if it has none yet. */
  load(threadId: string): Promise<[ThreadDocument, number] | null>;
  /**
   * Store `document` (JSON text) unless the thread already has a newer version, or (with
   * `runId` and `owner`) another run or runtime holds it; null when the write was refused.
   */
  save(
    threadId: string,
    document: string,
    version: number,
    runId?: string | null,
    owner?: string | null,
  ): Promise<RunSignals | null>;
  /** Replace only the document's `progress` (JSON text) and `next`, same rules. */
  saveProgress(
    threadId: string,
    progress: string,
    nextStep: string,
    version: number,
    runId?: string | null,
    owner?: string | null,
  ): Promise<RunSignals | null>;
  delete(threadId: string): Promise<void>;
  /** The run holding the thread, or the last one that did. */
  runOf(threadId: string): Promise<RunInfo | null>;
  /**
   * Make `run` the thread's run, unless another one is running. A running run is replaced only
   * by itself (same id and owner) or when it is `replacing`. Claiming again with the same id
   * keeps a stop already asked for, and the takeover count.
   */
  claim(threadId: string, run: RunInfo, options?: { replacing?: RunInfo | null }): Promise<boolean>;
  /**
   * Record how `run` ended. False when it no longer holds the thread, or when it would end
   * `done` with messages in the inbox.
   */
  end(threadId: string, run: RunInfo): Promise<boolean>;
  /**
   * Add a user message to the inbox of the running run; null when it does not run. Throws
   * `InboxFull` at `INBOX_LIMIT` messages and `InboxEntryTooLarge` over `INBOX_ENTRY_LIMIT` bytes.
   */
  enqueue(threadId: string, entry: InboxEntry, runId?: string | null): Promise<RunInfo | null>;
  /** Remove and return everything in the inbox (only while `runId` on `owner` holds the thread). */
  take(threadId: string, runId?: string | null, owner?: string | null): Promise<InboxEntry[]>;
  /**
   * Optional, with `dropFromInbox`: the waiting entries as `[key, entry]`, in order (same rules as
   * `take`). A store with both has a run take its messages out only once they are saved; without
   * them the run uses `take`.
   */
  peekInbox?(threadId: string, runId?: string | null, owner?: string | null): Promise<[string, InboxEntry][]>;
  /** Remove the first entry of each of `keys`; whether any entry still waits. */
  dropFromInbox?(threadId: string, keys: string[], runId?: string | null, owner?: string | null): Promise<boolean>;
  /** Ask the running run `runId` to stop; false when it is not running. */
  requestStop(threadId: string, runId: string): Promise<boolean>;
  /** The thread's run record and how many messages wait in its inbox. */
  watch(threadId: string): Promise<[RunInfo | null, number]>;
  /** Set the running `run`'s `started_at`; false when it no longer runs the thread. */
  renewRun(threadId: string, run: RunInfo): Promise<boolean>;
  /** `owner` (a runtime) is alive for `seconds` more, by the store's clock. */
  renewLease(owner: string, seconds: number): Promise<void>;
  endLease(owner: string): Promise<void>;
  leaseAlive(owner: string): Promise<boolean>;
  /** `[threadId, run]` of running runs whose runtime's lease is gone. */
  orphans(limit?: number): Promise<[string, RunInfo][]>;
}

export type MessageCache = Map<BaseMessage, unknown>;

/** State values as JSON-ready data; `cache` encodes each message object once per run. */
export function encode(values: Record<string, unknown>, cache?: MessageCache): Record<string, unknown> {
  const out = { ...values };
  const messages = (values.messages as BaseMessage[] | undefined) ?? [];
  out.messages = messages.map((message) => {
    if (!cache) return toJson(message);
    let hit = cache.get(message);
    if (hit === undefined) {
      hit = toJson(message);
      cache.set(message, hit);
    }
    return hit;
  });
  return out;
}

export function decode(data: Record<string, unknown>): Record<string, unknown> {
  const values = { ...data };
  values.messages = ((data.messages as Record<string, unknown>[] | undefined) ?? []).map((m) => fromJson(m));
  return values;
}

export function checkFormat(document: ThreadDocument): void {
  if (document.format !== FORMAT) {
    throw new UnknownFormat(
      `thread document format ${JSON.stringify(document.format ?? null)}; this engine reads ${FORMAT}`,
    );
  }
}

function now(): number {
  return Date.now() / 1000;
}

/** Keeps each thread as a JSON string, so tests exercise the same encoding as Postgres. */
export class MemoryThreadStore implements ThreadStore {
  private rows = new Map<string, [string, number]>();
  private runs = new Map<string, string>();
  private inbox = new Map<string, InboxEntry[]>();
  private leases = new Map<string, number>();

  load(threadId: string): Promise<[ThreadDocument, number] | null> {
    const row = this.rows.get(threadId);
    return Promise.resolve(row ? [JSON.parse(row[0]) as ThreadDocument, row[1]] : null);
  }

  private heldByOther(threadId: string, runId?: string | null, owner?: string | null): boolean {
    const current = RunInfo.of(this.runs.get(threadId));
    if (runId === null || runId === undefined || current === null) return false;
    return current.id !== runId || (owner !== null && owner !== undefined && current.owner !== owner);
  }

  private signals(threadId: string): RunSignals {
    const current = RunInfo.of(this.runs.get(threadId));
    return { inbox: (this.inbox.get(threadId) ?? []).length > 0, stop: Boolean(current?.stop) };
  }

  save(
    threadId: string,
    document: string,
    version: number,
    runId?: string | null,
    owner?: string | null,
  ): Promise<RunSignals | null> {
    if (this.heldByOther(threadId, runId, owner)) return Promise.resolve(null);
    if (runId !== null && runId !== undefined && !this.runs.has(threadId)) return Promise.resolve(null);
    const current = this.rows.get(threadId);
    if (current && current[1] >= version) return Promise.resolve(null);
    this.rows.set(threadId, [document, version]);
    return Promise.resolve(this.signals(threadId));
  }

  saveProgress(
    threadId: string,
    progress: string,
    nextStep: string,
    version: number,
    runId?: string | null,
    owner?: string | null,
  ): Promise<RunSignals | null> {
    const current = this.rows.get(threadId);
    if (!current || current[1] >= version || this.heldByOther(threadId, runId, owner)) {
      return Promise.resolve(null);
    }
    const document = JSON.parse(current[0]) as ThreadDocument;
    document.progress = JSON.parse(progress);
    document.next = nextStep;
    this.rows.set(threadId, [JSON.stringify(document), version]);
    return Promise.resolve(this.signals(threadId));
  }

  delete(threadId: string): Promise<void> {
    this.rows.delete(threadId);
    this.runs.delete(threadId);
    this.inbox.delete(threadId);
    return Promise.resolve();
  }

  async runOf(threadId: string): Promise<RunInfo | null> {
    return RunInfo.of(this.runs.get(threadId));
  }

  async claim(threadId: string, run: RunInfo, options: { replacing?: RunInfo | null } = {}): Promise<boolean> {
    const replacing = options.replacing ?? null;
    const current = RunInfo.of(this.runs.get(threadId));
    if (current && current.state === RUNNING) {
      const same = current.id === run.id && current.owner === run.owner;
      const replaced = replacing !== null && current.id === replacing.id && current.owner === replacing.owner;
      if (!same && !replaced) return false;
    }
    let claimed = run;
    if (current && current.id === run.id) {
      claimed = run.with({
        stop: run.stop || current.stop,
        takeovers: Math.max(run.takeovers, current.takeovers),
      });
    }
    this.runs.set(threadId, claimed.toJson());
    return true;
  }

  async end(threadId: string, run: RunInfo): Promise<boolean> {
    const current = RunInfo.of(this.runs.get(threadId));
    if (!current || current.id !== run.id || current.owner !== run.owner) return false;
    if (run.state === DONE && (this.inbox.get(threadId) ?? []).length) return false;
    const ended = run.with({
      stop: run.stop || current.stop,
      takeovers: Math.max(run.takeovers, current.takeovers),
    });
    this.runs.set(threadId, ended.toJson());
    return true;
  }

  async enqueue(threadId: string, entry: InboxEntry, runId?: string | null): Promise<RunInfo | null> {
    const encoded = encodedEntry(entry);
    const current = RunInfo.of(this.runs.get(threadId));
    if (!current || current.state !== RUNNING || (runId !== null && runId !== undefined && runId !== current.id)) {
      return null;
    }
    let inbox = this.inbox.get(threadId);
    if (!inbox) {
      inbox = [];
      this.inbox.set(threadId, inbox);
    }
    if (inbox.length >= INBOX_LIMIT) {
      throw new InboxFull(`${inbox.length} messages already wait in ${threadId}`);
    }
    inbox.push(JSON.parse(encoded) as InboxEntry);
    return current;
  }

  async take(threadId: string, runId?: string | null, owner?: string | null): Promise<InboxEntry[]> {
    if (this.heldByOther(threadId, runId, owner)) return [];
    const entries = this.inbox.get(threadId) ?? [];
    this.inbox.delete(threadId);
    return entries;
  }

  async peekInbox(threadId: string, runId?: string | null, owner?: string | null): Promise<[string, InboxEntry][]> {
    if (this.heldByOther(threadId, runId, owner)) return [];
    return (this.inbox.get(threadId) ?? []).map((entry) => [entryKey(entry), entry]);
  }

  async dropFromInbox(
    threadId: string,
    keys: string[],
    runId?: string | null,
    owner?: string | null,
  ): Promise<boolean> {
    if (this.heldByOther(threadId, runId, owner)) return false;
    const left = [...keys];
    const kept = (this.inbox.get(threadId) ?? []).filter((entry) => {
      const at = left.indexOf(entryKey(entry));
      if (at >= 0) left.splice(at, 1);
      return at < 0;
    });
    if (kept.length) this.inbox.set(threadId, kept);
    else this.inbox.delete(threadId);
    return kept.length > 0;
  }

  async requestStop(threadId: string, runId: string): Promise<boolean> {
    const current = RunInfo.of(this.runs.get(threadId));
    if (!current || current.id !== runId || current.state !== RUNNING) return false;
    current.stop = true;
    this.runs.set(threadId, current.toJson());
    return true;
  }

  async watch(threadId: string): Promise<[RunInfo | null, number]> {
    return [RunInfo.of(this.runs.get(threadId)), (this.inbox.get(threadId) ?? []).length];
  }

  async renewRun(threadId: string, run: RunInfo): Promise<boolean> {
    const current = RunInfo.of(this.runs.get(threadId));
    if (!current || current.id !== run.id || current.owner !== run.owner || current.state !== RUNNING) {
      return false;
    }
    this.runs.set(threadId, current.with({ startedAt: run.startedAt }).toJson());
    return true;
  }

  renewLease(owner: string, seconds: number): Promise<void> {
    const at = now();
    for (const [o, t] of this.leases) if (t <= at - 86_400) this.leases.delete(o);
    this.leases.set(owner, at + seconds);
    return Promise.resolve();
  }

  endLease(owner: string): Promise<void> {
    this.leases.delete(owner);
    return Promise.resolve();
  }

  leaseAlive(owner: string): Promise<boolean> {
    return Promise.resolve((this.leases.get(owner) ?? 0) > now());
  }

  async orphans(limit = 100): Promise<[string, RunInfo][]> {
    const out: [string, RunInfo][] = [];
    for (const [threadId, raw] of this.runs) {
      const run = RunInfo.of(raw)!;
      if (run.state === RUNNING && !(await this.leaseAlive(run.owner))) out.push([threadId, run]);
    }
    return out.slice(0, limit);
  }
}

const SIGNALS = `
                RETURNING inbox <> '[]'::jsonb AS inbox, coalesce(run->>'stop', 'false') = 'true' AS stop
`;

function signalsOf(rows: Record<string, unknown>[]): RunSignals | null {
  const row = rows[0];
  return row ? { inbox: Boolean(row.inbox), stop: Boolean(row.stop) } : null;
}

/** An inbox entry's key: Postgres reads and drops by its own text of it. */
const ENTRY_KEY = "encode(sha256(convert_to(entry::text, 'UTF8')), 'hex')";

/**
 * `agent_threads` in the connection's search path, on a node-postgres `Pool`; the same table,
 * rows and SQL as the Python `PostgresThreadStore`, so both engines can share threads.
 *
 * `leasePool` (one connection is enough) renews leases apart from the run traffic.
 */
export class PostgresThreadStore implements ThreadStore {
  private readonly leasePool: PgPool;

  constructor(
    private readonly pool: PgPool,
    leasePool?: PgPool,
  ) {
    this.leasePool = leasePool ?? pool;
  }

  /** Create or upgrade the engine's tables. */
  async setup(): Promise<void> {
    await setupSchema(this.pool);
  }

  async load(threadId: string): Promise<[ThreadDocument, number] | null> {
    const rows = await query(this.pool, "SELECT document, version FROM agent_threads WHERE thread_id = %(t)s", {
      t: threadId,
    });
    const row = rows[0];
    return row ? [row.document as ThreadDocument, Number(row.version)] : null;
  }

  async save(
    threadId: string,
    document: string,
    version: number,
    runId?: string | null,
    owner?: string | null,
  ): Promise<RunSignals | null> {
    const params = { t: threadId, v: version, d: pgJson(document), run: runId ?? null, owner: owner ?? null };
    if (runId === null || runId === undefined) {
      return signalsOf(
        await query(
          this.pool,
          `
                    INSERT INTO agent_threads (thread_id, version, document)
                    VALUES (%(t)s, %(v)s, %(d)s::jsonb)
                    ON CONFLICT (thread_id) DO UPDATE
                        SET version = EXCLUDED.version,
                            document = EXCLUDED.document,
                            updated_at = now()
                        WHERE agent_threads.version < EXCLUDED.version
                    ` + SIGNALS,
          params,
        ),
      );
    }
    return signalsOf(
      await query(
        this.pool,
        `
                    UPDATE agent_threads
                    SET version = %(v)s, document = %(d)s::jsonb, updated_at = now()
                    WHERE thread_id = %(t)s AND version < %(v)s
                      AND (run IS NULL
                           OR (run->>'id' = %(run)s::text
                               AND (%(owner)s::text IS NULL
                                    OR run->>'owner' = %(owner)s::text)))
                    ` + SIGNALS,
        params,
      ),
    );
  }

  async saveProgress(
    threadId: string,
    progress: string,
    nextStep: string,
    version: number,
    runId?: string | null,
    owner?: string | null,
  ): Promise<RunSignals | null> {
    return signalsOf(
      await query(
        this.pool,
        `
                UPDATE agent_threads
                SET document = jsonb_set(
                        jsonb_set(document, '{progress}', %(p)s::jsonb), '{next}', to_jsonb(%(n)s::text)
                    ),
                    version = %(v)s,
                    updated_at = now()
                WHERE thread_id = %(t)s AND version < %(v)s
                  AND (%(run)s::text IS NULL OR run IS NULL
                       OR (run->>'id' = %(run)s::text
                           AND (%(owner)s::text IS NULL OR run->>'owner' = %(owner)s::text)))
                ` + SIGNALS,
        { p: pgJson(progress), n: nextStep, v: version, t: threadId, run: runId ?? null, owner: owner ?? null },
      ),
    );
  }

  async delete(threadId: string): Promise<void> {
    await query(this.pool, "DELETE FROM agent_threads WHERE thread_id = %(t)s", { t: threadId });
  }

  async runOf(threadId: string): Promise<RunInfo | null> {
    const rows = await query(this.pool, "SELECT run FROM agent_threads WHERE thread_id = %(t)s", {
      t: threadId,
    });
    return rows[0] ? RunInfo.of(rows[0].run) : null;
  }

  async claim(threadId: string, run: RunInfo, options: { replacing?: RunInfo | null } = {}): Promise<boolean> {
    const replacing = options.replacing ?? null;
    const rows = await query(
      this.pool,
      `
                INSERT INTO agent_threads (thread_id, version, document, run)
                VALUES (%(t)s, 0, %(empty)s::jsonb, %(run)s::jsonb)
                ON CONFLICT (thread_id) DO UPDATE
                    SET run = CASE
                            WHEN agent_threads.run->>'id' = EXCLUDED.run->>'id'
                            THEN EXCLUDED.run || jsonb_build_object(
                                'stop', coalesce(agent_threads.run->>'stop', 'false') = 'true'
                                        OR coalesce(EXCLUDED.run->>'stop', 'false') = 'true',
                                'takeovers', greatest(
                                    coalesce((agent_threads.run->>'takeovers')::int, 0),
                                    coalesce((EXCLUDED.run->>'takeovers')::int, 0)))
                            ELSE EXCLUDED.run
                        END,
                        updated_at = now()
                    WHERE agent_threads.run IS NULL
                       OR agent_threads.run->>'state' <> 'running'
                       OR (agent_threads.run->>'id' = %(id)s
                           AND agent_threads.run->>'owner' = %(owner)s)
                       OR (agent_threads.run->>'id' = %(rid)s
                           AND agent_threads.run->>'owner' = %(rowner)s)
                RETURNING thread_id
                `,
      {
        t: threadId,
        empty: JSON.stringify({ format: FORMAT, values: { messages: [] } }),
        run: pgJson(run.toJson()),
        id: run.id,
        owner: run.owner,
        rid: replacing ? replacing.id : null,
        rowner: replacing ? replacing.owner : null,
      },
    );
    return rows.length > 0;
  }

  async end(threadId: string, run: RunInfo): Promise<boolean> {
    const rows = await query(
      this.pool,
      `
                UPDATE agent_threads
                SET run = %(run)s::jsonb || jsonb_build_object(
                        'takeovers', greatest(coalesce((run->>'takeovers')::int, 0), %(takeovers)s::int),
                        'stop', coalesce(run->>'stop', 'false') = 'true' OR %(stop)s::boolean),
                    updated_at = now()
                WHERE thread_id = %(t)s AND run->>'id' = %(id)s AND run->>'owner' = %(owner)s
                  AND (%(state)s::text <> 'done' OR inbox = '[]'::jsonb)
                RETURNING thread_id
                `,
      {
        t: threadId,
        run: pgJson(run.toJson()),
        id: run.id,
        owner: run.owner,
        state: run.state,
        takeovers: run.takeovers,
        stop: run.stop,
      },
    );
    return rows.length > 0;
  }

  async enqueue(threadId: string, entry: InboxEntry, runId?: string | null): Promise<RunInfo | null> {
    const params = { e: pgJson(encodedEntry(entry)), t: threadId, run: runId ?? null, limit: INBOX_LIMIT };
    const rows = await query(
      this.pool,
      `
                UPDATE agent_threads
                SET inbox = inbox || jsonb_build_array(%(e)s::jsonb), updated_at = now()
                WHERE thread_id = %(t)s AND run->>'state' = 'running'
                  AND (%(run)s::text IS NULL OR run->>'id' = %(run)s::text)
                  AND jsonb_array_length(inbox) < %(limit)s::int
                RETURNING run
                `,
      params,
    );
    if (rows[0]) return RunInfo.of(rows[0].run);
    const full = await query(
      this.pool,
      `
                    SELECT 1 FROM agent_threads
                    WHERE thread_id = %(t)s AND run->>'state' = 'running'
                      AND (%(run)s::text IS NULL OR run->>'id' = %(run)s::text)
                      AND jsonb_array_length(inbox) >= %(limit)s::int
                    `,
      { t: threadId, run: runId ?? null, limit: INBOX_LIMIT },
    );
    if (full.length) throw new InboxFull(`${INBOX_LIMIT} messages already wait in ${threadId}`);
    return null;
  }

  async take(threadId: string, runId?: string | null, owner?: string | null): Promise<InboxEntry[]> {
    const rows = await query(
      this.pool,
      `
                UPDATE agent_threads t SET inbox = '[]'::jsonb
                FROM (SELECT inbox FROM agent_threads WHERE thread_id = %(t)s FOR UPDATE) old
                WHERE t.thread_id = %(t)s AND old.inbox <> '[]'::jsonb
                  AND (%(run)s::text IS NULL OR t.run->>'id' = %(run)s::text)
                  AND (%(owner)s::text IS NULL OR t.run->>'owner' = %(owner)s::text)
                RETURNING old.inbox
                `,
      { t: threadId, run: runId ?? null, owner: owner ?? null },
    );
    return rows[0] ? [...(rows[0].inbox as InboxEntry[])] : [];
  }

  async peekInbox(threadId: string, runId?: string | null, owner?: string | null): Promise<[string, InboxEntry][]> {
    const rows = await query(
      this.pool,
      `
                SELECT ${ENTRY_KEY} AS key, entry
                FROM agent_threads, jsonb_array_elements(inbox) WITH ORDINALITY AS i(entry, at)
                WHERE thread_id = %(t)s
                  AND (%(run)s::text IS NULL OR run->>'id' = %(run)s::text)
                  AND (%(owner)s::text IS NULL OR run->>'owner' = %(owner)s::text)
                ORDER BY at
                `,
      { t: threadId, run: runId ?? null, owner: owner ?? null },
    );
    return rows.map((row) => [String(row.key), row.entry as InboxEntry]);
  }

  async dropFromInbox(
    threadId: string,
    keys: string[],
    runId?: string | null,
    owner?: string | null,
  ): Promise<boolean> {
    const rows = await query(
      this.pool,
      `
                UPDATE agent_threads
                SET inbox = (
                    SELECT coalesce(jsonb_agg(entry ORDER BY at), '[]'::jsonb)
                    FROM (
                        SELECT entry, at, ${ENTRY_KEY} AS key,
                               row_number() OVER (PARTITION BY ${ENTRY_KEY} ORDER BY at) AS nth
                        FROM jsonb_array_elements(inbox) WITH ORDINALITY AS i(entry, at)
                    ) waiting
                    WHERE nth > (
                        SELECT count(*) FROM unnest(%(keys)s::text[]) AS r(key)
                        WHERE r.key = waiting.key
                    )
                )
                WHERE thread_id = %(t)s
                  AND (%(run)s::text IS NULL OR run->>'id' = %(run)s::text)
                  AND (%(owner)s::text IS NULL OR run->>'owner' = %(owner)s::text)
                RETURNING inbox <> '[]'::jsonb AS waiting
                `,
      { t: threadId, keys, run: runId ?? null, owner: owner ?? null },
    );
    return Boolean(rows[0]?.waiting);
  }

  async requestStop(threadId: string, runId: string): Promise<boolean> {
    const rows = await query(
      this.pool,
      `
                UPDATE agent_threads SET run = jsonb_set(run, '{stop}', 'true'::jsonb)
                WHERE thread_id = %(t)s AND run->>'id' = %(id)s AND run->>'state' = 'running'
                RETURNING thread_id
                `,
      { t: threadId, id: runId },
    );
    return rows.length > 0;
  }

  async watch(threadId: string): Promise<[RunInfo | null, number]> {
    const rows = await query(
      this.pool,
      "SELECT run, jsonb_array_length(inbox) AS waiting FROM agent_threads WHERE thread_id = %(t)s",
      { t: threadId },
    );
    const row = rows[0];
    return row ? [RunInfo.of(row.run), Number(row.waiting ?? 0)] : [null, 0];
  }

  async renewRun(threadId: string, run: RunInfo): Promise<boolean> {
    const rows = await query(
      this.pool,
      `
                UPDATE agent_threads
                SET run = jsonb_set(run, '{started_at}', to_jsonb(%(at)s::float8))
                WHERE thread_id = %(t)s AND run->>'id' = %(id)s AND run->>'owner' = %(owner)s
                  AND run->>'state' = 'running'
                RETURNING thread_id
                `,
      { t: threadId, id: run.id, owner: run.owner, at: run.startedAt },
    );
    return rows.length > 0;
  }

  async renewLease(owner: string, seconds: number): Promise<void> {
    await inTransaction(this.leasePool, async (client) => {
      await query(
        client,
        `
                INSERT INTO agent_runtimes (owner, expires_at)
                VALUES (%(o)s, now() + make_interval(secs => %(s)s::float8))
                ON CONFLICT (owner) DO UPDATE SET expires_at = EXCLUDED.expires_at
                `,
        { o: owner, s: seconds },
      );
      await client.query("DELETE FROM agent_runtimes WHERE expires_at < now() - interval '1 day'");
    });
  }

  async endLease(owner: string): Promise<void> {
    await query(this.leasePool, "DELETE FROM agent_runtimes WHERE owner = %(o)s", { o: owner });
  }

  async leaseAlive(owner: string): Promise<boolean> {
    const rows = await query(this.pool, "SELECT 1 FROM agent_runtimes WHERE owner = %(o)s AND expires_at > now()", {
      o: owner,
    });
    return rows.length > 0;
  }

  async orphans(limit = 100): Promise<[string, RunInfo][]> {
    const rows = await query(
      this.pool,
      `
                SELECT t.thread_id, t.run FROM agent_threads t
                WHERE t.run->>'state' = 'running'
                  AND NOT EXISTS (
                      SELECT 1 FROM agent_runtimes r
                      WHERE r.owner = t.run->>'owner' AND r.expires_at > now()
                  )
                LIMIT %(limit)s::int
                `,
      { limit },
    );
    return rows.map((row) => [String(row.thread_id), RunInfo.of(row.run)!]);
  }
}
