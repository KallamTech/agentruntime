// Tool results kept outside the conversation, and the references that replace them (SPEC §8).

import type { BaseMessage, ToolMessage } from "@langchain/core/messages";
import { tool } from "@langchain/core/tools";
import { z } from "zod";

import type { CitationFormat } from "./citations.js";
import { mediaParts } from "./media.js";
import { copyMessage, isAI, isHuman, isTool } from "./messages.js";
import { pgJson, type PgPool, pgText, query } from "./pg.js";
import { pyCollapse, pyLen, pyRepr, pyRstrip, pySlice, pyStr, pyStrip, pyThousands } from "./py.js";
import { setupSchema } from "./schema.js";

export const RECALL_TOOL = "recall_result";
/** Module name the recall tool is selected by. */
export const RESULTS_MODULE = "results";
export const REFERENCE_MARK = "[Stored result ";
const PREVIEW_CHARS = 300;
const MAX_LISTED_HEADERS = 30;
const LISTED_IN_REFERENCE = 12;
const RECALL_MAX_CHARS = 60_000;

type Part = Record<string, unknown>;

export interface StoredResult {
  ref: string;
  tool: string;
  args: Record<string, unknown>;
  /** The text; for a result made of content parts, the text of its text parts. */
  content: string;
  digest: string | null;
  createdAt: Date;
  /** The original content parts when the result was not plain text. */
  parts: Part[] | null;
}

export function storedImages(result: StoredResult): number {
  return mediaParts(result.parts).length;
}

export function storedResultOf(message: ToolMessage, toolName: string, args: Record<string, unknown>): StoredResult {
  const parts = Array.isArray(message.content) ? [...(message.content as Part[])] : null;
  return {
    ref: message.tool_call_id,
    tool: toolName,
    args: { ...args },
    content: textOf(message.content),
    digest: null,
    createdAt: new Date(),
    parts,
  };
}

/** The text of a message's content: a string, or the text of its text parts joined by newlines. */
export function textOf(content: unknown): string {
  if (typeof content === "string") return content;
  return ((content as unknown[] | null | undefined) ?? [])
    .filter((part) => !part || typeof part !== "object" || ((part as Part).type ?? "text") === "text")
    .map((part) => (part && typeof part === "object" ? String((part as Part).text ?? "") : pyStr(part)))
    .join("\n");
}

export interface ResultStore {
  save(threadId: string, result: StoredResult): Promise<void>;
  setDigest(threadId: string, ref: string, digest: string): Promise<void>;
  get(threadId: string, ref: string): Promise<StoredResult | null>;
  /** The stored ones of `refs`, each with its digest (null until written). */
  digests(threadId: string, refs: string[]): Promise<Map<string, string | null>>;
  deleteThread(threadId: string): Promise<void>;
}

export class MemoryResultStore implements ResultStore {
  private rows = new Map<string, StoredResult>();

  private key(threadId: string, ref: string): string {
    return JSON.stringify([threadId, ref]);
  }

  save(threadId: string, result: StoredResult): Promise<void> {
    this.rows.set(this.key(threadId, result.ref), result);
    return Promise.resolve();
  }

  setDigest(threadId: string, ref: string, digest: string): Promise<void> {
    const row = this.rows.get(this.key(threadId, ref));
    if (row) row.digest = digest;
    return Promise.resolve();
  }

  get(threadId: string, ref: string): Promise<StoredResult | null> {
    return Promise.resolve(this.rows.get(this.key(threadId, ref)) ?? null);
  }

  digests(threadId: string, refs: string[]): Promise<Map<string, string | null>> {
    const out = new Map<string, string | null>();
    for (const ref of refs) {
      const row = this.rows.get(this.key(threadId, ref));
      if (row) out.set(ref, row.digest || null);
    }
    return Promise.resolve(out);
  }

  deleteThread(threadId: string): Promise<void> {
    for (const key of [...this.rows.keys()]) if ((JSON.parse(key) as string[])[0] === threadId) this.rows.delete(key);
    return Promise.resolve();
  }
}

/** `agent_tool_results`, shared with the Python `PostgresResultStore`. */
export class PostgresResultStore implements ResultStore {
  constructor(private readonly pool: PgPool) {}

  async setup(): Promise<void> {
    await setupSchema(this.pool);
  }

  async save(threadId: string, result: StoredResult): Promise<void> {
    await query(
      this.pool,
      `
                INSERT INTO agent_tool_results (thread_id, ref, tool, args, content, digest, parts)
                SELECT %(t)s, %(ref)s, %(tool)s, %(args)s::jsonb, %(content)s, %(digest)s, %(parts)s::jsonb
                WHERE EXISTS (SELECT 1 FROM agent_threads WHERE thread_id = %(t)s)
                ON CONFLICT (thread_id, ref) DO UPDATE
                SET tool = EXCLUDED.tool, args = EXCLUDED.args, content = EXCLUDED.content,
                    parts = EXCLUDED.parts
                `,
      {
        t: threadId,
        ref: pgText(result.ref),
        tool: pgText(result.tool),
        args: pgJson(JSON.stringify(result.args, (_, v: unknown) => (typeof v === "bigint" ? v.toString() : v))),
        content: pgText(result.content),
        digest: pgText(result.digest),
        parts: result.parts === null ? null : pgJson(JSON.stringify(result.parts)),
      },
    );
  }

  async setDigest(threadId: string, ref: string, digest: string): Promise<void> {
    await query(this.pool, "UPDATE agent_tool_results SET digest = %(d)s WHERE thread_id = %(t)s AND ref = %(ref)s", {
      d: pgText(digest),
      t: threadId,
      ref: pgText(ref),
    });
  }

  async get(threadId: string, ref: string): Promise<StoredResult | null> {
    const rows = await query(
      this.pool,
      "SELECT ref, tool, args, content, digest, created_at, parts FROM agent_tool_results WHERE thread_id = %(t)s AND ref = %(ref)s",
      { t: threadId, ref: pgText(ref) },
    );
    const row = rows[0];
    if (!row) return null;
    return {
      ref: String(row.ref),
      tool: String(row.tool),
      args: row.args as Record<string, unknown>,
      content: String(row.content),
      digest: (row.digest as string | null) ?? null,
      createdAt: row.created_at instanceof Date ? row.created_at : new Date(String(row.created_at)),
      parts: (row.parts as Part[] | null) ?? null,
    };
  }

  async digests(threadId: string, refs: string[]): Promise<Map<string, string | null>> {
    if (!refs.length) return new Map();
    const rows = await query(
      this.pool,
      "SELECT ref, digest FROM agent_tool_results WHERE thread_id = %(t)s AND ref = ANY(%(refs)s::text[])",
      { t: threadId, refs: refs.map((ref) => pgText(ref)) },
    );
    return new Map(rows.map((row) => [String(row.ref), (row.digest as string | null) ?? null]));
  }

  async deleteThread(threadId: string): Promise<void> {
    await query(this.pool, "DELETE FROM agent_tool_results WHERE thread_id = %(t)s", { t: threadId });
  }
}

export function isReference(message: BaseMessage): boolean {
  return typeof message.content === "string" && message.content.startsWith(REFERENCE_MARK);
}

function headers(content: string, fmt: CitationFormat): string[] {
  return [...new Set(fmt.headers(content))];
}

/** The text that stands in for a stored result in the conversation. */
export function reference(result: StoredResult, fmt: CitationFormat, options: { preview?: boolean } = {}): string {
  const preview = options.preview ?? true;
  const images = storedImages(result);
  const imageText = images ? ` and ${images} image(s)` : "";
  const lines = [
    `${REFERENCE_MARK}ref=${pyRepr(result.ref)}: ${result.tool}, ` +
      `${pyThousands(pyLen(result.content))} characters${imageText}, from an earlier turn]`,
  ];
  const covered = headers(result.content, fmt);
  if (covered.length) {
    const more = covered.length - LISTED_IN_REFERENCE;
    lines.push(`Covered: ${covered.slice(0, LISTED_IN_REFERENCE).join(", ")}${more > 0 ? ` and ${more} more` : ""}.`);
  }
  if (result.digest) lines.push(`Digest: ${pyStrip(result.digest)}`);
  else if (preview) lines.push(`Began: ${pyCollapse(pySlice(result.content, 0, PREVIEW_CHARS))}…`);
  else lines.push("Digest: not written yet.");
  lines.push(`Exact text: ${RECALL_TOOL}(ref="${result.ref}"), pages=[…] for parts; faster than searching again.`);
  return lines.join("\n");
}

function sections(content: string, pages: string[], fmt: CitationFormat): string {
  const wanted = new Set(pages.filter((p) => p && pyStrip(p)).map((p) => pyStrip(p)));
  const starts = [...content.matchAll(fmt.header)].map((m) => [m.index, m[0]] as const);
  const out: string[] = [];
  starts.forEach(([start, header], i) => {
    if (wanted.has(header)) {
      const end = i + 1 < starts.length ? starts[i + 1]![0] : content.length;
      out.push(pyRstrip(content.slice(start, end)));
    }
  });
  return out.join("\n\n");
}

/** `recall_result(ref, pages?)`: a stored result of an earlier turn, exactly. */
export function makeRecallTool(results: ResultStore, threadId: string, fmt: CitationFormat) {
  return tool(
    async ({ ref, pages }: { ref: string; pages?: string[] | null }) => {
      const stored = await results.get(threadId, ref);
      if (stored === null) return `No stored result with ref ${pyRepr(ref)} in this conversation.`;
      if (stored.parts !== null && !pages?.length) return stored.parts;
      let text = stored.content;
      if (pages?.length) {
        text =
          sections(text, pages, fmt) ||
          `None of ${pyRepr(pages)} is in result ${pyRepr(ref)}; it covers: ` +
            headers(stored.content, fmt).slice(0, MAX_LISTED_HEADERS).join(", ");
      }
      const images = storedImages(stored);
      if (pages?.length && images) text += `\n[${images} image(s) of this result come back only without pages.]`;
      if (pyLen(text) > RECALL_MAX_CHARS)
        text = pySlice(text, 0, RECALL_MAX_CHARS) + "\n[… cut; ask for specific pages]";
      return text;
    },
    {
      name: RECALL_TOOL,
      description:
        "Return a stored tool result from an earlier turn exactly, without running the tool " +
        'again. Use the ref from a "[Stored result ref=…]" note. When an earlier result ' +
        "already covered what you need, recall it instead of searching or reading again. " +
        `Pass pages (headers listed under "Covered", e.g. "[${fmt.label} 3, Page 2]") to get ` +
        "only those parts.",
      schema: z.object({
        ref: z.string(),
        pages: z.array(z.string()).nullable().optional(),
      }),
    },
  );
}

function turnStarts(messages: readonly BaseMessage[]): number[] {
  const out: number[] = [];
  messages.forEach((m, i) => {
    if (isHuman(m)) out.push(i);
  });
  return out;
}

function callArgs(messages: readonly BaseMessage[]): Map<string, [string, Record<string, unknown>]> {
  const calls = new Map<string, [string, Record<string, unknown>]>();
  for (const message of messages) {
    if (!isAI(message)) continue;
    for (const call of message.tool_calls ?? []) {
      if (call.id) calls.set(call.id, [call.name || "?", { ...(call.args ?? {}) }]);
    }
  }
  return calls;
}

/** A large tool result: text from `minChars` on, or any result with images. */
export function evictable(message: BaseMessage, keep: ReadonlySet<string>, minChars: number): boolean {
  if (!isTool(message) || keep.has(message.name ?? "")) return false;
  if (Array.isArray(message.content)) {
    return mediaParts(message.content).length > 0 || pyLen(textOf(message.content)) >= minChars;
  }
  return typeof message.content === "string" && pyLen(message.content) >= minChars && !isReference(message);
}

/** Index where the last `turns` turns begin; results before it leave the window. */
export function windowStart(messages: readonly BaseMessage[], turns: number): number {
  const starts = turnStarts(messages);
  if (!starts.length || turns <= 0) return messages.length;
  return starts.length >= turns ? starts[starts.length - turns]! : 0;
}

/**
 * References for the large results older than the last `turns` turns: the replacement messages
 * (same ids) and the document/page headers no longer visible in full anywhere.
 */
export async function evict(
  messages: readonly BaseMessage[],
  options: {
    results: ResultStore;
    threadId: string;
    turns: number;
    keep: ReadonlySet<string>;
    minChars: number;
    fmt: CitationFormat;
    preview?: boolean;
  },
): Promise<[ToolMessage[], Set<string>]> {
  const { results, threadId, fmt } = options;
  const cut = windowStart(messages, options.turns);
  const calls = callArgs(messages);
  const targets = messages.slice(0, cut).filter((m) => evictable(m, options.keep, options.minChars)) as ToolMessage[];
  if (!targets.length) return [[], new Set()];
  const digests = await results.digests(
    threadId,
    targets.map((m) => m.tool_call_id),
  );
  const replaced: ToolMessage[] = [];
  const gone = new Set<string>();
  for (const message of targets) {
    const [name, args] = calls.get(message.tool_call_id) ?? [message.name || "?", {}];
    let stored: StoredResult;
    if (name === RECALL_TOOL) {
      const original = await results.get(threadId, String(args.ref ?? ""));
      if (original === null) continue;
      stored = original;
    } else {
      stored = storedResultOf(message, name, args);
      stored.digest = digests.get(message.tool_call_id) ?? null;
      if (!digests.has(message.tool_call_id)) await results.save(threadId, stored);
    }
    for (const h of headers(textOf(message.content), fmt)) gone.add(h);
    replaced.push(
      copyMessage(message, { content: reference(stored, fmt, { preview: options.preview ?? true }) }) as ToolMessage,
    );
  }
  const keptIds = new Set(replaced.map((m) => m.id));
  for (const message of messages) {
    if (isTool(message) && !keptIds.has(message.id) && !isReference(message)) {
      for (const h of fmt.headersWithContent(textOf(message.content))) gone.delete(h);
    }
  }
  return [replaced, gone];
}

export const PUT_AWAY_MARK = "[Put away ref=";

/** What stands in for a call's argument that was put away (SPEC §8). */
export function putAwayText(ref: string, chars: number): string {
  return `${PUT_AWAY_MARK}'${ref}': ${pyThousands(chars)} characters this call sent, from an earlier turn. Exact text: recall_result(ref="${ref}").]`;
}

/**
 * The calls of turns before the current one whose text arguments (at any depth) have `minChars`
 * characters or more: each such text saved in `results` under `<call id>:<its path>` and replaced by a
 * reference. The replacement assistant messages (same ids).
 */
export async function putAwayArgs(
  messages: readonly BaseMessage[],
  options: { results: ResultStore; threadId: string; minChars: number },
): Promise<BaseMessage[]> {
  const cut = windowStart(messages, 1);
  const replaced: BaseMessage[] = [];
  for (const message of messages.slice(0, cut)) {
    if (!isAI(message) || !message.tool_calls?.length) continue;
    let changed = false;
    const calls = [];
    for (const call of message.tool_calls) {
      const kept: { path: string; text: string }[] = [];
      const walk = (value: unknown, path: string): unknown => {
        if (typeof value === "string") {
          if (pyLen(value) < options.minChars || value.startsWith(PUT_AWAY_MARK)) return value;
          const ref = `${call.id ?? "call"}:${path}`;
          kept.push({ path: ref, text: value });
          return putAwayText(ref, pyLen(value));
        }
        if (Array.isArray(value)) return value.map((v, i) => walk(v, `${path}.${i}`));
        if (value && typeof value === "object")
          return Object.fromEntries(
            Object.entries(value as Record<string, unknown>).map(([k, v]) => [k, walk(v, path ? `${path}.${k}` : k)]),
          );
        return value;
      };
      const args = walk(call.args ?? {}, "") as Record<string, unknown>;
      for (const { path, text } of kept) {
        await options.results.save(options.threadId, {
          ref: path,
          tool: call.name || "?",
          args: {},
          content: text,
          digest: null,
          createdAt: new Date(),
          parts: null,
        });
      }
      if (kept.length) changed = true;
      calls.push(kept.length ? { ...call, args } : call);
    }
    if (changed) replaced.push(copyMessage(message, { tool_calls: calls }));
  }
  return replaced;
}

/** The user message that opened the current turn, as plain text. */
export function questionOf(messages: readonly BaseMessage[]): string {
  for (let i = messages.length - 1; i >= 0; i--) {
    const message = messages[i]!;
    if (!isHuman(message)) continue;
    let content: unknown = message.content;
    if (Array.isArray(content)) {
      content = content
        .filter((p) => p && typeof p === "object")
        .map((p) => String((p as Part).text ?? ""))
        .join(" ");
    }
    return pySlice(pyStrip(pyStr(content).replace(/\s+/g, " ")), 0, 2000);
  }
  return "";
}
