// The built-in memory extractor, a turn hook (SPEC §16).

import { createHash } from "node:crypto";

import { type AuxModel, complete } from "./aux-model.js";
import type { Configurable } from "./context.js";
import { jsonArray } from "./helpers.js";
import type { FinishedTurn, TurnHook } from "./host.js";
import { log } from "./log.js";
import { pyStrip } from "./py.js";

export const DEFAULT_KINDS: Readonly<Record<string, string>> = Object.freeze({
  fact: "key facts about the subject at hand (dates, names, amounts)",
  decision: "decisions or conclusions reached",
  finding: "important findings from documents or tool results",
  preference: "preferences the user expressed",
});

export const MEMORY_INSTRUCTIONS = `You review a conversation exchange and extract the information worth remembering in later conversations.

Kinds of memory:
{kinds}

Only extract genuinely important information. Skip greetings, small talk, questions without answers, and repetition of already-known information. Write each memory in one or two sentences.

Reply with a JSON array only, one object per memory: [{"type": "<kind>", "content": "<the memory>"}]. Reply [] when nothing is worth remembering.`;

export interface Memory {
  key: string;
  type: string;
  content: string;
}

/** At most this many known memories go into the extractor's prompt. */
export const MAX_KNOWN = 10;

export const KNOWN_RULE =
  'Return only what is not already remembered, however it is worded. When the exchange changes one of these, write it as it now stands and add "replaces": <its number>.';

/** The memories already kept, numbered, and how to treat them; empty when there are none. */
export function knownBlock(known: readonly Memory[]): string {
  if (!known.length) return "";
  const lines = known.map((m, i) => `${i + 1}. [${m.type}] ${m.content}`).join("\n");
  return `Already remembered:\n${lines}\n\n${KNOWN_RULE}`;
}

function exchange(question: string, answer: string): string {
  return `Review this exchange and extract what is worth remembering.\n\nUser: ${question}\nAssistant: ${answer}`;
}

function userOnly(question: string): string {
  return (
    "Review this message from the user and extract what is worth remembering. Only extract " +
    "what the user themselves says; skip questions, greetings and requests.\n\n" +
    `User: ${question}`
  );
}

/** The content-hash key: the same memory stored twice is one row. */
export function memoryKey(kind: string, content: string): string {
  return createHash("sha256").update(`${kind}\0${content}`, "utf8").digest("hex");
}

const isObject = (value: unknown): value is Record<string, unknown> =>
  !!value && typeof value === "object" && !Array.isArray(value);

/** Where the `{` at `start` closes, braces in strings not counted; -1 when it doesn't. */
function objectEnd(text: string, start: number): number {
  let depth = 0;
  let inString = false;
  let escaped = false;
  for (let at = start; at < text.length; at++) {
    const char = text[at];
    if (inString) {
      if (escaped) escaped = false;
      else if (char === "\\") escaped = true;
      else if (char === '"') inString = false;
    } else if (char === '"') inString = true;
    else if (char === "{") depth++;
    else if (char === "}") {
      depth--;
      if (depth === 0) return at;
    }
  }
  return -1;
}

/** The JSON objects written one after another in `text` (one per line, or comma-separated); a `{` that doesn't start one is skipped. */
function jsonObjects(text: string): Record<string, unknown>[] {
  const found: Record<string, unknown>[] = [];
  let start = text.indexOf("{");
  while (start >= 0) {
    const end = objectEnd(text, start);
    if (end >= 0) {
      let item: unknown;
      try {
        item = JSON.parse(text.slice(start, end + 1));
      } catch {
        item = null;
      }
      if (isObject(item)) {
        found.push(item);
        start = text.indexOf("{", end + 1);
        continue;
      }
    }
    start = text.indexOf("{", start + 1);
  }
  return found;
}

/**
 * `[{key, type, content}]` from the model's JSON array, or else from the JSON objects it wrote one
 * after another; [] when there are none. An item that `replaces` a known memory takes its key; one
 * that says what a known memory says, word for word, is left out.
 */
export function parseMemories(
  reply: string,
  kinds: Readonly<Record<string, string>>,
  known: readonly Memory[] = [],
): Memory[] {
  const items = (jsonArray(reply) ?? []).filter(isObject);
  const memories: Memory[] = [];
  const seen = new Set<string>();
  for (const item of items.length ? items : jsonObjects(reply)) {
    const { type: kind, content: raw } = item;
    if (typeof kind !== "string" || !Object.hasOwn(kinds, kind) || typeof raw !== "string") continue;
    const content = pyStrip(raw);
    if (!content) continue;
    const { replaces } = item;
    const old =
      typeof replaces === "number" && Number.isInteger(replaces) && replaces >= 1 && replaces <= known.length
        ? known[replaces - 1]!
        : null;
    const key = old ? old.key : memoryKey(kind, content);
    if (seen.has(key) || known.some((m) => m.type === kind && m.content === content)) continue;
    seen.add(key);
    memories.push({ key, type: kind, content });
  }
  return memories;
}

export interface MemoryExtractorFields {
  model: AuxModel;
  save: (configurable: Configurable, memories: Memory[]) => Promise<void>;
  kinds?: Readonly<Record<string, string>>;
  when?: (turn: FinishedTurn) => boolean;
  instructions?: string;
  /** The memories already kept that bear on the turn, at most `limit` (`knownMemories`). */
  known?: ((turn: FinishedTurn, limit: number) => Promise<Memory[]>) | null;
  maxKnown?: number;
}

/** A turn hook that asks `model` what to remember and hands it to `save`; only the user's words once the turn read outside content. */
export class MemoryExtractor implements TurnHook {
  readonly model: AuxModel;
  readonly save: MemoryExtractorFields["save"];
  readonly kinds: Readonly<Record<string, string>>;
  readonly when: (turn: FinishedTurn) => boolean;
  readonly instructions: string;
  readonly known: MemoryExtractorFields["known"];
  readonly maxKnown: number;

  constructor(fields: MemoryExtractorFields) {
    this.model = fields.model;
    this.save = fields.save;
    this.kinds = fields.kinds ?? DEFAULT_KINDS;
    this.when = fields.when ?? (() => true);
    this.instructions = fields.instructions ?? MEMORY_INSTRUCTIONS;
    this.known = fields.known ?? null;
    this.maxKnown = fields.maxKnown ?? MAX_KNOWN;
    Object.freeze(this);
  }

  /** The known memories for `turn`; none when there is no `known` or it fails. */
  async knownFor(turn: FinishedTurn): Promise<Memory[]> {
    if (!this.known || this.maxKnown < 1) return [];
    try {
      return (await this.known(turn, this.maxKnown))
        .slice(0, this.maxKnown)
        .map(({ key, type, content }) => ({ key, type, content }));
    } catch (error) {
      log.warn(`memory_extract: reading known memories failed: ${String(error)}`);
      return [];
    }
  }

  async afterTurn(turn: FinishedTurn): Promise<void> {
    if (!pyStrip(turn.question) || !this.when(turn)) return;
    const kinds = Object.entries(this.kinds)
      .map(([name, description]) => `- ${name}: ${description}`)
      .join("\n");
    const system = this.instructions.split("{kinds}").join(kinds);
    const known = await this.knownFor(turn);
    const said = turn.contentSeen ? userOnly(turn.question) : exchange(turn.question, turn.answer);
    const user = known.length ? `${said}\n\n${knownBlock(known)}` : said;
    const reply = await complete(this.model, system, user, { task: "memory_extract" });
    const memories = parseMemories(reply, this.kinds, known);
    if (memories.length) await this.save(turn.configurable, memories);
  }
}
