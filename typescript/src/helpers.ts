// One-shot helpers a host calls itself: starter prompts and conversation sections (SPEC §20).

import { type AuxModel, complete } from "./aux-model.js";
import { pyCollapse, pyLen, pyRstrip, pySlice, pyStr, pyStrip, rstripChars } from "./py.js";

export const STARTER_INSTRUCTIONS =
  "You suggest things a user could ask an AI assistant about their documents. " +
  "Given the document list, write {count} short, specific requests that would be " +
  "genuinely useful for THESE documents: name concrete documents, parties, amounts " +
  "or dates when the list gives them, and mix task types (summarize, compare, " +
  "extract, draft). Each request is one sentence, at most 110 characters, written " +
  "as the user would type it. Write in the language of the document titles and " +
  "summaries. Return only a JSON array of {count} strings.";

export const SECTION_INSTRUCTIONS =
  "You split a conversation between a user and an AI assistant into topic " +
  "sections, like chapters. You are given the user's messages in order, " +
  "numbered. Consecutive messages about the same topic or task belong to one " +
  "section: follow-up questions, corrections, 'now do the same for X' and " +
  "replies to the assistant's questions all stay in the section. Start a new " +
  "section only when the user moves to a different topic or task. Prefer fewer, " +
  "meaningful sections over many small ones. Title each section in 2-6 words, " +
  "specific to its content, no quotes, no trailing punctuation, in the language " +
  "of the messages. Return only a JSON array of objects " +
  '{"start": <number of the first message in the section>, "title": "..."} ' +
  "in order; the first section must start at the first number given.";

const MAX_TITLE_CHARS = 60;
const MAX_MESSAGE_CHARS = 300;

/** The JSON array from the reply's first `[` to its last `]`, so a code fence or prose around it doesn't matter; null when that isn't one. */
export function jsonArray(reply: string): unknown[] | null {
  const start = reply.indexOf("[");
  const end = reply.lastIndexOf("]");
  if (start < 0 || end < start) return null;
  try {
    const parsed: unknown = JSON.parse(reply.slice(start, end + 1));
    return Array.isArray(parsed) ? parsed : null;
  } catch {
    return null;
  }
}

/** The strings of a JSON array reply: collapsed, non-empty, short enough, each once. */
export function suggestions(reply: string, count: number, maxChars: number): string[] {
  const out: string[] = [];
  for (const item of jsonArray(reply) ?? []) {
    if (typeof item !== "string") continue;
    const text = pyCollapse(item);
    if (text && pyLen(text) <= maxChars && !out.includes(text)) out.push(text);
  }
  return out.slice(0, count);
}

/** Requests a user could start a chat with, from `corpus`; throws when the model gives none. */
export async function starterPrompts(
  model: AuxModel,
  corpus: string,
  options: { instructions?: string; count?: number; maxChars?: number } = {},
): Promise<string[]> {
  const count = options.count ?? 4;
  const system = (options.instructions ?? STARTER_INSTRUCTIONS).split("{count}").join(String(count));
  const reply = await complete(model, system, `${corpus}\n\nJSON array:`, { task: "starter_prompts" });
  const prompts = suggestions(reply, count, options.maxChars ?? 140);
  if (!prompts.length) throw new Error("the model returned no usable prompts");
  return prompts;
}

export interface Section {
  message_id: string;
  title: string;
}

function cleanTitle(raw: unknown): string {
  if (typeof raw !== "string") return "";
  const title = pyCollapse(raw).replace(/^["'“”]+/, "");
  return pyRstrip(pySlice(rstripChars(title, "\"'“”.:;, "), 0, MAX_TITLE_CHARS));
}

function parse(reply: string, first: number, last: number): [number, string][] {
  const out: [number, string][] = [];
  for (const item of jsonArray(reply) ?? []) {
    if (!item || typeof item !== "object" || Array.isArray(item)) continue;
    const start = (item as Record<string, unknown>).start;
    const title = cleanTitle((item as Record<string, unknown>).title);
    if (typeof start !== "number" || !Number.isInteger(start) || !title) continue;
    if (start < first || start > last || (out.length && start <= out[out.length - 1]![0])) continue;
    out.push([start, title]);
  }
  if (!out.length || out[0]![0] !== first) return [];
  return out;
}

function usableCache(cached: Record<string, unknown> | null | undefined, ids: string[]): Section[] {
  const sections = cached?.sections;
  if (!Array.isArray(sections) || !sections.length) return [];
  const positions: number[] = [];
  for (const section of sections) {
    if (!section || typeof section !== "object") return [];
    const s = section as Record<string, unknown>;
    if (!ids.includes(s.message_id as string) || !s.title) return [];
    positions.push(ids.indexOf(s.message_id as string));
  }
  const sorted = [...new Set(positions)].sort((a, b) => a - b);
  if (sorted.length !== positions.length || sorted.some((v, i) => v !== positions[i]) || positions[0] !== 0) return [];
  return sections.map((s) => ({
    message_id: (s as Section).message_id,
    title: (s as Section).title,
  }));
}

/** Topic sections of a conversation's user messages, re-reading only from the last cached section; throws when the reply can't be used. */
export async function segment(
  model: AuxModel,
  userMessages: readonly Record<string, unknown>[],
  cached: Record<string, unknown> | null = null,
  options: { instructions?: string; minMessages?: number; window?: number } = {},
): Promise<Section[]> {
  const messages = userMessages.filter((m) => pyStrip(String(m.content || "")));
  if (messages.length < (options.minMessages ?? 4)) return [];
  const ids = messages.map((m) => pyStr(m.id));
  const previous = usableCache(cached, ids);
  if (previous.length && cached?.count === messages.length) return previous;
  const frozen = previous.slice(0, -1);
  const currentTitle = previous.length ? previous[previous.length - 1]!.title : null;
  let windowStart = previous.length ? ids.indexOf(previous[previous.length - 1]!.message_id) : 0;
  windowStart = Math.max(windowStart, messages.length - (options.window ?? 60));
  const lines = messages
    .slice(windowStart)
    .map((m, i) => `${i + 1}. ${pySlice(pyCollapse(String(m.content)), 0, MAX_MESSAGE_CHARS)}`);
  let context = "";
  if (frozen.length) {
    context += `Earlier sections (already fixed, for context only): ${frozen.map((s) => s.title).join("; ")}.\n`;
  }
  if (currentTitle) {
    context +=
      `Message 1 opens an existing section titled "${currentTitle}". Find where that ` +
      "section ends: list it, reusing its title if it still fits, and then every new " +
      "section that starts after it.\n";
  }
  const user = `${context}Messages:\n${lines.join("\n")}\n\nJSON array:`;
  const reply = await complete(model, options.instructions ?? SECTION_INSTRUCTIONS, user, { task: "sections" });
  const parsed = parse(reply, 1, lines.length);
  if (!parsed.length) throw new Error("the model returned no usable sections");
  const fresh = parsed.map(([start, title]) => ({ message_id: ids[windowStart + start - 1]!, title }));
  fresh[0]!.message_id = previous.length ? previous[previous.length - 1]!.message_id : ids[0]!;
  return [...frozen, ...fresh];
}
