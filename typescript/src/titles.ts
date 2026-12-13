// Chat titles (SPEC §17).

import { BaseMessage } from "@langchain/core/messages";

import { type AuxModel, complete, messageText } from "./aux-model.js";
import type { Configurable } from "./context.js";
import { log } from "./log.js";
import { isAI, isHuman } from "./messages.js";
import { pyCollapse, pySlice, pyStrip } from "./py.js";
import { emitEvent } from "./streaming.js";

export const TITLE_INSTRUCTIONS =
  "Generate concise, specific chat titles. Return only the title with no " +
  "quotes or punctuation at the end. Prefer 3-7 words and include the " +
  "concrete task when possible.";

const QUOTE_ENDS = /^["']|["']$/g;

/** A message, or a `{role, content}` map. */
export type ConversationItem = BaseMessage | { role?: unknown; content?: unknown };

function lines(conversation: readonly ConversationItem[]): string[] {
  const out: string[] = [];
  for (const message of conversation) {
    let role: string;
    let text: string;
    if (message instanceof BaseMessage) {
      if (isHuman(message)) role = "user";
      else if (isAI(message)) role = "assistant";
      else continue;
      text = messageText(message.content);
    } else if (message && typeof message === "object") {
      role = message.role ? String(message.role) : "";
      text = messageText(message.content || "");
    } else continue;
    if (pyStrip(text)) out.push(`${role}: ${text}`);
  }
  return out;
}

/** A short title for `conversation`; throws when there is nothing to title or the model gives no title. */
export async function makeTitle(
  model: AuxModel,
  conversation: readonly ConversationItem[],
  options: { instructions?: string; maxChars?: number } = {},
): Promise<string> {
  const rendered = lines(conversation);
  if (!rendered.length) throw new Error("nothing to title");
  const user = `Conversation:\n${rendered.join("\n")}\n\nTitle:`;
  const raw = await complete(model, options.instructions ?? TITLE_INSTRUCTIONS, user, { task: "title" });
  const title = pySlice(pyCollapse(raw.replace(QUOTE_ENDS, "")), 0, options.maxChars ?? 80);
  if (!title) throw new Error("the model returned no title");
  return title;
}

export interface TitlesFields {
  model: AuxModel;
  save: (configurable: Configurable, title: string) => Promise<void>;
  instructions?: string;
  turns?: number;
  /** May return a promise. */
  wanted?: (configurable: Configurable) => boolean | Promise<boolean>;
  maxChars?: number;
}

/** Titles a conversation on its first `turns` turns while `wanted(configurable)`. */
export class Titles {
  readonly model: AuxModel;
  readonly save: TitlesFields["save"];
  readonly instructions: string;
  readonly turns: number;
  readonly wanted: NonNullable<TitlesFields["wanted"]>;
  readonly maxChars: number;

  constructor(fields: TitlesFields) {
    this.model = fields.model;
    this.save = fields.save;
    this.instructions = fields.instructions ?? TITLE_INSTRUCTIONS;
    this.turns = fields.turns ?? 2;
    this.wanted = fields.wanted ?? (() => true);
    this.maxChars = fields.maxChars ?? 80;
    Object.freeze(this);
  }

  due(turn: number): boolean {
    return turn >= 1 && turn <= this.turns;
  }

  /** Ask `wanted`, make the title, emit it as a `title` event and save it. */
  async run(messages: readonly BaseMessage[], configurable: Configurable): Promise<void> {
    try {
      if (!(await this.wanted(configurable))) return;
      const title = await makeTitle(this.model, messages, { instructions: this.instructions, maxChars: this.maxChars });
      emitEvent({ type: "title", title });
      await this.save(configurable, title);
    } catch (error) {
      log.warn(`title for thread ${String(configurable.thread_id)} failed: ${String(error)}`);
    }
  }
}
