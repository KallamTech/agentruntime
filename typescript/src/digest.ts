// The built-in result digester (SPEC §8).

import { type AuxModel, complete } from "./aux-model.js";
import type { ResultDigester } from "./host.js";
import { pyJsonDumps, pySlice } from "./py.js";

export const DIGEST_INSTRUCTIONS =
  "You write the note that replaces a tool result once it leaves an assistant's context. " +
  "In at most three sentences, state the facts in the result that bear on the user's " +
  "question: names, dates, amounts, conclusions. Keep every citation tag exactly as written. " +
  "If nothing in it bears on the question, say what it covers. No preamble.";

export interface ModelDigesterFields {
  model: AuxModel;
  instructions?: string | null;
  maxInputChars?: number;
  maxChars?: number;
  /** `wrap(digest, result)` marks a digest written from outside content. */
  wrap?: ((digest: string, result: string) => string) | null;
}

/** A `ResultDigester` that asks `model` for a few sentences on each stored result. */
export class ModelDigester implements ResultDigester {
  readonly model: AuxModel;
  readonly instructions: string | null;
  readonly maxInputChars: number;
  readonly maxChars: number;
  readonly wrap: ((digest: string, result: string) => string) | null;

  constructor(fields: ModelDigesterFields) {
    this.model = fields.model;
    this.instructions = fields.instructions ?? null;
    this.maxInputChars = fields.maxInputChars ?? 40_000;
    this.maxChars = fields.maxChars ?? 1_200;
    this.wrap = fields.wrap ?? null;
    Object.freeze(this);
  }

  async digest(tool: string, args: Record<string, unknown>, content: string, question: string): Promise<string | null> {
    const user =
      `Question: ${question}\n\nTool: ${tool}(${pySlice(pyJsonDumps(args), 0, 500)})\n\n` +
      `Result:\n${pySlice(content, 0, this.maxInputChars)}`;
    const reply = await complete(this.model, this.instructions || DIGEST_INSTRUCTIONS, user, { task: "result_digest" });
    const text = pySlice(reply, 0, this.maxChars);
    if (!text) return null;
    return this.wrap ? this.wrap(text, content) : text;
  }
}
