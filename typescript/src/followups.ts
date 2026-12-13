// Follow-up suggestions, a turn hook (SPEC §16).

import { type AuxModel, complete } from "./aux-model.js";
import type { Configurable } from "./context.js";
import { suggestions } from "./helpers.js";
import type { FinishedTurn, TurnHook } from "./host.js";
import { pyStrip } from "./py.js";

export const FOLLOWUP_INSTRUCTIONS =
  "You suggest what the user could ask an AI assistant next, after its answer. " +
  "Write {count} short follow-up requests that build on the conversation: go " +
  "deeper, check something, or take the next step. Each is one sentence, at most " +
  "100 characters, written as the user would type it, in the language of the " +
  "conversation. Return only a JSON array of {count} strings.";

export interface FollowUpsFields {
  model: AuxModel;
  save: (configurable: Configurable, suggestions: string[]) => Promise<void>;
  count?: number;
  when?: (turn: FinishedTurn) => boolean;
  instructions?: string;
  maxChars?: number;
}

/** A turn hook that asks `model` for next requests and hands them to `save`; from the question alone once the turn read outside content. */
export class FollowUps implements TurnHook {
  readonly model: AuxModel;
  readonly save: FollowUpsFields["save"];
  readonly count: number;
  readonly when: (turn: FinishedTurn) => boolean;
  readonly instructions: string;
  readonly maxChars: number;
  /** Suggestions for an answer the user has moved past are no use. */
  readonly dropWhenSuperseded = true;

  constructor(fields: FollowUpsFields) {
    this.model = fields.model;
    this.save = fields.save;
    this.count = fields.count ?? 3;
    this.when = fields.when ?? (() => true);
    this.instructions = fields.instructions ?? FOLLOWUP_INSTRUCTIONS;
    this.maxChars = fields.maxChars ?? 140;
    Object.freeze(this);
  }

  async afterTurn(turn: FinishedTurn): Promise<void> {
    if (!pyStrip(turn.question) || !this.when(turn)) return;
    const system = this.instructions.split("{count}").join(String(this.count));
    const user = turn.contentSeen
      ? `User: ${turn.question}\n\nJSON array:`
      : `User: ${turn.question}\nAssistant: ${turn.answer}\n\nJSON array:`;
    const reply = await complete(this.model, system, user, { task: "followups" });
    const found = suggestions(reply, this.count, this.maxChars);
    if (found.length) await this.save(turn.configurable, found);
  }
}
