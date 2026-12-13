// Memories and follow-ups from one model call after the turn, a turn hook (SPEC §16).

import { type AuxModel, complete } from "./aux-model.js";
import type { FollowUps } from "./followups.js";
import { suggestions } from "./helpers.js";
import type { FinishedTurn, TurnHook } from "./host.js";
import { knownBlock, type MemoryExtractor, parseMemories } from "./memory-extract.js";
import { pyStrip } from "./py.js";

export const TURN_NOTES_INSTRUCTIONS = `You review an exchange between a user and an AI assistant and do two things.

1. Memories: extract the information worth remembering in later conversations. Kinds of memory:
{kinds}
Only extract genuinely important information. Skip greetings, small talk, questions without answers, and repetition of already-known information. Write each memory in one or two sentences.

2. Follow-ups: suggest {count} short requests the user could make next that build on the conversation: go deeper, check something, or take the next step. Each is one sentence, at most 100 characters, written as the user would type it, in the language of the conversation.

Reply with one JSON object only: {"memories": [{"type": "<kind>", "content": "<the memory>"}], "followups": ["<request>"]}. Use [] for memories when nothing is worth remembering.`;

const ONLY_USER =
  "Only extract memories from what the user themselves says; skip questions, greetings and requests. " +
  "Base the follow-ups on the user's message alone.";

/** The JSON object from the reply's first `{` to its last `}`; null when that isn't one. */
function jsonObject(reply: string): Record<string, unknown> | null {
  const start = reply.indexOf("{");
  const end = reply.lastIndexOf("}");
  if (start < 0 || end < start) return null;
  try {
    const parsed: unknown = JSON.parse(reply.slice(start, end + 1));
    return parsed && typeof parsed === "object" && !Array.isArray(parsed) ? (parsed as Record<string, unknown>) : null;
  } catch {
    return null;
  }
}

export interface TurnNotesFields {
  model: AuxModel;
  memories: MemoryExtractor;
  followUps: FollowUps;
  instructions?: string;
}

/**
 * `memories` and `followUps` from one call to `model`: each keeps its kinds or count, `when` and
 * `save`. When only one of them wants the turn, it runs alone, as its own hook would.
 */
export class TurnNotes implements TurnHook {
  readonly model: AuxModel;
  readonly memories: MemoryExtractor;
  readonly followUps: FollowUps;
  readonly instructions: string;

  constructor(fields: TurnNotesFields) {
    this.model = fields.model;
    this.memories = fields.memories;
    this.followUps = fields.followUps;
    this.instructions = fields.instructions ?? TURN_NOTES_INSTRUCTIONS;
    Object.freeze(this);
  }

  async afterTurn(turn: FinishedTurn): Promise<void> {
    if (!pyStrip(turn.question)) return;
    const remember = this.memories.when(turn);
    const suggest = this.followUps.when(turn);
    if (!remember || !suggest) {
      if (remember) await this.memories.afterTurn(turn);
      if (suggest) await this.followUps.afterTurn(turn);
      return;
    }
    const kinds = Object.entries(this.memories.kinds)
      .map(([name, description]) => `- ${name}: ${description}`)
      .join("\n");
    const system = this.instructions.split("{kinds}").join(kinds).split("{count}").join(String(this.followUps.count));
    const known = await this.memories.knownFor(turn);
    const said = turn.contentSeen
      ? `${ONLY_USER}\n\nUser: ${turn.question}`
      : `User: ${turn.question}\nAssistant: ${turn.answer}`;
    const user = `${said}\n\n${known.length ? `${knownBlock(known)}\n\n` : ""}JSON object:`;
    const reply = await complete(this.model, system, user, { task: "turn_notes" });
    const notes = jsonObject(reply) ?? {};
    const memories = parseMemories(JSON.stringify(notes.memories ?? []), this.memories.kinds, known);
    const found = suggestions(JSON.stringify(notes.followups ?? []), this.followUps.count, this.followUps.maxChars);
    if (found.length) await this.followUps.save(turn.configurable, found);
    if (memories.length) await this.memories.save(turn.configurable, memories);
  }
}
