import { AIMessage } from "@langchain/core/messages";
import { describe, expect, it } from "vitest";

import { AuxModel } from "../src/aux-model.js";
import { FOLLOWUP_INSTRUCTIONS, FollowUps } from "../src/followups.js";
import type { FinishedTurn } from "../src/host.js";
import { MemoryExtractor } from "../src/memory-extract.js";
import { ScriptedChatModel, StaticModels } from "../src/testing.js";
import { TurnNotes } from "../src/turn-notes.js";

const turn: FinishedTurn = {
  threadId: "t",
  runId: "r",
  turn: 1,
  question: "How long is the lease?",
  answer: "Three years.",
  contentSeen: false,
  configurable: {},
};

describe("TurnNotes", () => {
  it("runs a part alone, with its own prompt, when the other doesn't want the turn", async () => {
    const model = new ScriptedChatModel({ responses: [new AIMessage('["When does it end?"]')] });
    const aux = new AuxModel({ models: new StaticModels(model), modelId: "aux" });
    const saved: string[][] = [];
    const notes = new TurnNotes({
      model: aux,
      memories: new MemoryExtractor({ model: aux, save: () => Promise.resolve(), when: () => false }),
      followUps: new FollowUps({
        model: aux,
        save: (_c, found) => {
          saved.push(found);
          return Promise.resolve();
        },
      }),
    });

    await notes.afterTurn(turn);

    expect(saved).toEqual([["When does it end?"]]);
    expect(model.calls).toHaveLength(1);
    expect(model.calls[0]![0]!.content).toBe(FOLLOWUP_INSTRUCTIONS.split("{count}").join("3"));
  });
});
