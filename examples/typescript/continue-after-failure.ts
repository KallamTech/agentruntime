// A run that fails halfway continues from the step it was in, and nothing runs twice.
//
// The agent charges a card and sends a receipt, then the model provider goes down before the
// agent can answer. The run is saved as failed, at the step it was in. Continuing it makes only
// the model call that failed: the card is not charged again.
//
//   npx tsx continue-after-failure.ts
//
// With PostgresThreadStore (npm install pg) the same holds across processes: a run cut by a
// deploy or a crash is continued by the next process (runtime.orphans(), adopt()).
//
// The model's replies are scripted, so the run is the same every time.

import assert from "node:assert/strict";

import { AIMessage, HumanMessage } from "@langchain/core/messages";
import { tool } from "@langchain/core/tools";
import { z } from "zod";

import { createAgentRuntime, MemoryThreadStore } from "kare-ai";
import { makeHost, ScriptedChatModel } from "kare-ai/testing";

const charges: number[] = [];

const chargeCard = tool(
  ({ amount }) => {
    charges.push(amount);
    console.log(`  [charge_card] ${amount.toFixed(2)} EUR`);
    return "charged";
  },
  { name: "charge_card", description: "Charge the customer's card.", schema: z.object({ amount: z.number() }) },
);

const sendReceipt = tool(
  ({ amount }) => {
    console.log(`  [send_receipt] ${amount.toFixed(2)} EUR`);
    return "sent";
  },
  { name: "send_receipt", description: "Email the customer a receipt.", schema: z.object({ amount: z.number() }) },
);

const model = new ScriptedChatModel({
  responses: [
    new AIMessage({ content: "", tool_calls: [{ name: "charge_card", args: { amount: 120 }, id: "c1" }] }),
    new AIMessage({ content: "", tool_calls: [{ name: "send_receipt", args: { amount: 120 }, id: "c2" }] }),
    new Error("the model provider is down"),
    new AIMessage("Charged 120.00 EUR and sent the receipt."),
  ],
});

const runtime = createAgentRuntime(new MemoryThreadStore(), { host: makeHost(model, [chargeCard, sendReceipt]) });
const config = { configurable: { thread_id: "failure-demo" } };

const request = "Charge the 120 EUR deposit and send a receipt.";
console.log(`you:   ${request}`);
try {
  await runtime.invoke({ messages: [new HumanMessage(request)] }, config);
} catch (error) {
  console.log(`\nThe turn failed: ${(error as Error).message}`);
}
const run = await runtime.runOf(config);
console.log(`The run is ${run?.state}, at the step '${run?.step}'. Continuing it.\n`);

const values = await runtime.invoke(null, config);
console.log(`agent: ${values.messages.at(-1)?.content}\n`);
console.log(`card charged ${charges.length} time(s)`);
assert.deepEqual(charges, [120]);
