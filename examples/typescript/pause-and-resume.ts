// A tool asks the user before it acts, and nothing else in its batch runs twice.
//
// The agent sends the customer an email and refunds an order in one batch of tool calls. The
// refund asks the user first: the run pauses, saved with the email already sent. When the answer
// comes back, only the refund runs again; the email is not sent a second time.
//
//   npx tsx pause-and-resume.ts
//
// The model's replies are scripted, so the run is the same every time. Any chat model works in
// their place.

import assert from "node:assert/strict";

import { AIMessage, HumanMessage } from "@langchain/core/messages";
import { tool } from "@langchain/core/tools";
import { z } from "zod";

import { createAgentRuntime, interrupt, MemoryThreadStore, Resume, ToolPolicy } from "kare-ai";
import { makeHost, ScriptedChatModel } from "kare-ai/testing";

const sent: string[] = [];
const refunded: string[] = [];

const sendEmail = tool(
  ({ to, text }) => {
    sent.push(to);
    console.log(`  [send_email] to ${to}: ${text}`);
    return "sent";
  },
  { name: "send_email", description: "Send an email.", schema: z.object({ to: z.string(), text: z.string() }) },
);

const refund = tool(
  ({ orderId, amount }) => {
    const answer = interrupt({ question: `Refund ${amount.toFixed(2)} EUR on order ${orderId}?` });
    if (answer !== "yes") return "the user said no";
    refunded.push(orderId);
    console.log(`  [refund] order ${orderId}: ${amount.toFixed(2)} EUR`);
    return "refunded";
  },
  {
    name: "refund",
    description: "Refund an order. Asks the user first.",
    schema: z.object({ orderId: z.string(), amount: z.number() }),
  },
);

const model = new ScriptedChatModel({
  responses: [
    new AIMessage({
      content: "",
      tool_calls: [
        { name: "send_email", args: { to: "sam@example.com", text: "We're sorry, a refund is on its way." }, id: "c1" },
        { name: "refund", args: { orderId: "1042", amount: 49.9 }, id: "c2" },
      ],
    }),
    new AIMessage("Done: Sam has the apology and order 1042 is refunded."),
  ],
});

const host = makeHost(model, [sendEmail, refund], { policy: new ToolPolicy({ pausing: ["refund"] }) });
const runtime = createAgentRuntime(new MemoryThreadStore(), { host });
const config = { configurable: { thread_id: "pause-demo" } };

const request = "Order 1042 arrived broken. Apologise to Sam and refund it.";
console.log(`you:   ${request}`);
await runtime.invoke({ messages: [new HumanMessage(request)] }, config);

const state = await runtime.getState(config);
const run = await runtime.runOf(config);
console.log(`\nThe run is ${run?.state}, waiting for: ${(state.pending?.value as { question: string }).question}`);
console.log("you:   yes\n");

const values = await runtime.invoke(new Resume("yes"), config);
console.log(`agent: ${values.messages.at(-1)?.content}\n`);
console.log(`emails sent: ${sent.length}, refunds: ${refunded.length}`);
assert.deepEqual([sent, refunded], [["sam@example.com"], ["1042"]]);
