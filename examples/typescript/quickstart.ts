// An agent with two tools, on a model of your choice or a scripted one.
//
//   npx tsx quickstart.ts                                  # no key: a scripted model
//   OPENAI_API_KEY=sk-... npx tsx quickstart.ts            # OpenAI
//   OPENAI_BASE_URL=http://localhost:11434/v1 OPENAI_API_KEY=ollama \
//     KARE_MODEL=qwen3:8b npx tsx quickstart.ts            # Ollama, or any OpenAI-compatible server

import { AIMessage, HumanMessage } from "@langchain/core/messages";
import type { BaseChatModel } from "@langchain/core/language_models/chat_models";
import { tool } from "@langchain/core/tools";
import { z } from "zod";

import { createAgentRuntime, MemoryThreadStore } from "kare-ai";
import { makeHost, ScriptedChatModel } from "kare-ai/testing";

const ORDERS: Record<string, { status: string; carrier: string | null; eta: string }> = {
  "1042": { status: "shipped", carrier: "DHL", eta: "Thursday" },
  "1043": { status: "packing", carrier: null, eta: "next week" },
};

const lookupOrder = tool(
  ({ orderId }) => {
    const order = ORDERS[orderId];
    return order ? `order ${orderId}: ${JSON.stringify(order)}` : `no order ${orderId}`;
  },
  {
    name: "lookup_order",
    description: "Look up an order's status by its number.",
    schema: z.object({ orderId: z.string() }),
  },
);

const listOrders = tool(() => Object.keys(ORDERS).join(", "), {
  name: "list_orders",
  description: "List the customer's open orders.",
  schema: z.object({}),
});

async function chatModel(): Promise<BaseChatModel> {
  if (process.env.OPENAI_API_KEY) {
    const { ChatOpenAI } = await import("@langchain/openai");
    return new ChatOpenAI({ model: process.env.KARE_MODEL ?? "gpt-4.1-mini" });
  }
  console.log("(no OPENAI_API_KEY: a scripted model plays the agent's part)\n");
  return new ScriptedChatModel({
    responses: [
      new AIMessage({
        content: "",
        tool_calls: [
          { name: "lookup_order", args: { orderId: "1042" }, id: "c1" },
          { name: "lookup_order", args: { orderId: "1043" }, id: "c2" },
        ],
      }),
      new AIMessage(
        "Order 1042 has shipped with DHL and arrives Thursday. Order 1043 is still being packed and ships next week.",
      ),
    ],
  });
}

const host = makeHost(await chatModel(), [lookupOrder, listOrders]);
const runtime = createAgentRuntime(new MemoryThreadStore(), { host });
const config = { configurable: { thread_id: "quickstart" } };

const question = "Where are my orders 1042 and 1043?";
console.log(`you:   ${question}`);
const values = await runtime.invoke({ messages: [new HumanMessage(question)] }, config);
for (const message of values.messages) {
  for (const call of (message as AIMessage).tool_calls ?? []) {
    console.log(`tool:  ${call.name}(${JSON.stringify(call.args)})`);
  }
}
console.log(`agent: ${values.messages.at(-1)?.content}`);
