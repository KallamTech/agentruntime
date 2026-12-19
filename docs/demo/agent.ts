// The README's crash demo: a run killed mid-turn is taken over by the next process.
//
//   npx tsx agent.ts "Charge the 120 EUR deposit and send a receipt"
//   npx tsx agent.ts --recover
//
// DATABASE_URL names the Postgres the runs are kept in. The model is scripted from the
// conversation, so the demo needs no API key and runs the same every time.

import { BaseChatModel } from "@langchain/core/language_models/chat_models";
import {
  AIMessage,
  type BaseMessage,
  HumanMessage,
  ToolMessage,
} from "@langchain/core/messages";
import type { ChatResult } from "@langchain/core/outputs";
import { tool } from "@langchain/core/tools";
import {
  createAgentRuntime,
  makeHost,
  PostgresThreadStore,
} from "@kallamtech/agentruntime";
import pg from "pg";
import { z } from "zod";

const THREAD = { configurable: { thread_id: "deposit-42" } };
const [DIM, RESET, GREEN, CYAN] = [
  "\x1b[2m",
  "\x1b[0m",
  "\x1b[32m",
  "\x1b[36m",
];
const pool = new pg.Pool({ connectionString: process.env.DATABASE_URL });

const chargeCard = tool(
  async ({ amount }) => {
    await pool.query("INSERT INTO ledger (amount) VALUES ($1)", [amount]);
    console.log(
      `  ${CYAN}→ chargeCard${RESET}(${amount})     ${GREEN}charged${RESET}`,
    );
    return "charged";
  },
  {
    name: "chargeCard",
    description: "Charge the customer's card.",
    schema: z.object({ amount: z.number() }),
  },
);

const sendReceipt = tool(
  async ({ amount }) => {
    console.log(
      `  ${CYAN}→ sendReceipt${RESET}(${amount})    ${GREEN}sent${RESET}`,
    );
    return "sent";
  },
  {
    name: "sendReceipt",
    description: "Email the customer a receipt.",
    schema: z.object({ amount: z.number() }),
  },
);

class Clerk extends BaseChatModel {
  _llmType(): string {
    return "clerk";
  }

  override bindTools(): this {
    return this;
  }

  async _generate(messages: BaseMessage[]): Promise<ChatResult> {
    console.log(`  ${DIM}thinking…${RESET}`);
    await new Promise((resolve) => setTimeout(resolve, 1200));
    const done = new Set(
      messages
        .filter((m) => m instanceof ToolMessage)
        .map((m) => (m as ToolMessage).name),
    );
    const call = (name: string, id: string) =>
      new AIMessage({
        content: "",
        tool_calls: [{ name, args: { amount: 120 }, id }],
      });
    const reply = !done.has("chargeCard")
      ? call("chargeCard", "c1")
      : !done.has("sendReceipt")
        ? call("sendReceipt", "c2")
        : new AIMessage("Charged 120 EUR and sent the receipt.");
    return { generations: [{ message: reply, text: "" }] };
  }
}

await pool.query("CREATE TABLE IF NOT EXISTS ledger (amount numeric)");
const threads = new PostgresThreadStore(pool);
await threads.setup();
const agent = createAgentRuntime(threads, {
  host: makeHost(new Clerk({}), [chargeCard, sendReceipt]),
  leaseSeconds: 3,
});
await agent.start();

let values;
if (process.argv[2] === "--recover") {
  console.log(`${DIM}looking for runs whose process died…${RESET}`);
  let orphans = await agent.orphans();
  while (!orphans.length) {
    await new Promise((resolve) => setTimeout(resolve, 500));
    orphans = await agent.orphans();
  }
  const [threadId, run] = orphans[0];
  console.log(`found ${threadId}: its process died mid-run. Taking it over.`);
  await agent.adopt(threadId, run);
  values = await agent.invoke(null, {
    configurable: { thread_id: threadId, run_id: run.id },
  });
} else {
  console.log(`you:   ${process.argv[2]}`);
  values = await agent.invoke(
    { messages: [new HumanMessage(process.argv[2])] },
    THREAD,
  );
}

console.log(`agent: ${String(values.messages.at(-1)?.content)}`);
const { rows } = await pool.query("SELECT count(*)::int AS n FROM ledger");
console.log(
  `${GREEN}✓ card charged ${rows[0].n} time${rows[0].n === 1 ? "" : "s"}${RESET}`,
);
await agent.stop();
await pool.end();
