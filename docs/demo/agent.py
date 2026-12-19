"""The README's crash demo: a run killed mid-turn is taken over by the next process.

    python agent.py "Charge the 120 EUR deposit and send a receipt"
    python agent.py --recover

DATABASE_URL names the Postgres the runs are kept in. The model is scripted from the
conversation, so the demo needs no API key and runs the same every time.
"""

import asyncio
import logging
import os
import sys

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import tool
from psycopg_pool import AsyncConnectionPool

from agentruntime import PostgresThreadStore, create_agent_runtime, make_host

THREAD = {"configurable": {"thread_id": "deposit-42"}}
DIM, RESET, GREEN, CYAN = "\033[2m", "\033[0m", "\033[32m", "\033[36m"
pool: AsyncConnectionPool


@tool
async def charge_card(amount: float) -> str:
    """Charge the customer's card."""
    async with pool.connection() as conn:
        await conn.execute("INSERT INTO ledger (amount) VALUES (%s)", (amount,))
    print(f"  {CYAN}→ charge_card{RESET}({amount:.0f})    {GREEN}charged{RESET}", flush=True)
    return "charged"


@tool
async def send_receipt(amount: float) -> str:
    """Email the customer a receipt."""
    print(f"  {CYAN}→ send_receipt{RESET}({amount:.0f})   {GREEN}sent{RESET}", flush=True)
    return "sent"


class Clerk(BaseChatModel):
    """Charges, then sends the receipt, then answers: what a model would do here."""

    @property
    def _llm_type(self) -> str:
        return "clerk"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        raise NotImplementedError

    async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
        print(f"  {DIM}thinking…{RESET}", flush=True)
        await asyncio.sleep(1.2)
        done = {m.name for m in messages if isinstance(m, ToolMessage)}
        if "charge_card" not in done:
            reply = AIMessage(
                "", tool_calls=[{"name": "charge_card", "args": {"amount": 120}, "id": "c1"}]
            )
        elif "send_receipt" not in done:
            reply = AIMessage(
                "", tool_calls=[{"name": "send_receipt", "args": {"amount": 120}, "id": "c2"}]
            )
        else:
            reply = AIMessage("Charged 120 EUR and sent the receipt.")
        return ChatResult(generations=[ChatGeneration(message=reply)])


async def main() -> None:
    global pool
    pool = AsyncConnectionPool(os.environ["DATABASE_URL"], open=False)
    await pool.open()
    async with pool.connection() as conn:
        await conn.execute("CREATE TABLE IF NOT EXISTS ledger (amount numeric)")
    threads = PostgresThreadStore(pool)
    await threads.setup()
    agent = create_agent_runtime(
        threads, host=make_host(Clerk(), [charge_card, send_receipt]), lease_seconds=3
    )
    await agent.start()

    if sys.argv[1] == "--recover":
        print(f"{DIM}looking for runs whose process died…{RESET}", flush=True)
        while not (orphans := await agent.orphans()):
            await asyncio.sleep(0.5)
        thread_id, run = orphans[0]
        print(f"found {thread_id}: its process died mid-run. Taking it over.", flush=True)
        await agent.adopt(thread_id, run)
        values = await agent.ainvoke(
            None, {"configurable": {"thread_id": thread_id, "run_id": run.id}}
        )
    else:
        question = sys.argv[1]
        print(f"you:   {question}", flush=True)
        values = await agent.ainvoke({"messages": [HumanMessage(question)]}, THREAD)

    print(f"agent: {values['messages'][-1].content}", flush=True)
    async with pool.connection() as conn:
        count = (await (await conn.execute("SELECT count(*) FROM ledger")).fetchone())[0]
    print(f"{GREEN}✓ card charged {count} time{'s' if count != 1 else ''}{RESET}", flush=True)
    await agent.stop()
    await pool.close()


if __name__ == "__main__":
    logging.disable(logging.CRITICAL)
    asyncio.run(main())
