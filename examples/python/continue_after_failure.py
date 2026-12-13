"""A run that fails halfway continues from the step it was in, and nothing runs twice.

The agent charges a card and sends a receipt, then the model provider goes down before the agent
can answer. The run is saved as failed, at the step it was in. Continuing it makes only the model
call that failed: the card is not charged again.

    python continue_after_failure.py

With PostgresThreadStore (pip install "kare-ai[postgres]") the same holds across processes: a
run cut by a deploy or a crash is continued by the next process (runtime.orphans(), adopt()).

The model's replies are scripted, so the run is the same every time.
"""

import asyncio
import logging

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import tool

from kare import MemoryThreadStore, create_agent_runtime
from kare.testing import ScriptedChatModel, make_host

charges: list[float] = []


@tool
def charge_card(amount: float) -> str:
    """Charge the customer's card."""
    charges.append(amount)
    print(f"  [charge_card] {amount:.2f} EUR")
    return "charged"


@tool
def send_receipt(amount: float) -> str:
    """Email the customer a receipt."""
    print(f"  [send_receipt] {amount:.2f} EUR")
    return "sent"


model = ScriptedChatModel(
    responses=[
        AIMessage(
            content="",
            tool_calls=[{"name": "charge_card", "args": {"amount": 120.0}, "id": "c1"}],
        ),
        AIMessage(
            content="",
            tool_calls=[{"name": "send_receipt", "args": {"amount": 120.0}, "id": "c2"}],
        ),
        ConnectionError("the model provider is down"),
        AIMessage(content="Charged 120.00 EUR and sent the receipt."),
    ]
)


async def main() -> None:
    store = MemoryThreadStore()
    config = {"configurable": {"thread_id": "failure-demo"}}
    question = "Charge the 120 EUR deposit and send a receipt."

    runtime = create_agent_runtime(store, host=make_host(model, [charge_card, send_receipt]))
    print(f"you:   {question}")
    try:
        await runtime.ainvoke({"messages": [HumanMessage(question)]}, config)
    except ConnectionError as error:
        print(f"\nThe turn failed: {error}")
    run = await runtime.run_of(config)
    print(f"The run is {run.state}, at the step {run.step!r}. Continuing it.\n")

    values = await runtime.ainvoke(None, config)
    print(f"agent: {values['messages'][-1].content}\n")
    print(f"card charged {len(charges)} time(s)")
    assert charges == [120.0]


if __name__ == "__main__":
    logging.getLogger("kare").setLevel(logging.CRITICAL)
    asyncio.run(main())
