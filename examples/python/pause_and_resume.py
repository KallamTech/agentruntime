"""A tool asks the user before it acts, and nothing else in its batch runs twice.

The agent sends the customer an email and refunds an order in one batch of tool calls. The refund
asks the user first: the run pauses, saved with the email already sent. When the answer comes
back, only the refund runs again; the email is not sent a second time.

    python pause_and_resume.py

The model's replies are scripted, so the run is the same every time. Any chat model works in
their place.
"""

import asyncio
import logging

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import tool

from kare import MemoryThreadStore, Resume, ToolPolicy, create_agent_runtime, interrupt
from kare.testing import ScriptedChatModel, make_host

sent: list[str] = []
refunded: list[str] = []


@tool
def send_email(to: str, text: str) -> str:
    """Send an email."""
    sent.append(to)
    print(f"  [send_email] to {to}: {text}")
    return "sent"


@tool
def refund(order_id: str, amount: float) -> str:
    """Refund an order. Asks the user first."""
    answer = interrupt({"question": f"Refund {amount:.2f} EUR on order {order_id}?"})
    if answer != "yes":
        return "the user said no"
    refunded.append(order_id)
    print(f"  [refund] order {order_id}: {amount:.2f} EUR")
    return "refunded"


model = ScriptedChatModel(
    responses=[
        AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "send_email",
                    "args": {
                        "to": "sam@example.com",
                        "text": "We're sorry, a refund is on its way.",
                    },
                    "id": "c1",
                },
                {"name": "refund", "args": {"order_id": "1042", "amount": 49.9}, "id": "c2"},
            ],
        ),
        AIMessage(content="Done: Sam has the apology and order 1042 is refunded."),
    ]
)


async def main() -> None:
    host = make_host(model, [send_email, refund], policy=ToolPolicy(pausing=frozenset({"refund"})))
    runtime = create_agent_runtime(MemoryThreadStore(), host=host)
    config = {"configurable": {"thread_id": "pause-demo"}}

    print("you:   Order 1042 arrived broken. Apologise to Sam and refund it.")
    await runtime.ainvoke(
        {"messages": [HumanMessage("Order 1042 arrived broken. Apologise to Sam and refund it.")]},
        config,
    )

    state = await runtime.aget_state(config)
    run = await runtime.run_of(config)
    print(f"\nThe run is {run.state}, waiting for: {state.pending.value['question']}")
    print("you:   yes\n")

    values = await runtime.ainvoke(Resume("yes"), config)
    print(f"agent: {values['messages'][-1].content}\n")
    print(f"emails sent: {len(sent)}, refunds: {len(refunded)}")
    assert sent == ["sam@example.com"] and refunded == ["1042"]


if __name__ == "__main__":
    logging.getLogger("kare").setLevel(logging.CRITICAL)
    asyncio.run(main())
