"""An agent with two tools, on a model of your choice or a scripted one.

    python quickstart.py                                  # no key: a scripted model
    OPENAI_API_KEY=sk-... python quickstart.py            # OpenAI
    OPENAI_BASE_URL=http://localhost:11434/v1 OPENAI_API_KEY=ollama \
        KARE_MODEL=qwen3:8b python quickstart.py          # Ollama, or any OpenAI-compatible server
"""

import asyncio
import os

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import tool

from kare import MemoryThreadStore, create_agent_runtime
from kare.testing import ScriptedChatModel, make_host

ORDERS = {
    "1042": {"status": "shipped", "carrier": "DHL", "eta": "Thursday"},
    "1043": {"status": "packing", "carrier": None, "eta": "next week"},
}


@tool
def lookup_order(order_id: str) -> str:
    """Look up an order's status by its number."""
    order = ORDERS.get(order_id)
    return f"order {order_id}: {order}" if order else f"no order {order_id}"


@tool
def list_orders() -> str:
    """List the customer's open orders."""
    return ", ".join(ORDERS)


def chat_model():
    if os.environ.get("OPENAI_API_KEY"):
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(model=os.environ.get("KARE_MODEL", "gpt-4.1-mini"))
    print("(no OPENAI_API_KEY: a scripted model plays the agent's part)\n")
    return ScriptedChatModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "lookup_order", "args": {"order_id": "1042"}, "id": "c1"},
                    {"name": "lookup_order", "args": {"order_id": "1043"}, "id": "c2"},
                ],
            ),
            AIMessage(
                content="Order 1042 has shipped with DHL and arrives Thursday. "
                "Order 1043 is still being packed and ships next week."
            ),
        ]
    )


async def main() -> None:
    host = make_host(chat_model(), [lookup_order, list_orders])
    runtime = create_agent_runtime(MemoryThreadStore(), host=host)
    config = {"configurable": {"thread_id": "quickstart"}}

    question = "Where are my orders 1042 and 1043?"
    print(f"you:   {question}")
    values = await runtime.ainvoke({"messages": [HumanMessage(question)]}, config)
    for message in values["messages"]:
        for call in getattr(message, "tool_calls", None) or []:
            print(f"tool:  {call['name']}({call['args']})")
    print(f"agent: {values['messages'][-1].content}")


if __name__ == "__main__":
    asyncio.run(main())
