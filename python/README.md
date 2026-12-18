# KARE: durable AI agents for Python

[![PyPI](https://img.shields.io/pypi/v/kare-ai)](https://pypi.org/project/kare-ai/)
[![CI](https://github.com/KallamTech/kare-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/KallamTech/kare-ai/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-Apache%202.0-blue)](https://github.com/KallamTech/kare-ai/blob/main/LICENSE)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)

**An AI agent framework for agents that survive production.** Servers restart, users interrupt,
tools take minutes and chats run for weeks: a KARE agent picks up exactly where it was, and no
tool runs twice.

A ReAct agent loop with its own durable runtime, on LangChain's chat models and tools: OpenAI,
Anthropic, Gemini, Ollama and every other provider LangChain supports work unchanged. Also
[in TypeScript](https://www.npmjs.com/package/kare-ai), with the same behaviour and thread format.

## Install

```sh
pip install kare-ai langchain-openai
```

Python 3.11 or newer. The import name is `kare`.

## Quick start

```python
import asyncio

from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI

from kare import create_agent


@tool
def get_weather(city: str) -> str:
    """Get the weather for a city."""
    return f"It's sunny in {city}."


agent = create_agent(ChatOpenAI(model="gpt-4.1-mini"), [get_weather])


async def main():
    result = await agent.ainvoke(
        {"messages": [HumanMessage("What's the weather in Paris?")]},
        {"configurable": {"thread_id": "1"}},
    )
    print(result["messages"][-1].content)


asyncio.run(main())
```

Any LangChain chat model works: `ChatAnthropic`, `ChatGoogleGenerativeAI`, `ChatOllama`, or
`ChatOpenAI` pointed at any OpenAI-compatible server. A name works too
(`create_agent("anthropic:claude-sonnet-4-5", tools)`) with the `langchain` package installed.

The same `thread_id` continues the conversation. Threads are kept in memory by default; give the
agent a Postgres store and runs survive restarts, deploys and crashes:

```python
from kare import PostgresThreadStore  # pip install "kare-ai[postgres]"

threads = PostgresThreadStore(pool)
await threads.setup()
agent = create_agent(model, tools, threads=threads)
await agent.start()
```

## Why KARE

- **Durable by design.** The thread is saved after every step and every finished tool call. A
  restart, a crash or a failed model call continues from where it was.
- **Human in the loop.** Any tool can pause the run to ask the user; on resume only that call
  runs again, never its siblings.
- **Production-ready loop.** Budgets, repeat detection and a last wrap-up call, so a long turn
  ends in an answer instead of an error. Messages sent while the agent works reach it.
- **Cheap long chats.** Large tool results are stored outside the conversation and recalled on
  demand, and the prompt cache keeps hitting: long chats cost 23–44% less.
- **Fast.** 22 ms per 10-round turn on Postgres, against LangGraph's 46 ms.

## Optional extras

```sh
pip install "kare-ai[postgres]"  # Postgres thread and result stores
pip install "kare-ai[mcp]"       # tools from MCP servers
pip install "kare-ai[code]"      # run_code: Python and TypeScript in a WebAssembly sandbox
pip install "kare-ai[files]"     # PDF, Word, Excel, CSV and text attachments
pip install "kare-ai[search]"    # embeddings and reranking for document search
pip install "kare-ai[vector]"    # a sqlite-vec index for search by meaning
pip install "kare-ai[browser]"   # a browser of the agent's own, through an installed Chrome
pip install "kare-ai[speech]"    # transcription through whisper.cpp or an OpenAI-compatible server
pip install "kare-ai[peers]"     # agents on different devices, paired and end-to-end encrypted
```

## Documentation

- [Examples](https://github.com/KallamTech/kare-ai/tree/main/examples/python): pause and resume, continue after a failure
- [The Python reference](https://github.com/KallamTech/kare-ai/blob/main/docs/python.md): the host's components, streaming, persistence, testing
- [What's inside](https://github.com/KallamTech/kare-ai/blob/main/docs/features.md) and [Turn it on, turn it off](https://github.com/KallamTech/kare-ai/blob/main/docs/configuration.md)
- [Why KARE, and how it compares to LangGraph](https://github.com/KallamTech/kare-ai/blob/main/docs/why.md)
- [SPEC.md](https://github.com/KallamTech/kare-ai/blob/main/SPEC.md): the engine's specification

## License

[Apache License 2.0](https://github.com/KallamTech/kare-ai/blob/main/LICENSE). Issues and ideas are welcome on [GitHub](https://github.com/KallamTech/kare-ai/issues).
