# Kallam AgentRuntime: durable AI agents for Python and TypeScript

[![PyPI](https://img.shields.io/pypi/v/kallam-agentruntime)](https://pypi.org/project/kallam-agentruntime/)
[![npm](https://img.shields.io/npm/v/@kallamtech/agentruntime)](https://www.npmjs.com/package/@kallamtech/agentruntime)
[![CI](https://github.com/KallamTech/agentruntime/actions/workflows/ci.yml/badge.svg)](https://github.com/KallamTech/agentruntime/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-Apache%202.0-blue)](LICENSE)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![Node](https://img.shields.io/badge/node-22.13%2B-green)

**An AI agent framework for agents that survive production.** Servers restart, users interrupt,
tools take minutes and chats run for weeks: an agent picks up exactly where it was, and no
finished tool call runs twice. (A call cut off midway runs again: give side effects an idempotency
key.)

Kallam AgentRuntime is a ReAct agent loop with its own durable runtime. It runs
on LangChain's chat models and tools, so OpenAI, Anthropic, Gemini, Ollama and every other
provider LangChain supports work unchanged, and it replaces LangGraph underneath them.

<p align="center"><img src="docs/demo/crash-python.gif" alt="An agent charges a card, its process is killed with kill -9, and a new process takes the run over and finishes it without charging the card again" width="731"></p>

The process is killed with `kill -9` right after the agent charged the card. A new process
finds the run in Postgres, takes it over and finishes it: the card is charged once.
([The demo's code](docs/demo/): a real run, with the model's replies scripted.)

## Install

```sh
pip install kallam-agentruntime langchain-openai     # Python 3.11+
npm install @kallamtech/agentruntime @langchain/openai    # Node 22.13+
```

## Quick start

```python
import asyncio

from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI

from agentruntime import create_agent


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

```ts
import { HumanMessage } from "@langchain/core/messages";
import { tool } from "@langchain/core/tools";
import { ChatOpenAI } from "@langchain/openai";
import { createAgent } from "@kallamtech/agentruntime";
import { z } from "zod";

const getWeather = tool(({ city }) => `It's sunny in ${city}.`, {
  name: "get_weather",
  description: "Get the weather for a city.",
  schema: z.object({ city: z.string() }),
});

const agent = createAgent(new ChatOpenAI({ model: "gpt-4.1-mini" }), [
  getWeather,
]);

const result = await agent.invoke(
  { messages: [new HumanMessage("What's the weather in Paris?")] },
  { configurable: { thread_id: "1" } },
);
console.log(result.messages.at(-1)?.content);
```

Any LangChain chat model works: `ChatAnthropic`, `ChatGoogleGenerativeAI`, `ChatOllama`, or
`ChatOpenAI` pointed at any OpenAI-compatible server. In Python, a name works too
(`create_agent("anthropic:claude-sonnet-4-5", tools)`) with the `langchain` package installed.

The same `thread_id` continues the conversation. Threads are kept in memory by default; give the
agent a Postgres store and runs survive restarts, deploys and crashes:

```python
from agentruntime import PostgresThreadStore  # pip install "kallam-agentruntime[postgres]"

threads = PostgresThreadStore(pool)
await threads.setup()
agent = create_agent(model, tools, threads=threads)
await agent.start()
```

## Try the examples

```sh
git clone https://github.com/KallamTech/agentruntime && cd agentruntime/examples/python
uv run quickstart.py          # or: pip install kallam-agentruntime && python quickstart.py
```

No API key needed: without one, a scripted model plays the agent's part. Set `OPENAI_API_KEY`
for OpenAI; for Ollama or any OpenAI-compatible server, set `OPENAI_BASE_URL`, `OPENAI_API_KEY` (any
value, if the server needs none) and `AGENTRUNTIME_MODEL`.

- **[Quick start](examples/python/quickstart.py)**: an agent with two tools.
- **[Pause and resume](examples/python/pause_and_resume.py)**: a tool asks the user before a
  refund; the email sent in the same batch is not sent again when the answer comes back.
- **[Continue after a failure](examples/python/continue_after_failure.py)**: the model provider
  goes down mid-turn; the run continues from the step it was in, and the card is charged once.

Each is in [Python](examples/python) and [TypeScript](examples/typescript).

## Why AgentRuntime

- **Durable by design.** The thread is saved after every step and every finished tool call. A
  restart, a crash or a failed model call continues from where it was.
- **Human in the loop.** Any tool can pause the run to ask the user; on resume only that call
  runs again, never its siblings.
- **Production-ready loop.** Budgets, repeat detection and a last wrap-up call, so a long turn
  ends in an answer instead of an error. Messages sent while the agent works reach it.
- **Cheap long chats.** Large tool results are stored outside the conversation and recalled on
  demand, and the prompt cache keeps hitting: in simulations, long chats that span days cost
  23–36% less with the defaults.
- **Python and TypeScript, one behaviour.** One [spec](SPEC.md) and 233 conformance cases; a
  thread started in one language continues in the other.
- **Fast.** 22 ms per 10-round turn on Postgres (17 ms in TypeScript), against LangGraph's 46 ms.

**Why not:** AgentRuntime is one agent loop, built all the way down. If you need arbitrary graphs of
nodes, use LangGraph. If you want a prototype in a notebook, any agent library will do; AgentRuntime pays
off when the agent runs for real users.

## Features

- **Tools:** any LangChain tool; tool modules switched on per request or per run; MCP servers;
  sub-agents; background jobs.
- **Code:** a WebAssembly sandbox runs Python, TypeScript and JavaScript the agent writes, with no
  host filesystem or network ([SANDBOX.md](SANDBOX.md)).
- **Web and browser:** search through Brave, Tavily, SearXNG or a model's built-in search; a
  browser of the agent's own that asks before each new site.
- **Memory and documents:** long-term memories; hybrid search, reranking, a knowledge graph and
  page vision over your documents; spreadsheets as SQL tables; PDF, Word and Excel readers.
- **Answers you can check:** page-level citations, flagged numbers, prompt-injection guard.
- **Many processes:** leases, graceful handoff on deploy, takeover of crashed runs, stop from
  anywhere.
- **Agents on different devices:** paired, end-to-end encrypted, no account or server needed
  ([PEERS.md](PEERS.md)).
- **Observability:** per-call context breakdown, run timing, OpenTelemetry spans.

## Documentation

- [Why AgentRuntime, and how it compares to LangGraph](docs/why.md)
- [What's inside](docs/features.md): every feature in detail
- [Turn it on, turn it off](docs/configuration.md): tool modules, policies, limits
- [Architecture and performance](docs/architecture.md)
- The package references: [Python](docs/python.md), [TypeScript](docs/typescript.md)
- [SPEC.md](SPEC.md): the engine's specification

## Status

AgentRuntime runs Kallam's agents. The interfaces exported from each package are supported; everything
else may change in 0.x releases. The thread format is versioned, and both implementations read
and write format 1.

## Development

```sh
cd python && uv sync && uv run pytest && uv run python -m agentruntime.conformance
cd typescript && npm ci && npm test && npm run conformance
```

Postgres-backed tests run when `AGENTRUNTIME_TEST_DSN` points at a Postgres database.

## Contributing

Issues are welcome: bugs, questions and ideas. Pull requests are welcome for fixes and docs; for a
larger change, open an issue first. See [CONTRIBUTING.md](CONTRIBUTING.md), and
[SECURITY.md](SECURITY.md) to report a vulnerability.

## License

[Apache License 2.0](LICENSE). Copyright 2026 Kallam.
