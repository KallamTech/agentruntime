# KARE: durable AI agents for TypeScript

[![npm](https://img.shields.io/npm/v/kare-ai)](https://www.npmjs.com/package/kare-ai)
[![CI](https://github.com/KallamTech/kare-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/KallamTech/kare-ai/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-Apache%202.0-blue)](https://github.com/KallamTech/kare-ai/blob/main/LICENSE)
![Node](https://img.shields.io/badge/node-22.13%2B-green)

**An AI agent framework for agents that survive production.** Servers restart, users interrupt,
tools take minutes and chats run for weeks: a KARE agent picks up exactly where it was, and no
tool runs twice.

A ReAct agent loop with its own durable runtime, on LangChain's chat models and tools: OpenAI,
Anthropic, Gemini, Ollama and every other provider LangChain supports work unchanged. Also
[in Python](https://pypi.org/project/kare-ai/), with the same behaviour and thread format.

## Install

```sh
npm install kare-ai @langchain/core @langchain/openai zod
```

Node 22.13 or newer. ESM and CommonJS builds with type declarations.

## Quick start

```ts
import { HumanMessage } from "@langchain/core/messages";
import { tool } from "@langchain/core/tools";
import { ChatOpenAI } from "@langchain/openai";
import { createAgent } from "kare-ai";
import { z } from "zod";

const getWeather = tool(({ city }) => `It's sunny in ${city}.`, {
  name: "get_weather",
  description: "Get the weather for a city.",
  schema: z.object({ city: z.string() }),
});

const agent = createAgent(new ChatOpenAI({ model: "gpt-4.1-mini" }), [getWeather]);

const result = await agent.invoke(
  { messages: [new HumanMessage("What's the weather in Paris?")] },
  { configurable: { thread_id: "1" } },
);
console.log(result.messages.at(-1)?.content);
```

Any LangChain chat model works: `ChatAnthropic`, `ChatGoogleGenerativeAI`, `ChatOllama`, or
`ChatOpenAI` pointed at any OpenAI-compatible server.

The same `thread_id` continues the conversation. Threads are kept in memory by default; give the
agent a Postgres store and runs survive restarts, deploys and crashes:

```ts
import pg from "pg"; // npm install pg
import { PostgresThreadStore } from "kare-ai";

const threads = new PostgresThreadStore(new pg.Pool({ connectionString: process.env.DATABASE_URL }));
await threads.setup();
const agent = createAgent(model, tools, { threads });
await agent.start();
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
- **Fast.** 17 ms per 10-round turn on Postgres, against LangGraph's 46 ms.

## Optional packages

```sh
npm install pg                             # Postgres thread and result stores
npx kare-code fetch                        # run_code: the WebAssembly sandbox's interpreters (kare-ai/code)
npm install unpdf @napi-rs/canvas fflate   # attached files: PDF, Word, Excel (kare-ai/files)
npm install sqlite-vec                     # a sqlite-vec index for search by meaning
npm install playwright-core                # a browser of the agent's own, through an installed Chrome (kare-ai/chrome)
```

Agents on different devices, paired and end-to-end encrypted: `kare-ai/peers`.

## Documentation

- [Examples](https://github.com/KallamTech/kare-ai/tree/main/examples/typescript): pause and resume, continue after a failure
- [The TypeScript reference](https://github.com/KallamTech/kare-ai/blob/main/docs/typescript.md): the host's components, streaming, pausing, persistence, testing
- [What's inside](https://github.com/KallamTech/kare-ai/blob/main/docs/features.md) and [Turn it on, turn it off](https://github.com/KallamTech/kare-ai/blob/main/docs/configuration.md)
- [Why KARE, and how it compares to LangGraph](https://github.com/KallamTech/kare-ai/blob/main/docs/why.md)
- [SPEC.md](https://github.com/KallamTech/kare-ai/blob/main/SPEC.md): the engine's specification

## License

[Apache License 2.0](https://github.com/KallamTech/kare-ai/blob/main/LICENSE). Issues and ideas are welcome on [GitHub](https://github.com/KallamTech/kare-ai/issues).
