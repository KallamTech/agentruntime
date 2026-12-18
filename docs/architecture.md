# Architecture and performance

## Architecture

```
                  ┌────────────────────── your application ───────────────────────┐
                  │ models · prompts · tools · memory · guard · citations · limits │
                  └───────────────────────────────┬────────────────────────────────┘
                                                  │ EngineHost
┌─────────────────────────────────────────────────▼──────────────────────────────────┐
│ AgentRuntime: claims the thread, holds the lease, reads the inbox, stops, adopts   │
│                                                                                    │
│   consume_pending ──▶ agent ──tool calls──▶ tools ──▶ check_pending ──▶ agent …    │
│         │              │                     │              │                      │
│      compact        answer ──▶ END   jobs · pauses   inbox messages                │
│                                                                                    │
│   saved after every step                                                           │
└──────────────┬─────────────────────────────────────────────┬───────────────────────┘
               │                                             │
   ThreadStore: one JSON document per thread      ResultStore: large tool results
   memory or Postgres, versioned format           memory or Postgres, recalled on demand
```

- **The host owns the product; the engine owns the loop.** Models, prompts, tools, memory and
  policies come in through a small `EngineHost` interface, and nothing domain-specific lives in
  the engine.
- **The loop is a short, fixed graph.** `consume_pending` starts a turn, `agent` makes one model
  call, `tools` runs one batch, `check_pending` reads the inbox, and `compact` folds old turns
  into host memory (SPEC §3).
- **A thread is one versioned JSON document** that both languages read and write.
- **The run record is the source of truth for ownership.** Any process can read it to see who
  holds a thread and why a run stopped.
- **The prompt cache is a design constraint**, not an afterthought: stable system prompt,
  per-call context in a trailing note, references written once.
- **The spec comes first.** A behaviour change starts as a `SPEC.md` edit and a conformance case,
  then lands in both implementations.

## Performance

Model calls are 78–89% of a turn's wall time. The engine adds 0.5–2 ms per model call in Python
and 0.2–0.6 ms in TypeScript. On a native Postgres a 10-round turn takes 22 ms (17 ms in
TypeScript) against LangGraph's 46 ms. A turn makes 24 database queries, so at 15 ms per query
one process with a pool of 4 connections serves about 100 concurrent chats. Details, methods and the benchmark suite are in
[`PERFORMANCE.md`](../python/PERFORMANCE.md).

## Repository layout

```
SPEC.md            the specification
PEERS.md           the peers protocol
SANDBOX.md         the code sandbox: design and threat model
sandbox/           the scripts run inside the sandbox, and their build
conformance/       shared conformance cases (SPEC §13)
python/            the Python package, its tests and benchmarks
typescript/        the TypeScript package and its tests
examples/          runnable examples in both languages
docs/              these pages
deploy/relay/      an example for running the peer relay
```
