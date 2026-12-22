# Why AgentRuntime

## Why AgentRuntime exists

A demo agent is a `while` loop around a model call. A production agent is that loop plus everything
that happens around it:

- **A deploy rolls the pods** while 40 chats are halfway through a tool batch.
- **A tool asks the user a question**, and the three tools that ran next to it must not run again
  when the answer comes back. (One of them sent an email.)
- **The user sends "actually, only 2024"** while the agent is still searching.
- **A search returns 30 pages** and the next 50 model calls pay to re-read them.
- **A tool hangs**, the turn has used 59 of its 60 calls, or the clock is about to run out.

We built our agent on LangGraph first. Every item on that list became a workaround on top of it,
until the workarounds outweighed the framework. So we wrote the runtime the agent actually
needed, specified it, and rebuilt Kallam's chat agent on it. That engine is AgentRuntime.

## How it compares to LangGraph

LangGraph is a general graph framework; this is one loop, built all the way down. Compared with
the open-source LangGraph library and a graph built by hand, with one `ToolNode` that runs the batch.
LangChain's own `create_agent` sends each call of a batch to a task of its own, so there the first two
rows don't apply: finished calls are not run again.

|                            | LangGraph                                                                             | AgentRuntime                                                                                                          |
| -------------------------- | ------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------- |
| A tool pauses for the user | The node re-runs from the start on resume: every sibling call in the batch runs again | Only the paused call re-runs; finished calls keep their results                                               |
| The process dies mid-batch | Resumes from the last checkpoint: the whole batch runs again                          | Progress is saved after each finished call; only unfinished calls run                                         |
| Saving                     | A checkpoint per step, with the message history                                       | One JSON document per thread; progress saves write only what changed, newer state replaces queued older saves |
| A message arrives mid-run  | Not handled by the library                                                            | Delivered to the running agent between tool batches                                                           |
| Several processes          | Not handled by the library                                                            | Leases, graceful handoff on shutdown, takeover of crashed runs, stop from any process                         |
| Large tool results         | Stay in the history                                                                   | Stored outside it, replaced by fixed references once the prompt cache has expired, recalled on demand         |
| Runaway loops              | `recursion_limit` raises an error                                                     | Budgets, repeat and streak detection, and a last wrap-up call with tools off, so the user gets an answer      |
| 10 tool rounds on Postgres | 46 ms per turn                                                                        | **22 ms** per turn, 17 ms in TypeScript ([benchmarks](../python/PERFORMANCE.md))                              |
