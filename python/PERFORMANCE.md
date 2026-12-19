# Measuring engine performance

Two tools, from cheapest to most realistic:

1. **Benchmarks**: `uv run python -m benchmarks.agentruntime` (from `python/`).
   Engine functions on realistic inputs (`micro`) and whole turns through the runtime
   with a scripted model and in-memory tools (`turn`). Each turn case reports a
   breakdown per category and the engine cost per model call.
   - `--save results.json` / `--compare baseline.json [--tolerance 0.25]`: exits 1 when a
     case got slower than the baseline by more than the tolerance (and 0.2 ms).
     `benchmarks/agentruntime/baseline.json` (in memory) and `baseline_postgres.json` (`turn`
     cases, local Postgres) were recorded on an Apple-silicon Mac; timings only compare on the
     same machine. `baseline_langgraph.json` and `baseline_langgraph_postgres.json` are runs of
     the same cases on LangGraph, kept for reference.
   - The TypeScript package runs the same `turn` cases with `npm run bench [-- --postgres DSN]`
     (from `typescript/`); its baselines are in `typescript/benchmarks/`.
   - `--postgres DSN`: save threads to a local Postgres instead of memory (refuses remote hosts).
   - `--model-latency-ms N`: let the scripted model wait like a provider would.
   - `--memory`: peak memory per case (tracemalloc), `--only <substr>`, `--quick`.
2. **Run timing in production**: the runtime profiles every run itself and logs one
   `run_timing thread=… run=… {json}` line, also emitted as a `run_timing` event
   (`agentruntime.profiling`).
   - **Kind and outcome:** turn, resume or continue; finished, paused or error.
   - **Wall time** split into `model`, `tool`, `host`, `engine` and `checkpoint` (busy time;
     saves overlap other work), plus `unattributed` (the runtime's own scheduling).
   - **Model calls:** each one's duration and time to first token. The same two numbers are in
     that call's `context_window` line.
   - **Tools:** per tool, the call count, total and slowest time.
   - **Steps** and every other segment, each with its count.

A host can also wrap several runs in its own `profile_turn()`: each run's profile is folded
into it.

## Where the time goes

In live chats (real models) model calls take 78–89% of a turn's wall time and tools most of the rest.
The engine itself costs about 0.5–2 ms per model call in Python and 0.2–0.6 ms in TypeScript
(6 ms and 2 ms with a long history to count), so a faster engine changes turn latency by well
under 1%. What the engine can still save is model time: fewer round
trips and better prompt caching (below).

The engine-side costs that did show up were token counting and saving:
- Loading the tiktoken encoder takes about 50 ms on the first turn; warm it at startup.
- Tool results over 32k characters were re-tokenized at every step. They are now cached by
  digest; a turn with big results went from 55 ms to 21.5 ms.
- Tool definitions are converted to the provider's format once per tool per run, and the
  model's tool set is built once per run; reasoning is saved in the background, off the model's
  path.

## How the numbers were taken

Apple M5 Pro, Python 3.11, Node 26. Postgres is a native PostgreSQL 15 (Homebrew) on localhost,
not a container: a Docker database on macOS adds a virtual-network round trip to every query and
roughly tripled the Postgres timings. Each configuration ran 5 times, interleaved (AgentRuntime Python,
AgentRuntime TypeScript, LangGraph, in memory then on Postgres, five rounds), each run 2 warm-up turns and
15 timed ones. The tables give the median of the five runs' medians; the five medians stayed
within a few percent of each other except where a range is shown. LangGraph is the same
benchmark at the last commit before the engine left it, on `AsyncPostgresSaver`.

## AgentRuntime vs LangGraph

Median ms per turn, scripted model, Python:

| Case | LangGraph, memory | AgentRuntime, memory | LangGraph, Postgres | AgentRuntime, Postgres |
|---|---|---|---|---|
| answer only | 1.7 | 1.3 | 4.5 | 2.6 |
| 10 tool rounds | 18.9 | 13.5 | 45.7 | 21.6 |
| 40 tool rounds | 65.9 | 47.6 | 178.6 (164–188) | 87.5 (83–97) |
| 5 rounds × 8 parallel calls | 14.8 | 15.0 | 32.7 | 22.2 |
| 5 rounds, long history | 38.4 | 43.7 | 152.1 | 136.0 |
| 5 rounds, big results | 57.8 | 20.9 | 68.7 | 35.8 |

On Postgres AgentRuntime takes about half LangGraph's time for tool-heavy turns (two thirds with
parallel calls, 90% with a long history). Where it comes from:
- Each message is encoded once per run, not once per save.
- The document is dumped once, and that dump is also the check that it is JSON.
- A save while another is being written replaces any queued older one.
- Progress saves after each finished tool call update only `progress` and `next`, not the history.

In memory the gap is smaller, and the long-history case is the one where AgentRuntime is slower (+14%);
its time is in token counting, not in the runtime.

## Python and TypeScript

The same cases, median ms per turn:

| Case | Python, memory | TypeScript, memory | Python, Postgres | TypeScript, Postgres |
|---|---|---|---|---|
| answer only | 1.3 | 0.7 | 2.6 | 2.4 |
| 10 tool rounds | 13.5 | 5.2 | 21.6 | 16.6 |
| 40 tool rounds | 47.6 | 13.2 | 87.5 (83–97) | 82.5 (78–90) |
| 5 rounds × 8 parallel calls | 15.0 | 6.3 | 22.2 | 17.4 |
| 5 rounds, long history | 43.7 | 14.8 | 136.0 | 115.2 |
| 5 rounds, big results | 20.9 | 13.5 | 35.8 | 32.8 |

In memory TypeScript is 1.5–3.6× faster; per model call its engine costs 0.2–0.6 ms against
Python's 0.5–2 ms. On Postgres the database round trips dominate and TypeScript is 6–30% faster.

## Many chats on one process

`benchmarks/agentruntime/load.py` runs N chats at once on one process against Postgres, through
one pool of 4 connections. Each turn makes 4 tool rounds and an answer; the model takes 2 s a
call and a tool 1 s (±30%), so a turn needs 14 s of waiting at best. `--db-rtt-ms 15` holds each
query's connection 15 ms longer, standing in for the round trip to a hosted database. 3 turns per
chat, starts spread over 10 s.

| chats at once | queries per turn | turn p50 | turn p95 | connection wait p95 | peak memory |
|---|---|---|---|---|---|
| 50 | 24 | 14.3 s | 15.8 s | 0.03 ms | 118 MiB |
| 100 | 24 | 14.3 s | 15.7 s | 12 ms | 135 MiB |
| 200 | 24 | 17.0 s | 18.5 s | 459 ms | 201 MiB |

A turn used to make 41–48 queries. What cut them to 24:
- A run reads its inbox only when a save reported messages in it. Its saves also report a stop
  request; the thread's run record is read only when a save was refused, or no save happened for
  30 s.
- A step that changed nothing does not save. A new turn's message is saved with the first step's
  result, or before a failure is reported, not separately.
- A claim tries the conditional update first and reads the record only when refused.
- A result already stored is not stored again when it leaves the window.

What is left per turn: claim, load, end and one record read; 10 saves (after each model call and
each tool batch, plus the turn's first step); 4 result saves and 4 digest writes; one digest read;
one inbox read. `tests/test_load.py` fails above 25 per turn.

At 15 ms per query the pool of 4 serves about 100 chats per process with no visible queueing;
at 200 it saturates. Event-loop lag stayed under 2 ms at p95.

## Context at scale

`benchmarks/agentruntime/scale_sim.py` drives long chats through the real engine with a scripted
model and prices every call with a prompt-cache model. The cache model follows what an
OpenAI-compatible proxy was measured to do:
- System messages form one block, cached on its own when it matches exactly.
- Beyond it, only the whole input of an earlier request that prefixes the new one is cached.
- A different reasoning effort or JSON-schema response format misses.

The case is generated (150 documents, 2,400-character pages). Every call carries 12k tokens of
tool schemas and a 10k-token system prompt. A call reuses the longest prefix the same model was
sent within its cache lifetime: 1 hour for the OpenAI-style model, 5 minutes for the
Anthropic-style one. `tests/test_scale.py` checks the same properties at a size CI can run.

Cost per chat on the large model (1-hour cache) against no result store. The default replaces
results only on a cold turn, once the cache has expired anyway; `result_window_turns=1` also
replaces the last turn's results on warm turns.

| chat | no store | default | window 1 | window 2 | peak context, no store → window 1 |
|---|---|---|---|---|---|
| 30 turns, 2 min apart | $4.58 | same | $2.96 (−35%) | +5% | 124k → 61k |
| 30 turns, 14-page searches | $7.33 | same | $4.11 (−44%) | −13% | 145k → 74k |
| 60 turns, 2 min apart | $12.36 | same | $7.58 (−39%) | +18% | 149k → 97k |
| 5 days × 6 turns | $5.70 | −36% | $3.30 (−42%) | −35% | 124k → 60k |
| 4 days × 15 turns | $13.54 | −23% | $8.15 (−40%) | −26% | 149k → 97k |
| 4 sessions a week apart | $5.85 | −33% | $3.40 (−42%) | −32% | 126k → 63k |
| 16 turns, model switched at turn 8 | $1.51 | −9% | $1.16 (−23%) | −8% | 85k → 48k |
| one turn, 40 tool rounds | $1.76 | same | same | same | 77k (view trimming) |

With the 5-minute cache, 20 turns 10 minutes apart cost 37% less under every policy: each turn
starts cold. A two-turn window can cost more than none, because a rewrite two turns back
re-reads both turns.

- **Warm turns:** replacing the last turn's results costs about 1k fresh tokens. The rewritten
  tail is only references, the answer and the new question.
- **The default** saves 23–36% on chats with overnight or longer gaps and nothing on warm ones.
- **Without a result store** the 200k compaction runs 1–3 times in 30 turns and 5 times in 60.
- **With the store, growth continues slowly:** about 1.2k tokens a turn of references, answers
  and questions remain; a chat reaches the 200k compaction after roughly 150 turns.
- **Within one turn** view-time trimming (`tool_result_stubs`) is what bounds the context. The
  window acts between turns.

In live runs on a generated 1,454-page case, the model's search behaviour set the cost more than
the context policy did (110 to 349 calls per chat for the same 16 questions), recalls of stored
results were rare (2 in 654 calls), and answer quality under window 1 was within the run-to-run
noise of the baseline. Replaying recorded chats (same replies and tool outputs, call for call)
isolates the context policy: window 1 saved 33–34%.
