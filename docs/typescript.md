# The TypeScript package

The reference for `@kallamtech/agentruntime` in TypeScript: install options, the host's components, streaming, pausing, persistence and testing. Start with the [README](../README.md).

The TypeScript implementation of Kallam AgentRuntime. The engine's behaviour is specified in
[`SPEC.md`](../SPEC.md) and checked by the shared [conformance cases](../conformance/cases); this
package passes all of them. It reads and writes the same thread documents, run records, inboxes and
Postgres tables as the [Python package](python.md), so a thread one of them started, the other can
resume or continue.

```sh
npm install @kallamtech/agentruntime @langchain/core zod
npm install pg   # only for the Postgres thread and result stores
npm install unpdf @napi-rs/canvas fflate   # only for @kallamtech/agentruntime/files (attached files)
npm install sqlite-vec                     # only for vectorIndex: "sqlite-vec" in PageIndex and SqliteMemoryStore
npm install playwright-core                # only for @kallamtech/agentruntime/chrome (ChromeBrowser, for browserModule)
npx agentruntime-code fetch   # only for run_code: the sandbox's interpreters (@kallamtech/agentruntime/code)
```

Node 22.13 or newer. ESM and CommonJS builds with type declarations. `@langchain/core` (messages,
chat models, tools), `zod` and the optional `pg` are peer dependencies.

## Quick start

An agent with a model and one tool:

```ts
import { ChatOpenAI } from "@langchain/openai";
import { HumanMessage } from "@langchain/core/messages";
import { tool } from "@langchain/core/tools";
import { z } from "zod";

import { createAgent } from "@kallamtech/agentruntime";

const lookup = tool(({ term }) => `${term}: found`, {
  name: "lookup",
  description: "Look a term up.",
  schema: z.object({ term: z.string() }),
});

const agent = createAgent(new ChatOpenAI({ model: "gpt-4.1-mini" }), [lookup]);
const config = { configurable: { thread_id: "demo" } };

const values = await agent.invoke(
  { messages: [new HumanMessage("Look up 'lease'.")] },
  config,
);
console.log(values.messages.at(-1)?.content);
```

`createAgent` takes a chat model, a list of tools and options: `systemPrompt`, and `threads`, in
memory by default, `PostgresThreadStore` for runs that survive restarts. A production host builds
an `EngineHost` from its own components and runs on `createAgentRuntime`:

| Component               | Required | Provides                                                                                                                                                                                               |
| ----------------------- | -------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `models`                | yes      | `modelId(configurable)`, `chatModel(modelId, effort)`, `prepare(messages)`, `addAttachments(...)`, `isRetryable(error)`, optional `cacheTtlSeconds(modelId)`, `contextWindow(modelId)`, `prewarm(...)` |
| `prompts`               | yes      | `systemPrompt` (byte-stable for a session), `attachmentManifest`, `memoryContext`, `planBlock`, `loopWarning`                                                                                          |
| `tools`                 | yes      | `tools(request)`, a `ToolPolicy`, `label(name, args)`, `newTurn(configurable)`; or `ModularTools`                                                                                                      |
| `runs`                  | no       | plan rows, saved reasoning, step rows around tool calls (`toolStep`); with `createPlan`, the plan module (`PLAN`, `formatPlanBlock`)                                                                   |
| `loopRules`             | no       | `NarrowCallRule`s: a warning when a tool is fed one item at a time                                                                                                                                     |
| `memory`                | no       | `absorb(...)`: where compaction folds the messages it drops                                                                                                                                            |
| `citations`             | no       | a `CitationFormat` label and the document ids a citation may name                                                                                                                                      |
| `guard`                 | no       | marks outside content and asks the user before risky calls                                                                                                                                             |
| `enhancer`, `digester`  | no       | prompt rewrite proposals; digests of stored results (`ModelDigester` built in)                                                                                                                         |
| `summarizer`            | no       | folds what compaction drops into the thread's running summary (`ModelSummarizer` built in)                                                                                                             |
| `turnHooks`, `onUsage`  | no       | run after a turn that ends with an answer (`MemoryExtractor` built in; `runtime.settled()` waits for them); their `usage` events                                                                       |
| `titles`                | no       | `Titles`: a title on the first turns, emitted as a `title` event and saved                                                                                                                             |
| `classifier`, `router`  | no       | `ModelClassifier` / `FallbackClassifier`; `ClassifierRouter` picks each new turn's effort and gates the enhancer                                                                                       |
| `limits`                | no       | `EngineLimits` (tool budget, wrap-up, compaction, stall and time limits, jobs)                                                                                                                         |
| `savedKeys`, `callTags` | no       | run keys saved with the thread; a wrapper around every model and tool call                                                                                                                             |

`ToolPolicy` names the tools the engine treats specially: `pausing`, `untracked`, `webSources`,
`trimmable`, `repeatFree`, `plan`, `reasoningOwners`, `terminal`, `concurrent`, `background`
(SPEC §5.1). Tools are LangChain structured tools; the engine's own are modules: `ASK_USER`,
`CALC`, `CITATIONS` and `JOBS`.

The keys of `config.configurable` that belong to the engine are `thread_id`, `run_id`,
`session_id`, `user_id`, `assistant_message_id`, `effort` (`"fast"` or `"thinking"`), `features`,
`model` and `tool_selection` (`{only?: [...], without: [...]}`, by module or tool name). A host
adds its own keys next to them; `new RunContext({...}).configurable(hostKeys)` builds the map.

## Streaming

`runtime.stream(input, config)` runs the same turn and yields `["token", text]` for answer text
and `["custom", event]` for the engine's events (SPEC §9): `model_start`, `tool_status`,
`step_start`, `step_end`, `reasoning`, `thinking`, `usage`, `model_call`, `number_verify`,
`context_window`, `run_timing`, `user_message_delivered`, `jobs_waiting`, `job_delivered`,
`live_progress`, `live_progress_done`.

```ts
for await (const [kind, payload] of runtime.stream(
  { messages: [new HumanMessage("Hi")] },
  config,
)) {
  if (kind === "token") process.stdout.write(payload as string);
  else console.log(payload);
}
```

Closing the stream early (`break`) cancels the run, which then ends `stopped`. Pass
`{ signal }` as the third argument of `invoke` or `stream` to cancel it from elsewhere.
`astreamTurn` retries once when loading the thread failed before the run started.

## Local models

A local model serves one request at a time, so whatever reaches it first delays the rest. Set
`new EngineLimits({ sharedModel: true })`: titles, result digests and turn hooks then run after the
turn, one at a time, and give way to the next turn; background jobs' model calls give way to the
turn's own. Give the model provider `prewarm(modelId, effort, messages, tools)` (one request with at
most one output token) and call `await runtime.prewarm(config)` when a chat opens or the user starts
typing: the next turn finds its history cached. `contextWindow(modelId)` keeps compaction inside
the model's window. With `sharedModel` the `title` event isn't streamed; `Titles.save` delivers the
title.

With a router, `new EngineLimits({ routeAhead: true })` starts the turn's first model call while the
router (and the prompt enhancer, when on) decides and holds what it streams until they answer; a
changed effort cancels it and starts again, a proposed rewrite cancels it and asks the user. `new TurnNotes({ model, memories, followUps })` asks one call for both a
`MemoryExtractor`'s memories and a `FollowUps`' suggestions after each turn.

## Pausing and resuming

A tool pauses the run by calling `interrupt(value)`. The thread is saved with the pause pending,
together with the results of the calls its batch already finished. `new Resume(answer)` runs the
paused call again, and this time `interrupt` returns `answer`; the finished calls are not run
again.

```ts
import { interrupt, Resume } from "@kallamtech/agentruntime";

const confirm = tool(
  ({ action }) => {
    const answer = interrupt({
      type: "input_request",
      prompt: `Go ahead with ${action}?`,
    });
    return answer === "yes" ? `${action}: done` : `${action}: cancelled`;
  },
  {
    name: "confirm",
    description: "Ask before acting.",
    schema: z.object({ action: z.string() }),
  },
);
// host policy: new ToolPolicy({ pausing: ["confirm"], untracked: ["confirm"] })

await runtime.invoke(
  { messages: [new HumanMessage("Delete the draft.")] },
  config,
);
const state = await runtime.getState(config);
console.log(state.pending?.value); // { type: "input_request", prompt: "Go ahead with ...?" }
await runtime.invoke(new Resume("yes"), config);
```

A new user message instead of a resume abandons the pause: the open call gets a placeholder
result and the unfinished turn is closed. `null` as input continues a run that failed, was
stopped or died, from the step it was in (`NothingToContinue` while a pause waits).

## Persistence

A thread is one JSON document (SPEC §6.3) plus its run record and inbox, kept in a
`ThreadStore`:

- `MemoryThreadStore`: in-process, for tests and single-process tools.
- `PostgresThreadStore(pool)`: the `agent_threads` and `agent_runtimes` tables in the pool's
  search path. `await store.setup()` creates or upgrades them (the same numbered schema steps as
  the Python package, recorded in `agent_engine_schema`).

```ts
import pg from "pg";
import {
  createAgentRuntime,
  PostgresResultStore,
  PostgresThreadStore,
} from "@kallamtech/agentruntime";

const pool = new pg.Pool({ connectionString: process.env.DATABASE_URL });
const threads = new PostgresThreadStore(pool);
await threads.setup();
const results = new PostgresResultStore(pool);

const runtime = createAgentRuntime(threads, { host, results });
await runtime.start(); // holds this runtime's lease, so other processes see its runs alive
// ...
runtime.shutdown(); // runs cancelled from now on are handed off, not ended
await runtime.stop(); // ends the lease
```

With a result store, large tool results are stored as they are produced and replaced by
references on a cold turn; the model gets them back with `recall_result` (SPEC §8). With
`condenseResultsFromChars` set, a large result reaches the model condensed in its own turn (long
JSON lists and repeated lines shortened, deterministically), the whole kept for `recall_result`.

A run holds its thread while it works: another run on a live thread fails with `ThreadBusy`.
Other processes reach a live run through its inbox (`runtime.send(config, {id, message})`) and
can stop it (`runtime.requestStop(config, runId)`). A run whose runtime's lease expired is taken
over; `runtime.orphans()` lists them and `runtime.adopt(threadId, run)` continues one here.

## Sharing threads with the Python package

Both packages write the same thread document (`format: 1`), the same run record
(`{id, owner, state, started_at, ended_at, step, error, stop, takeovers, handed_off, began}`),
the same inbox entries and the same Postgres rows, using the same SQL for claiming, ending,
saving, the inbox, stop requests, leases and orphans. Point both at the same database (and
schema) and either runtime can resume a pause, continue a failed or handed-off run, or deliver a
message to a run of the other. Give each runtime a distinct `owner`.

The host must offer the same tools on both sides for a thread to carry on meaningfully, since the
saved history refers to them by name. `toJson` and `fromJson` convert single messages; `encode`
and `decode` convert state values.

Differences from the Python package:

- A tool result that is neither text nor a list of content parts is stored as JSON text
  (LangChain.js's conversion), where Python stores `str(value)`.
- Numbers in tool arguments and state are JavaScript numbers: a Python float with no fractional
  part (`2.0`) comes back as `2`.
- Cancellation uses `AbortSignal`s. A cancelled tool call stops being awaited; a tool that keeps
  working after that should watch the `signal` LangChain passes in its config.
- Not ported: the OpenAI adapter (`FallbackSafeChatOpenAI`), OpenTelemetry spans, and the
  micro, load and context-cost benchmarks. The whole-turn benchmark is: `npm run bench`
  (`-- --postgres DSN` for a local Postgres); results are in `python/PERFORMANCE.md`. Logging is off until a host calls `setLogger(console)` or its own logger.

## Testing helpers

`@kallamtech/agentruntime/testing` has `ScriptedChatModel` (replies in order and records
every request), `makeHost`, `StaticModels`, `StaticPrompts`, `StaticTools`, `RecordingRunStore`
and `capturedInto(events, fn)`.

## Conformance

```sh
npm run conformance                         # every case in ../conformance/cases
npm run conformance -- 07_pause_and_resume  # some cases
npm run conformance -- --cases path/to/cases
AGENTRUNTIME_CASES=path/to/cases npm run conformance
```

It prints `ok <name>` per case, or the case's name and a line diff of what differs from its
`expect`, and exits non-zero when a case fails. `npm test` runs the cases too, with the unit tests.

Environment for the optional tests:

- `AGENTRUNTIME_TEST_DSN`: a Postgres database. The Postgres tests (stores, schema steps, and every
  conformance case on Postgres) run in a new schema and drop it afterwards.
- `AGENTRUNTIME_PYTHON`: a command that runs Python with the reference `agentruntime` package
  importable, e.g. `uv run --no-sync --project ../python python`. The interop tests then have
  Python decode what TypeScript wrote and, with a DSN too, hand paused threads across the two
  engines on Postgres. `test/fixtures/python_interop.py write` regenerates the fixture of
  Python-written threads the other interop tests read.

## Development

```sh
npm ci
npm run build       # tsup: ESM, CJS and .d.ts in dist/
npm run typecheck
npm run lint        # eslint and prettier --check
npm test            # vitest
npm run conformance
```
