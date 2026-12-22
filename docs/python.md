# The Python package

The reference for `kallam-agentruntime`, the Python package: what the engine does, the host's components, the built-ins, testing and the Postgres tables. Start with the [README](../README.md).

The Python implementation of Kallam AgentRuntime. The engine's behaviour is specified in
[`SPEC.md`](../SPEC.md) and checked by the shared [conformance cases](../conformance); the
[TypeScript implementation](typescript.md) passes the same cases and shares the thread format,
so both can work on the same threads.

```sh
pip install kallam-agentruntime            # core
pip install "kallam-agentruntime[postgres]" # Postgres thread and result stores
pip install "kallam-agentruntime[mcp]"      # mcp_module: tools from MCP servers
pip install "kallam-agentruntime[files]"    # agentruntime.files: PDF, Word, Excel, CSV and text attachments
pip install "kallam-agentruntime[code]"     # code_module: run_code in a WebAssembly sandbox
pip install "kallam-agentruntime[speech]"   # HttpTranscriber: whisper.cpp or OpenAI-compatible transcription
pip install "kallam-agentruntime[search]"   # HttpEmbedder and HttpReranker for agentruntime.search
pip install "kallam-agentruntime[browser]"  # ChromeBrowser for browser_module: drives an installed Chrome
pip install "kallam-agentruntime[vector]"   # vector_index="sqlite-vec": an index for agentruntime.search by meaning
```

Python 3.11 or newer. The import name is `agentruntime`.

## Quick start

```python
import asyncio

from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI

from agentruntime import create_agent


@tool
def lookup(term: str) -> str:
    """Look a term up."""
    return f"{term}: found"


async def main() -> None:
    agent = create_agent(ChatOpenAI(model="gpt-4.1-mini"), [lookup])
    config = {"configurable": {"thread_id": "demo"}}
    values = await agent.ainvoke({"messages": [HumanMessage("Look up 'lease'.")]}, config)
    print(values["messages"][-1].content)


asyncio.run(main())
```

`create_agent` takes a chat model (or, with `langchain` installed, a name such as
`"openai:gpt-4.1-mini"`), a list of tools, a `system_prompt`, and `threads`: in memory by default,
`PostgresThreadStore` for runs that survive restarts. A production host implements the
`EngineHost` components below and runs on `create_agent_runtime`.

## What it does

A ReAct agent with its own runtime, and the parts that are hard to get right in production:

- **Runtime** (`runtime.py`): a turn is a sequence of steps. Each step's result is saved before
  the next starts, as one JSON document per thread (`threads.py`, in memory or Postgres).
  - **Exact resume:** a tool that calls `interrupt()` pauses the run. `Resume(answer)` re-runs only
    that call; calls it shared a batch with finished earlier and are not run again.
  - **Surviving restarts:** the tools step saves its progress after every finished call.
    `ainvoke(None, …)` continues a run that failed, was stopped or died, from the step it was in.
  - **Run record** (`threads.RunInfo`): a run claims its thread and records how it ended:
    `done`, `paused`, `failed` (with the step and the error) or `stopped`. A thread held by a
    live run raises `ThreadBusy`. Each runtime holds a lease (`await runtime.start()`, renewed
    every 10 s for 30 s; `stop()` ends it): a run whose runtime's lease expired, or that is past
    `EngineLimits.max_run_seconds`, is taken over. `orphans()` lists such runs and `adopt()` takes
    one over to continue it here. `request_stop` stops a run from any process. After `shutdown()`, runs cut by the process
    stopping are handed off: their record stays `running` (`handed_off`), and another runtime
    adopts and continues them once this one's lease ends.
  - **Inbox:** `send(config, entry)` adds a user message to a live run from any process; the run
    reads it between steps and never ends `done` with messages left in it.
  - **Stalled tools:** a tool call with no progress (an event, or `report_progress()`) for
    `EngineLimits.tool_stall_seconds` is stopped and becomes an error result; the turn goes on.
  - **Leftovers are closed:** a new message on a paused or dead thread keeps finished results and
    gives the open calls a placeholder before the turn starts.
  - **Saving:** writes run in the background. Newer state replaces queued older state, and progress
    saves update the progress only.
- **Tool loop**: per-turn tool budget, same-tool streak breaker, repeated-pattern detection, and a last
  "wrap-up" call with tools off before the step limit or wall clock would stop the turn. Calls with
  arguments that are not valid JSON get an error result the model can correct.
- **Mid-turn messages**: a user message sent while the agent works (the inbox) is delivered between
  tool batches, or after the final answer, into the same run.
- **Context**: compaction folds old turns into host memory once the window passes 200k tokens.
  - A cut inside a turn keeps the turn's question.
  - Large consumed tool results are trimmed in the model's view only.
  - A per-session index of retrieved content stops re-fetches from re-inlining text.
- **Context window breakdown** (`context_window.py`): every model call logs one
  `context_window run=… {json}` line and emits a `context_window` event. It holds tokens per part:
  - the system prompt, and each part of the trailing note (attachments, memory, plan, loop warning, wrap-up)
  - user text, assistant text and tool-call arguments
  - tool results per tool, and what trimming saved per tool
  - tool schemas, and the number of images and files
  - `images`: estimated from each image's size (`media.py`, OpenAI's tile rule; 765 for a URL
    image). The same estimate counts in `message_tokens`, so compaction thresholds see images.
  - the provider's input, cached, output and reasoning tokens, and `unexplained`: the provider's input minus the estimate. Schemas are counted as compact JSON, about 20% above what OpenAI charges for them.

  `for_thread(values)` rebuilds the same view for every past call of a saved thread.

- **Results outside the conversation** (`results.py`, optional `ResultStore`): tool results
  from `EngineLimits.store_results_from_chars` (2,000) on are stored when produced.
  - **Replaced when the cache is gone:** on a cold turn, results from earlier turns are
    replaced in the thread by references. While the prompt cache holds them they stay, so a
    follow-up question still sees them; `result_window_turns` (off) also replaces results older
    than that many turns on warm turns. The reference holds the tool and
    arguments, the document/page headers it covered, the host digester's summary of what it said
    for that turn's question, a preview, and the `recall_result(ref, pages=[…])` call. The
    reference is written once, so every later call sends the same bytes.
  - **Condensing** (`condense.py`, `EngineLimits.condense_results_from_chars`, off by default):
    a stored text result from that many characters on reaches the model condensed in its own
    turn. JSON arrays over 20 items keep their first 10, their last 3 and up to 10 notable
    items between (errors, failures, warnings…), each as written, with `"[… N items left out]"`
    in the gaps; other text folds repeated lines (numbers aside) and, past 100 lines, keeps the
    first 40, the last 20 and up to 40 notable lines. A header names the `recall_result` call for
    the whole result. Deterministic (SPEC §8); `conformance/condense/vectors.json` holds the cases
    both packages reproduce.
  - **Recall:** `recall_result` returns the stored text exactly, or only the pages asked for. It
    never re-runs the tool, which makes it safe for searches, paid web lookups and side-effecting
    tools alike. Results of pausing tools (answers) never leave.
  - **Cold turns:** a turn that starts after the prompt cache expired re-reads the whole history
    anyway, so only that turn keeps its results. A turn is cold when the idle time since the
    thread's last model call reaches the cache lifetime, or the model changed. The lifetime comes
    from the host's `ModelProvider.cache_ttl_seconds(model_id)` (any provider: 0 = no prompt cache,
    a local server = how long the model stays loaded), else `EngineLimits.rest_after_seconds` (1h).
    With `rest_compact_tokens` set (off by default), a cold turn whose history is still above it
    folds older turns into host memory down to `rest_keep_tokens`. Folding drops those turns'
    references, and in live runs the model then searched again instead of recalling.
  - Results made of content parts (text plus images) are stored too: any with an image, or with
    text from the size limit. Their reference counts the images, and `recall_result` returns the
    original parts, images included. Asked for `pages`, it returns the text of those pages.
- **Repeated calls** (`repeats.py`): for tools in `ToolPolicy.repeat_free`, an exact repeat
  of a call already made this turn (same name and arguments) is answered with a note pointing at
  the earlier result instead of running again. The note gets firmer on each further repeat. A
  call whose earlier result failed, or is trimmed from the model's view, runs again.
- **Run timing** (`profiling.py`): every run logs one `run_timing` line and emits the same as
  an event. It splits wall time into model, tools (per tool), host, engine and saving, with each
  model call's duration and time to first token (see [`PERFORMANCE.md`](../python/PERFORMANCE.md)).
- **Prompt cache**: the system prompt is computed once per turn and stays byte-stable. Everything that
  changes per call goes in one trailing system note.
- **Citations**: document and URL sources are collected from tool output (and the `cite_sources`
  tool) into `state["sources"]`, validated against the host's known documents. When the turn ends
  the host calls `register_inline_urls` + `finalize_inline_citations` on the answer to rewrite it
  to numbered `[N]` chips with page-level `inline_citations`; markdown links are left alone.
- **Fast mode** (`effort="fast"`): the host decides the tool bundle and model settings. The plan
  refresh and plan block are skipped.
- **Optional prompt enhancer**: a "did you mean…?" pause before the agent runs.
- **Tool modules** (`modules.py`): a `ToolModule` is a named set of tools with the `ToolPolicy` they
  need and an optional `when(request)`. `ModularTools([...])` is a tool provider built from
  modules; its policy is their union. The engine's own tools are modules (`agentruntime.tools`:
  `ASK_USER`, `CALC`, `CITATIONS`). A run narrows the tools with
  `RunContext(tool_selection={"only": [...], "without": [...]})`, by module or tool name. The
  engine applies it to any provider, `recall_result` (module `results`) included.
- **Task mode** (`task.py`): `run_task(host, Task(instructions, modules, model, effort, output),
prompt)` runs the loop for a job with no chat behind it, on the host's models, guard and
  citations, with no plan or memory. A `TaskSession` keeps the conversation, so each `ask` extends
  the previous request and the provider's prompt cache serves it (98% cached on the second ask,
  live). With an `output` schema the task ends on a `submit_result` call whose arguments are the
  schema, which keeps the request shape (and the cache) of plain prompts.
- **Sub-agents** (`subagents.py`): `subagent(SubAgent(name, description, task))` is a module whose
  tool runs `task` in its own conversation, on its own model, and returns only its answer. The
  caller's host keys pass through.
- **Background jobs** (`jobs.py`): tools in `ToolPolicy.background` (and sub-agents with
  `background=True`, when the call asks) return "started" at once and run on. The result comes
  back as a message when the job ends; the run doesn't end while jobs are open, so after its
  reply it waits for them and answers messages meanwhile. Jobs live inside their run: a run that
  pauses, fails or is stopped stops them, and the next run tells the agent why. A job with no
  progress for `tool_stall_seconds` is stopped; its step row runs until it ends; `stop_job`
  (`agentruntime.tools.JOBS`) stops one the agent no longer needs.
- **Thinking** (`thinking.py`): the provider's reasoning text streams as
  `{"type": "thinking", "delta"}` events and is not saved in the message.
- **Streaming**: `runtime.astream` yields `("token", text)` and `("custom", event)`.
  `runner.astream_turn` retries once if loading the thread failed, and `pending_interrupt` reads
  the pause payload.

## Hosting it

The host supplies an `EngineHost` (`host.py`). Required:

| Component | Provides                                                                                                                                                                                                                       |
| --------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `models`  | model id per turn, the chat model, last message rewrite, attachments, which errors get one retry                                                                                                                               |
| `prompts` | stable system prompt, attachment manifest, memory context, plan block, loop warning                                                                                                                                            |
| `tools`   | the tools for a request, a `ToolPolicy` (pausing / untracked / web-source / trimmable / repeat-free / plan / reasoning-owner / terminal / concurrent / background tool names, all empty by default), labels; or `ModularTools` |

Optional components:

- `runs`: plan rows, reasoning persistence and step rows around tool calls; a store with
  `create_plan`, `add_step`, `set_step` and `set_message_reasoning` backs the plan module
  (`agentruntime.tools.PLAN`, rendered by `format_plan_block`).
- `loop_rules`: `NarrowCallRule`s that warn when a tool is fed one item at a time.
- `memory`: where compaction absorbs dropped messages.
- `citations`: a `CitationFormat` label ("Exhibit", "Document", …) and the set of known document
  ids. Source rows are `{document_id | url, pages, title, snippet, position}`; the model names a
  document id after the label (`exhibit_id` for "Exhibit"), and either key is accepted.
- `guard`: prompt-injection gating, confirmation and wrapping of tool output.
- `enhancer`
- `digester`: a few sentences per stored result for its reference (runs in the background; a cheap model is enough).
- `summarizer`: folds what compaction drops into the thread's running summary, shown first in
  the trailing note.
- `turn_hooks`: run after a turn that ends with an answer, off the run's path (`await
runtime.settled()` waits for them); `on_usage` receives their `usage` events.
- `titles`: titles the conversation on its first turns and emits a `title` event.
- `classifier`, `router`: `ModelClassifier` / `FallbackClassifier`, and `ClassifierRouter`, which
  picks each new turn's effort (`effort_routed`) and gates the enhancer; `escalation_module` lets a
  fast turn ask for thinking effort.
- `call_tags`: a context manager around every model and tool call.
- `limits`: `EngineLimits` (tool budget, streak cap, wrap-up, compaction thresholds, heartbeat,
  steps per run). A provider's optional `context_window(model_id)` keeps compaction inside the
  model's window.

**A local model** serves one request at a time, so whatever reaches it first delays the rest. Set
`EngineLimits(shared_model=True)`: titles, result digests and turn hooks then run after the turn,
one at a time, and give way to the next turn; background jobs' model calls give way to the turn's
own. Give the provider `async prewarm(model_id, effort, messages, tools)` (one request with at
most one output token) and call `await runtime.prewarm(config)` when a chat opens or the user
starts typing: the next turn finds its history cached. With `shared_model` the `title` event isn't
streamed; `Titles.save` delivers the title.

**Built-ins on the turn's path.** With a router, `EngineLimits(route_ahead=True)` starts the turn's
first model call while the router (and the prompt enhancer, when on) decides and holds what it
streams until they answer; a changed effort cancels it and starts again, a proposed rewrite cancels
it and asks the user. `TurnNotes(model, memories, follow_ups)` asks one call
for both a `MemoryExtractor`'s memories and a `FollowUps`' suggestions after each turn.

Without the optional components the engine runs with no persistence and no guard.

Built-in implementations call one cheap model of your own provider (`AuxModel(models, model_id)`,
`complete(...)`): `ModelDigester`, `ModelSummarizer`, `MemoryExtractor` (a turn hook that keeps
memories under content-hash keys, from the user's own words once a turn read outside content),
`FollowUps`, `TurnNotes` (both of those in one call), `Titles` / `make_title`, the helpers `starter_prompts` and `segment`, and
`UsageLedger` for totals, timing and cost (`Price`) from the stream. `finalize_answer` and
`CachedDocuments` prepare a final answer's citations for saving. Each takes `instructions`
in place of its default prompt.

```python
from agentruntime import (
    PostgresResultStore,
    PostgresThreadStore,
    Resume,
    astream_turn,
    create_agent_runtime,
)
from agentruntime.context import RunContext

threads = PostgresThreadStore(pool)
await threads.setup()  # creates or upgrades the engine's tables
results = PostgresResultStore(pool)
agent = create_agent_runtime(threads, host=my_host, store=store, results=results)
await agent.start()  # the runtime's lease; ``await agent.stop()`` at shutdown
config = {"configurable": RunContext(thread_id="t1", effort="thinking").configurable(**my_keys)}
async for kind, payload in astream_turn(agent, {"messages": [HumanMessage("…")]}, config):
    ...
if (await agent.aget_state(config)).pending:
    await agent.ainvoke(Resume({"response": "the 2023 one"}), config)
```

Tools pause with `agentruntime.runtime.interrupt(payload)`, and emit events with
`agentruntime.streaming.emit_event`. Besides the `RunContext` keys, the engine reads two keys that
the stream owner sets:

- `run_started_at` (epoch seconds), which starts the wrap-up clock
- `assistant_message_ref` (`message_ref.init_assistant_message_ref`), which follows the assistant
  row across mid-turn splits

The custom stream events and interrupt payloads the engine emits are declared in `events.py`
and checked by `tests/test_events.py`.

`agentruntime.testing` has `ScriptedChatModel`, `make_host` and `captured_into` for tests. The engine's tests live in `tests/`;
`uv run coverage run -m pytest && uv run coverage report` runs them with branch coverage and
fails under 90% (CI runs the same gate). `AGENTRUNTIME_TEST_DSN` points the Postgres thread
store test at a local database.

[`SPEC.md`](../SPEC.md) is the language-neutral specification, and
[`conformance/cases/*.json`](../conformance/cases) its executable part: scripted model replies, tools and steps, with every request, message and event the engine
must produce. `python -m agentruntime.conformance` checks them (`--cases DIR` or
`AGENTRUNTIME_CONFORMANCE_CASES` outside a checkout; `--record` rewrites them from this
implementation; review the diff) and `tests/test_conformance.py` runs them in CI.

## Interface, dependencies and tables

The names exported from `agentruntime` (`agentruntime.__all__`), `agentruntime.testing` and
`agentruntime.adapters` are the supported interface, with what these docs import from
`agentruntime.context`, `.modules`, `.tools`, `.attachments`, `.code`, `.files` and `.peers`; other
modules are internal. Any of it may change in 0.x releases.

Required: `langchain_core` 0.3 or 1.x (messages and tools are LangChain's), `pydantic` and
`tiktoken`.
Optional: `opentelemetry` (spans are no-ops without it); `openai` and `langchain_openai` for
`agentruntime.adapters.openai_chat.FallbackSafeChatOpenAI`, a `ChatOpenAI` that survives a proxy's
mid-stream fallback and keeps reasoning deltas; it uses Chat Completions unless
`use_responses_api=True`. Postgres stores take a psycopg
`AsyncConnectionPool`. `tests/test_boundary.py` enforces all of this and runs a turn
without the optional packages.

In Postgres the engine keeps `agent_threads`, `agent_runtimes`, `agent_tool_results` and
`agent_engine_schema`. `setup()` (`agentruntime.schema.setup_schema`) applies the numbered steps
the database lacks, one process at a time, and raises `SchemaTooNew` on a database a newer engine
already upgraded.
