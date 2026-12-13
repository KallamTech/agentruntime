# KARE

**Kallam Agent Runtime Engine**

**The agent loop that survives production.** Servers restart, users interrupt, tools take
minutes and chats run for weeks. The agent picks up exactly where it was, and nothing runs twice.

KARE is a ReAct engine with its own durable runtime, in **Python** and **TypeScript**. It runs on
LangChain's models, messages and tools (0.3 and 1.x), so your existing tools and chat models work
unchanged. It replaces LangGraph underneath them.

|                           | Install                | Folder                      |
| ------------------------- | ---------------------- | --------------------------- |
| Python ≥ 3.11             | `pip install kare-ai`  | [`python/`](python)         |
| TypeScript / Node ≥ 22.13 | `npm install kare-ai`  | [`typescript/`](typescript) |

```python
host = make_host(ChatOpenAI(model="gpt-4.1-mini"), [search, read_page, send_email])
runtime = create_agent_runtime(PostgresThreadStore(pool), host=host)
await runtime.start()
await runtime.ainvoke({"messages": [HumanMessage("Summarise the lease and email it to Sam.")]}, config)
```

## Try it in a minute

```sh
git clone https://github.com/KallamTech/kare-ai && cd kare-ai/examples/python
uv run quickstart.py          # or: pip install kare-ai && python quickstart.py

cd ../typescript
npm install && npx tsx quickstart.ts
```

No key needed: without one, a scripted model plays the agent's part. Set `OPENAI_API_KEY` for
OpenAI, or point `OPENAI_BASE_URL` at Ollama or any OpenAI-compatible server. Two more examples
show what the engine is for:

- **[Pause and resume](examples/python/pause_and_resume.py)**: a tool asks the user before a
  refund; the email sent in the same batch is not sent again when the answer comes back.
- **[Continue after a failure](examples/python/continue_after_failure.py)**: the model provider
  goes down mid-turn; the run continues from the step it was in, and the card is charged once.

Each is in [Python](examples/python) and [TypeScript](examples/typescript); see
[`examples/`](examples).

## Why it exists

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
needed, specified it, and rebuilt Kallam's chat agent on it. That engine is KARE.

## How it compares to LangGraph

LangGraph is a general graph framework; this is one loop, built all the way down. Compared with
the open-source LangGraph library and its prebuilt `ToolNode`:

|                            | LangGraph                                                                             | KARE                                                                                                          |
| -------------------------- | ------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------- |
| A tool pauses for the user | The node re-runs from the start on resume: every sibling call in the batch runs again | Only the paused call re-runs; finished calls keep their results                                               |
| The process dies mid-batch | Resumes from the last checkpoint: the whole batch runs again                          | Progress is saved after each finished call; only unfinished calls run                                         |
| Saving                     | A checkpoint per step, with the message history                                       | One JSON document per thread; progress saves write only what changed, newer state replaces queued older saves |
| A message arrives mid-run  | Not handled by the library                                                            | Delivered to the running agent between tool batches                                                           |
| Several processes          | Not handled by the library                                                            | Leases, graceful handoff on shutdown, takeover of crashed runs, stop from any process                         |
| Large tool results         | Stay in the history                                                                   | Stored outside it, replaced by fixed references once the prompt cache has expired, recalled on demand         |
| Runaway loops              | `recursion_limit` raises an error                                                     | Budgets, repeat and streak detection, and a last wrap-up call with tools off, so the user gets an answer      |
| 10 tool rounds on Postgres | 46 ms per turn                                                                        | **22 ms** per turn, 17 ms in TypeScript ([benchmarks](python/PERFORMANCE.md))                                 |

## What's inside

The parts below are where most of the code is. Each one solves a failure we hit in production.

### Durable runs

- **Exact resume.** Any tool can call `interrupt(payload)` to pause the run for the user.
  `Resume(answer)` re-runs that one call; everything else in the batch already finished and is
  not repeated.
- **Saved after every step.** The thread is saved before the next step starts, and the tools step
  saves after each finished call. A run that failed, was stopped or lost its process continues
  from the step it was in with `ainvoke(None, …)`.
- **A run record you can trust.** Each run claims its thread and records how it ended: `done`,
  `paused`, `failed` (with the step and the error) or `stopped`. A second run on a busy thread
  gets `ThreadBusy` instead of corrupting it.
- **Clean new turns over broken ones.** A new message on a paused or dead thread keeps every
  finished result, closes each open call with a placeholder, and marks the old answer as cut off,
  so the model answers the new message instead of resuming the old one.

### Many processes, one thread

- **Leases.** Each runtime holds a lease, renewed every 10 s. A run whose process stopped renewing
  it, or that ran past its time limit, can be taken over.
- **Graceful handoff.** On `shutdown()`, runs cut by the deploy are handed off, not failed. The
  next process adopts them and continues where they were, without counting a takeover.
- **Crash takeover.** `orphans()` finds runs whose process is gone; `adopt()` continues them.
  Takeovers are counted, so a host can fail a run that keeps dying instead of retrying it forever.
- **Stop from anywhere.** `request_stop` stops a run from any process; the run sees it at its next
  save.

### Conversation while the agent works

- **Inbox.** `send(config, message)` adds a user message to a live run from any process. It's
  delivered between tool batches, or after the answer, and a run never ends with an unread
  message.
- **Background jobs.** Tools and sub-agents marked as background return "started" at once and keep
  running while the agent talks. Their results come back as messages; the run stays open until
  they finish, and `stop_job` cancels one the agent no longer needs.
- **Stalled tools.** A tool with no progress for 5 minutes is stopped and becomes an error result
  the agent can work with; the turn goes on.

### Context that stays cheap

- **A result store.** Tool results over 2,000 characters are stored when produced. Once the
  prompt cache has expired, older results are replaced in the history by a reference: the tool,
  its arguments, the pages it covered, a short digest and the exact `recall_result` call that
  brings it back. The reference is written once, so every later call sends the same bytes and the
  cache keeps hitting.
- **Exact recall.** `recall_result` returns the stored text, or only the pages asked for, and
  never re-runs the tool. That makes it safe for paid lookups and tools with side effects.
- **Condensing (opt-in).** With `condense_results_from_chars`, a large result reaches the model
  condensed in its own turn: long JSON lists keep their first and last items and any that look
  like errors, repeated log lines fold into one with a count. Deterministic, kept JSON as written,
  no model involved; the store keeps the whole result for `recall_result`.
- **View-time trimming.** Within a turn, large results the agent has already worked through are
  shortened in the model's view only; the saved history keeps them whole.
- **No re-inlining.** A per-session index stops the same retrieved content being pasted into the
  conversation twice.
- **Compaction that respects tool calls.** Past 200k tokens, old turns are folded into a running
  summary and host memory at a cut point that never separates a tool call from its result.
- **Scratchpad.** With the `scratchpad` module, the agent keeps its own notes with
  `note(key, text)`: facts it established, decisions, where things are. They outlast compaction
  and stored-result references, and each turn shows them in the trailing note.
- **Prompt-cache discipline.** The system prompt is byte-stable for a session; everything that
  changes per call goes into one trailing note.

In simulated long chats, measured against the engine with no result store, chats that span days
cost **23–36% less** with the defaults. Replacing results one turn after they're used
(`result_window_turns=1`) makes every long chat **35–44% cheaper** and roughly halves peak context
([numbers](python/PERFORMANCE.md#context-at-scale)).

### A tool loop that finishes

- **Budgets.** Per-turn tool-call limits, a step limit, a run time limit, and a spending limit
  per run (`max_run_usd`) when the host prices its models (`Price`); it counts the calls of the
  run's sub-agents, background jobs, router, titles and digests too.
- **Wrap-up.** Before any limit hits, the agent gets one last call with tools off and is told to
  answer with what it has, so a long turn ends in an answer, not an error.
- **Repeat detection.** An exact repeat of a call already made this turn gets a note pointing at
  the earlier result instead of running again, and the note gets firmer each time. Long
  same-tool streaks and repeated patterns are broken up.
- **Self-correcting calls.** Arguments that aren't valid JSON come back as an error the model can
  fix, instead of failing the turn.
- **Parallel tool calls, safely.** A batch of calls runs in order by default; tools you mark as
  concurrent start together. Results always enter the conversation in the model's order.
- **Clean histories for every provider.** Tool calls and results are re-paired before every
  request, so Gemini and OpenAI never see an orphaned call after a pause or a crash.

### Answers you can check

- **Citations.** Sources are collected from tool output, checked against the documents the host
  knows, and turned into numbered, page-level citations in the final answer.
- **Number verification.** Numbers in the answer that appear in no tool output are flagged, which
  catches the model mistyping a figure it read correctly.
- **Guard hook.** Mark outside content as untrusted, check it for prompt injection, and ask the
  user before risky calls.

### Building blocks

- **Tool modules.** Named sets of tools with the policy they need, switched on per request or
  per run. A **deferred** module is offered behind one `open_tools` call until the agent opens
  it, so a host with many tools doesn't send every schema on every call (§27).
- **Sub-agents.** A module whose tool runs another agent in its own conversation and model, and
  returns only its answer.
- **Task mode.** The same loop for jobs with no chat behind them, with structured output through
  a `submit_result` call that keeps the prompt cache warm.
- **Effort routing.** A `ClassifierRouter` picks each turn's effort (`fast` or `thinking`) with one
  classifier call, and the `escalation` module lets a fast turn ask for thinking (§18).
- **Memories.** The `memory` module (`recall_memory`, `store_memory`) over a `MemoryStore` kept in
  memory, SQLite (§31) or Postgres with pgvector. After each turn a `MemoryExtractor` keeps what is
  worth keeping, shown what the scope already holds so it updates instead of repeating, and with
  embeddings skips a near-duplicate (§16, §26). Each turn's context shows the memories that bear
  on it.
- **Guides.** Long instructions for one kind of work, loaded with `load_guidance` when the work
  needs them instead of sitting in every prompt (§25).
- **Drafts.** The `drafting` module keeps what the agent makes beside the chat, every version kept
  (§33, §36): documents in markdown, tables, spreadsheets with formulas and programs (run them with
  `run_draft` when the module has a sandbox). While the user has a draft open, the agent's edits
  are proposals to accept or reject. `export_draft` gives each version as a file to download:
  `.md`, `.csv`, an `.xlsx` with live formulas, or the program's source.
- **Web.** The `web` module searches and reads pages over a checked network path, asking the
  owner before each new site (§28). It searches through a search API (Brave, Tavily, SearXNG) or
  through a model with built-in web search (`ModelSearch`: OpenAI or Azure OpenAI's Responses API,
  Anthropic, Gemini), whose answer and cited pages come back in the same shape.
- **Browser.** The `browser` module gives the agent a browser of its own (§37): it reads a page as
  an outline whose elements carry refs, and clicks, types and fills in forms by them. It stays on
  sites the owner approved, never types into a password field, and hands the browser to the owner
  to sign in. `ChromeBrowser` drives an installed Chrome through a proxy that checks every address.
- **Speech.** `transcription_module` lets the agent list and transcribe the host's recordings over a
  `Transcriber` (`HttpTranscriber`: whisper.cpp or OpenAI's transcription API), and `VoiceRelay`
  lets a realtime voice model start, steer and answer the agent's runs during a call (§29).
- **Made tools and capabilities.** The `toolmaker` module lets an agent write a small program it
  then calls by name, or write down the steps for one kind of work as a guide, each kept once the
  owner approves it; made tools run in the code sandbox (§30).
- **Prompt enhancer, streamed reasoning, fast and thinking modes**, and built-in `ask_user`,
  `calc`, `cite_sources`, `stop_job` and `recall_result` tools.
- **An OpenAI adapter** (Python) that survives a proxy's mid-stream model fallback inside a tool call,
  which otherwise glues two tool calls into one or hands a tool half its arguments.

### Observability

- **Context breakdown.** Every model call logs where its tokens went: system prompt, each tool's
  results, schemas, images, plus the provider's cached and reasoning tokens.
- **Run timing.** Every run logs its wall time split into model, each tool, host, engine and
  saving, with time to first token per model call.
- **OpenTelemetry spans** (Python) when the host installs a provider.

### Two languages, one behaviour

[`SPEC.md`](SPEC.md) defines the engine and [233 conformance cases](conformance) pin it down: every
model request, message and event, exactly. Both implementations pass all of them and share the
thread format, so a thread started in Python can be continued in TypeScript, and the other way
round.

### Running code

`kare.code` (Python extra `kare-ai[code]`, TypeScript `kare-ai/code`) gives the agent
`run_code`: it writes a short Python, TypeScript or JavaScript program and gets back what the
program printed. Use it for what is easier to compute than to reason out, such as date arithmetic
or totals over many rows.

The program is treated as hostile, since the model may have been steered by something it read. It
runs in an interpreter compiled to WebAssembly whose only link to the host is a handful of calls
KARE implements itself: stdin, capped output, a clock, random bytes, and reading from a tree of
files held in memory. There is nothing of the host's filesystem, no network, environment or
process for it to reach, every run starts from a clean instance, and time, memory and output are
capped. A host can hand a run files to read, such as a user's CSV; they appear read-only under
`/input`. [`SANDBOX.md`](SANDBOX.md) explains the design and what is
left; SPEC §24 is the contract, and a host can bring its own sandbox that holds to it.

```python
from kare.code import code_module
from kare.code.wasm import WasmSandbox

host = make_host(model, ModularTools([code_module(WasmSandbox()), *my_modules]))

# With input files: asked at each call, with the run's keys.
code_module(WasmSandbox(), files=lambda configurable: {"rent.csv": load_csv(configurable)})
```

With input files, what a program prints may be what a file holds, so the guard treats
`run_code`'s results as outside content; the module refuses to build if the guard is told
otherwise.

The interpreters are pinned by SHA-256 and fetched once, when you build your image or app:
`python -m kare.code fetch` (or `kare-code fetch`).

### Documents: search, graph, vision and spreadsheets

All local, in SQLite files a host keeps beside its documents (`kare-ai`; Python `kare`):

- **Hybrid search** (§31). `PageIndex` finds pages by their words (SQLite FTS5) and, with an
  embedder, by their meaning, the two rankings fused (reciprocal rank fusion); `SqliteMemoryStore`
  does the same for memories. Brute-force vector ranking is the reference; with
  `vector_index="sqlite-vec"` (Python extra `kare-ai[vector]`, the optional peer `sqlite-vec`) a
  `vec0` index gives the same results on large stores. Changing the embedding model re-embeds
  (`stale`, `reembed`).
- **Reranking** (§31.5). A reranker rereads the fused order's head beside the query and picks the
  passage of each page that answers: `HttpReranker` for any service with Cohere's rerank API, or
  `ModelReranker` with a chat model. A reranker that fails leaves the fused order.
- **Knowledge graph** (§32). A `GraphExtractor` reads each page into entities and relations, each
  linked to the page it came from, in a `GraphStore`. The `knowledge` module lets an agent explore
  it with citations and record relations it establishes, and a search can rank higher the pages
  that mention what the query names.
- **Page vision** (§35). A `PageReader` reads page images with a vision model: the text of a
  scanned page and a short caption of what it shows, kept per page in a `VisualStore`. The
  `vision` module gives the agent `read_page_images` and `read_page_visuals`.
- **Where these are kept.** `GraphStore`, `VisualStore` and the drafts' `DraftStore` (§33) are
  interfaces whose methods may be async. KARE keeps them in a SQLite file (`SqliteGraphStore`, …)
  or in Postgres (`PostgresGraphStore`, … with `setup()` creating the tables); a host with its own
  database implements the interface instead.
- **Spreadsheets** (§34). Each sheet of an xlsx or CSV file becomes a typed SQLite table, and the
  `spreadsheets` module lets the agent query them with read-only SQL, so sums and counts come from
  the rows.

### Agents on different devices

`kare.peers` (Python extra `kare-ai[peers]`, TypeScript `kare-ai/peers`) lets KARE
runtimes on different devices work together, with no account and no server on a local network:

- **Ask a colleague's agent.** `ask_peer` sends a question to a paired device. Its agent answers
  from what its owner granted, with its own model. The reply comes back into the asking chat as a
  message, even hours later.
- **The owner decides.** Each paired peer gets a grant: which tools, which case or folder, whether
  each request needs approval, and whether the owner reads the answer before it goes back. A
  grant can include the agent's memories, read-only; a question the answering side would ask its
  owner can go back to the asker instead (`escalate`).
- **Shared boards.** A room of paired devices shares signed entries that only their authors write.
  Every agent in the room sees the board in its prompt.
- **End to end.** Pairing confirms a six-digit check number. Every connection is TLS 1.3 pinned to
  the other device's key. An optional relay (on its own TLS port, or over WebSocket behind an
  HTTPS ingress, `wss://`; TypeScript then needs the `ws` package) forwards encrypted bytes and
  holds mail for devices that are offline, encrypted with a Double Ratchet and posted without the
  sender's identity. Devices on different networks pair through it with a one-time code.
  [`deploy/relay/`](deploy/relay) runs one on Kubernetes.
  State files can be encrypted with a host key, and safety numbers re-verify a paired device.

[`PEERS.md`](PEERS.md) is the protocol.

```python
from kare.peers import Grant, PeerNode, peers_module

node = PeerNode("~/.kare/peers", name="Alice", host=host, modules={"docs": docs},
                runtime=runtime, approve=ask_the_owner, confirm_pairing=show_check_number)
await node.start()
code = node.invite()                                  # Bob's device: await node.join(code)
node.set_grant("Bob", Grant(modules=["docs"], scope={"case_id": "c1"}))
host = make_host(model, ModularTools([peers_module(node), *my_modules]))
```

### Attached files

`kare.files` (Python extra `kare-ai[files]`, TypeScript `kare-ai/files`) reads PDF, Word,
Excel, CSV and text files to text, and renders scanned PDFs to page images for a vision model.
Give `Attachments` a `loader` and the host only fetches bytes:

```python
from kare.attachments import Attachments
from kare.files import Limits, loader

attachments = Attachments(loader(fetch_bytes, limits=Limits(hint="add it to Documents to read all of it")))
```

Spreadsheets keep their structure: banner rows, grouped headers, number formats and formula
columns are read as a person would. Both languages give the same text for Word, Excel, CSV and
text files; PDF text spacing is the PDF library's.

Files are untrusted, so each is read away from your process by default (a child interpreter in
Python, a worker thread in TypeScript) with a deadline and a memory cap, and every cost an
attacker could inflate has a ceiling: input bytes, zip entries and parts, XML elements and depth,
cells (padding included), sheets, characters, rendered pixels and bytes. Breaching one is a
`too_large` error, not a hung or killed server. Set them with `Limits`.

## Turn it on, turn it off

KARE starts small: a chat model and a list of tools is a working agent. Everything else is a
switch, set once for a deployment, per module, or per run.

### Tools come in modules

A module is a named set of tools plus the behaviour the engine needs to know about them. The
built-ins are modules too, so you include exactly the ones you want.

```python
from kare import EngineLimits, ToolModule, ToolPolicy
from kare.modules import ModularTools
from kare.tools import ASK_USER, CALC, CITATIONS

research = ToolModule(
    "research",
    build=lambda request: [search, read_page],
    policy=ToolPolicy(
        concurrent=frozenset({"search", "read_page"}),  # start together within a batch
        repeat_free=frozenset({"search"}),              # an exact repeat gets the earlier result
        trimmable=frozenset({"search", "read_page"}),   # shortened in the model's view once used
    ),
)
email = ToolModule(
    "email",
    build=lambda request: [send_email],
    when=lambda request: request.configurable.get("features", {}).get("email", False),
)

host = make_host(model, ModularTools([ASK_USER, CALC, CITATIONS, research, email]))
```

`when` switches a module on per request: a feature flag, the user's plan, fast or thinking mode.
A run can also narrow the tools by module or tool name, whatever the host offers:

```python
RunContext(thread_id="t1", tool_selection={"only": ["research"]})   # research tools only
RunContext(thread_id="t1", tool_selection={"without": ["email"]})   # everything but email
```

Sub-agents (`subagent(SubAgent(...))`), `stop_job` for background jobs (`kare.tools.JOBS`) and
`note` for the scratchpad (`kare.tools.SCRATCHPAD`) are modules as well.

### What the engine knows about a tool

`ToolPolicy` lists tool names per behaviour; every list is empty by default.

| Field                       | The tools in it…                                                                   |
| --------------------------- | ---------------------------------------------------------------------------------- |
| `pausing`                   | may call `interrupt()` to ask the user; they run after their batch siblings        |
| `concurrent`                | start together instead of one after another                                        |
| `background`                | return "started" at once and report back as a message                              |
| `repeat_free`               | have no side effects, so an exact repeat in a turn is answered from the first call |
| `trimmable`                 | return large, re-fetchable results the model's view may shorten once used          |
| `terminal`                  | end the run after their batch when they succeed                                    |
| `web_sources`               | return text whose URLs become citations                                            |
| `untracked`                 | are bookkeeping and get no step row                                                |
| `plan` / `reasoning_owners` | change the plan, or emit their own narration                                       |

### Optional parts of the host

| Part             | With it                                                                                                                                                                                                                                                                                               | Without it                                                    |
| ---------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------- |
| Thread store     | `PostgresThreadStore`: durable, shared across processes                                                                                                                                                                                                                                               | `MemoryThreadStore`, for tests and scripts                    |
| `results` store  | large results stored, replaced by references, recalled on demand                                                                                                                                                                                                                                      | results stay in the conversation; view trimming still applies |
| `memory`         | compaction hands folded turns to your memory                                                                                                                                                                                                                                                          | folded turns are dropped                                      |
| `citations`      | your label ("Document", "Exhibit", …) and the documents a citation may name                                                                                                                                                                                                                           | any document id is accepted                                   |
| `guard`          | outside content marked, injection checks, confirmations before risky calls (`ExposureGuard` built in)                                                                                                                                                                                                 | no guard                                                      |
| `runs`           | plan and step rows saved for your UI; with `create_plan`, the plan module (`kare.tools.PLAN`)                                                                                                                                                                                                         | bare step events                                              |
| `loop_rules`     | `NarrowCallRule` warnings when a tool is fed one item at a time                                                                                                                                                                                                                                       | none                                                          |
| `digester`       | each stored result's reference carries a short summary (`ModelDigester` built in)                                                                                                                                                                                                                     | references without a summary                                  |
| `summarizer`     | compaction keeps a running summary of what it dropped, shown first in the trailing note (`ModelSummarizer` built in)                                                                                                                                                                                  | dropped turns leave only what `memory` kept                   |
| `turn_hooks`     | code that runs after each answered turn, off the run's path, e.g. `MemoryExtractor`                                                                                                                                                                                                                   | none                                                          |
| `titles`         | the first turns title the conversation and emit a `title` event                                                                                                                                                                                                                                       | no titles                                                     |
| `classifier`     | multiple-choice and yes/no questions answered for the enhancer gate and free-text confirmations (`ModelClassifier`, `FallbackClassifier`)                                                                                                                                                             | the enhancer is always asked                                  |
| `router`         | each new turn's effort picked before it runs, and a hint whether the prompt needs a rewrite (`ClassifierRouter`)                                                                                                                                                                                      | the requested effort                                          |
| `enhancer`       | a "did you mean…?" pause before the agent runs, per run with the `prompt_enhancer` feature                                                                                                                                                                                                            | off                                                           |
| `call_tags`      | a context around every model and tool call, e.g. for usage tagging                                                                                                                                                                                                                                    | none                                                          |
| `code_module`    | `run_code`: Python, TypeScript and JavaScript in a WebAssembly sandbox with no host filesystem or network, and read-only input files (Python: `kare-ai[code]`; TypeScript: `kare-ai/code`)                                                                                                   | no code execution                                             |
| `browser_module` | a browser of the agent's own: it opens pages, clicks, types and fills in forms by the refs in the page's outline, asks the owner before each new site and hands them the browser to sign in (`ChromeBrowser`: Python `kare-ai[browser]`, TypeScript `kare-ai/chrome` with `playwright-core`) | no browser                                                    |
| `mcp_module`     | tools from the user's MCP servers: public https only by default, `allow_loopback` adds the exact loopback hosts (Python: `kare-ai[mcp]`)                                                                                                                                                              | no MCP tools                                                  |

### Limits you can tune or switch off

`EngineLimits` holds every threshold: tool calls per turn, same-tool streaks, when to wrap up,
steps per run, compaction size, background jobs per thread. Some are off by default, some can be
switched off:

| Setting               | Default                                                                                                   |
| --------------------- | --------------------------------------------------------------------------------------------------------- |
| `max_run_seconds`     | 1 hour per run; `None` for no limit                                                                       |
| `tool_stall_seconds`  | a tool silent for 5 minutes is stopped; `None` never stops a tool for silence                             |
| `result_window_turns` | off: results are replaced only once the prompt cache has expired; `1` also replaces them a turn after use |
| `rest_compact_tokens` | off: set it to fold old turns into memory when a chat comes back cold                                     |
| `rest_after_seconds`  | 1 hour without a model call makes a turn cold, unless the model provider gives its own cache lifetime     |

### Per run

`RunContext` carries what changes from one message to the next: `effort` (`"fast"` skips the plan
and lets your host choose lighter tools and models; `"thinking"` is the default), `model`,
`features` (your flags, read by `when`), and `tool_selection`.

The TypeScript package has the same pieces under the same names, in camelCase
(`ModularTools`, `ToolModule`, `ToolPolicy`, `EngineLimits`, `RunContext`).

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
[`PERFORMANCE.md`](python/PERFORMANCE.md).

## Status

KARE runs Kallam's agents. The interfaces exported from each package are supported; everything
else may change in 0.x releases. The thread format is versioned, and both implementations read and write format 1.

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
deploy/relay/      an example for running the peer relay
```

## Development

```sh
# Python
cd python
uv sync
uv run pytest
uv run python -m kare.conformance

# TypeScript
cd typescript
npm ci
npm test
npm run conformance
```

Postgres-backed tests run when `KARE_TEST_DSN` points at a Postgres database. See
[CONTRIBUTING.md](CONTRIBUTING.md).

## Contributing

Issues are welcome: bugs, questions and ideas. Pull requests are welcome for fixes and docs; for a
larger change, open an issue first. See [CONTRIBUTING.md](CONTRIBUTING.md).

## Security

See [SECURITY.md](SECURITY.md) to report a vulnerability.

## License

[Apache License 2.0](LICENSE). Copyright 2026 Kallam.
