# What's inside

The parts below are where most of the code is. Each one solves a failure we hit in production.

## Durable runs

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

## Many processes, one thread

- **Leases.** Each runtime holds a lease, renewed every 10 s. A run whose process stopped renewing
  it, or that ran past its time limit, can be taken over.
- **Graceful handoff.** On `shutdown()`, runs cut by the deploy are handed off, not failed. The
  next process adopts them and continues where they were, without counting a takeover.
- **Crash takeover.** `orphans()` finds runs whose process is gone; `adopt()` continues them.
  Takeovers are counted, so a host can fail a run that keeps dying instead of retrying it forever.
- **Stop from anywhere.** `request_stop` stops a run from any process; the run sees it at its next
  save.

## Conversation while the agent works

- **Inbox.** `send(config, message)` adds a user message to a live run from any process. It's
  delivered between tool batches, or after the answer, and a run never ends with an unread
  message.
- **Background jobs.** Tools and sub-agents marked as background return "started" at once and keep
  running while the agent talks. Their results come back as messages; the run stays open until
  they finish, and `stop_job` cancels one the agent no longer needs.
- **Stalled tools.** A tool with no progress for 5 minutes is stopped and becomes an error result
  the agent can work with; the turn goes on.

## Context that stays cheap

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
([numbers](../python/PERFORMANCE.md#context-at-scale)).

## A tool loop that finishes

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

## Answers you can check

- **Citations.** Sources are collected from tool output, checked against the documents the host
  knows, and turned into numbered, page-level citations in the final answer.
- **Number verification.** Numbers in the answer that appear in no tool output are flagged, which
  catches the model mistyping a figure it read correctly.
- **Guard hook.** Mark outside content as untrusted, check it for prompt injection, and ask the
  user before risky calls.

## Building blocks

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

## Observability

- **Context breakdown.** Every model call logs where its tokens went: system prompt, each tool's
  results, schemas, images, plus the provider's cached and reasoning tokens.
- **Run timing.** Every run logs its wall time split into model, each tool, host, engine and
  saving, with time to first token per model call.
- **OpenTelemetry spans** (Python) when the host installs a provider.

## Two languages, one behaviour

[`SPEC.md`](../SPEC.md) defines the engine and [233 conformance cases](../conformance) pin it down: every
model request, message and event, exactly. Both implementations pass all of them and share the
thread format, so a thread started in Python can be continued in TypeScript, and the other way
round.

## Running code

`agentruntime.code` (Python extra `kallam-agentruntime[code]`, TypeScript `@kallamtech/agentruntime/code`) gives the agent
`run_code`: it writes a short Python, TypeScript or JavaScript program and gets back what the
program printed. Use it for what is easier to compute than to reason out, such as date arithmetic
or totals over many rows.

The program is treated as hostile, since the model may have been steered by something it read. It
runs in an interpreter compiled to WebAssembly whose only link to the host is a handful of calls
AgentRuntime implements itself: stdin, capped output, a clock, random bytes, and reading from a tree of
files held in memory. There is nothing of the host's filesystem, no network, environment or
process for it to reach, every run starts from a clean instance, and time, memory and output are
capped. A host can hand a run files to read, such as a user's CSV; they appear read-only under
`/input`. [`SANDBOX.md`](../SANDBOX.md) explains the design and what is
left; SPEC §24 is the contract, and a host can bring its own sandbox that holds to it.

```python
from agentruntime.code import code_module
from agentruntime.code.wasm import WasmSandbox

host = make_host(model, ModularTools([code_module(WasmSandbox()), *my_modules]))

# With input files: asked at each call, with the run's keys.
code_module(WasmSandbox(), files=lambda configurable: {"rent.csv": load_csv(configurable)})
```

With input files, what a program prints may be what a file holds, so the guard treats
`run_code`'s results as outside content; the module refuses to build if the guard is told
otherwise.

The interpreters are pinned by SHA-256 and fetched once, when you build your image or app:
`python -m agentruntime.code fetch` (or, from npm, `npx agentruntime-code fetch`).

## Documents: search, graph, vision and spreadsheets

All local, in SQLite files a host keeps beside its documents (`@kallamtech/agentruntime`; Python `agentruntime`):

- **Hybrid search** (§31). `PageIndex` finds pages by their words (SQLite FTS5) and, with an
  embedder, by their meaning, the two rankings fused (reciprocal rank fusion); `SqliteMemoryStore`
  does the same for memories. Brute-force vector ranking is the reference; with
  `vector_index="sqlite-vec"` (Python extra `kallam-agentruntime[vector]`, the optional peer `sqlite-vec`) a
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
  interfaces whose methods may be async. AgentRuntime keeps them in a SQLite file (`SqliteGraphStore`, …)
  or in Postgres (`PostgresGraphStore`, … with `setup()` creating the tables); a host with its own
  database implements the interface instead.
- **Spreadsheets** (§34). Each sheet of an xlsx or CSV file becomes a typed SQLite table, and the
  `spreadsheets` module lets the agent query them with read-only SQL, so sums and counts come from
  the rows.

## Agents on different devices

`agentruntime.peers` (Python extra `kallam-agentruntime[peers]`, TypeScript `@kallamtech/agentruntime/peers`) lets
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
  [`deploy/relay/`](../deploy/relay) runs one on Kubernetes.
  State files can be encrypted with a host key, and safety numbers re-verify a paired device.

[`PEERS.md`](../PEERS.md) is the protocol.

```python
from agentruntime.peers import Grant, PeerNode, peers_module

node = PeerNode("~/.agentruntime/peers", name="Alice", host=host, modules={"docs": docs},
                runtime=runtime, approve=ask_the_owner, confirm_pairing=show_check_number)
await node.start()
code = node.invite()                                  # Bob's device: await node.join(code)
node.set_grant("Bob", Grant(modules=["docs"], scope={"case_id": "c1"}))
host = make_host(model, ModularTools([peers_module(node), *my_modules]))
```

## Attached files

`agentruntime.files` (Python extra `kallam-agentruntime[files]`, TypeScript `@kallamtech/agentruntime/files`) reads PDF, Word,
Excel, CSV and text files to text, and renders scanned PDFs to page images for a vision model.
Give `Attachments` a `loader` and the host only fetches bytes:

```python
from agentruntime.attachments import Attachments
from agentruntime.files import Limits, loader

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
