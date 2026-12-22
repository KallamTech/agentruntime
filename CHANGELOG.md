# Changelog

All notable changes to both packages. They are released together with the same version.

## [Unreleased]

## [0.22.0] - 2026-12-22

**Fixed: runs and threads**

- Text that spells a tokenizer's special token (`<|endoftext|>`) no longer fails the run and every
  later turn of its thread.
- A new turn's message and the answer to a pause are saved before the first step, so a process that
  dies loses neither (one more save per turn). Continuing an adopted run with nothing left to run
  ends it instead of leaving the thread busy.
- A message sent during a run leaves the inbox only once it is saved, and isn't delivered twice after
  a crash. A finished job's result survives a failure of the step that took it.
- Python: a stored message without an id is read without one on `langchain-core` 1.9.5 too, which
  gave it a new id at each read.
- The Postgres stores accept text with U+0000 (dropped) or a lone surrogate (stored as U+FFFD).
- `TaskSession.ask` returns its answer after the conversation was compacted. TypeScript tasks follow
  the model's context window.
- A store error while claiming or adopting a run no longer makes its id unusable in that process, and
  a run whose end can't be recorded waits between tries.
- A run handed off while waiting for background jobs keeps its renewed time limit. TypeScript: time
  limits over 24 days work, and a run's limit holds while it waits for background work.
- `PostgresDraftStore.remove` leaves no version behind when an edit runs at the same time.
- Tool calls that reuse an id each run and keep their own result. Condensed results stay condensed
  after a pause.
- Turn hooks start without the finished run's budget, and `SideWork` no longer grows with every
  thread it serves.

**Fixed: tools**

- MCP and web reading: replies are asked for uncompressed; one that comes gzip- or zlib-compressed all
  the same is read, its size limits counting the inflated bytes. Long event
  streams are read in linear time, and a slow session close no longer loses a tool's result.
  TypeScript: stopping a run ends its MCP request.
- Guard and citations: long runs of text no longer stall the web address, email and tag checks, and over-long
  numbers no longer crash or name a source.
- Spreadsheets: queries have limits on row combinations and result size, and 10 seconds,
  off the event loop (TypeScript: `SheetTables.queryAsync`, in a thread of its own).
- Calculator: rounding to tens, fractional powers of negative numbers, and names such as
  `constructor`.

**Fixed: peers**

- Refused requests, requests to an unpaired device and requests never received now end, and their
  thread is told.
- Boards no longer miss older entries when a newer one arrives first (`complete` in a pull's reply;
  older devices ignore it).
- A crash while an accept is stored, or while a request is allowed, no longer loses the pairing.
- Deciding on a room (`on_room`, `onRoom`) no longer holds up the peer's other messages, and a room not
  yet decided on is asked about again after a restart.
- Discovery announces only IPv4 addresses; a host name in `advertise` no longer breaks it.
- Python: at most 4 handshakes at once per address, and a deeply nested message is refused.

**Added**

- `create_agent` / `createAgent` take `prompts` and `results`.
- Thread stores may implement `peek_inbox` and `drop_from_inbox` (`peekInbox`, `dropFromInbox`): a run
  then removes messages only once they are saved. **A store that extends one of ours and overrides
  `take` must override these two as well**: runs no longer call `take` when they are there.
- Python: type checkers see the package's exports, `StepLimitReached` is exported, and peers have
  `PeerNode(rename=)`, `rename_peer` and `ScreenHost(generation=)`.

## [0.21.0] - 2026-12-19

- **A new name: Kallam AgentRuntime.** The packages are now `kallam-agentruntime` on PyPI and
  `@kallamtech/agentruntime` on npm, imported as `agentruntime` in Python and
  `@kallamtech/agentruntime` (and its subpaths, `@kallamtech/agentruntime/code`, `/peers`, …) in
  TypeScript; the repository is `KallamTech/agentruntime`. `kare-ai` stays on npm at
  0.20.0, deprecated, and is no longer on PyPI. The commands are `npx agentruntime-code` (npm) and
  `python -m agentruntime.code` and `python -m agentruntime.peers` (Python), the environment variables
  `AGENTRUNTIME_*` (`AGENTRUNTIME_TEST_DSN`, `AGENTRUNTIME_CODE_DIR`, …), and the sandbox's
  interpreters are kept in `~/.cache/agentruntime/code` (fetch them again). What is stored or
  sent keeps its name, so existing data and paired devices carry on: the Postgres and SQLite
  tables, the peer protocol (methods, ALPN, pairing codes and addresses, mDNS services, key
  derivation labels) and the relay's Kubernetes resources (`kare-relay`: a Deployment's labels can't change in place).
- The npm and PyPI pages are short: the pitch, the install, the quick start, why, the optional
  extras and links. The package references move to `docs/python.md` and `docs/typescript.md`.

## [0.20.0] - 2026-12-18

- `create_agent(model, tools)` (TypeScript `createAgent`): an agent from a chat model and a list of
  tools, with a `system_prompt` and threads in memory unless a store is given. In Python the model
  can be a name such as `"openai:gpt-4.1-mini"`, made by LangChain's `init_chat_model` when the
  `langchain` package is installed. `make_host`, `StaticModels`, `StaticPrompts` and `StaticTools`
  are exported from the package; `kare.testing` keeps its versions, whose tools record each request
  and whose prompt is the test agent's.
- The host's model id is the model's own name (`model_name` or `model`) instead of `"scripted"`.
- A shorter README with a quick start in both languages; the details moved to `docs/`. The package
  READMEs link to GitHub, so their links work on PyPI and npm.
- The release jobs fetch the code sandbox's interpreters before the tests.

## [0.19.0] - 2026-12-13

- First public release, under the Apache License 2.0. Both packages are named `kare-ai`: on PyPI
  (import `kare`) and on npm (before this, `@kallamtech/kare`, never published).
- Examples in Python and TypeScript (`examples/`): a quick start that runs with no key, pausing
  for the user without running a batch's other calls again, and continuing a failed run.
