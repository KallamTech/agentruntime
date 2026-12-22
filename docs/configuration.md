# Turn it on, turn it off

AgentRuntime starts small: a chat model and a list of tools is a working agent (`create_agent`).
Everything else is a switch, set once for a deployment, per module, or per run.

## Tools come in modules

A module is a named set of tools plus the behaviour the engine needs to know about them. The
built-ins are modules too, so you include exactly the ones you want.

```python
from agentruntime import ToolModule, ToolPolicy, make_host
from agentruntime.modules import ModularTools
from agentruntime.tools import ASK_USER, CALC, CITATIONS
from langchain_openai import ChatOpenAI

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

host = make_host(ChatOpenAI(model="gpt-4.1-mini"), ModularTools([ASK_USER, CALC, CITATIONS, research, email]))
```

`when` switches a module on per request: a feature flag, the user's plan, fast or thinking mode.
A run can also narrow the tools by module or tool name, whatever the host offers:

```python
from agentruntime.context import RunContext

RunContext(thread_id="t1", tool_selection={"only": ["research"]})   # research tools only
RunContext(thread_id="t1", tool_selection={"without": ["email"]})   # everything but email
```

Sub-agents (`subagent(SubAgent(...))`), `stop_job` for background jobs (`agentruntime.tools.JOBS`) and
`note` for the scratchpad (`agentruntime.tools.SCRATCHPAD`) are modules as well.

## What the engine knows about a tool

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

## Optional parts of the host

| Part             | With it                                                                                                                                                                                                                                                                                      | Without it                                                    |
| ---------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------- |
| Thread store     | `PostgresThreadStore`: durable, shared across processes                                                                                                                                                                                                                                      | `MemoryThreadStore`, for tests and scripts                    |
| `results` store  | large results stored, replaced by references, recalled on demand                                                                                                                                                                                                                             | results stay in the conversation; view trimming still applies |
| `memory`         | compaction hands folded turns to your memory                                                                                                                                                                                                                                                 | folded turns are dropped                                      |
| `citations`      | your label ("Document", "Exhibit", …) and the documents a citation may name                                                                                                                                                                                                                  | any document id is accepted                                   |
| `guard`          | outside content marked, injection checks, confirmations before risky calls (`ExposureGuard` built in)                                                                                                                                                                                        | no guard                                                      |
| `runs`           | plan and step rows saved for your UI; with `create_plan`, the plan module (`agentruntime.tools.PLAN`)                                                                                                                                                                                                | bare step events                                              |
| `loop_rules`     | `NarrowCallRule` warnings when a tool is fed one item at a time                                                                                                                                                                                                                              | none                                                          |
| `digester`       | each stored result's reference carries a short summary (`ModelDigester` built in)                                                                                                                                                                                                            | references without a summary                                  |
| `summarizer`     | compaction keeps a running summary of what it dropped, shown first in the trailing note (`ModelSummarizer` built in)                                                                                                                                                                         | dropped turns leave only what `memory` kept                   |
| `turn_hooks`     | code that runs after each answered turn, off the run's path, e.g. `MemoryExtractor`                                                                                                                                                                                                          | none                                                          |
| `titles`         | the first turns title the conversation and emit a `title` event                                                                                                                                                                                                                              | no titles                                                     |
| `classifier`     | multiple-choice and yes/no questions answered for the enhancer gate and free-text confirmations (`ModelClassifier`, `FallbackClassifier`)                                                                                                                                                    | the enhancer is always asked                                  |
| `router`         | each new turn's effort picked before it runs, and a hint whether the prompt needs a rewrite (`ClassifierRouter`)                                                                                                                                                                             | the requested effort                                          |
| `enhancer`       | a "did you mean…?" pause before the agent runs, per run with the `prompt_enhancer` feature                                                                                                                                                                                                   | off                                                           |
| `call_tags`      | a context around every model and tool call, e.g. for usage tagging                                                                                                                                                                                                                           | none                                                          |
| `code_module`    | `run_code`: Python, TypeScript and JavaScript in a WebAssembly sandbox with no host filesystem or network, and read-only input files (Python: `kallam-agentruntime[code]`; TypeScript: `@kallamtech/agentruntime/code`)                                                                                                   | no code execution                                             |
| `browser_module` | a browser of the agent's own: it opens pages, clicks, types and fills in forms by the refs in the page's outline, asks the owner before each new site and hands them the browser to sign in (`ChromeBrowser`: Python `kallam-agentruntime[browser]`, TypeScript `@kallamtech/agentruntime/chrome` with `playwright-core`) | no browser                                                    |
| `mcp_module`     | tools from the user's MCP servers: public https only by default, `allow_loopback` adds the exact loopback hosts (Python: `kallam-agentruntime[mcp]`)                                                                                                                                                     | no MCP tools                                                  |

## Limits you can tune or switch off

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

## Per run

`RunContext` carries what changes from one message to the next: `effort` (`"fast"` skips the plan
and lets your host choose lighter tools and models; `"thinking"` is the default), `model`,
`features` (your flags, read by `when`), and `tool_selection`.

The TypeScript package has the same pieces under the same names, in camelCase
(`ModularTools`, `ToolModule`, `ToolPolicy`, `EngineLimits`, `RunContext`).
