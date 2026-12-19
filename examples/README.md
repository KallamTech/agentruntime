# Examples

Three small programs, the same in Python and TypeScript. Each runs with no key and no database:
the model's replies are scripted, so you see exactly what the engine does with them.

| Example                  | What it shows                                                                                                         |
| ------------------------ | --------------------------------------------------------------------------------------------------------------------- |
| `quickstart`             | An agent with two tools answers a question. Set a key to run it on a real model.                                      |
| `pause_and_resume`       | A tool asks the user before a refund. The email sent in the same batch is not sent again when the answer comes back. |
| `continue_after_failure` | The model provider goes down mid-turn. The run continues from the step it was in, and the card is charged once.      |

## Python

```sh
cd python
uv run quickstart.py
uv run pause_and_resume.py
uv run continue_after_failure.py
```

Without uv: `pip install kallam-agentruntime langchain-openai`, then `python quickstart.py`.

## TypeScript

```sh
cd typescript
npm install
npx tsx quickstart.ts
npx tsx pause-and-resume.ts
npx tsx continue-after-failure.ts
```

## A real model

`quickstart` uses OpenAI's chat API when `OPENAI_API_KEY` is set (`AGENTRUNTIME_MODEL` picks the model,
`gpt-4.1-mini` by default). Any server with the same API works too, Ollama for one:

```sh
OPENAI_BASE_URL=http://localhost:11434/v1 OPENAI_API_KEY=ollama AGENTRUNTIME_MODEL=qwen3:8b uv run quickstart.py
```

Any LangChain chat model works in place of the scripted ones: pass it to `create_agent` (`createAgent`).

## Next

- Keep threads in Postgres (`PostgresThreadStore`, `pip install "kallam-agentruntime[postgres]"` or
  `npm install pg`): runs then survive restarts and move between processes.
- Group tools into modules, switch them per request, and set limits: see
  ["Turn it on, turn it off"](../docs/configuration.md).
- The package references: [Python](../docs/python.md), [TypeScript](../docs/typescript.md).
