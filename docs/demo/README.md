# The README's demo

A real run, recorded: `agent.py` (and `agent.ts`) start a turn that charges a card; `record.py`
kills its process group with SIGKILL once the card is charged, then starts the same script with
`--recover`, which takes the run over from Postgres. `render.py` draws what the terminal showed as
a GIF. The model's replies are scripted from the conversation, so it needs no API key.

```sh
export DATABASE_URL=postgresql://localhost/demo
pip install "kallam-agentruntime[postgres]" pillow
python record.py "$(which python)"          # session.json
python render.py crash-python.gif 2 session.json "kallam-agentruntime: a run that survives kill -9"
```

For the TypeScript take, install `@kallamtech/agentruntime @langchain/core zod pg tsx` in a
`demo-ts` folder beside this one with `agent.ts` in it, then run `python record.py ts`.
