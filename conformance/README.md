# Conformance cases

Each file in [`cases/`](cases) is one case: the engine's behaviour as data. A case declares a
host (scripted tools, tool policy, limits, memory, enhancer, guard, digester, sub-agents), the
models' scripted replies, and the steps a client takes (user messages, resumes, task asks,
actions taken while a step streams). Its `expect` holds what the engine must do: every request it
sends each model, the thread's messages afterwards, and per step the events it streams and the
pause it ends on. [`SPEC.md`](../SPEC.md) §13 describes the format.

An implementation conforms when it reproduces every case's `expect` exactly. Some events carry
timings (`context_window`, `run_timing`, `model_call`) and are not compared, and the ids the
engine or client mints (`stepId`, `parentStepId`, `messageId`, `runId`) are left out of events
before comparing.

## Running them

```sh
# Python
cd python && uv run python -m agentruntime.conformance [names…]

# TypeScript
cd typescript && npm run conformance -- [names…]
```

Outside a checkout, point the Python runner at a copy of this folder with `--cases DIR` or
`AGENTRUNTIME_CONFORMANCE_CASES`.

## Adding or changing a case

1. Describe the behaviour in `SPEC.md` first.
2. Write the case's host and steps, then record its `expect` from the Python implementation:
   `uv run python -m agentruntime.conformance --record <name>`.
3. Read the recorded diff: it is the contract other implementations will be held to.
4. Make the TypeScript implementation pass it.

## The code sandbox

[`code/`](code) holds the vectors for the code sandbox (SPEC §24), which run real programs rather
than scripted ones:

- `sandbox.json`: programs with the `status` and result text every sandbox must give, among them
  attempts on the filesystem, the network, processes, the environment, the input files and each
  limit.
- `guests.json`: hand-written WebAssembly modules (as text and as bytes) with the outcome the
  built-in sandbox must give them, and modules it must refuse to run.

Both packages' tests run them once the interpreters are fetched (`python -m agentruntime.code fetch`);
`AGENTRUNTIME_CODE_REQUIRED=1` fails the tests instead of skipping them when the interpreters are missing.
