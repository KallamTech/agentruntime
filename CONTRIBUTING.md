# Contributing

Thanks for helping. Issues are welcome: bugs, questions and ideas. Pull requests are welcome for
fixes and documentation; for anything larger, open an issue first so we can agree on it before
you write the code.

## Before you start

- For a bug, open an issue with a minimal reproduction: the host setup, the scripted model
  replies (`ScriptedChatModel`) and what the engine did against what you expected.
- For a change in behaviour, open an issue first. Behaviour is defined by [`SPEC.md`](SPEC.md)
  and the [conformance cases](conformance), and both implementations must follow it.

## How changes are made

1. **Behaviour changes start in the spec.** Update `SPEC.md` (and its version line), then add or
   update a conformance case that shows the new behaviour.
2. **Both implementations follow.** A pull request that changes behaviour updates the Python and
   the TypeScript packages so that both pass every case. Recording a case from the Python
   implementation (`python -m agentruntime.conformance --record <name>`) rewrites its `expect`;
   review the diff before committing it.
3. **Keep the thread format stable.** Python and TypeScript share threads. A change to the
   thread document or the run record needs a new format version, a migration path, and an
   interop test.

Fixes that only bring one implementation in line with the spec need only that implementation.

## Checks

Python (`python/`):

```sh
uv sync
uv run ruff check . && uv run ruff format --check .
uv run coverage run -m pytest && uv run coverage report   # fails under 90%
uv run python -m agentruntime.conformance
```

TypeScript (`typescript/`):

```sh
npm ci
npm run typecheck && npm run lint && npm test && npm run build
npm run conformance
```

Set `AGENTRUNTIME_TEST_DSN` to a local Postgres to run
the Postgres store tests and the cross-language interop test, and to run the `knowledge`,
`drafting` and `vision` conformance cases on the Postgres stores as well. They create and drop
their own schemas.

## Style

- Plain names, small functions, no speculative abstractions.
- Comments only where the reason is not obvious from the code.
- Python: ruff (lint and format), line length 100. TypeScript: eslint and prettier.
- Every behaviour change comes with a test; every bug fix with a test that failed before it.

## Pull requests

- One topic per pull request, with a short description of what changed and why.
- Sign off every commit (`git commit -s`). The `Signed-off-by` line certifies the
  [Developer Certificate of Origin](https://developercertificate.org): that you wrote the change,
  or otherwise have the right to submit it under the project's license. CI checks it.
- Add a line to [`CHANGELOG.md`](CHANGELOG.md) under "Unreleased".
- CI must pass. A maintainer reviews and squash-merges.

## Releases

Both packages are released together with the same version. A maintainer bumps the version in
`python/pyproject.toml` and `typescript/package.json`, moves the changelog entries under the new
version, and pushes a `vX.Y.Z` tag; the release workflow publishes to PyPI and npm after an
environment approval.

## License

Contributions are licensed under the [Apache License 2.0](LICENSE), as the project is.

## Conduct

This project follows the [Code of Conduct](CODE_OF_CONDUCT.md).
