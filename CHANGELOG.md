# Changelog

All notable changes to both packages. They are released together with the same version.

## [Unreleased]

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
