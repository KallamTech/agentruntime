# Releasing

Both packages are released together with the same version: `@kallamtech/agentruntime` on PyPI and `@kallamtech/agentruntime` on
npm.

1. Open a pull request that sets the version in `python/pyproject.toml`, `python/uv.lock`,
   `typescript/package.json` and `typescript/package-lock.json`, and moves the changelog's
   "Unreleased" entries under the new version.
2. Merge it, then push the tag as an administrator: `git tag vX.Y.Z && git push origin vX.Y.Z`.
3. The `release` workflow checks that both versions match the tag, tests both packages, and waits
   for approval on the `pypi` and `npm` environments before publishing. Approve both.

Publishing uses trusted publishing (OIDC); no tokens are stored in the repository.

## Setting up the repository

- Protect `main`: pull requests, the required check `ci-ok`, no
  force pushes. Restrict `v*` tags to administrators.
- Environments `pypi` and `npm`: required reviewers and a deployment policy for `v*` tags.
- PyPI: a trusted publisher for this repository, workflow `release.yml`, environment `pypi` (a
  pending publisher until the first release creates the project).
- npm: a trusted publisher for this repository, workflow `release.yml`, environment `npm`, with
  "Allow npm publish". npm configures trusted publishing only for a package that exists, so the
  first version is published by hand (`npm publish --access public` from `typescript/`), and the
  trusted publisher is added after it.
- Private vulnerability reporting, secret scanning and push protection on.
