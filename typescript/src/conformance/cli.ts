// `npm run conformance [-- --cases DIR] [names…]`: check every case; exits non-zero on a failure.
// The cases directory defaults to `../conformance/cases` (from the package directory), or
// `AGENTRUNTIME_CASES` when set.

import { resolve } from "node:path";

import { diffJson, loadCases, runCase, sameJson } from "./index.js";

async function main(argv: string[]): Promise<number> {
  let args = [...argv];
  let dir = process.env.AGENTRUNTIME_CASES ?? resolve(process.cwd(), "../conformance/cases");
  const at = args.indexOf("--cases");
  if (at >= 0) {
    dir = resolve(args[at + 1] ?? dir);
    args = [...args.slice(0, at), ...args.slice(at + 2)];
  }
  const names = new Set(args.filter((a) => !a.startsWith("--")));
  let failed = 0;
  let passed = 0;
  for (const [name, c] of loadCases(dir)) {
    if (names.size && !names.has(name)) continue;
    let observed: unknown;
    try {
      observed = await runCase(c);
    } catch (error) {
      failed++;
      console.log(`FAIL ${name}: ${error instanceof Error ? (error.stack ?? error.message) : String(error)}`);
      continue;
    }
    if (sameJson(observed, c.expect)) {
      passed++;
      console.log(`ok   ${name}`);
    } else {
      failed++;
      console.log(`FAIL ${name}\n${diffJson(c.expect, observed)}`);
    }
  }
  console.log(`\n${passed} passed, ${failed} failed`);
  return failed ? 1 : 0;
}

main(process.argv.slice(2)).then(
  (code) => process.exit(code),
  (error: unknown) => {
    console.error(error);
    process.exit(2);
  },
);
