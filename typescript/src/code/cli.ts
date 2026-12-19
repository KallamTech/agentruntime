#!/usr/bin/env node
// `agentruntime-code fetch|check [--dir DIR]`: get the sandbox's interpreters, or try them.

import { realpathSync } from "node:fs";
import { pathToFileURL } from "node:url";

import { ArtifactError, defaultDir, fetchArtifacts } from "./artifacts.js";
import { CodeLimits, formatResult, LANGUAGES } from "./core.js";
import { WasmSandbox } from "./wasm.js";

export const HELLO: Record<string, string> = {
  python: "print(6 * 7)",
  javascript: "console.log(6 * 7)",
  typescript: "const answer: number = 6 * 7;\nconsole.log(answer)",
};

export async function check(directory: string, print: (line: string) => void): Promise<boolean> {
  const sandbox = new WasmSandbox(directory);
  const limits = new CodeLimits();
  let passed = true;
  for (const language of LANGUAGES) {
    const text = formatResult(await sandbox.run(language, HELLO[language] as string, limits), limits);
    print(`${language}: ${text === "42" ? "ok" : text}`);
    passed = passed && text === "42";
  }
  return passed;
}

export interface CliOutput {
  out: (line: string) => void;
  err: (line: string) => void;
  fetch?: typeof fetchArtifacts;
}

export async function main(argv: readonly string[], output: CliOutput): Promise<number> {
  const args = [...argv];
  let directory = defaultDir();
  const at = args.indexOf("--dir");
  if (at >= 0) {
    directory = args[at + 1] ?? directory;
    args.splice(at, 2);
  }
  const command = args[0];
  if (args.length !== 1 || (command !== "fetch" && command !== "check")) {
    output.err("usage: agentruntime-code fetch|check [--dir DIR]");
    return 2;
  }
  try {
    if (command === "fetch") {
      for (const path of await (output.fetch ?? fetchArtifacts)(directory)) output.out(path);
      return 0;
    }
    return (await check(directory, output.out)) ? 0 : 1;
  } catch (error) {
    if (!(error instanceof ArtifactError)) throw error;
    output.err(error.message);
    return 1;
  }
}

/* v8 ignore start */
if (process.argv[1] && import.meta.url === pathToFileURL(realpathSync(process.argv[1])).href) {
  main(process.argv.slice(2), { out: (line) => console.log(line), err: (line) => console.error(line) }).then(
    (code) => process.exit(code),
    (error) => {
      console.error(error);
      process.exit(1);
    },
  );
}
/* v8 ignore stop */
