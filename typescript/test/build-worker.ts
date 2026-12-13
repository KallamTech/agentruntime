// Builds dist/files/worker.js from the current sources before the tests run, so isolated reads
// never use a stale worker.

import { build } from "tsup";

export default async function setup(): Promise<void> {
  await build({
    config: false,
    entry: { "files/worker": "src/files/worker.ts" },
    format: ["esm"],
    outDir: "dist",
    clean: false,
    dts: false,
    splitting: false,
    sourcemap: false,
    silent: true,
    shims: true,
    target: "node22",
    external: ["@langchain/core", "zod", "pg", "js-tiktoken", "multicast-dns", "unpdf", "@napi-rs/canvas", "fflate"],
  });
}
