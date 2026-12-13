import { defineConfig } from "vitest/config";

export default defineConfig({
  test: {
    include: ["test/**/*.test.ts"],
    globalSetup: ["test/build-worker.ts"],
    testTimeout: 30_000,
    coverage: {
      provider: "v8",
      include: ["src/files/**"],
      exclude: ["src/files/worker.ts"],
      reporter: ["text"],
      thresholds: { lines: 98, statements: 97, functions: 97, branches: 92 },
    },
  },
});
