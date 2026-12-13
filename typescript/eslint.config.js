import js from "@eslint/js";
import tseslint from "typescript-eslint";

export default tseslint.config(
  { ignores: ["dist/", "build/", "node_modules/", "coverage/", "src/code/scripts.generated.ts"] },
  js.configs.recommended,
  { files: ["scripts/**/*.mjs"], languageOptions: { globals: { console: "readonly", fetch: "readonly" } } },
  {
    // The Floors extension and the script it (and Safari) runs in an agent's page: a browser's globals.
    files: ["floor/extension/**/*.js"],
    languageOptions: {
      globals: Object.fromEntries(
        [
          "chrome",
          "clearTimeout",
          "document",
          "Event",
          "getComputedStyle",
          "HTMLInputElement",
          "HTMLTextAreaElement",
          "history",
          "innerHeight",
          "KeyboardEvent",
          "location",
          "Node",
          "scrollBy",
          "scrollTo",
          "setInterval",
          "setTimeout",
          "URL",
          "WebSocket",
        ].map((name) => [name, "readonly"]),
      ),
    },
  },
  {
    // The phone page: runs in a browser (and its link module in Node's tests, which has the same globals).
    files: ["floor/phone/**/*.js"],
    languageOptions: {
      globals: Object.fromEntries(
        [
          "atob",
          "btoa",
          "clearInterval",
          "clearTimeout",
          "crypto",
          "document",
          "history",
          "indexedDB",
          "location",
          "navigator",
          "requestAnimationFrame",
          "setInterval",
          "setTimeout",
          "TextDecoder",
          "TextEncoder",
        ].map((name) => [name, "readonly"]),
      ),
    },
  },
  ...tseslint.configs.recommended,
  {
    files: ["**/*.ts"],
    rules: {
      "@typescript-eslint/no-unused-vars": ["error", { argsIgnorePattern: "^_", varsIgnorePattern: "^_" }],
      "@typescript-eslint/consistent-type-imports": ["error", { fixStyle: "inline-type-imports" }],
    },
  },
);
