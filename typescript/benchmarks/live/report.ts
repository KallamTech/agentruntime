/**
 * Summarise live benchmark rows: medians per scenario and variant, and where each turn's time went.
 *
 *   node --import tsx benchmarks/live/report.ts results/baseline.jsonl [results/after.jsonl]
 */
import { readFileSync } from "node:fs";

import type { TurnRow } from "./run.js";

const files = process.argv.slice(2);

function load(file: string): TurnRow[] {
  return readFileSync(file, "utf8")
    .split("\n")
    .filter(Boolean)
    .map((l) => JSON.parse(l) as TurnRow);
}

const median = (xs: number[]) => {
  const s = xs.filter((x) => Number.isFinite(x)).sort((a, b) => a - b);
  if (!s.length) return NaN;
  const m = Math.floor(s.length / 2);
  return s.length % 2 ? s[m]! : (s[m - 1]! + s[m]!) / 2;
};
const sec = (ms: number) => (Number.isFinite(ms) ? (ms / 1000).toFixed(2) : "–");

export interface Summary {
  key: string;
  scenario: string;
  variant: string;
  n: number;
  visible: number;
  answer: number;
  done: number;
  settled: number;
  mainCalls: number;
  auxCalls: number;
  prompt: number;
  uncached: number;
  prefill: number;
  decode: number;
  decodeTokens: number;
  queue: number;
  auxBefore: number;
  auxAfter: number;
  tool: number;
  engine: number;
  empty: number;
  errors: number;
}

export function summarise(rows: TurnRow[]): Summary[] {
  const groups = new Map<string, TurnRow[]>();
  for (const r of rows) {
    const key = `${r.variant}|${r.scenario}|${r.scenario === "conversation" || r.scenario === "compaction" || r.scenario === "long-history" || r.scenario === "multiagent" || r.scenario === "pause" ? "" : ""}`;
    groups.set(key, [...(groups.get(key) ?? []), r]);
  }
  return [...groups.entries()].map(([key, rs]) => {
    const m = (f: (r: TurnRow) => number | null) => median(rs.map((r) => f(r) ?? NaN));
    return {
      key,
      scenario: rs[0]!.scenario,
      variant: rs[0]!.variant,
      n: rs.length,
      visible: m((r) => r.firstVisibleMs),
      answer: m((r) => r.firstAnswerTokenMs),
      done: m((r) => r.doneMs),
      settled: m((r) => r.settledMs),
      mainCalls: m((r) => r.mainCalls),
      auxCalls: m((r) => r.auxCalls),
      prompt: m((r) => r.maxPromptTokens),
      uncached: m((r) => r.uncachedTokens),
      prefill: m((r) => r.prefillMs),
      decode: m((r) => r.decodeMs),
      decodeTokens: m((r) => r.decodeTokens),
      queue: m((r) => r.queueMs),
      auxBefore: m((r) => r.auxBeforeDoneMs),
      auxAfter: m((r) => r.auxAfterDoneMs),
      tool: m((r) => r.toolMs),
      engine: m((r) => r.engineMs),
      empty: rs.filter((r) => !r.paused && !r.answerChars).length,
      errors: rs.filter((r) => r.error).length,
    };
  });
}

function table(rows: TurnRow[]): void {
  console.log(
    "variant      scenario       n  visible  answer    done settled  calls  prompt uncached prefill  decode (tok)  queue auxIn auxAfter tool engine empty",
  );
  for (const s of summarise(rows)) {
    console.log(
      `${s.variant.padEnd(12)} ${s.scenario.padEnd(13)} ${String(s.n).padStart(2)} ${sec(s.visible).padStart(8)} ${sec(s.answer).padStart(7)} ${sec(s.done).padStart(7)} ${sec(s.settled).padStart(7)} ` +
        `${String(s.mainCalls)}+${String(s.auxCalls)}`.padStart(6) +
        ` ${String(Math.round(s.prompt)).padStart(7)} ${String(Math.round(s.uncached)).padStart(8)} ${sec(s.prefill).padStart(7)} ${sec(s.decode).padStart(7)} ${String(Math.round(s.decodeTokens)).padStart(5)} ` +
        `${sec(s.queue).padStart(6)} ${sec(s.auxBefore).padStart(5)} ${sec(s.auxAfter).padStart(8)} ${sec(s.tool).padStart(4)} ${String(Math.round(s.engine)).padStart(6)}ms ${s.empty}${s.errors ? ` ERR${s.errors}` : ""}`,
    );
  }
}

function perTurn(rows: TurnRow[], scenario: string): void {
  const rs = rows.filter((r) => r.scenario === scenario);
  if (!rs.length) return;
  console.log(`\n${scenario}: per turn`);
  for (const r of rs) {
    console.log(
      `  ${r.variant.padEnd(10)} t${String(r.turn).padStart(2)} visible ${sec(r.firstVisibleMs ?? NaN).padStart(6)} answer ${sec(r.firstAnswerTokenMs ?? NaN).padStart(6)} done ${sec(r.doneMs).padStart(6)} settled ${sec(r.settledMs).padStart(6)} ` +
        `calls ${r.mainCalls}+${r.auxCalls} prompt ${String(r.maxPromptTokens).padStart(6)} uncached ${String(r.uncachedTokens).padStart(6)} prefill ${sec(r.prefillMs)} decode ${sec(r.decodeMs)} queue ${sec(r.queueMs)} auxIn ${sec(r.auxBeforeDoneMs)} | ${r.label}`,
    );
  }
}

for (const file of files) {
  const rows = load(file);
  console.log(`\n=== ${file} (${rows.length} turns)`);
  table(rows);
  for (const s of ["conversation", "compaction", "long-history", "multiagent", "pause", "background", "helper"])
    perTurn(rows, s);
}
