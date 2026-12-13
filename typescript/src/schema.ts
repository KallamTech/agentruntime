import { inTransaction, type PgPool } from "./pg.js";

/** `[version, statements, the lowest schema version an engine needs to run on it]`. */
export const STEPS: [number, string[], number][] = [
  [
    1,
    [
      `
            CREATE TABLE IF NOT EXISTS agent_threads (
                thread_id text PRIMARY KEY,
                version bigint NOT NULL,
                document jsonb NOT NULL,
                updated_at timestamptz NOT NULL DEFAULT now()
            )
            `,
      `
            ALTER TABLE agent_threads
                ADD COLUMN IF NOT EXISTS run jsonb,
                ADD COLUMN IF NOT EXISTS inbox jsonb NOT NULL DEFAULT '[]'::jsonb
            `,
      `
            CREATE INDEX IF NOT EXISTS agent_threads_running
            ON agent_threads ((run->>'owner')) WHERE run->>'state' = 'running'
            `,
      `
            CREATE TABLE IF NOT EXISTS agent_runtimes (
                owner text PRIMARY KEY,
                expires_at timestamptz NOT NULL
            )
            `,
      `
            CREATE TABLE IF NOT EXISTS agent_tool_results (
                thread_id text NOT NULL,
                ref text NOT NULL,
                tool text NOT NULL,
                args jsonb NOT NULL,
                content text NOT NULL,
                digest text,
                parts jsonb,
                created_at timestamptz NOT NULL DEFAULT now(),
                PRIMARY KEY (thread_id, ref)
            )
            `,
      "ALTER TABLE agent_tool_results ADD COLUMN IF NOT EXISTS parts jsonb",
    ],
    1,
  ],
];

export const SCHEMA_VERSION = STEPS[STEPS.length - 1]![0];

/** The database was set up by a newer engine than this one. */
export class SchemaTooNew extends Error {
  constructor(message: string) {
    super(message);
    this.name = "SchemaTooNew";
  }
}

/**
 * Create or upgrade the engine's tables (shared with the Python package), one process at a time;
 * returns the schema version.
 */
export async function setupSchema(pool: PgPool): Promise<number> {
  return inTransaction(pool, async (client) => {
    await client.query("SELECT pg_advisory_xact_lock(hashtext('agent_engine.setup'))");
    await client.query(`
            CREATE TABLE IF NOT EXISTS agent_engine_schema (
                version int PRIMARY KEY,
                needs int NOT NULL DEFAULT 1,
                applied_at timestamptz NOT NULL DEFAULT now()
            )
            `);
    const { rows } = await client.query(
      "SELECT coalesce(max(version), 0) AS current, coalesce(max(needs), 0) AS needs FROM agent_engine_schema",
    );
    const current = Number(rows[0]!.current);
    const needs = Number(rows[0]!.needs);
    if (needs > SCHEMA_VERSION) {
      throw new SchemaTooNew(`the database needs an engine at schema ${needs}; this one is at ${SCHEMA_VERSION}`);
    }
    await client.query("SET LOCAL lock_timeout = '5s'");
    for (const [version, statements, stepNeeds] of STEPS) {
      if (version <= current) continue;
      for (const statement of statements) await client.query(statement);
      await client.query("INSERT INTO agent_engine_schema (version, needs) VALUES ($1, $2)", [version, stepNeeds]);
    }
    return Math.max(current, SCHEMA_VERSION);
  });
}
