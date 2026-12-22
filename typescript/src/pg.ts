/** What the Postgres stores need from node-postgres: a `pg.Pool` satisfies it. */
export interface PgClient {
  query(text: string, values?: unknown[]): Promise<{ rows: Record<string, unknown>[] }>;
  release(error?: Error | boolean): void;
}

export interface PgPool {
  query(text: string, values?: unknown[]): Promise<{ rows: Record<string, unknown>[] }>;
  connect(): Promise<PgClient>;
}

/** `%(name)s` placeholders (the Python reference's SQL) as `$n`, the same name reusing its number. */
export function named(text: string, params: Record<string, unknown>): [string, unknown[]] {
  const order: string[] = [];
  const sql = text.replace(/%\((\w+)\)s/g, (_, name: string) => {
    let at = order.indexOf(name);
    if (at < 0) {
      if (!(name in params)) throw new Error(`no value for SQL parameter ${name}`);
      order.push(name);
      at = order.length - 1;
    }
    return `$${at + 1}`;
  });
  return [sql, order.map((name) => params[name] ?? null)];
}

export async function query(
  pool: PgPool | PgClient,
  text: string,
  params: Record<string, unknown> = {},
): Promise<Record<string, unknown>[]> {
  const [sql, values] = named(text, params);
  return (await pool.query(sql, values)).rows;
}

export async function inTransaction<T>(pool: PgPool, work: (client: PgClient) => Promise<T>): Promise<T> {
  const client = await pool.connect();
  try {
    await client.query("BEGIN");
    const result = await work(client);
    await client.query("COMMIT");
    return result;
  } catch (error) {
    await client.query("ROLLBACK").catch(() => undefined);
    throw error;
  } finally {
    client.release();
  }
}

/** The string as Postgres text holds it: without U+0000, a lone surrogate as U+FFFD. */
export function pgText<T>(value: T): T {
  return (typeof value === "string" ? value.replace(LONE_SURROGATE, "\ufffd").replaceAll("\0", "") : value) as T;
}

const LONE_SURROGATE = /\p{Surrogate}/gu;
const JSON_ESCAPE = /\\(?:\\|u0000|ud[89ab][0-9a-f]{2}\\ud[c-f][0-9a-f]{2}|(ud[89a-f][0-9a-f]{2}))/g;

/** JSON text as `jsonb` takes it: its strings as {@link pgText} leaves them. */
export function pgJson(encoded: string): string {
  if (!encoded.includes("\\u0000") && !encoded.includes("\\ud")) return encoded;
  return encoded.replace(JSON_ESCAPE, (found: string, lone?: string) =>
    lone ? "\\ufffd" : found === "\\u0000" ? "" : found,
  );
}

/** Runs startup DDL in one transaction, one process at a time. */
export async function setupTables(pool: PgPool, statements: readonly string[]): Promise<void> {
  await inTransaction(pool, async (client) => {
    await client.query("SELECT pg_advisory_xact_lock(hashtext('agent_engine.setup'))");
    for (const statement of statements) await client.query(statement);
  });
}
