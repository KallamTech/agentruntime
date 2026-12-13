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

/** Postgres text can't hold U+0000: the string without it. */
export function pgText<T>(value: T): T {
  return (typeof value === "string" ? value.replaceAll("\0", "") : value) as T;
}

/** Runs startup DDL in one transaction, one process at a time. */
export async function setupTables(pool: PgPool, statements: readonly string[]): Promise<void> {
  await inTransaction(pool, async (client) => {
    await client.query("SELECT pg_advisory_xact_lock(hashtext('agent_engine.setup'))");
    for (const statement of statements) await client.query(statement);
  });
}
