"""The engine's Postgres tables, brought up to date by ordered, numbered steps.

``agent_engine_schema`` records the steps applied. ``setup_schema`` applies the
missing ones in order, one process at a time. A release that changes a table
adds a step; steps are never edited once released. Each step runs in one
transaction with the others, so it cannot use statements that refuse one
(``CREATE INDEX CONCURRENTLY``, ``ALTER TYPE ... ADD VALUE``).

A step older engines cannot run against (a dropped or renamed column) sets
``needs`` to its own version: an older engine then refuses the database
(:class:`SchemaTooNew`). Additive steps keep the default, so rolling back to
an older engine still works.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from contextlib import asynccontextmanager

# (version, statements, the lowest schema version an engine needs to run on it)
STEPS: list[tuple[int, tuple[str, ...], int]] = [
    (
        1,
        (
            """
            CREATE TABLE IF NOT EXISTS agent_threads (
                thread_id text PRIMARY KEY,
                version bigint NOT NULL,
                document jsonb NOT NULL,
                updated_at timestamptz NOT NULL DEFAULT now()
            )
            """,
            """
            ALTER TABLE agent_threads
                ADD COLUMN IF NOT EXISTS run jsonb,
                ADD COLUMN IF NOT EXISTS inbox jsonb NOT NULL DEFAULT '[]'::jsonb
            """,
            """
            CREATE INDEX IF NOT EXISTS agent_threads_running
            ON agent_threads ((run->>'owner')) WHERE run->>'state' = 'running'
            """,
            """
            CREATE TABLE IF NOT EXISTS agent_runtimes (
                owner text PRIMARY KEY,
                expires_at timestamptz NOT NULL
            )
            """,
            """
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
            """,
            "ALTER TABLE agent_tool_results ADD COLUMN IF NOT EXISTS parts jsonb",
        ),
        1,
    ),
]

SCHEMA_VERSION = STEPS[-1][0]


class SchemaTooNew(RuntimeError):
    """The database was set up by a newer engine than this one."""


@asynccontextmanager
async def setup_connection(pool):
    """A connection for startup DDL, one process at a time.

    ``CREATE ... IF NOT EXISTS`` run by several processes at once on a fresh
    database collide (pods starting together); a transaction-scoped advisory
    lock serialises them, and holds through a transaction pooler too.
    """
    async with pool.connection() as conn:
        async with conn.transaction():
            await conn.execute("SELECT pg_advisory_xact_lock(hashtext('agent_engine.setup'))")
            yield conn


async def setup_schema(pool) -> int:
    """Apply the steps this database lacks; returns the schema version."""
    async with setup_connection(pool) as conn:
        await conn.execute(
            """
            CREATE TABLE IF NOT EXISTS agent_engine_schema (
                version int PRIMARY KEY,
                needs int NOT NULL DEFAULT 1,
                applied_at timestamptz NOT NULL DEFAULT now()
            )
            """
        )
        cur = await conn.execute(
            "SELECT coalesce(max(version), 0), coalesce(max(needs), 0) FROM agent_engine_schema"
        )
        current, needs = await cur.fetchone()
        if needs > SCHEMA_VERSION:
            raise SchemaTooNew(
                f"the database needs an engine at schema {needs}; this one is at {SCHEMA_VERSION}"
            )
        # Give up rather than queue every chat behind a long table lock.
        await conn.execute("SET LOCAL lock_timeout = '5s'")
        for version, statements, step_needs in STEPS:
            if version <= current:
                continue
            for statement in statements:
                await conn.execute(statement)
            await conn.execute(
                "INSERT INTO agent_engine_schema (version, needs) VALUES (%s, %s)",
                (version, step_needs),
            )
        return max(current, SCHEMA_VERSION)


_LONE_SURROGATE = re.compile("[\ud800-\udfff]")
_JSON_ESCAPE = re.compile(
    r"\\(?:\\|u0000|ud[89ab][0-9a-f]{2}\\ud[c-f][0-9a-f]{2}|(ud[89a-f][0-9a-f]{2}))"
)


def pg_text(value):
    """The string as Postgres text holds it: without U+0000, a lone surrogate as U+FFFD."""
    if not isinstance(value, str):
        return value
    if _LONE_SURROGATE.search(value):
        value = value.encode("utf-16", "surrogatepass").decode("utf-16", "replace")
    return value.replace("\x00", "")


def pg_json(encoded: str) -> str:
    """JSON text as ``jsonb`` takes it: its strings as :func:`pg_text` leaves them."""
    if "\\u0000" not in encoded and "\\ud" not in encoded:
        return encoded
    return _JSON_ESCAPE.sub(
        lambda found: "\\ufffd" if found[1] else "" if found[0] == "\\u0000" else found[0],
        encoded,
    )


async def fetch(conn, sql: str, params=()) -> list[dict]:
    """The rows of a query, as dicts, whatever row factory the pool's connections have."""
    cur = await conn.execute(sql, params)
    if cur.description is None:
        return []
    names = [column.name for column in cur.description]
    return [
        dict(row) if isinstance(row, Mapping) else dict(zip(names, row, strict=True))
        for row in await cur.fetchall()
    ]


async def run(conn, sql: str, params=()) -> int:
    """Runs a statement; how many rows it changed."""
    cur = await conn.execute(sql, params)
    return cur.rowcount
