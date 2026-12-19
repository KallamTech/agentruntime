"""The engine's tables are created and upgraded by numbered steps."""

import os
import uuid
from contextlib import asynccontextmanager

import pytest

from agentruntime.schema import SCHEMA_VERSION, SchemaTooNew, setup_schema

pytestmark = pytest.mark.skipif(
    not os.getenv("AGENTRUNTIME_TEST_DSN"), reason="set AGENTRUNTIME_TEST_DSN to a local Postgres"
)


@asynccontextmanager
async def _fresh_schema():
    """A pool whose search path is an empty schema, dropped afterwards."""
    from psycopg_pool import AsyncConnectionPool

    dsn = os.environ["AGENTRUNTIME_TEST_DSN"]
    schema = f"schema_{uuid.uuid4().hex[:10]}"
    scoped = f"{dsn}{'&' if '?' in dsn else '?'}options=-csearch_path%3D{schema}"
    async with AsyncConnectionPool(dsn, kwargs={"autocommit": True}, open=False) as admin:
        async with admin.connection() as conn:
            await conn.execute(f"CREATE SCHEMA {schema}")
        try:
            async with AsyncConnectionPool(scoped, kwargs={"autocommit": True}, open=False) as pool:
                yield pool
        finally:
            async with admin.connection() as conn:
                await conn.execute(f"DROP SCHEMA {schema} CASCADE")


async def _columns(pool, table: str) -> set[str]:
    async with pool.connection() as conn:
        cur = await conn.execute(
            """
            SELECT column_name FROM information_schema.columns
            WHERE table_name = %s AND table_schema = current_schema()
            """,
            (table,),
        )
        return {row[0] for row in await cur.fetchall()}


async def _versions(pool) -> list[int]:
    async with pool.connection() as conn:
        cur = await conn.execute("SELECT version FROM agent_engine_schema ORDER BY version")
        return [row[0] for row in await cur.fetchall()]


async def test_a_fresh_database_gets_every_table_once():
    async with _fresh_schema() as pool:
        assert await setup_schema(pool) == SCHEMA_VERSION
        assert await setup_schema(pool) == SCHEMA_VERSION

        assert await _versions(pool) == list(range(1, SCHEMA_VERSION + 1))
        assert {"thread_id", "version", "document", "run", "inbox"} <= await _columns(
            pool, "agent_threads"
        )
        assert await _columns(pool, "agent_runtimes") == {"owner", "expires_at"}
        assert "parts" in await _columns(pool, "agent_tool_results")


async def test_tables_from_before_the_schema_steps_are_brought_up_to_date():
    async with _fresh_schema() as pool:
        async with pool.connection() as conn:
            await conn.execute(
                """
                CREATE TABLE agent_threads (
                    thread_id text PRIMARY KEY, version bigint NOT NULL,
                    document jsonb NOT NULL, updated_at timestamptz NOT NULL DEFAULT now()
                );
                INSERT INTO agent_threads (thread_id, version, document) VALUES ('t', 3, '{}');
                CREATE TABLE agent_tool_results (
                    thread_id text NOT NULL, ref text NOT NULL, tool text NOT NULL,
                    args jsonb NOT NULL, content text NOT NULL, digest text,
                    created_at timestamptz NOT NULL DEFAULT now(), PRIMARY KEY (thread_id, ref)
                );
                """
            )

        await setup_schema(pool)

        assert {"run", "inbox"} <= await _columns(pool, "agent_threads")
        assert "parts" in await _columns(pool, "agent_tool_results")
        async with pool.connection() as conn:
            cur = await conn.execute("SELECT version, inbox FROM agent_threads")
            assert await cur.fetchall() == [(3, [])]


async def test_an_older_engine_runs_on_a_database_a_newer_one_extended():
    async with _fresh_schema() as pool:
        await setup_schema(pool)
        async with pool.connection() as conn:
            await conn.execute(
                "INSERT INTO agent_engine_schema (version) VALUES (%s)", (SCHEMA_VERSION + 1,)
            )

        assert await setup_schema(pool) == SCHEMA_VERSION + 1


async def test_an_older_engine_refuses_a_database_it_cannot_run_on():
    async with _fresh_schema() as pool:
        await setup_schema(pool)
        newer = SCHEMA_VERSION + 1
        async with pool.connection() as conn:
            await conn.execute(
                "INSERT INTO agent_engine_schema (version, needs) VALUES (%s, %s)", (newer, newer)
            )

        with pytest.raises(SchemaTooNew):
            await setup_schema(pool)
