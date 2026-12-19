"""PostgresResultStore against a real local Postgres (skipped without one)."""

import os
import uuid

import pytest

from agentruntime.results import PostgresResultStore, StoredResult
from agentruntime.threads import PostgresThreadStore

DSN = os.getenv("AGENTRUNTIME_TEST_DSN")
pytestmark = pytest.mark.skipif(not DSN, reason="set AGENTRUNTIME_TEST_DSN to a local Postgres")


async def test_save_get_digest_and_delete():
    from psycopg_pool import AsyncConnectionPool

    async with AsyncConnectionPool(DSN, kwargs={"autocommit": True}, open=False) as pool:
        results = PostgresResultStore(pool)
        await results.setup()
        thread = f"test-{uuid.uuid4()}"
        # Results are kept only for a thread that exists.
        await PostgresThreadStore(pool).save(thread, '{"values": {"messages": []}}', 1)
        try:
            await results.save(
                thread, StoredResult(ref="c1", tool="search", args={"q": "x"}, content="text")
            )
            await results.save(
                thread, StoredResult(ref="c1", tool="search", args={"q": "x"}, content="newer")
            )
            await results.set_digest(thread, "c1", "a digest")

            stored = await results.get(thread, "c1")
            assert (stored.tool, stored.args, stored.content, stored.digest) == (
                "search",
                {"q": "x"},
                "newer",
                "a digest",
            )
            assert await results.digests(thread, ["c1", "missing"]) == {"c1": "a digest"}
            assert await results.get(thread, "missing") is None
        finally:
            await results.delete_thread(thread)
            await PostgresThreadStore(pool).delete(thread)
        assert await results.get(thread, "c1") is None


async def test_content_parts_with_images_round_trip():
    from psycopg_pool import AsyncConnectionPool

    parts = [
        {"type": "text", "text": "[Document 2, Page 1]\nSite photo."},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}},
    ]
    async with AsyncConnectionPool(DSN, kwargs={"autocommit": True}, open=False) as pool:
        results = PostgresResultStore(pool)
        await results.setup()
        thread = f"test-{uuid.uuid4()}"
        # Results are kept only for a thread that exists.
        await PostgresThreadStore(pool).save(thread, '{"values": {"messages": []}}', 1)
        try:
            await results.save(
                thread,
                StoredResult(ref="p1", tool="read_page_images", args={}, content="x", parts=parts),
            )
            stored = await results.get(thread, "p1")
            assert stored.parts == parts and stored.images == 1
        finally:
            await results.delete_thread(thread)
            await PostgresThreadStore(pool).delete(thread)
