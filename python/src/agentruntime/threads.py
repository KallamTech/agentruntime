"""Where a thread's state lives between steps and turns.

One row per thread: the latest values and the pending pause, if any, as JSON.
Every save carries a version, and a store never lets an older version overwrite
a newer one.

Next to the state, the row says who runs the thread (``RunInfo``) and holds its
inbox: user messages sent while a run works, which the run reads between steps.
Any process can add to the inbox; only one run at a time can hold the thread.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import time
from dataclasses import asdict, dataclass, replace
from typing import Protocol

from agentruntime.messages import FORMAT, from_json, to_json
from agentruntime.schema import pg_json, pg_text, setup_schema

log = logging.getLogger(__name__)

# Messages that may wait in a running run's inbox; one more raises InboxFull.
INBOX_LIMIT = 20
INBOX_ENTRY_LIMIT = 64 * 1024


class InboxFull(Exception):
    """The running run's inbox already holds ``INBOX_LIMIT`` messages."""


class InboxEntryTooLarge(Exception):
    """An inbox entry's JSON is over ``INBOX_ENTRY_LIMIT`` bytes."""


class UnknownFormat(ValueError):
    """A thread document or run record in a shape this engine doesn't read."""


_RUN_KEYS = (("id", str), ("owner", str), ("state", str), ("started_at", (int, float)))


def _encoded_entry(entry: dict) -> str:
    encoded = json.dumps(entry, ensure_ascii=False, separators=(",", ":"))
    size = len(encoded.encode("utf-8", "surrogatepass"))
    if size > INBOX_ENTRY_LIMIT:
        raise InboxEntryTooLarge(f"inbox entry of {size} bytes; the limit is {INBOX_ENTRY_LIMIT}")
    return encoded


def _entry_key(entry: dict) -> str:
    encoded = json.dumps(entry, sort_keys=True).encode()
    return hashlib.sha256(encoded).hexdigest()


RUNNING = "running"
PAUSED = "paused"
FAILED = "failed"
STOPPED = "stopped"
DONE = "done"


@dataclass
class RunInfo:
    """The run that holds a thread, or how the last one ended.

    ``owner`` is the runtime running it (see its lease); ``step`` and ``error``
    say where and why a run failed, so it can be continued from there. ``stop``
    asks the run to stop, from any process; ``takeovers`` counts how often the
    run was adopted after its runtime died. ``handed_off``: its runtime shut down
    and left it running for another to adopt, which does not count as a takeover.
    ``began``: the engine started it (a run claimed ahead of time has not yet).
    """

    id: str
    owner: str
    state: str
    started_at: float
    ended_at: float | None = None
    step: str | None = None
    error: str | None = None
    stop: bool = False
    takeovers: int = 0
    handed_off: bool = False
    began: bool = False

    def to_json(self) -> str:
        return json.dumps(asdict(self))

    @classmethod
    def of(cls, data) -> RunInfo | None:
        if not data:
            return None
        if isinstance(data, str):
            data = json.loads(data)
        if not isinstance(data, dict) or not all(
            isinstance(data.get(key), kind) for key, kind in _RUN_KEYS
        ):
            raise UnknownFormat(
                f"run record without id, owner, state and started_at: {data!r:.200}"
            )
        fields = cls.__dataclass_fields__
        return cls(**{k: data[k] for k in fields if k in data})


@dataclass
class RunSignals:
    """What a save learned about the thread on the way: whether the saving run
    still holds it, has messages waiting in its inbox, or was asked to stop.

    Lets a run notice these without a query of its own at every step.
    """

    inbox: bool = False
    stop: bool = False


class ThreadStore(Protocol):
    """Where threads are kept. A store may also have ``peek_inbox(thread_id, run_id, owner)``,
    the waiting entries as ``(key, entry)`` in order, and ``drop_from_inbox(thread_id, keys,
    run_id, owner)``, which removes the first entry of each key and says whether any wait still;
    a run then takes its messages out only once they are saved. Without them it uses ``take``."""

    async def load(self, thread_id: str) -> tuple[dict, int] | None:
        """``(document, version)`` of the thread, or None if it has none yet."""
        ...

    async def save(
        self,
        thread_id: str,
        document: str,
        version: int,
        run_id: str | None = None,
        owner: str | None = None,
    ) -> RunSignals | None:
        """Store ``document`` (JSON text) unless the thread already has a newer version,
        or (with ``run_id`` and ``owner``) another run or runtime holds it; None when
        the write was refused."""
        ...

    async def save_progress(
        self,
        thread_id: str,
        progress: str,
        next_step: str,
        version: int,
        run_id: str | None = None,
        owner: str | None = None,
    ) -> RunSignals | None:
        """Replace only the document's ``progress`` (JSON text) and ``next``, same rules."""
        ...

    async def delete(self, thread_id: str) -> None: ...

    async def run_of(self, thread_id: str) -> RunInfo | None:
        """The run holding the thread, or the last one that did."""
        ...

    async def claim(
        self, thread_id: str, run: RunInfo, *, replacing: RunInfo | None = None
    ) -> bool:
        """Make ``run`` the thread's run, unless another one is running.

        A running run is replaced only by itself (same id and owner) or when it
        is ``replacing`` (same id and owner): a running run the caller found
        gone. Of two callers replacing the same run, one wins. Claiming again
        with the same id keeps a stop already asked for, and the takeover count.
        """
        ...

    async def end(self, thread_id: str, run: RunInfo) -> bool:
        """Record how ``run`` ended. False when it (that id on that owner) no longer
        holds the thread, or when it would end ``done`` with messages in the inbox.
        A stop already asked for and the takeover count are kept."""
        ...

    async def enqueue(
        self, thread_id: str, entry: dict, run_id: str | None = None
    ) -> RunInfo | None:
        """Add a user message to the inbox of the running run (``run_id``, if given);
        None when it does not run. Raises :class:`InboxFull` at ``INBOX_LIMIT`` messages and
        :class:`InboxEntryTooLarge` for an entry over ``INBOX_ENTRY_LIMIT`` bytes of JSON."""
        ...

    async def take(
        self, thread_id: str, run_id: str | None = None, owner: str | None = None
    ) -> list[dict]:
        """Remove and return everything in the inbox (only while ``run_id`` on ``owner``
        holds the thread)."""
        ...

    async def request_stop(self, thread_id: str, run_id: str) -> bool:
        """Ask the running run ``run_id`` to stop; False when it is not running."""
        ...

    async def watch(self, thread_id: str) -> tuple[RunInfo | None, int]:
        """The thread's run record and how many messages wait in its inbox."""
        ...

    async def renew_run(self, thread_id: str, run: RunInfo) -> bool:
        """Set the running ``run``'s ``started_at`` (its age counts from then); False
        when it (that id on that owner) no longer runs the thread."""
        ...

    async def renew_lease(self, owner: str, seconds: float) -> None:
        """``owner`` (a runtime) is alive for ``seconds`` more, by the store's clock."""
        ...

    async def end_lease(self, owner: str) -> None: ...

    async def lease_alive(self, owner: str) -> bool:
        """``owner`` renewed its lease and it has not expired."""
        ...

    async def orphans(self, limit: int = 100) -> list[tuple[str, RunInfo]]:
        """``(thread_id, run)`` of running runs whose runtime's lease is gone."""
        ...


def encode(values: dict, cache: dict | None = None) -> dict:
    """State values as JSON-ready data (checked when the document is dumped).

    ``cache`` maps ``id(message)`` to ``(message, encoded)`` so a run encodes
    each message once, however many steps save it again.
    """
    out = dict(values)
    messages = list(values.get("messages") or [])
    if cache is None:
        out["messages"] = [to_json(m) for m in messages]
        return out
    encoded = []
    for message in messages:
        hit = cache.get(id(message))
        if hit is None or hit[0] is not message:
            hit = (message, to_json(message))
            cache[id(message)] = hit
        encoded.append(hit[1])
    out["messages"] = encoded
    return out


def check_format(document: dict) -> None:
    if document.get("format") != FORMAT:
        raise UnknownFormat(
            f"thread document format {document.get('format')!r}; this engine reads {FORMAT}"
        )


def decode(data: dict) -> dict:
    values = dict(data)
    values["messages"] = [from_json(m) for m in data.get("messages") or []]
    return values


class MemoryThreadStore:
    """Keeps each thread as a JSON string, so tests exercise the same encoding as Postgres."""

    def __init__(self) -> None:
        self._rows: dict[str, tuple[str, int]] = {}
        self._runs: dict[str, str] = {}
        self._inbox: dict[str, list[dict]] = {}
        self._leases: dict[str, float] = {}

    async def load(self, thread_id: str) -> tuple[dict, int] | None:
        row = self._rows.get(thread_id)
        return (json.loads(row[0]), row[1]) if row else None

    def _held_by_other(self, thread_id: str, run_id: str | None, owner: str | None = None) -> bool:
        current = RunInfo.of(self._runs.get(thread_id))
        if run_id is None or current is None:
            return False
        return current.id != run_id or (owner is not None and current.owner != owner)

    def _signals(self, thread_id: str) -> RunSignals:
        current = RunInfo.of(self._runs.get(thread_id))
        return RunSignals(
            inbox=bool(self._inbox.get(thread_id)), stop=bool(current and current.stop)
        )

    async def save(
        self,
        thread_id: str,
        document: str,
        version: int,
        run_id: str | None = None,
        owner: str | None = None,
    ) -> RunSignals | None:
        if self._held_by_other(thread_id, run_id, owner):
            return None
        if run_id is not None and thread_id not in self._runs:
            # Deleted while the run went on: never brought back.
            return None
        current = self._rows.get(thread_id)
        if current is not None and current[1] >= version:
            return None
        self._rows[thread_id] = (document, version)
        return self._signals(thread_id)

    async def save_progress(
        self,
        thread_id: str,
        progress: str,
        next_step: str,
        version: int,
        run_id: str | None = None,
        owner: str | None = None,
    ) -> RunSignals | None:
        current = self._rows.get(thread_id)
        if (
            current is None
            or current[1] >= version
            or self._held_by_other(thread_id, run_id, owner)
        ):
            return None
        document = json.loads(current[0])
        document["progress"], document["next"] = json.loads(progress), next_step
        self._rows[thread_id] = (json.dumps(document), version)
        return self._signals(thread_id)

    async def delete(self, thread_id: str) -> None:
        self._rows.pop(thread_id, None)
        self._runs.pop(thread_id, None)
        self._inbox.pop(thread_id, None)

    async def run_of(self, thread_id: str) -> RunInfo | None:
        await asyncio.sleep(0)
        return RunInfo.of(self._runs.get(thread_id))

    async def claim(
        self, thread_id: str, run: RunInfo, *, replacing: RunInfo | None = None
    ) -> bool:
        await asyncio.sleep(0)
        current = RunInfo.of(self._runs.get(thread_id))
        if current and current.state == RUNNING:
            held = (current.id, current.owner)
            if held != (run.id, run.owner) and (
                replacing is None or held != (replacing.id, replacing.owner)
            ):
                return False
        if current and current.id == run.id:
            run = replace(
                run, stop=run.stop or current.stop, takeovers=max(run.takeovers, current.takeovers)
            )
        self._runs[thread_id] = run.to_json()
        return True

    async def end(self, thread_id: str, run: RunInfo) -> bool:
        await asyncio.sleep(0)
        current = RunInfo.of(self._runs.get(thread_id))
        if current is None or current.id != run.id or current.owner != run.owner:
            return False
        if run.state == DONE and self._inbox.get(thread_id):
            return False
        run = replace(
            run, stop=run.stop or current.stop, takeovers=max(run.takeovers, current.takeovers)
        )
        self._runs[thread_id] = run.to_json()
        return True

    async def enqueue(
        self, thread_id: str, entry: dict, run_id: str | None = None
    ) -> RunInfo | None:
        encoded = _encoded_entry(entry)
        await asyncio.sleep(0)
        current = RunInfo.of(self._runs.get(thread_id))
        if current is None or current.state != RUNNING or run_id not in (None, current.id):
            return None
        inbox = self._inbox.setdefault(thread_id, [])
        if len(inbox) >= INBOX_LIMIT:
            raise InboxFull(f"{len(inbox)} messages already wait in {thread_id}")
        inbox.append(json.loads(encoded))
        return current

    async def take(
        self, thread_id: str, run_id: str | None = None, owner: str | None = None
    ) -> list[dict]:
        await asyncio.sleep(0)
        if self._held_by_other(thread_id, run_id, owner):
            return []
        return self._inbox.pop(thread_id, [])

    async def peek_inbox(
        self, thread_id: str, run_id: str | None = None, owner: str | None = None
    ) -> list[tuple[str, dict]]:
        await asyncio.sleep(0)
        if self._held_by_other(thread_id, run_id, owner):
            return []
        return [(_entry_key(entry), entry) for entry in self._inbox.get(thread_id, [])]

    async def drop_from_inbox(
        self,
        thread_id: str,
        keys: list[str],
        run_id: str | None = None,
        owner: str | None = None,
    ) -> bool:
        await asyncio.sleep(0)
        if self._held_by_other(thread_id, run_id, owner):
            return False
        left = list(keys)
        kept = []
        for entry in self._inbox.pop(thread_id, []):
            key = _entry_key(entry)
            if key in left:
                left.remove(key)
            else:
                kept.append(entry)
        if kept:
            self._inbox[thread_id] = kept
        return bool(kept)

    async def request_stop(self, thread_id: str, run_id: str) -> bool:
        await asyncio.sleep(0)
        current = RunInfo.of(self._runs.get(thread_id))
        if current is None or current.id != run_id or current.state != RUNNING:
            return False
        current.stop = True
        self._runs[thread_id] = current.to_json()
        return True

    async def watch(self, thread_id: str) -> tuple[RunInfo | None, int]:
        await asyncio.sleep(0)
        return RunInfo.of(self._runs.get(thread_id)), len(self._inbox.get(thread_id) or [])

    async def renew_run(self, thread_id: str, run: RunInfo) -> bool:
        await asyncio.sleep(0)
        current = RunInfo.of(self._runs.get(thread_id))
        if current is None or (current.id, current.owner, current.state) != (
            run.id,
            run.owner,
            RUNNING,
        ):
            return False
        self._runs[thread_id] = replace(current, started_at=run.started_at).to_json()
        return True

    async def renew_lease(self, owner: str, seconds: float) -> None:
        now = time.time()
        self._leases = {o: t for o, t in self._leases.items() if t > now - 86_400}
        self._leases[owner] = now + seconds

    async def end_lease(self, owner: str) -> None:
        self._leases.pop(owner, None)

    async def lease_alive(self, owner: str) -> bool:
        return self._leases.get(owner, 0.0) > time.time()

    async def orphans(self, limit: int = 100) -> list[tuple[str, RunInfo]]:
        out = []
        for thread_id, raw in self._runs.items():
            run = RunInfo.of(raw)
            if run.state == RUNNING and not await self.lease_alive(run.owner):
                out.append((thread_id, run))
        return out[:limit]


# Appended to a save: what the run should know about its thread, in the same query.
_SIGNALS = """
                RETURNING inbox <> '[]'::jsonb, coalesce(run->>'stop', 'false') = 'true'
"""


def _signals_of(row) -> RunSignals | None:
    return RunSignals(inbox=bool(row[0]), stop=bool(row[1])) if row else None


# An inbox entry's key: Postgres reads and drops by its own text of it.
_ENTRY_KEY = "encode(sha256(convert_to(entry::text, 'UTF8')), 'hex')"


class PostgresThreadStore:
    """``agent_threads`` in the connection's search path, on a psycopg ``AsyncConnectionPool``.

    ``lease_pool`` (one connection is enough) renews leases apart from the run
    traffic, so a busy pool never delays a renewal past the lease.
    """

    def __init__(self, pool, lease_pool=None) -> None:
        self._pool = pool
        self._lease_pool = lease_pool or pool

    async def setup(self) -> None:
        """Create or upgrade the engine's tables (:mod:`agentruntime.schema`)."""
        await setup_schema(self._pool)

    async def load(self, thread_id: str) -> tuple[dict, int] | None:
        async with self._pool.connection() as conn:
            cur = await conn.execute(
                "SELECT document, version FROM agent_threads WHERE thread_id = %s", (thread_id,)
            )
            row = await cur.fetchone()
        return (row[0], row[1]) if row else None

    async def save(
        self,
        thread_id: str,
        document: str,
        version: int,
        run_id: str | None = None,
        owner: str | None = None,
    ) -> RunSignals | None:
        params = {
            "t": thread_id,
            "v": version,
            "d": pg_json(document),
            "run": run_id,
            "owner": owner,
        }
        async with self._pool.connection() as conn:
            if run_id is None:
                cur = await conn.execute(
                    """
                    INSERT INTO agent_threads (thread_id, version, document)
                    VALUES (%(t)s, %(v)s, %(d)s::jsonb)
                    ON CONFLICT (thread_id) DO UPDATE
                        SET version = EXCLUDED.version,
                            document = EXCLUDED.document,
                            updated_at = now()
                        WHERE agent_threads.version < EXCLUDED.version
                    """
                    + _SIGNALS,
                    params,
                )
            else:
                # The claim made the row: a run never brings back a deleted thread.
                cur = await conn.execute(
                    """
                    UPDATE agent_threads
                    SET version = %(v)s, document = %(d)s::jsonb, updated_at = now()
                    WHERE thread_id = %(t)s AND version < %(v)s
                      AND (run IS NULL
                           OR (run->>'id' = %(run)s::text
                               AND (%(owner)s::text IS NULL
                                    OR run->>'owner' = %(owner)s::text)))
                    """
                    + _SIGNALS,
                    params,
                )
            return _signals_of(await cur.fetchone())

    async def save_progress(
        self,
        thread_id: str,
        progress: str,
        next_step: str,
        version: int,
        run_id: str | None = None,
        owner: str | None = None,
    ) -> RunSignals | None:
        async with self._pool.connection() as conn:
            cur = await conn.execute(
                """
                UPDATE agent_threads
                SET document = jsonb_set(
                        jsonb_set(document, '{progress}', %(p)s::jsonb), '{next}', to_jsonb(%(n)s::text)
                    ),
                    version = %(v)s,
                    updated_at = now()
                WHERE thread_id = %(t)s AND version < %(v)s
                  AND (%(run)s::text IS NULL OR run IS NULL
                       OR (run->>'id' = %(run)s::text
                           AND (%(owner)s::text IS NULL OR run->>'owner' = %(owner)s::text)))
                """
                + _SIGNALS,
                {
                    "p": pg_json(progress),
                    "n": next_step,
                    "v": version,
                    "t": thread_id,
                    "run": run_id,
                    "owner": owner,
                },
            )
            return _signals_of(await cur.fetchone())

    async def delete(self, thread_id: str) -> None:
        async with self._pool.connection() as conn:
            await conn.execute("DELETE FROM agent_threads WHERE thread_id = %s", (thread_id,))

    async def run_of(self, thread_id: str) -> RunInfo | None:
        async with self._pool.connection() as conn:
            cur = await conn.execute(
                "SELECT run FROM agent_threads WHERE thread_id = %s", (thread_id,)
            )
            row = await cur.fetchone()
        return RunInfo.of(row[0]) if row else None

    async def claim(
        self, thread_id: str, run: RunInfo, *, replacing: RunInfo | None = None
    ) -> bool:
        # A thread with no row yet gets an empty one; its first save replaces it.
        async with self._pool.connection() as conn:
            cur = await conn.execute(
                """
                INSERT INTO agent_threads (thread_id, version, document, run)
                VALUES (%(t)s, 0, %(empty)s::jsonb, %(run)s::jsonb)
                ON CONFLICT (thread_id) DO UPDATE
                    SET run = CASE
                            WHEN agent_threads.run->>'id' = EXCLUDED.run->>'id'
                            THEN EXCLUDED.run || jsonb_build_object(
                                'stop', coalesce(agent_threads.run->>'stop', 'false') = 'true'
                                        OR coalesce(EXCLUDED.run->>'stop', 'false') = 'true',
                                'takeovers', greatest(
                                    coalesce((agent_threads.run->>'takeovers')::int, 0),
                                    coalesce((EXCLUDED.run->>'takeovers')::int, 0)))
                            ELSE EXCLUDED.run
                        END,
                        updated_at = now()
                    WHERE agent_threads.run IS NULL
                       OR agent_threads.run->>'state' <> 'running'
                       OR (agent_threads.run->>'id' = %(id)s
                           AND agent_threads.run->>'owner' = %(owner)s)
                       OR (agent_threads.run->>'id' = %(rid)s
                           AND agent_threads.run->>'owner' = %(rowner)s)
                RETURNING thread_id
                """,
                {
                    "t": thread_id,
                    "empty": json.dumps({"format": FORMAT, "values": {"messages": []}}),
                    "run": pg_json(run.to_json()),
                    "id": run.id,
                    "owner": run.owner,
                    "rid": replacing.id if replacing else None,
                    "rowner": replacing.owner if replacing else None,
                },
            )
            return await cur.fetchone() is not None

    async def end(self, thread_id: str, run: RunInfo) -> bool:
        async with self._pool.connection() as conn:
            cur = await conn.execute(
                """
                UPDATE agent_threads
                SET run = %(run)s::jsonb || jsonb_build_object(
                        'takeovers', greatest(coalesce((run->>'takeovers')::int, 0), %(takeovers)s),
                        'stop', coalesce(run->>'stop', 'false') = 'true' OR %(stop)s),
                    updated_at = now()
                WHERE thread_id = %(t)s AND run->>'id' = %(id)s AND run->>'owner' = %(owner)s
                  AND (%(state)s <> 'done' OR inbox = '[]'::jsonb)
                RETURNING thread_id
                """,
                {
                    "t": thread_id,
                    "run": pg_json(run.to_json()),
                    "id": run.id,
                    "owner": run.owner,
                    "state": run.state,
                    "takeovers": run.takeovers,
                    "stop": run.stop,
                },
            )
            return await cur.fetchone() is not None

    async def enqueue(
        self, thread_id: str, entry: dict, run_id: str | None = None
    ) -> RunInfo | None:
        encoded = pg_json(pg_text(_encoded_entry(entry)))
        params = {"e": encoded, "t": thread_id, "run": run_id, "limit": INBOX_LIMIT}
        async with self._pool.connection() as conn:
            cur = await conn.execute(
                """
                UPDATE agent_threads
                SET inbox = inbox || jsonb_build_array(%(e)s::jsonb), updated_at = now()
                WHERE thread_id = %(t)s AND run->>'state' = 'running'
                  AND (%(run)s::text IS NULL OR run->>'id' = %(run)s::text)
                  AND jsonb_array_length(inbox) < %(limit)s
                RETURNING run
                """,
                params,
            )
            row = await cur.fetchone()
            if row is None:
                cur = await conn.execute(
                    """
                    SELECT 1 FROM agent_threads
                    WHERE thread_id = %(t)s AND run->>'state' = 'running'
                      AND (%(run)s::text IS NULL OR run->>'id' = %(run)s::text)
                      AND jsonb_array_length(inbox) >= %(limit)s
                    """,
                    params,
                )
                if await cur.fetchone() is not None:
                    raise InboxFull(f"{INBOX_LIMIT} messages already wait in {thread_id}")
        return RunInfo.of(row[0]) if row else None

    async def take(
        self, thread_id: str, run_id: str | None = None, owner: str | None = None
    ) -> list[dict]:
        async with self._pool.connection() as conn:
            cur = await conn.execute(
                """
                UPDATE agent_threads t SET inbox = '[]'::jsonb
                FROM (SELECT inbox FROM agent_threads WHERE thread_id = %(t)s FOR UPDATE) old
                WHERE t.thread_id = %(t)s AND old.inbox <> '[]'::jsonb
                  AND (%(run)s::text IS NULL OR t.run->>'id' = %(run)s::text)
                  AND (%(owner)s::text IS NULL OR t.run->>'owner' = %(owner)s::text)
                RETURNING old.inbox
                """,
                {"t": thread_id, "run": run_id, "owner": owner},
            )
            row = await cur.fetchone()
        return list(row[0]) if row else []

    async def peek_inbox(
        self, thread_id: str, run_id: str | None = None, owner: str | None = None
    ) -> list[tuple[str, dict]]:
        async with self._pool.connection() as conn:
            cur = await conn.execute(
                f"""
                SELECT {_ENTRY_KEY}, entry
                FROM agent_threads, jsonb_array_elements(inbox) WITH ORDINALITY AS i(entry, at)
                WHERE thread_id = %(t)s
                  AND (%(run)s::text IS NULL OR run->>'id' = %(run)s::text)
                  AND (%(owner)s::text IS NULL OR run->>'owner' = %(owner)s::text)
                ORDER BY at
                """,
                {"t": thread_id, "run": run_id, "owner": owner},
            )
            return [(key, entry) for key, entry in await cur.fetchall()]

    async def drop_from_inbox(
        self,
        thread_id: str,
        keys: list[str],
        run_id: str | None = None,
        owner: str | None = None,
    ) -> bool:
        async with self._pool.connection() as conn:
            cur = await conn.execute(
                f"""
                UPDATE agent_threads
                SET inbox = (
                    SELECT coalesce(jsonb_agg(entry ORDER BY at), '[]'::jsonb)
                    FROM (
                        SELECT entry, at, {_ENTRY_KEY} AS key,
                               row_number() OVER (PARTITION BY {_ENTRY_KEY} ORDER BY at) AS nth
                        FROM jsonb_array_elements(inbox) WITH ORDINALITY AS i(entry, at)
                    ) waiting
                    WHERE nth > (
                        SELECT count(*) FROM unnest(%(keys)s::text[]) AS r(key)
                        WHERE r.key = waiting.key
                    )
                )
                WHERE thread_id = %(t)s
                  AND (%(run)s::text IS NULL OR run->>'id' = %(run)s::text)
                  AND (%(owner)s::text IS NULL OR run->>'owner' = %(owner)s::text)
                RETURNING inbox <> '[]'::jsonb
                """,
                {"t": thread_id, "keys": keys, "run": run_id, "owner": owner},
            )
            row = await cur.fetchone()
        return bool(row and row[0])

    async def request_stop(self, thread_id: str, run_id: str) -> bool:
        async with self._pool.connection() as conn:
            cur = await conn.execute(
                """
                UPDATE agent_threads SET run = jsonb_set(run, '{stop}', 'true'::jsonb)
                WHERE thread_id = %s AND run->>'id' = %s AND run->>'state' = 'running'
                RETURNING thread_id
                """,
                (thread_id, run_id),
            )
            return await cur.fetchone() is not None

    async def watch(self, thread_id: str) -> tuple[RunInfo | None, int]:
        async with self._pool.connection() as conn:
            cur = await conn.execute(
                "SELECT run, jsonb_array_length(inbox) FROM agent_threads WHERE thread_id = %s",
                (thread_id,),
            )
            row = await cur.fetchone()
        return (RunInfo.of(row[0]), int(row[1] or 0)) if row else (None, 0)

    async def renew_run(self, thread_id: str, run: RunInfo) -> bool:
        async with self._pool.connection() as conn:
            cur = await conn.execute(
                """
                UPDATE agent_threads
                SET run = jsonb_set(run, '{started_at}', to_jsonb(%(at)s::float8))
                WHERE thread_id = %(t)s AND run->>'id' = %(id)s AND run->>'owner' = %(owner)s
                  AND run->>'state' = 'running'
                RETURNING thread_id
                """,
                {"t": thread_id, "id": run.id, "owner": run.owner, "at": run.started_at},
            )
            return await cur.fetchone() is not None

    async def renew_lease(self, owner: str, seconds: float) -> None:
        async with self._lease_pool.connection(timeout=seconds / 3) as conn:
            await conn.execute(
                """
                INSERT INTO agent_runtimes (owner, expires_at)
                VALUES (%(o)s, now() + make_interval(secs => %(s)s))
                ON CONFLICT (owner) DO UPDATE SET expires_at = EXCLUDED.expires_at
                """,
                {"o": owner, "s": seconds},
            )
            # Runtimes that died a day ago: nothing reads their lease any more.
            await conn.execute(
                "DELETE FROM agent_runtimes WHERE expires_at < now() - interval '1 day'"
            )

    async def end_lease(self, owner: str) -> None:
        async with self._lease_pool.connection() as conn:
            await conn.execute("DELETE FROM agent_runtimes WHERE owner = %s", (owner,))

    async def lease_alive(self, owner: str) -> bool:
        async with self._pool.connection() as conn:
            cur = await conn.execute(
                "SELECT 1 FROM agent_runtimes WHERE owner = %s AND expires_at > now()", (owner,)
            )
            return await cur.fetchone() is not None

    async def orphans(self, limit: int = 100) -> list[tuple[str, RunInfo]]:
        async with self._pool.connection() as conn:
            cur = await conn.execute(
                """
                SELECT t.thread_id, t.run FROM agent_threads t
                WHERE t.run->>'state' = 'running'
                  AND NOT EXISTS (
                      SELECT 1 FROM agent_runtimes r
                      WHERE r.owner = t.run->>'owner' AND r.expires_at > now()
                  )
                LIMIT %s
                """,
                (limit,),
            )
            rows = await cur.fetchall()
        return [(thread_id, RunInfo.of(run)) for thread_id, run in rows]
