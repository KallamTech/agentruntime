"""Side work on a model the turns share (SPEC §22).

With ``EngineLimits.shared_model`` (a local model that serves one request at a
time), titles, digests and turn hooks wait until no run is going, run one at a
time, and give way when a run starts: the one running is cancelled and runs
again later, unless a later turn of its thread made it pointless
(``drop_when_superseded``). Background jobs' model calls give way to the turn's
own calls through a :class:`ModelGate`.
"""

from __future__ import annotations

import asyncio
import logging
from collections import deque
from collections.abc import Awaitable, Callable
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, TypeVar

log = logging.getLogger(__name__)

T = TypeVar("T")


@dataclass
class SideJob:
    """One piece of side work: a title, a result digest or a turn hook."""

    name: str
    thread_id: str
    run: Callable[[], Awaitable[Any]]
    # Dropped when a later turn of its thread starts before it has finished (follow-ups).
    drop_when_superseded: bool = False
    # Where what it streams goes (its ``usage`` events to ``EngineHost.on_usage``).
    writer: Callable[[str, Any], None] | None = None
    superseded: bool = field(default=False, compare=False)


class SideWork:
    """Runs side jobs one at a time while no run is going.

    ``spawn(run, writer)`` starts one job outside any run and returns its task:
    the runtime's ``detach``, so ``settled()`` and ``shutdown()`` cover it.
    """

    def __init__(self, spawn: Callable[[Callable[[], Awaitable[Any]], Any], asyncio.Task]):
        self._spawn = spawn
        self._queue: deque[SideJob] = deque()
        self._current: tuple[SideJob, asyncio.Task] | None = None
        self._preempted = False
        self._runs = 0
        self._idle: asyncio.Event | None = None

    @property
    def pending(self) -> int:
        return len(self._queue) + (1 if self._current else 0)

    def enter(self, thread_id: str, *, turn: bool = True) -> None:
        """A run starts on ``thread_id``: side work waits, and the job running now stops and
        goes back to the queue. ``turn=False`` (a prewarm) holds side work without counting
        a new turn."""
        self._runs += 1
        if turn:
            for job in [*self._queue, *([self._current[0]] if self._current else [])]:
                if job.thread_id == thread_id:
                    job.superseded = True
        if self._current is not None and not self._current[1].done():
            self._preempted = True
            self._current[1].cancel()

    def leave(self) -> None:
        self._runs = max(0, self._runs - 1)
        self._pump()

    def add(self, job: SideJob) -> None:
        job.superseded = False
        self._queue.append(job)
        self._pump()

    async def drained(self) -> None:
        """Returns when nothing is queued or running."""
        if not self.pending:
            return
        if self._idle is None or self._idle.is_set():
            self._idle = asyncio.Event()
        await self._idle.wait()

    def cancel(self) -> None:
        """Forget what is queued and stop what runs."""
        self._queue.clear()
        if self._current is not None:
            self._current[1].cancel()

    def _superseded(self, job: SideJob) -> bool:
        return job.drop_when_superseded and job.superseded

    def _pump(self) -> None:
        if self._current is not None or self._runs:
            return
        job = self._queue.popleft() if self._queue else None
        while job is not None and self._superseded(job):
            log.info(
                "side work: dropped %s for thread %s, a later turn started", job.name, job.thread_id
            )
            job = self._queue.popleft() if self._queue else None
        if job is None:
            if self._idle is not None:
                self._idle.set()
            return
        self._preempted = False
        task = self._spawn(job.run, job.writer)
        self._current = (job, task)
        task.add_done_callback(lambda _task, job=job: self._finished(job))

    def _finished(self, job: SideJob) -> None:
        self._current = None
        if self._preempted and not self._superseded(job):
            log.info(
                "side work: %s for thread %s gave way to a turn; it runs again later",
                job.name,
                job.thread_id,
            )
            self._queue.appendleft(job)
        self._preempted = False
        self._pump()


class ModelGate:
    """Model calls of background jobs give way to the turn's own calls.

    A job's call waits while a foreground call runs; one in flight when a
    foreground call starts is cancelled and made again after it.
    """

    def __init__(self) -> None:
        self._foreground = 0
        self._idle = asyncio.Event()
        self._idle.set()
        self._background: set[asyncio.Task] = set()
        self._preempted: set[asyncio.Task] = set()

    async def as_foreground(self, call: Callable[[], Awaitable[T]]) -> T:
        self._foreground += 1
        self._idle.clear()
        for task in self._background:
            if not task.done():
                self._preempted.add(task)
                task.cancel()
        try:
            return await call()
        finally:
            self._foreground -= 1
            if not self._foreground:
                self._idle.set()

    async def as_background(self, call: Callable[[], Awaitable[T]]) -> T:
        """``call()`` once no foreground call runs; again each time one interrupts it."""
        while True:
            await self._idle.wait()
            task = asyncio.ensure_future(call())
            self._background.add(task)
            try:
                return await task
            except asyncio.CancelledError:
                me = asyncio.current_task()
                if task not in self._preempted or (me is not None and me.cancelling()):
                    raise
            finally:
                self._background.discard(task)
                self._preempted.discard(task)


# The run's side-work queue and gate (with a shared model), and whether this is a background job.
_side_work: ContextVar[SideWork | None] = ContextVar("agentruntime_side_work", default=None)
_gate: ContextVar[ModelGate | None] = ContextVar("agentruntime_gate", default=None)
_in_job: ContextVar[bool] = ContextVar("agentruntime_in_job", default=False)


def current_side_work() -> SideWork | None:
    return _side_work.get()


async def gated(call: Callable[[], Awaitable[T]]) -> T:
    """A model call through the run's gate: foreground in a turn, background in a job."""
    gate = _gate.get()
    if gate is None:
        return await call()
    if _in_job.get():
        return await gate.as_background(call)
    return await gate.as_foreground(call)


__all__ = ["ModelGate", "SideJob", "SideWork", "current_side_work", "gated"]
