"""The agent's own runtime: steps a turn, saves after every step, pauses and resumes exactly.

A run is a sequence of named steps; each step reads the thread's values and
returns an update, and a route picks the next step. After every step the
values are saved, so a run that dies loses at most the step it was in.

Pausing: a step (usually a tool inside it) calls :func:`interrupt`. The first
time, that raises :class:`Pause`; the runtime saves the thread with the pause
pending and returns. ``Resume(answer)`` re-runs the paused step, and this time
the same ``interrupt`` call returns ``answer``. Answers are kept per *scope*
(the tool call that paused), and a step can record its own progress in
:func:`step_progress`, so a resumed tools step re-runs only the call that asked
— never its siblings.
"""

from __future__ import annotations

import asyncio
import json
import logging
import socket
import time
import uuid
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from typing import Any, AsyncIterator, Awaitable, Callable, Iterator, TypeVar

from langchain_core.messages import BaseMessage, RemoveMessage

from agentruntime.budget import RunSpend
from agentruntime.jobs import STOP_REASONS, STOPPED_WITH_RUN, Jobs, _jobs, listed_jobs
from agentruntime.messages import FORMAT
from agentruntime.profiling import TurnProfile, profile_turn, record_step, segment
from agentruntime.side_work import ModelGate, SideWork, _gate, _in_job, _side_work
from agentruntime.telemetry import span
from agentruntime.threads import (
    DONE,
    FAILED,
    PAUSED,
    RUNNING,
    STOPPED,
    RunInfo,
    RunSignals,
    ThreadStore,
    check_format,
    decode,
    encode,
)

log = logging.getLogger(__name__)

T = TypeVar("T")

END = "end"


class Pause(BaseException):
    """Raised by :func:`interrupt`; carries what to show the user.

    A ``BaseException`` so a tool's ``except Exception`` cannot swallow it.
    """

    def __init__(self, value: Any, scope: str):
        super().__init__(value)
        self.value = value
        self.scope = scope


class NothingToResume(Exception):
    pass


class StepLimitReached(Exception):
    """The run took more steps than ``EngineLimits.max_steps``."""


@dataclass
class Resume:
    value: Any


@dataclass
class PendingPause:
    """What the run is waiting for: the question, and the answers given so far per scope."""

    step: str
    scope: str
    value: Any
    answers: dict[str, list] = field(default_factory=dict)
    progress: dict = field(default_factory=dict)


@dataclass
class ThreadState:
    values: dict
    pending: PendingPause | None = None
    version: int = 0
    # The step to run if the run continues, that step's progress so far, and
    # the answers it was resumed with; ``next`` is None once a run finished.
    next: str | None = None
    progress: dict = field(default_factory=dict)
    answers: dict[str, list] = field(default_factory=dict)


# ------------------------------------------------------------- inside a step


@dataclass
class _StepRun:
    name: str
    answers: dict[str, list]
    progress: dict
    save_progress: Callable[[], None] = lambda: None
    asked: dict[str, int] = field(default_factory=dict)


_step: ContextVar[_StepRun | None] = ContextVar("agentruntime_step", default=None)
_scope: ContextVar[str | None] = ContextVar("agentruntime_pause_scope", default=None)
_writer: ContextVar[Callable[[str, Any], None] | None] = ContextVar(
    "agentruntime_writer", default=None
)
_background: ContextVar[set[asyncio.Task] | None] = ContextVar(
    "agentruntime_background", default=None
)
# Whether the run's inbox may hold messages: ``{"waiting": bool}``. Saves report
# it, so the run reads its inbox only when there is something to read.
_inbox: ContextVar[dict | None] = ContextVar("agentruntime_inbox", default=None)
_spend: ContextVar[RunSpend | None] = ContextVar("agentruntime_spend", default=None)


# Per run: tool sets by (effort, content_seen, open modules), the last job queued by
# ``in_order``, and ``per_run`` values. The model sees the same tools every step; only running them
# needs a fresh build (their closures hold the step's source collector).
_run_local: ContextVar[dict | None] = ContextVar("agentruntime_run_local", default=None)
# Raises ``RunStopRequested`` when the run was asked to stop, wherever that was asked.
_stop_check: ContextVar[Callable[[], Awaitable[None]] | None] = ContextVar(
    "agentruntime_stop_check", default=None
)
# How often a wait inside a step checks whether its run was asked to stop.
STOP_POLL_SECONDS = 1.0


async def wait_unless_stopped(seconds: float) -> None:
    """Wait ``seconds``, ending early with ``RunStopRequested`` when the run is asked to stop
    (SPEC §4)."""
    check = _stop_check.get()
    if check is None:
        await asyncio.sleep(seconds)
        return
    left = seconds
    while left > 0:
        await asyncio.sleep(min(left, STOP_POLL_SECONDS))
        left -= STOP_POLL_SECONDS
        try:
            await check()
        except RunStopRequested:
            raise
        except Exception:
            log.warning("a stop check failed", exc_info=True)


async def build_toolset(host, request, *, fresh: bool):
    """``host.tools.tools(request)``, reused within the run unless ``fresh``."""
    local = _run_local.get()
    cache = local.setdefault("toolsets", {}) if local is not None else None
    key = (request.effort, request.content_seen, tuple(request.open_modules))
    if not fresh and cache is not None and key in cache:
        return cache[key]
    toolset = await host.tools.tools(request)
    if cache is not None:
        cache[key] = toolset
    return toolset


def current_writer() -> Callable[[str, Any], None] | None:
    """Whoever streams the current run (None: nothing is streamed)."""
    return _writer.get()


def set_writer(writer: Callable[[str, Any], None] | None) -> None:
    """Stream what the current task writes to ``writer`` instead."""
    _writer.set(writer)


def run_local() -> dict | None:
    """The current run's own values (None outside a run)."""
    return _run_local.get()


def current_spend() -> RunSpend | None:
    """The budget the current run spends from (its own, or the run that started it)."""
    return _spend.get()


def _count_spend(payload: Any) -> None:
    spend = _spend.get()
    if (
        spend is not None
        and _run_local.get() is spend.owner
        and isinstance(payload, dict)
        and payload.get("type") in ("model_call", "usage")
    ):
        spend.add(payload)


def take_resumed() -> bool:
    """The run resumed with an answer and this is its first ask; true once per run."""
    local = _run_local.get()
    return bool(local is not None and local.pop("resumed", False))


def forget_toolsets() -> None:
    """The run builds its tools again at its next step (its host keys changed)."""
    local = _run_local.get()
    if local is not None:
        local.pop("toolsets", None)


def per_run(key: str, make: Callable[[], T]) -> T:
    """``make()``, once per run for ``key``; outside a run, every call."""
    local = _run_local.get()
    if local is None:
        return make()
    if ("per_run", key) not in local:
        local[("per_run", key)] = make()
    return local[("per_run", key)]


async def in_order(key: str, job: Awaitable) -> None:
    """Run ``job`` in the background after the run's previous ``key`` job; outside a run, now."""
    local = _run_local.get()
    if local is None or _background.get() is None:
        await job
        return
    previous = local.get(("in_order", key))

    async def after_previous():
        if previous is not None:
            await asyncio.gather(previous, return_exceptions=True)
        await job

    local[("in_order", key)] = in_background(after_previous())


async def wait_in_order(key: str) -> None:
    """Wait for the jobs ``in_order`` queued under ``key`` in this run."""
    local = _run_local.get()
    last = local.get(("in_order", key)) if local is not None else None
    if last is not None:
        await asyncio.gather(last, return_exceptions=True)


def inbox_waiting() -> bool:
    """The run's inbox may hold messages (outside a run: always)."""
    hint = _inbox.get()
    return hint is None or hint["waiting"]


def current_owner() -> str | None:
    """The runtime the current run belongs to (None outside a run)."""
    hint = _inbox.get()
    return hint.get("owner") if hint is not None else None


async def read_inbox(inbox: ThreadStore, thread_id: str, run_id: str | None) -> list[dict]:
    """The messages waiting for the run, in order. They leave the inbox once the step that
    reads them is saved; with a store that can't do that, and outside a run, now (SPEC §6.2)."""
    hint = _inbox.get()
    peek = getattr(inbox, "peek_inbox", None)
    if hint is None or peek is None or not hasattr(inbox, "drop_from_inbox"):
        entries = await inbox.take(thread_id, run_id, current_owner())
    else:
        waiting = await peek(thread_id, run_id, current_owner())
        hint["read"] = [key for key, _ in waiting]
        entries = [entry for _, entry in waiting]
    if hint is not None:
        hint["waiting"] = False
    return entries


# When the running tool call last showed progress (time.monotonic()).
_progress: ContextVar[list[float] | None] = ContextVar("agentruntime_progress", default=None)


class ToolStalled(Exception):
    """A tool call showed no progress for ``EngineLimits.tool_stall_seconds``."""


def report_progress() -> None:
    """The running tool call is still making progress (events it emits count too)."""
    clock = _progress.get()
    if clock is not None:
        clock[0] = time.monotonic()


async def watch_progress(job: Awaitable, stall_seconds: float | None) -> Any:
    """Await ``job``, stopping it once it shows no progress for ``stall_seconds``."""
    if not stall_seconds:
        return await job
    clock = [time.monotonic()]
    token = _progress.set(clock)
    try:
        task = asyncio.ensure_future(job)
    finally:
        _progress.reset(token)
    try:
        while True:
            left = clock[0] + stall_seconds - time.monotonic()
            if left <= 0:
                raise ToolStalled(
                    f"it showed no progress for {stall_seconds:.0f} s and was stopped; "
                    "try a narrower request or another way"
                )
            done, _ = await asyncio.wait({task}, timeout=left)
            if done:
                return task.result()
    finally:
        if not task.done():
            task.cancel()
            try:
                await task
            except BaseException:
                pass


def interrupt(value: Any) -> Any:
    """Ask the user: pauses the run the first time, returns their answer once resumed."""
    run = _step.get()
    if run is None:
        raise RuntimeError("interrupt() called outside an agent run")
    scope = _scope.get() or run.name
    index = run.asked.get(scope, 0)
    run.asked[scope] = index + 1
    answers = run.answers.get(scope, [])
    if index < len(answers):
        return answers[index]
    raise Pause(value, scope)


def current_tool_call_id() -> str | None:
    """The id of the tool call running now (None outside one)."""
    return _scope.get()


@contextmanager
def pause_scope(scope: str) -> Iterator[None]:
    """Answers to pauses raised inside are kept under ``scope`` (e.g. a tool call id)."""
    token = _scope.set(scope)
    try:
        yield
    finally:
        _scope.reset(token)


def step_progress() -> dict:
    """The current step's progress record, saved with a pause and handed back on resume."""
    run = _step.get()
    return run.progress if run is not None else {}


def save_progress_now() -> None:
    """Save the current step's progress now, so a run that dies keeps what the step finished."""
    run = _step.get()
    if run is not None:
        run.save_progress()


def in_background(job: Awaitable) -> asyncio.Task:
    """Start ``job`` alongside the run; the run waits for it before it returns.

    The job keeps the run's stream, so what it emits (its usage, say) reaches
    the run's client. Outside a run it just runs.
    """
    task = asyncio.ensure_future(job)
    jobs = _background.get()
    if jobs is not None:
        jobs.add(task)
    return task


class _Settling:
    """``shutdown()``'s result: awaiting it waits for the turn hooks; ignoring it is fine."""

    def __init__(self, wait: Callable[[], Awaitable[None]]):
        self._wait = wait

    def __await__(self):
        return self._wait().__await__()


async def _await_background(jobs: set[asyncio.Task]) -> None:
    while jobs:
        pending = list(jobs)
        jobs.difference_update(pending)
        await asyncio.gather(*pending, return_exceptions=True)


def write(kind: str, payload: Any) -> None:
    """Send ``(kind, payload)`` to whoever is streaming this run; dropped otherwise."""
    if kind == "custom":
        report_progress()
        _count_spend(payload)
    writer = _writer.get()
    if writer is not None:
        writer(kind, payload)


# ------------------------------------------------------------------- merging


def merge_messages(current: list, updates: list) -> list:
    """Same id replaces in place, ``RemoveMessage`` deletes, the rest appends; ids are assigned."""
    merged = list(current)
    index = {m.id: i for i, m in enumerate(merged) if m.id}
    removed: set[str] = set()
    for message in updates:
        if isinstance(message, RemoveMessage):
            if message.id not in index:
                raise ValueError(f"cannot remove message {message.id!r}: not in the thread")
            removed.add(message.id)
            continue
        if not message.id:
            message = message.model_copy(update={"id": str(uuid.uuid4())})
        if message.id in index:
            merged[index[message.id]] = message
            removed.discard(message.id)
        else:
            index[message.id] = len(merged)
            merged.append(message)
    return [m for m in merged if m.id not in removed]


def apply_update(values: dict, update: dict) -> None:
    for key, value in update.items():
        if key == "messages":
            values["messages"] = merge_messages(values.get("messages") or [], list(value))
        else:
            values[key] = value


def with_ids(messages: list[BaseMessage]) -> list[BaseMessage]:
    return merge_messages([], messages)


# ------------------------------------------------------------------- the run

Step = Callable[[dict, dict], Awaitable[dict | None]]
Route = Callable[[dict, dict], str]


class ThreadBusy(Exception):
    """Another run, still alive, holds the thread. Send to its inbox instead."""

    def __init__(self, run: RunInfo | None):
        super().__init__(f"thread is held by run {run.id if run else '?'}")
        self.run = run


class NothingToContinue(Exception):
    pass


class ThreadPaused(Exception):
    """The thread waits for the user's answer to a pause: deliveries can't start a run on it."""


class InvalidDelivery(ValueError):
    pass


def check_delivery(entry: dict) -> None:
    """A ``delivery`` entry is well-formed (SPEC §6.2), or :class:`InvalidDelivery`."""
    delivery = entry.get("delivery")
    if not isinstance(delivery, dict):
        raise InvalidDelivery("delivery must be an object")
    name = delivery.get("name")
    if not isinstance(name, str) or not name:
        raise InvalidDelivery("delivery.name must be a non-empty string")
    if not isinstance(delivery.get("content", ""), (str, list)):
        raise InvalidDelivery("delivery.content must be a string or a list of parts")
    if not isinstance(delivery.get("args", {}), dict):
        raise InvalidDelivery("delivery.args must be an object")
    if not isinstance(delivery.get("external", False), bool):
        raise InvalidDelivery("delivery.external must be a boolean")


class RunStopRequested(Exception):
    """Someone asked the run to stop (``request_stop``), possibly from another process."""


class RunLost(Exception):
    """Another run took the thread over; this one stops without writing more."""


# How often a run waiting for its jobs reads its thread's record (stop, inbox).
_WAIT_POLL_SECONDS = 3.0

# A run's saves tell it whether it still holds its thread and was asked to stop;
# it reads the thread's record itself only when no save told it for this long.
_HOLD_CHECK_SECONDS = 30.0

# A run whose end can't be recorded tries again after a wait that doubles up to this.
_END_RETRY_MAX_SECONDS = 5.0

# In the saved progress: the inbox entries the saved step read, until they leave the inbox.
INBOX_READ_KEY = "inbox_read"


def process_owner_id() -> str:
    """An owner id for this runtime: the host name and a fresh suffix."""
    return f"{socket.gethostname()}/{uuid.uuid4().hex[:12]}"


class _Drain:
    """Input that carries a finished run on with the messages left in its inbox."""


_DRAIN = _Drain()


class AgentRuntime:
    """Runs turns over a thread store; built by :func:`agentruntime.graph.create_agent_runtime`.

    Inputs: ``{"messages": [...], ...}`` starts a new turn (closing out
    whatever the previous run left unfinished); ``Resume(answer)`` answers the
    pending pause; ``None`` continues a run that failed, was stopped, died or
    was handed off at shutdown, from the step it was in: finished tool calls
    are kept, the rest run again.

    A run holds its thread (``ThreadStore.claim``) until it ends, and records
    how it ended: ``done``, ``paused``, ``failed`` (with the step and error) or
    ``stopped``. A thread held by a live run raises :class:`ThreadBusy`; a run
    whose runtime's lease expired (``start``) or that is older than the time
    limit is taken over. Messages sent to the thread's inbox while it runs are
    read between steps, and a run does not end ``done`` while its inbox holds
    any.
    """

    def __init__(
        self,
        *,
        threads: ThreadStore,
        steps: dict[str, Step],
        routes: dict[str, Route],
        start: str,
        max_steps: int,
        # ``(values, unfinished step, its progress, the input)``.
        on_new_turn: Callable[[dict, str | None, dict, dict], None],
        inbox_step: str | None = None,
        max_run_seconds: float | None = None,
        owner: str | None = None,
        lease_seconds: float = 30.0,
        # ``(values, config)`` after a run recorded ``done``: start the turn hooks.
        after_done: Callable[[dict, dict], None] | None = None,
        # The model serves one request at a time: side work waits for the runs (SPEC §22).
        shared_model: bool = False,
        # A side-work queue shared with other runtimes on the same model; default: this one's own.
        side_work: SideWork | None = None,
        # ``(values, config) -> bool``: sends a thread's next-turn prefix to the model (``prewarm``).
        prewarm: Callable[[dict, dict], Awaitable[bool]] | None = None,
        spend: Callable[[dict, dict], RunSpend | None] | None = None,
    ):
        self.threads = threads
        self._steps = steps
        self._routes = routes
        self._start = start
        self._max_steps = max_steps
        self._on_new_turn = on_new_turn
        self._inbox_step = inbox_step
        self._max_run_seconds = max_run_seconds
        self.owner_id: str = owner or process_owner_id()
        self._lease_seconds = lease_seconds
        self._lease_task: asyncio.Task | None = None
        self._shutting_down = False
        # Runs this process holds a claim for (claimed ahead, or running).
        self._active: set[str] = set()
        # Runs being driven here: a second driver for one of them is refused.
        self._running: set[str] = set()
        self._lease_ok = 0.0
        # Background jobs by thread (``agentruntime.jobs``).
        self._jobs: dict[str, Jobs] = {}
        self._after_done = after_done
        # Turn hooks still running (``detach``).
        self._detached: set[asyncio.Task] = set()
        self.side_work: SideWork | None = (
            (side_work or SideWork(lambda job, writer: self.detach(job, writer=writer)))
            if shared_model
            else None
        )
        self.gate: ModelGate | None = ModelGate() if shared_model else None
        self._prewarm = prewarm
        self._spend = spend

    async def prewarm(self, config: dict) -> bool:
        """Have the model cache the thread's prompt up to its next message, while the user
        writes it (SPEC §22). False when the host can't prewarm, the thread is busy or waits
        for an answer."""
        if self._prewarm is None:
            return False
        thread_id = _thread_id(config)
        run = await self.threads.run_of(thread_id)
        if run is not None and run.state == RUNNING and await self.alive(run):
            return False
        thread = await self.aget_state(config)
        if thread.pending is not None:
            return False
        if self.side_work is not None:
            self.side_work.enter(thread_id, turn=False)
        try:
            return await self._prewarm(thread.values, config)
        except Exception as exc:
            log.warning("prewarm thread=%s failed: %s", thread_id, exc)
            return False
        finally:
            if self.side_work is not None:
                self.side_work.leave()

    @property
    def step_names(self) -> frozenset[str]:
        return frozenset(self._steps)

    async def start(self) -> None:
        """Hold this runtime's lease: renewed every third of ``lease_seconds``.

        Other processes count this runtime's runs alive only while the lease
        holds; a runtime that dies stops renewing, and its runs can be taken
        over once the lease expires. One process per thread store needs none.
        """
        await self._renew_once()
        self._lease_task = asyncio.create_task(self._renew_lease())

    async def stop(self) -> None:
        """End the lease."""
        if self._lease_task is not None:
            self._lease_task.cancel()
            try:
                await self._lease_task
            except BaseException:
                pass
        try:
            await self.threads.end_lease(self.owner_id)
        except Exception:
            log.exception("lease: ending %s failed", self.owner_id)

    async def _renew_once(self) -> None:
        started = time.monotonic()
        await self.threads.renew_lease(self.owner_id, self._lease_seconds)
        self._lease_ok = started

    async def _renew_lease(self) -> None:
        while True:
            await asyncio.sleep(self._lease_seconds / 3)
            try:
                await self._renew_once()
            except Exception:
                log.exception("lease: renewing %s failed", self.owner_id)

    async def _fresh_lease(self) -> None:
        """Before claiming: renew now if the last renewal is half a lease old, so a
        runtime that could not renew does not start runs others see as dead."""
        if self._lease_task is None:
            return
        if time.monotonic() - self._lease_ok > self._lease_seconds / 2:
            await self._renew_once()

    async def orphans(self, limit: int = 100) -> list[tuple[str, RunInfo]]:
        """Other runtimes' running runs whose lease is gone: ``(thread_id, run)``."""
        return [
            (thread_id, run)
            for thread_id, run in await self.threads.orphans(limit)
            if run.owner != self.owner_id
        ]

    async def adopt(self, thread_id: str, run: RunInfo) -> RunInfo:
        """Hold the thread of ``run`` (gone with its runtime) here, as a takeover.

        A run its runtime handed off at shutdown is not counted as a takeover, and
        keeps its start, so its time limit still holds across handoffs.

        Running it on with input ``None`` and the same run id continues it from
        its step. Raises :class:`ThreadBusy` when another runtime adopted it first.
        """
        if run.owner == self.owner_id or run.id in self._running or run.id in self._active:
            raise ThreadBusy(run)
        # Reserved before any await: adopting it twice here adopts it once.
        self._active.add(run.id)
        try:
            return await self._adopt(thread_id, run)
        except BaseException:
            self._active.discard(run.id)
            raise

    async def _adopt(self, thread_id: str, run: RunInfo) -> RunInfo:
        await self._fresh_lease()
        adopted = RunInfo(
            id=run.id,
            owner=self.owner_id,
            state=RUNNING,
            started_at=run.started_at if run.handed_off else time.time(),
            step=run.step,
            takeovers=run.takeovers if run.handed_off else run.takeovers + 1,
            began=run.began,
        )
        current = await self.threads.run_of(thread_id)
        if (
            current is None
            or (current.id, current.owner, current.state) != (run.id, run.owner, RUNNING)
            or not await self.threads.claim(thread_id, adopted, replacing=run)
        ):
            raise ThreadBusy(current)
        log.warning(
            "run.adopt thread=%s run=%s from=%s takeovers=%d",
            thread_id,
            run.id,
            run.owner,
            adopted.takeovers,
        )
        return adopted

    @property
    def stopping(self) -> bool:
        return self._shutting_down

    def shutdown(self, wait_seconds: float = 10.0) -> Awaitable[None]:
        """Runs cancelled from now on are not ended: their records stay ``running``, for
        another runtime to adopt once this one's lease ends (:meth:`stop`).

        Awaiting the result gives the turn hooks still running up to
        ``wait_seconds``, then cancels the rest.
        """
        self._shutting_down = True

        async def wait() -> None:
            if await self.settled(wait_seconds):
                return
            left = [task for task in self._detached if not task.done()]
            log.warning("shutdown: cancelling %d turn hook(s) still running", len(left))
            if self.side_work is not None:
                self.side_work.cancel()
            for task in left:
                task.cancel()
            await asyncio.gather(*left, return_exceptions=True)

        return _Settling(wait)

    def detach(self, job: Callable[[], Awaitable], *, writer=None) -> asyncio.Task:
        """Run ``job()`` outside any run, tracked for :meth:`settled` and :meth:`shutdown`.

        What it streams goes to ``writer`` (dropped without one).
        """

        async def run() -> None:
            _writer.set(writer)
            _background.set(None)
            _run_local.set(None)
            _spend.set(None)
            _inbox.set(None)
            _step.set(None)
            _jobs.set(None)
            _stop_check.set(None)
            _side_work.set(None)
            _gate.set(None)
            _in_job.set(False)
            try:
                await job()
            except Exception:
                log.exception("turn hook failed")

        task = asyncio.ensure_future(run())
        self._detached.add(task)
        task.add_done_callback(self._detached.discard)
        return task

    async def settled(self, timeout: float | None = None) -> bool:
        """Wait for the turn hooks still running; False when ``timeout`` passed first."""
        deadline = None if timeout is None else time.monotonic() + timeout
        while self._detached or (self.side_work is not None and self.side_work.pending):
            left = None if deadline is None else max(0.0, deadline - time.monotonic())
            waiting = set(self._detached)
            drained = None
            if self.side_work is not None and self.side_work.pending:
                drained = asyncio.ensure_future(self.side_work.drained())
                waiting.add(drained)
            done, pending = await asyncio.wait(waiting, timeout=left)
            if drained is not None and not drained.done():
                drained.cancel()
            self._detached.difference_update(done)
            if pending:
                return False
        return True

    async def aget_state(self, config: dict) -> ThreadState:
        thread_id = _thread_id(config)
        with segment("checkpoint.load"):
            row = await self.threads.load(thread_id)
        if row is None:
            return ThreadState(values={"messages": []})
        document, version = row
        check_format(document)
        pending = document.get("pending")
        nxt = document.get("next")
        progress = document.get("progress") or {}
        return ThreadState(
            values=decode(document["values"]),
            pending=PendingPause(step=nxt, progress=progress, **pending) if pending else None,
            version=version,
            next=nxt,
            progress=progress,
            answers=document.get("answers") or {},
        )

    async def run_of(self, config: dict) -> RunInfo | None:
        """The run holding the thread, or how the last one ended."""
        return await self.threads.run_of(_thread_id(config))

    async def waiting_for(self, config: dict) -> list[dict]:
        """The background jobs the thread's live run waits for after its reply."""
        if not await self.alive(await self.run_of(config)):
            return []
        thread = await self.aget_state(config)
        if thread.next and thread.next != END:
            return []
        return list(thread.values.get("jobs") or [])

    def past_time_limit(self, run: RunInfo) -> bool:
        """``run`` started longer ago than the time limit allows (plus a minute)."""
        return bool(
            self._max_run_seconds and time.time() - run.started_at > self._max_run_seconds + 60
        )

    async def alive(self, run: RunInfo | None) -> bool:
        """``run`` is running in a process that still exists, within the time limit."""
        if run is None or run.state != RUNNING:
            return False
        if self.past_time_limit(run):
            return False
        if run.owner == self.owner_id:
            return run.id in self._active
        return await self.threads.lease_alive(run.owner)

    async def release(
        self,
        config: dict,
        run_id: str,
        *,
        state: str = STOPPED,
        error: str | None = None,
        from_states: tuple[str, ...] = (RUNNING,),
        owner: str | None = None,
    ) -> bool:
        """End ``run_id``'s hold on the thread if its record is in ``from_states``.

        For a run claimed ahead of time that never ran (or whose driver gave
        up): without it, the thread would look busy until the time limit. With
        ``from_states=(PAUSED,)`` it stops a run that waits for an answer. A
        running run is ended only while ``owner`` (default: this runtime) holds
        it, so a runtime cleaning up never ends a run another one took over.
        """
        if run_id in self._running:
            # Its driver here records how it ends.
            return False
        thread_id = _thread_id(config)
        self._active.discard(run_id)
        current = await self.threads.run_of(thread_id)
        if current is None or current.id != run_id or current.state not in from_states:
            return False
        if current.state == RUNNING and current.owner != (owner or self.owner_id):
            return False
        log.warning(
            "run.release thread=%s run=%s state=%s error=%s", thread_id, run_id, state, error
        )
        return await self._end(thread_id, current, state, step=current.step, error=error)

    async def request_stop(self, config: dict, run_id: str) -> bool:
        """Ask ``run_id`` to stop, wherever it runs; it stops before its next step."""
        thread_id = _thread_id(config)
        asked = await self.threads.request_stop(thread_id, run_id)
        self._wake(thread_id)
        return asked

    async def send(self, config: dict, entry: dict) -> RunInfo | None:
        """Put a user message in the inbox of the live run; None when no live run holds it.

        ``entry`` is ``{"id", "message", ...}``; the run delivers it between steps.
        """
        if "delivery" in entry:
            check_delivery(entry)
        thread_id = _thread_id(config)
        run = await self.threads.run_of(thread_id)
        if not await self.alive(run):
            return None
        queued = await self.threads.enqueue(thread_id, entry, run.id)
        self._wake(thread_id)
        return queued

    def _wake(self, thread_id: str) -> None:
        """A run here that waits for its jobs looks at its thread now."""
        jobs = self._jobs.get(thread_id)
        if jobs is not None:
            jobs.changed.set()

    async def ainvoke(self, input: dict | Resume | None, config: dict) -> dict:
        """Run a turn, resume or continue one, to its end or its next pause; returns the values."""
        with profile_turn() as profile:
            run, thread = await self._begin(input, config)
            if run is None:
                return thread.values
            return (await self._timed_run(input, config, run, thread, profile)).values

    async def astream(
        self, input: dict | Resume | None, config: dict
    ) -> AsyncIterator[tuple[str, Any]]:
        """Run like :meth:`ainvoke`, yielding ``("token", text)`` and ``("custom", event)``."""
        with profile_turn() as profile:
            try:
                run, thread = await self._begin(input, config)
            except ThreadBusy:
                raise  # not a stale connection: retrying would not help
            except Exception as exc:
                # Nothing ran yet, so the caller may safely retry (stale pooled connection).
                exc.before_run = True
                raise
            if run is None:
                return
            queue: asyncio.Queue = asyncio.Queue()
            done = object()

            async def go() -> None:
                token = _writer.set(lambda kind, payload: queue.put_nowait((kind, payload)))
                try:
                    await self._timed_run(input, config, run, thread, profile)
                finally:
                    _writer.reset(token)
                    queue.put_nowait(done)

            task = asyncio.create_task(go())
            try:
                while True:
                    item = await queue.get()
                    if item is done:
                        break
                    yield item
                await task
            finally:
                if not task.done():
                    task.cancel()
                    try:
                        await task
                    except BaseException:
                        pass

    async def claim(self, config: dict, run_id: str) -> RunInfo:
        """Hold the thread for ``run_id`` ahead of running it.

        Messages sent from then on go to its inbox. Running it later with the
        same ``run_id`` keeps the claim. Raises :class:`ThreadBusy` when a live
        run holds the thread; takes it over from one that is gone.
        """
        if run_id in self._running or run_id in self._active:
            # Claimed here already: a second claim would let two callers drive it.
            raise ThreadBusy(await self.threads.run_of(_thread_id(config)))
        return await self._claim(config, run_id)

    async def _claim(
        self, config: dict, run_id: str, *, began: bool = False, started_at: float | None = None
    ) -> RunInfo:
        thread_id = _thread_id(config)
        await self._fresh_lease()
        run = RunInfo(
            id=run_id,
            owner=self.owner_id,
            state=RUNNING,
            started_at=started_at or time.time(),
            began=began,
        )
        self._active.add(run.id)
        try:
            # Usually nobody runs the thread: claim straight away, read only if refused.
            if not await self.threads.claim(thread_id, run):
                await self._take_over(thread_id, run)
        except BaseException:
            self._active.discard(run.id)
            raise
        return run

    async def _take_over(self, thread_id: str, run: RunInfo) -> None:
        """Claim the thread for ``run`` from a run that is gone; ThreadBusy when it is alive."""
        current = await self.threads.run_of(thread_id)
        replacing = None
        if current and current.state == RUNNING:
            if await self.alive(current):
                raise ThreadBusy(current)
            replacing = current
            log.warning(
                "run.takeover thread=%s run=%s from=%s owner=%s step=%s age_s=%d",
                thread_id,
                run.id,
                current.id,
                current.owner,
                current.step,
                time.time() - current.started_at,
            )
        if not await self.threads.claim(thread_id, run, replacing=replacing):
            raise ThreadBusy(await self.threads.run_of(thread_id))

    async def _begin(self, input, config: dict) -> tuple[RunInfo | None, ThreadState]:
        """Claim the thread for this run, taking it over from a run that is gone.

        A resume needs a pause and a continuation something unfinished: these are
        checked before claiming, so a stray one leaves the thread's record as it
        was. Continuing a thread with nothing unfinished claims nothing (``None``),
        unless this runtime already holds it for this run: then the run ends.
        """
        thread_id = _thread_id(config)
        configurable = (config or {}).get("configurable") or {}
        run_id = str(configurable.get("run_id") or uuid.uuid4())
        if isinstance(input, Resume) or input is None:
            thread = await self.aget_state(config)
            if isinstance(input, Resume) and thread.pending is None:
                raise NothingToResume(f"thread {thread_id} has no pending pause")
            if input is None and thread.pending is not None:
                held = await self._held_here(thread_id, run_id)
                if held is not None:
                    await self._end(thread_id, held, PAUSED, step=thread.next)
                    self._active.discard(run_id)
                raise NothingToContinue(f"thread {thread_id} is waiting for an answer")
            if (
                input is None
                and (not thread.next or thread.next == END)
                and not thread.values.get("jobs")
                and await self._held_here(thread_id, run_id) is None
            ):
                return None, thread
        elif isinstance(input, dict) and "deliveries" in input:
            for entry in input["deliveries"]:
                check_delivery(entry)
            if (await self.aget_state(config)).pending is not None:
                raise ThreadPaused(f"thread {thread_id} is waiting for an answer")
        # Reserved before any await: a second driver of this run here is refused.
        if run_id in self._running:
            raise ThreadBusy(await self.threads.run_of(thread_id))
        self._running.add(run_id)
        try:
            held = await self._recorded_here(thread_id, run_id)
            run = await self._claim(
                config, run_id, began=True, started_at=held.started_at if held else None
            )
        except BaseException:
            self._running.discard(run_id)
            raise
        try:
            thread = await self.aget_state(config)
        except BaseException:
            self._active.discard(run.id)
            self._running.discard(run.id)
            await self._end(thread_id, run, FAILED, error="loading the thread failed")
            raise
        log.info(
            "run.start thread=%s run=%s kind=%s next=%s owner=%s",
            thread_id,
            run.id,
            _kind(input),
            thread.next,
            run.owner,
        )
        return run, thread

    async def _recorded_here(self, thread_id: str, run_id: str) -> RunInfo | None:
        """The thread's record, when it says ``run_id`` is running in this runtime."""
        run = await self.threads.run_of(thread_id)
        mine = run and (run.id, run.owner, run.state) == (run_id, self.owner_id, RUNNING)
        return run if mine else None

    async def _held_here(self, thread_id: str, run_id: str) -> RunInfo | None:
        """The record of ``run_id``, claimed or adopted by this runtime and not being driven."""
        if run_id in self._running:
            return None
        return await self._recorded_here(thread_id, run_id)

    async def _end(
        self,
        thread_id: str,
        run: RunInfo,
        state: str,
        *,
        step: str | None = None,
        error: str | None = None,
    ) -> bool:
        ended = replace(run, state=state, ended_at=time.time(), step=step, error=error)
        try:
            return await self.threads.end(thread_id, ended)
        except Exception:
            log.exception("run.end thread=%s run=%s: recording %s failed", thread_id, run.id, state)
            return False

    async def _hand_off(self, thread_id: str, run: RunInfo, step: str | None) -> None:
        try:
            await self.threads.end(thread_id, replace(run, step=step, handed_off=True))
        except Exception:
            log.exception("run.handoff thread=%s run=%s: recording it failed", thread_id, run.id)

    async def _timed_run(
        self,
        input,
        config: dict,
        run: RunInfo,
        thread: ThreadState,
        profile: TurnProfile,
    ) -> ThreadState:
        """``_run`` within the time limit, how it ended recorded on the thread, then one
        ``run_timing`` log line and event for it."""
        thread_id = _thread_id(config)
        # ``checked`` 0: the first step checks for a stop asked before the run began.
        where: dict = {"step": None, "run": run, "checked": 0.0, "writes_seen": 0}
        outcome = "error"
        jobs: set[asyncio.Task] = set()
        token = _background.set(jobs)
        # Unknown at the start: the first drain reads the inbox.
        inbox_token = _inbox.set({"waiting": True, "owner": run.owner, "read": []})
        local = {"resumed": isinstance(input, Resume)}
        local_token = _run_local.set(local)
        spend = (
            self._spend(config.get("configurable") or {}, local)
            if self._spend is not None and _spend.get() is None
            else None
        )
        spend_token = _spend.set(spend) if spend is not None else None
        self._forget_old_jobs()
        open_jobs = self._jobs.setdefault(thread_id, Jobs())
        open_jobs.ended_at = None
        open_jobs.adopt(listed_jobs(thread.values, thread.progress))
        open_jobs.attach(_writer.get())
        jobs_token = _jobs.set(open_jobs)

        outer_check = _stop_check.get()

        async def stop_check() -> None:
            if outer_check is not None:
                await outer_check()
            current, _ = await self.threads.watch(thread_id)
            if current is not None and current.id == run.id and current.stop:
                raise RunStopRequested(f"run {run.id} was asked to stop")

        stop_token = _stop_check.set(stop_check)
        if self.side_work is not None:
            self.side_work.enter(thread_id)
        # A task's runtime inside a run keeps the caller's gate: the model is the same.
        side_token = _side_work.set(_side_work.get() or self.side_work)
        gate_token = _gate.set(_gate.get() or self.gate)
        limit = asyncio.timeout(
            max(0.0, run.started_at + self._max_run_seconds - time.time())
            if self._max_run_seconds
            else None
        )
        retry_in = 0.0
        try:
            async with limit:
                result = await self._run(input, config, thread, where)
                while not result.pending:
                    # Background jobs report on this run's stream; the run is not over before them.
                    with segment("background"):
                        await _await_background(jobs)
                    if result.values.get("jobs"):
                        await self._wait_for_news(
                            thread_id, config, run, result.values, open_jobs, limit
                        )
                        _inbox.get()["waiting"] = True
                        result = await self._run(_DRAIN, config, result, where)
                        continue
                    if await self._end(thread_id, run, DONE):
                        self._done(result.values, config)
                        break
                    await self._still_held(thread_id, run)
                    # Messages arrived as the run finished: carry on with them.
                    _inbox.get()["waiting"] = True
                    answered = result.version
                    result = await self._run(_DRAIN, config, result, where)
                    if result.version > answered:
                        retry_in = 0.0
                    else:
                        retry_in = min(_END_RETRY_MAX_SECONDS, retry_in * 2 or 0.05)
                        await wait_unless_stopped(retry_in)
            if result.pending:
                with segment("background"):
                    await _await_background(jobs)
                await self._end(thread_id, run, PAUSED, step=result.next)
            outcome = "paused" if result.pending else "finished"
            log.info("run.end thread=%s run=%s state=%s", thread_id, run.id, outcome)
            return result
        except RunStopRequested:
            outcome = STOPPED
            await self._end(thread_id, run, STOPPED, step=where["step"])
            log.warning("run.end thread=%s run=%s state=stopped (requested)", thread_id, run.id)
            raise
        except RunLost:
            outcome = "lost"
            log.error("run.lost thread=%s run=%s: another run took the thread", thread_id, run.id)
            raise
        except asyncio.CancelledError:
            if self._shutting_down:
                outcome = "handed_off"
                await asyncio.shield(self._hand_off(thread_id, run, where["step"]))
                log.warning(
                    "run.handoff thread=%s run=%s step=%s", thread_id, run.id, where["step"]
                )
                raise
            outcome = STOPPED
            await asyncio.shield(self._end(thread_id, run, STOPPED, step=where["step"]))
            log.warning(
                "run.end thread=%s run=%s state=stopped step=%s", thread_id, run.id, where["step"]
            )
            raise
        except BaseException as exc:
            timed_out = isinstance(exc, TimeoutError) and limit.expired()
            if timed_out:
                exc = RunTimedOut(f"the run took longer than {self._max_run_seconds} s")
            error = f"{type(exc).__name__}: {exc}" if str(exc) else type(exc).__name__
            await self._end(thread_id, run, FAILED, step=where["step"], error=error[:500])
            log.error(
                "run.end thread=%s run=%s state=failed step=%s error=%s",
                thread_id,
                run.id,
                where["step"],
                error[:500],
                exc_info=not timed_out,
            )
            if timed_out:
                raise exc from None
            raise
        finally:
            self._active.discard(run.id)
            self._running.discard(run.id)
            _inbox.reset(inbox_token)
            _run_local.reset(local_token)
            if spend_token is not None:
                _spend.reset(spend_token)
            _background.reset(token)
            _jobs.reset(jobs_token)
            _stop_check.reset(stop_token)
            # Jobs live inside their run; the reasons they stopped wait for the next run here.
            open_jobs.stop(STOP_REASONS.get(outcome, STOPPED_WITH_RUN))
            open_jobs.attach(None)
            open_jobs.ended_at = time.monotonic()
            if (outcome in ("finished", "lost") or not open_jobs.finished) and self._jobs.get(
                thread_id
            ) is open_jobs:
                del self._jobs[thread_id]
            with segment("background"):
                await _await_background(jobs)
            report = {"kind": _kind(input), "outcome": outcome, **profile.report()}
            log.info(
                "run_timing thread=%s run=%s %s",
                thread_id,
                run.id,
                json.dumps(report, separators=(",", ":"), default=str),
            )
            write("custom", {"type": "run_timing", **report})
            _side_work.reset(side_token)
            _gate.reset(gate_token)
            if self.side_work is not None:
                self.side_work.leave()

    def _done(self, values: dict, config: dict) -> None:
        if self._after_done is None:
            return
        try:
            self._after_done(values, config)
        except Exception:
            log.exception("starting the turn hooks failed")

    async def _run(self, input, config: dict, thread: ThreadState, where: dict) -> ThreadState:
        thread_id = _thread_id(config)
        values = thread.values
        unsaved = False
        holder = where["run"]
        saver = _Saver(self.threads, thread_id, thread.version, holder.id, holder.owner)
        inbox = _inbox.get()
        jobs = _jobs.get()
        await self._drop_from_inbox(thread_id, holder, thread.progress.pop(INBOX_READ_KEY, None))

        if isinstance(input, Resume):
            pending = thread.pending
            if pending is None:
                raise NothingToResume(f"thread {thread_id} has no pending pause")
            pending.answers.setdefault(pending.scope, []).append(input.value)
            step, answers, progress = pending.step, pending.answers, pending.progress
            unsaved = True
        elif input is None:
            if thread.pending is not None:
                raise NothingToContinue(f"thread {thread_id} is waiting for an answer")
            if not thread.next or thread.next == END:
                return thread
            step, answers, progress = thread.next, thread.answers, thread.progress
        elif input is _DRAIN:
            step, answers, progress = self._inbox_step or self._start, {}, {}
        else:
            unfinished = thread.next if thread.next not in (None, END) else None
            self._on_new_turn(values, unfinished, thread.progress, input)
            apply_update(values, input)
            step, answers, progress = self._start, {}, {}
            unsaved = True

        taken = 0
        try:
            if unsaved:
                saver.save(values, step, progress, answers=answers)
                await saver.flush()
                unsaved = False
            while step != END:
                if taken >= self._max_steps:
                    raise StepLimitReached(f"run stopped after {taken} steps")
                if step == self._inbox_step:
                    # The step before's save reports the inbox: wait for it, so a
                    # message sent during that step is delivered now.
                    await saver.flush()
                await self._check_hold(thread_id, where, saver)
                where["step"] = step
                inbox["read"] = []
                run = _StepRun(step, answers, progress)
                run.save_progress = lambda run=run: saver.save_progress(run.name, run.progress)
                token = _step.set(run)
                started = time.perf_counter()
                try:
                    with span("engine.step", step=step, **_trace_ids(config)):
                        update = await self._steps[step](
                            {**values, "remaining_steps": self._max_steps - taken}, config
                        )
                except Pause as pause:
                    pending = PendingPause(step, pause.scope, pause.value, answers, run.progress)
                    saver.save(values, step, run.progress, pending)
                    await saver.flush()
                    return ThreadState(values, pending, saver.version, step, run.progress)
                finally:
                    _step.reset(token)
                    elapsed = time.perf_counter() - started
                    record_step(step, elapsed)
                    log.debug("step thread=%s step=%s ms=%d", thread_id, step, int(elapsed * 1000))
                read, handed = inbox["read"], bool(jobs.handed)
                changed = (
                    _changes(values, update or {})
                    or bool(run.progress or answers or read)
                    or handed
                )
                answers, progress = {}, {}
                apply_update(values, update or {})
                taken += 1
                step = self._routes[step](values, config)
                # A step that changed nothing is safe to run again: no save for it.
                if changed:
                    saver.save(values, step, {INBOX_READ_KEY: read} if read else {})
                if read or handed:
                    await saver.flush()
                    jobs.settle()
                    await self._drop_from_inbox(thread_id, holder, read)
            await saver.flush()
            return ThreadState(values, None, saver.version, END)
        except BaseException:
            # Whatever the steps finished, and the input if it wasn't saved yet, is
            # saved before the run reports its failure.
            jobs.take_back()
            try:
                if unsaved:
                    saver.save(values, step, progress, answers=answers)
                await asyncio.shield(saver.flush())
            except BaseException:
                log.exception("run thread=%s: saving after a failure failed", thread_id)
            raise

    async def _drop_from_inbox(self, thread_id: str, run: RunInfo, keys: list[str] | None) -> None:
        """Take saved messages out of the inbox."""
        drop = getattr(self.threads, "drop_from_inbox", None)
        if not keys or drop is None:
            return
        if await drop(thread_id, keys, run.id, run.owner):
            _inbox.get()["waiting"] = True

    def _forget_old_jobs(self) -> None:
        now = time.monotonic()
        for thread_id, jobs in list(self._jobs.items()):
            if jobs.ended_at is not None and jobs.stale(now):
                del self._jobs[thread_id]

    async def _wait_for_news(
        self,
        thread_id: str,
        config: dict,
        run: RunInfo,
        values: dict,
        jobs: Jobs,
        limit: asyncio.Timeout,
    ) -> None:
        """After the reply: wait until one of the thread's jobs ends, a message arrives
        or the run is asked to stop. The run's time limit counts from the last
        renewal, and its wrap-up clock from the news."""
        listed = [{"id": j.get("id"), "name": j.get("name")} for j in values.get("jobs") or []]
        ids = {j["id"] for j in listed}
        jobs.adopt(listed)
        if not any(f.id in ids for f in jobs.finished):
            write("custom", {"type": "jobs_waiting", "jobs": listed})
        renewed = await self._renew(thread_id, run, limit)
        poll = _WAIT_POLL_SECONDS
        if self._max_run_seconds:
            poll = min(poll, self._max_run_seconds / 4)
        with segment("waiting"):
            while not any(f.id in ids for f in jobs.finished):
                try:
                    await asyncio.wait_for(jobs.changed.wait(), poll)
                except TimeoutError:
                    pass
                jobs.changed.clear()
                current, inbox = await self.threads.watch(thread_id)
                if current is None or current.id != run.id or current.owner != run.owner:
                    raise RunLost(f"thread {thread_id} is now held by another run")
                if current.stop:
                    raise RunStopRequested(f"run {current.id} was asked to stop")
                if inbox:
                    break
                if self._max_run_seconds and time.time() - renewed > self._max_run_seconds / 2:
                    renewed = await self._renew(thread_id, run, limit)
        now = await self._renew(thread_id, run, limit)
        configurable = config.get("configurable") or {}
        if "run_started_at" in configurable:
            configurable["run_started_at"] = now

    async def _renew(self, thread_id: str, run: RunInfo, limit: asyncio.Timeout) -> float:
        """The run's age, which others judge it alive by, and its time limit count from now."""
        now = time.time()
        if not await self.threads.renew_run(thread_id, replace(run, started_at=now)):
            raise RunLost(f"thread {thread_id} is now held by another run")
        run.started_at = now
        if self._max_run_seconds:
            limit.reschedule(asyncio.get_running_loop().time() + self._max_run_seconds)
        return now

    async def _still_held(self, thread_id: str, run: RunInfo) -> RunInfo:
        """The thread's record, as long as ``run`` (that id, on that runtime) holds it."""
        current = await self.threads.run_of(thread_id)
        if current is None or current.id != run.id or current.owner != run.owner:
            raise RunLost(f"thread {thread_id} is now held by {current.owner if current else None}")
        return current

    async def _check_hold(self, thread_id: str, where: dict, saver: _Saver) -> None:
        """Between steps: still ours, and nobody asked us to stop?

        The run's own saves report both; the thread's record is read only when
        a save was refused, at the run's first step (a stop asked before it
        began), and when no save reported for ``_HOLD_CHECK_SECONDS``.
        """
        run = where["run"]
        if saver.stop:
            raise RunStopRequested(f"run {run.id} was asked to stop")
        if saver.written > where["writes_seen"]:
            where["writes_seen"] = saver.written
            where["checked"] = time.monotonic()
        stale = time.monotonic() - where["checked"] >= _HOLD_CHECK_SECONDS
        if not (saver.refused or stale):
            return
        where["checked"] = time.monotonic()
        current = await self._still_held(thread_id, run)
        if current.stop:
            raise RunStopRequested(f"run {run.id} was asked to stop")


def _changes(values: dict, update: dict) -> bool:
    """``update`` would change ``values``."""
    missing = object()
    return any(
        (bool(v) if k == "messages" else values.get(k, missing) != v) for k, v in update.items()
    )


class RunTimedOut(Exception):
    """The run passed ``EngineLimits.max_run_seconds``."""


def _kind(input) -> str:
    if isinstance(input, Resume):
        return "resume"
    return "continue" if input is None else "turn"


class _Saver:
    """Writes the thread in the background, newest state wins.

    A full save carries the values; a progress save only the running step's
    progress (the values cannot change while a step runs), so a long history
    is not re-sent after every finished tool call. While a write is in flight
    newer snapshots replace queued older ones — each holds the whole state.
    ``flush`` waits until everything queued is written and re-raises a
    failed write.
    """

    def __init__(
        self,
        threads: ThreadStore,
        thread_id: str,
        version: int,
        run_id: str | None = None,
        owner: str | None = None,
    ):
        self._threads = threads
        self._thread_id = thread_id
        self._run_id = run_id
        self._owner = owner
        self.version = version
        self._encoded: dict = {}
        self._full: tuple[str, int] | None = None
        self._progress: tuple[str, str, int] | None = None
        self._writer: asyncio.Task | None = None
        self._error: BaseException | None = None
        # From the latest write: refused, a stop asked for; ``inbox`` is the run's
        # inbox hint (see ``inbox_waiting``).
        self.refused = False
        self.stop = False
        self.written = 0
        self.inbox: dict | None = _inbox.get()

    def save(
        self,
        values: dict,
        next_step: str,
        progress: dict,
        pending: PendingPause | None = None,
        *,
        answers: dict | None = None,
    ) -> None:
        self.version += 1
        # Dumped now: the JSON text is the snapshot (the step keeps adding to
        # its progress) and the check that everything in it is JSON.
        document = json.dumps(
            {
                "format": FORMAT,
                "values": encode(values, self._encoded),
                "next": next_step,
                "progress": progress,
                "answers": answers or {},
                "pending": (
                    {"scope": pending.scope, "value": pending.value, "answers": pending.answers}
                    if pending
                    else None
                ),
            }
        )
        self._full, self._progress = (document, self.version), None
        self._start()

    def save_progress(self, next_step: str, progress: dict) -> None:
        self.version += 1
        self._progress = (json.dumps(progress), next_step, self.version)
        self._start()

    def _start(self) -> None:
        if self._writer is None or self._writer.done():
            self._writer = asyncio.ensure_future(self._write())

    async def _write(self) -> None:
        try:
            while self._full or self._progress:
                if self._full:
                    document, version = self._full
                    self._full = None
                    with segment("checkpoint.save"):
                        signals = await self._threads.save(
                            self._thread_id, document, version, self._run_id, self._owner
                        )
                else:
                    progress, next_step, version = self._progress
                    self._progress = None
                    with segment("checkpoint.save"):
                        signals = await self._threads.save_progress(
                            self._thread_id, progress, next_step, version, self._run_id, self._owner
                        )
                self._note(signals)
        except Exception as exc:
            self._error = exc
            raise

    def _note(self, signals: RunSignals | None) -> None:
        """What the write learned: refused (another run may hold the thread),
        messages in the inbox, a stop asked for."""
        self.written += 1
        self.refused = signals is None
        if signals is not None:
            self.stop = self.stop or signals.stop
            if signals.inbox and self.inbox is not None:
                self.inbox["waiting"] = True

    async def flush(self) -> None:
        """Wait until everything queued is written. A cancelled caller stops
        waiting, but the write in flight goes on: cancelling it would lose the step."""
        if (self._full or self._progress) and self._error is None:
            self._start()
        while self._writer is not None and not self._writer.done():
            try:
                await asyncio.shield(self._writer)
            except asyncio.CancelledError:
                if self._writer.done():
                    break
                raise
            except Exception:
                break
        if self._error is not None:
            raise self._error


def _trace_ids(config: dict) -> dict[str, str]:
    configurable = (config or {}).get("configurable") or {}
    return {k: str(configurable.get(k) or "") for k in ("thread_id", "run_id", "session_id")}


def _thread_id(config: dict) -> str:
    thread_id = ((config or {}).get("configurable") or {}).get("thread_id")
    if not thread_id:
        raise ValueError('config["configurable"]["thread_id"] is required')
    return str(thread_id)
