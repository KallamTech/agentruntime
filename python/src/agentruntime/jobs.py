"""Background jobs: tool calls that run while the agent carries on.

A call of a ``ToolPolicy.background`` tool returns at once with the job's id.
The job runs in this process; when it ends, its result reaches the agent as a
message at the next step that reads the inbox, or wakes the run that waits for
it. A run with open jobs does not end: after its reply it waits for a job to
end or for a message, and answers either.

Jobs live inside their run: a run that ends without them (it paused, failed,
was stopped or taken over) stops them. The thread lists its open jobs
(``state["jobs"]``); the next run tells the agent how each one ended, here
from this process's record of it, or, when another process runs the thread,
as stopped with its run.
"""

from __future__ import annotations

import asyncio
import logging
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable

log = logging.getLogger(__name__)

STARTED = (
    "Started as background job {id}. Its result will arrive as a message when it ends; "
    "carry on meanwhile. Tell the user it is running. Don't call it again or wait for it."
)
STOPPED_WITH_RUN = (
    "It stopped before it finished, when the run it belonged to ended. "
    "Start it again if it is still needed."
)
# Why a run's jobs stop when the run ends without them, by how it ended.
STOP_REASONS = {
    "paused": "It stopped when the chat paused for the user's answer. "
    "Start it again if it is still needed.",
    "stopped": "The user stopped it.",
}
# How long the reasons of stopped jobs are kept for the thread's next run here.
_KEEP_SECONDS = 3600.0


@dataclass
class Finished:
    id: str
    name: str
    content: Any
    errored: bool
    sources: list = field(default_factory=list)
    content_seen: bool = False


@dataclass
class _Running:
    name: str
    task: asyncio.Task


class Jobs:
    """The jobs of one thread in this process."""

    def __init__(self) -> None:
        self.running: dict[str, _Running] = {}
        self.finished: list[Finished] = []
        # Taken by the running step, whose result isn't saved yet.
        self.handed: list[Finished] = []
        # Set when a job ends or a message arrives here for the thread's run.
        self.changed = asyncio.Event()
        self.ended_at: float | None = None
        self._writer: Callable[[str, Any], None] | None = None
        self._stopping: set[asyncio.Task] = set()

    def start(
        self,
        job_id: str,
        name: str,
        run: Callable[[], Awaitable[Any]],
        *,
        seconds: float,
        stall_seconds: float | None,
        sources: Callable[[], list],
        tainted: bool,
    ) -> None:
        task = asyncio.create_task(
            self._run(job_id, name, run, seconds, stall_seconds, sources, tainted)
        )
        self.running[job_id] = _Running(name, task)

    async def _run(self, job_id, name, run, seconds, stall_seconds, sources, tainted) -> None:
        from agentruntime.runtime import (
            Pause,
            ToolStalled,
            _background,
            _step,
            _StepRun,
            _writer,
            watch_progress,
        )
        from agentruntime.side_work import _in_job

        # The job's own events stay out of the client's stream; its usage is billed.
        _writer.set(self._forward)
        _background.set(None)
        _in_job.set(True)
        step = _StepRun("job", {}, {})
        _step.set(step)
        try:
            async with asyncio.timeout(seconds):
                content, errored = await watch_progress(run(), stall_seconds), False
        except asyncio.CancelledError:
            raise
        except Pause:
            content, errored = "It needed to ask the user, which a background job cannot.", True
        except ToolStalled:
            content = f"It showed no progress for {stall_seconds / 60:.0f} minutes and was stopped."
            errored = True
        except TimeoutError:
            content = f"It ran longer than {seconds / 60:.0f} minutes and was stopped."
            errored = True
        except BaseException as exc:
            log.exception("job %s (%s) failed", job_id, name)
            content, errored = f"Error executing {name}: {exc}", True
        self._finish(
            Finished(
                job_id,
                name,
                content,
                errored,
                sources(),
                tainted or bool(step.progress.get("content_seen")),
            )
        )

    def _finish(self, done: Finished) -> None:
        if self.running.pop(done.id, None) is None:
            return
        self.finished.append(done)
        self.changed.set()
        log.info("job %s (%s) ended errored=%s", done.id, done.name, done.errored)

    def _forward(self, kind: str, payload: Any) -> None:
        if kind != "custom" or not isinstance(payload, dict) or payload.get("type") != "usage":
            return
        if self._writer is not None:
            self._writer(kind, payload)

    def attach(self, writer: Callable[[str, Any], None] | None) -> None:
        """Usage of jobs reaches ``writer``, the stream of the run they belong to."""
        self._writer = writer

    def adopt(self, listed: list[dict]) -> None:
        """Jobs the thread lists that this process doesn't hold stopped with their run."""
        known = set(self.running) | {f.id for f in self.finished}
        for job in listed:
            if job.get("id") not in known:
                self.finished.append(
                    Finished(job["id"], job.get("name", "?"), STOPPED_WITH_RUN, True)
                )

    def take(self, listed: list[dict]) -> list[Finished]:
        """The ended jobs the thread lists; ended jobs it doesn't list are dropped."""
        ids = {job.get("id") for job in listed}
        mine = [f for f in self.finished if f.id in ids]
        self.finished = []
        self.handed = mine
        self.changed.clear()
        return mine

    def settle(self) -> None:
        """The step that took jobs is saved."""
        self.handed = []

    def take_back(self) -> None:
        """The step that took jobs wasn't saved: they wait to be taken again."""
        self.finished = [*self.handed, *self.finished]
        self.handed = []

    def drop(self, job_id: str) -> bool:
        """Stop the job without reporting it; whether it was open here."""
        job = self.running.pop(job_id, None)
        if job is not None:
            job.task.cancel()
            self._stopping.add(job.task)
            job.task.add_done_callback(self._stopping.discard)
            log.info("job %s (%s) dropped", job_id, job.name)
            return True
        kept = [f for f in self.finished if f.id != job_id]
        dropped = len(kept) < len(self.finished)
        self.finished = kept
        return dropped

    def stop(self, reason: str) -> None:
        """Stop the running jobs; each ends as failed with ``reason``."""
        for job_id, job in list(self.running.items()):
            job.task.cancel()
            self._stopping.add(job.task)
            job.task.add_done_callback(self._stopping.discard)
            self._finish(Finished(job_id, job.name, reason, True))

    def stale(self, now: float) -> bool:
        """Nothing runs, and the reasons kept for the next run are old."""
        return not self.running and (
            not self.finished or (self.ended_at is not None and now - self.ended_at > _KEEP_SECONDS)
        )


# The jobs of the thread the current run works on.
_jobs: ContextVar[Jobs | None] = ContextVar("agentruntime_jobs", default=None)


def current_jobs() -> Jobs | None:
    return _jobs.get()


def detached(background: frozenset[str], tool: Any, args: Any) -> bool:
    """Whether this call runs as a background job: always, unless the tool takes a
    ``background`` argument, which then decides."""
    if tool is None or tool.name not in background or current_jobs() is None:
        return False
    if "background" in (getattr(tool, "args", None) or {}):
        return isinstance(args, dict) and args.get("background") is True
    return True


def listed_jobs(values: dict, progress: dict | None) -> list[dict]:
    """The thread's open jobs, with those its unfinished step started, less those it stopped."""
    progress = progress or {}
    stopped = set(progress.get("stopped_jobs") or [])
    return [
        job
        for job in [*(values.get("jobs") or []), *(progress.get("jobs") or [])]
        if job.get("id") not in stopped
    ]


def delivered_message(done: Finished, label: str | None = None) -> Any:
    """The content of the result that hands ``done`` to the agent; ``label`` says what it did."""
    head = "\n".join(
        line
        for line in (
            f"[Background job {done.id} ({done.name}) {'failed' if done.errored else 'finished'}]",
            f"The job: {label}" if label else "",
            "The user can't see this result. Reply to them now with what they asked of this "
            "job; don't point them to it. Use it as it is: search or read again only for what "
            "it says is missing or what looks wrong.",
        )
        if line
    )
    if isinstance(done.content, list):
        return [{"type": "text", "text": head}, *done.content]
    return f"{head}\n\n{done.content}"
