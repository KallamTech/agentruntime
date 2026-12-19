"""Where a turn's time goes: model, tools, host calls, or the engine itself.

The runtime profiles every run itself and reports it as one ``run_timing``
log line and event (:meth:`TurnProfile.report`). Steps (and the threads and
tasks they start) inherit the context, so every :func:`segment` inside the run
adds to the same :class:`TurnProfile`. A host may wrap several runs in its own
:func:`profile_turn`: each run's profile is folded into it when the run ends.
Outside a profiled run, :func:`segment` costs one context-variable lookup.

Segment names start with their category: ``model``, ``tool.<name>``, ``host.*``
(storage, prompts, guard — the host's code), ``engine.*`` (this package's
own CPU work) or ``checkpoint.*`` (loading and saving the thread). Saves run
in the background, concurrently with the next step, so ``checkpoint`` is busy
time and the categories may sum to more than the wall time. ``unattributed``
is the wall time no segment covers — the step loop and state merging.
"""

from __future__ import annotations

import time
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Iterator

CATEGORIES = ("model", "tool", "host", "engine", "checkpoint")


@dataclass
class TurnProfile:
    started: float = field(default_factory=time.perf_counter)
    ended: float | None = None
    segments: dict[str, list[float]] = field(default_factory=dict)
    intervals: list[tuple[str, float, float]] = field(default_factory=list)
    # Per model call: {"ms", "first_token_ms"}; per runtime step: seconds.
    model_calls: list[dict] = field(default_factory=list)
    steps: dict[str, list[float]] = field(default_factory=dict)

    def absorb(self, other: "TurnProfile") -> None:
        for name, times in other.segments.items():
            self.segments.setdefault(name, []).extend(times)
        self.intervals.extend(other.intervals)
        self.model_calls.extend(other.model_calls)
        for name, times in other.steps.items():
            self.steps.setdefault(name, []).extend(times)

    def add(self, name: str, seconds: float, span: tuple[float, float] | None = None) -> None:
        self.segments.setdefault(name, []).append(seconds)
        if span is not None:
            self.intervals.append((name, *span))

    def busy(self, prefix: str = "") -> float:
        """Wall time covered by segments under ``prefix`` (all when empty), overlaps counted once."""
        spans = sorted(
            (start, end)
            for name, start, end in self.intervals
            if not prefix or name == prefix or name.startswith(prefix + ".")
        )
        covered, reach = 0.0, float("-inf")
        for start, end in spans:
            if end <= reach:
                continue
            covered += end - max(start, reach)
            reach = end
        return covered

    def total(self, prefix: str) -> float:
        return sum(
            sum(times)
            for name, times in self.segments.items()
            if name == prefix or name.startswith(prefix + ".")
        )

    def wall(self) -> float:
        return (self.ended or time.perf_counter()) - self.started

    def summary(self) -> dict:
        """Milliseconds per category and per segment (total and count)."""
        wall = self.wall()
        by_category = {category: self.total(category) for category in CATEGORIES}
        by_category["checkpoint"] = self.busy("checkpoint")
        return {
            "wall_ms": round(wall * 1000, 2),
            **{f"{category}_ms": round(t * 1000, 2) for category, t in by_category.items()},
            "unattributed_ms": round((wall - self.busy()) * 1000, 2),
            "segments": {
                name: {"ms": round(sum(times) * 1000, 3), "count": len(times)}
                for name, times in sorted(self.segments.items())
            },
        }

    def report(self) -> dict:
        """The ``run_timing`` breakdown: categories, model calls, tools and steps."""
        summary = self.summary()
        segments = summary.pop("segments")
        tools: dict[str, dict] = {}
        for name, times in sorted(self.segments.items()):
            if name.startswith("tool."):
                tools[name[5:]] = {
                    "count": len(times),
                    "ms": round(sum(times) * 1000, 1),
                    "max_ms": round(max(times) * 1000, 1),
                }
        return {
            **summary,
            "model_calls": self.model_calls,
            "tools": dict(sorted(tools.items(), key=lambda kv: -kv[1]["ms"])),
            "steps": {
                name: {"count": len(times), "ms": round(sum(times) * 1000, 1)}
                for name, times in self.steps.items()
            },
            "segments": {
                name: data
                for name, data in segments.items()
                if not name.startswith("tool.") and name != "model"
            },
        }


_current: ContextVar[TurnProfile | None] = ContextVar("agentruntime_turn_profile", default=None)


@contextmanager
def profile_turn() -> Iterator[TurnProfile]:
    """Collect segments from everything run inside this block into one profile.

    Inside another profiled block, the inner profile is folded into the outer
    one when it ends.
    """
    parent = _current.get()
    profile = TurnProfile()
    token = _current.set(profile)
    try:
        yield profile
    finally:
        profile.ended = time.perf_counter()
        try:
            _current.reset(token)
        except ValueError:
            # A stream closed by its consumer is finalised in another context;
            # the variable there was never set, so there is nothing to undo.
            pass
        if parent is not None:
            parent.absorb(profile)


def record_model_call(ms: float, first_token_ms: float | None) -> None:
    profile = _current.get()
    if profile is not None:
        profile.model_calls.append(
            {
                "ms": round(ms, 1),
                "first_token_ms": None if first_token_ms is None else round(first_token_ms, 1),
            }
        )


def record_step(name: str, seconds: float) -> None:
    profile = _current.get()
    if profile is not None:
        profile.steps.setdefault(name, []).append(seconds)


@contextmanager
def segment(name: str) -> Iterator[None]:
    profile = _current.get()
    if profile is None:
        yield
        return
    start = time.perf_counter()
    try:
        yield
    finally:
        end = time.perf_counter()
        profile.add(name, end - start, (start, end))


def current_profile() -> TurnProfile | None:
    return _current.get()


@contextmanager
def segment_excluding(name: str, nested: str) -> Iterator[None]:
    """Like :func:`segment`, minus time recorded under ``nested`` inside the block."""
    profile = _current.get()
    if profile is None:
        yield
        return
    start, nested_before = time.perf_counter(), profile.total(nested)
    try:
        yield
    finally:
        end = time.perf_counter()
        profile.add(name, end - start - (profile.total(nested) - nested_before), (start, end))
