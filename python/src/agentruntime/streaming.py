"""Emitting custom stream events (shapes in ``agentruntime.events``)."""

import logging
from contextlib import contextmanager
from typing import Any, Iterator

from agentruntime.runtime import _writer, write

log = logging.getLogger(__name__)


def emit_event(event: dict) -> None:
    """Send a custom event to whoever streams the run; dropped outside one.

    Never raises: the writes that precede an event are what clients read on
    reconnect, the event is only a live update.
    """
    try:
        write("custom", event)
    except Exception:
        pass


def emit_live_progress(current: int, total: int, text: str, can_cancel: bool = True) -> None:
    """Show the inline progress chip ("Reviewing 21 of 23…")."""
    emit_event(
        {
            "type": "live_progress",
            "current": current,
            "total": total,
            "text": text,
            "canCancel": can_cancel,
        }
    )


def emit_live_progress_done() -> None:
    emit_event({"type": "live_progress_done"})


@contextmanager
def usage_tagged(task: str) -> Iterator[None]:
    """``usage`` events emitted inside are tagged ``task`` (a router's, an enhancer gate's)."""
    outer = _writer.get()

    def tagged(kind, payload) -> None:
        if outer is None:
            return
        if kind == "custom" and isinstance(payload, dict) and payload.get("type") == "usage":
            payload = {**payload, "task": task}
        outer(kind, payload)

    token = _writer.set(tagged)
    try:
        yield
    finally:
        _writer.reset(token)


def usage_writer(host, configurable: dict):
    """Where side work's stream goes (turn hooks, and with a shared model titles and digests):
    its ``usage`` events to ``host.on_usage``."""

    def write(kind: str, payload: Any) -> None:
        if host.on_usage is None or kind != "custom" or not isinstance(payload, dict):
            return
        if payload.get("type") != "usage":
            return
        try:
            host.on_usage(payload, configurable)
        except Exception:
            log.exception("on_usage failed")

    return write
