"""Driving the agent runtime for one turn, independent of the transport."""

import logging
from typing import Any, AsyncIterator

from agentruntime.telemetry import span

log = logging.getLogger(__name__)


async def astream_turn(
    runtime,
    turn_input,
    config: dict,
    *,
    retry_on: tuple[type[BaseException], ...] = (),
) -> AsyncIterator[tuple[str, Any]]:
    """``runtime.astream``, retried once if loading the thread failed with ``retry_on``.

    Only a failure before the run started is retried (a stale pooled
    connection on the first read); once a step ran, retrying would apply the
    input twice.
    """
    configurable = (config or {}).get("configurable") or {}
    with span(
        "engine.astream",
        **{
            "chat.session_id": str(configurable.get("session_id") or ""),
            "chat.thread_id": str(configurable.get("thread_id") or ""),
            "chat.has_input": str(turn_input is not None),
        },
    ):
        retried = False
        while True:
            stream = runtime.astream(turn_input, config)
            try:
                first = await stream.__anext__()
            except StopAsyncIteration:
                return
            except retry_on as exc:
                if retried or not getattr(exc, "before_run", False):
                    raise
                retried = True
                log.warning(
                    "loading thread %s failed before the run; retrying once",
                    configurable.get("thread_id"),
                )
                continue
            yield first
            async for chunk in stream:
                yield chunk
            return


def agent_token(chunk) -> str | None:
    """Answer text the agent streamed, from a ``("token", text)`` item; else None."""
    if isinstance(chunk, tuple) and len(chunk) == 2 and chunk[0] == "token" and chunk[1]:
        return chunk[1]
    return None


async def pending_interrupt(runtime, config: dict) -> dict | None:
    """Payload of the pause the thread is waiting on, or None."""
    state = await runtime.aget_state(config)
    if state.pending is None:
        return None
    value = state.pending.value
    return value if isinstance(value, dict) else {"prompt": str(value)}
