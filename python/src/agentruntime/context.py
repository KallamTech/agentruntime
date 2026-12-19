"""The keys of ``config["configurable"]`` that belong to the engine."""

from dataclasses import dataclass, field
from typing import Any, Mapping

ENGINE_KEYS = frozenset(
    {
        "thread_id",
        "run_id",
        "session_id",
        "user_id",
        "assistant_message_id",
        "effort",
        "features",
        "model",
        "tool_selection",
        "run_started_at",
        "max_run_usd",
    }
)


@dataclass(frozen=True)
class RunContext:
    thread_id: str
    run_id: str | None = None
    session_id: Any = None
    user_id: str | None = None
    # The assistant row the turn streams into; a mid-turn message moves it.
    assistant_message_id: str | None = None
    effort: str = "thinking"
    # Explicit model override; otherwise the host's model provider picks.
    model: str | None = None
    # Feature flags; the engine reads ``prompt_enhancer``, hosts add their own.
    features: Mapping[str, Any] = field(default_factory=dict)
    # Modules and tools this run may use (``agentruntime.modules.ToolSelection``).
    tool_selection: Any = None
    # When the turn's wrap-up clock started (epoch seconds); None: no time-based wrap-up.
    run_started_at: float | None = None
    max_run_usd: float | None = None

    def configurable(self, **host_keys: Any) -> dict:
        """The configurable dict: engine keys plus the host's own, which may not shadow them."""
        engine = {
            "thread_id": self.thread_id,
            "run_id": self.run_id,
            "session_id": self.session_id,
            "user_id": self.user_id,
            "assistant_message_id": self.assistant_message_id,
            "effort": self.effort,
            "features": dict(self.features),
        }
        if self.model is not None:
            engine["model"] = self.model
        if self.tool_selection is not None:
            engine["tool_selection"] = self.tool_selection
        if self.run_started_at is not None:
            engine["run_started_at"] = self.run_started_at
        if self.max_run_usd is not None:
            engine["max_run_usd"] = self.max_run_usd
        clash = engine.keys() & host_keys.keys()
        if clash:
            raise ValueError(f"host keys shadow engine keys: {sorted(clash)}")
        return {**engine, **host_keys}
