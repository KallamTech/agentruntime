"""Loop rules: a warning when a tool is called again and again with one item at a time (SPEC §7)."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Sequence

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class NarrowCallRule:
    """Fires when the last ``window`` calls hold ``min_calls`` of ``tool``, ``min_narrow`` of
    them passing ``arg`` as a list of 1 to ``narrow_len`` items."""

    tool: str
    arg: str
    text: str
    window: int = 10
    min_calls: int = 5
    min_narrow: int = 4
    narrow_len: int = 1

    def check(self, tool_calls: Sequence[dict]) -> str | None:
        if len(tool_calls) < self.window:
            return None
        calls = [tc for tc in tool_calls[-self.window :] if tc.get("name") == self.tool]
        if len(calls) < self.min_calls:
            return None
        narrow = 0
        for call in calls:
            value = (call.get("args") or {}).get(self.arg)
            if isinstance(value, (list, tuple)) and 0 < len(value) <= self.narrow_len:
                narrow += 1
        if narrow < self.min_narrow:
            return None
        log.warning(
            "loop rule: %d/%d narrow calls of %s(%s)", narrow, len(calls), self.tool, self.arg
        )
        return self.text


def loop_warning(rules: Sequence[NarrowCallRule], prompts, tool_calls: Sequence[dict]) -> str:
    """The rules that fire, then the host's own ``loop_warning`` when it has one."""
    parts = [text for rule in rules if (text := rule.check(tool_calls))]
    own = getattr(prompts, "loop_warning", None)
    if own is not None:
        text = own(tool_calls)
        if text:
            parts.append(text)
    return "\n\n".join(parts)


__all__ = ["NarrowCallRule", "loop_warning"]
