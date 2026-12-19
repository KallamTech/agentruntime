"""A run's spending limit (SPEC §7): what its model calls cost, priced as they return.

The run that sets the budget counts the ``model_call`` and ``usage`` events written
on its own stream: its own calls, and the calls of its sub-agents, background jobs,
router, titles and digests, which reach that stream as ``usage`` events. Runs it
starts (a sub-agent's task) share its budget and don't count on their own.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Mapping

from agentruntime.usage import Price, cost_of

log = logging.getLogger(__name__)

BUDGET_KEY = "max_run_usd"


@dataclass
class RunSpend:
    limit: float
    prices: Mapping[str, Price]
    aliases: Mapping[str, str]
    owner: dict
    usd: float = 0.0
    unpriced: set[str] = field(default_factory=set)
    reported: bool = False

    def add(self, event: dict) -> None:
        model = str(event.get("model") or "")
        cost = cost_of(
            int(event.get("input_tokens") or 0),
            int(event.get("output_tokens") or 0),
            model,
            self.prices,
            cached_tokens=int(event.get("cached_tokens") or 0),
            aliases=self.aliases,
        )
        if cost is None:
            if model not in self.unpriced:
                self.unpriced.add(model)
                log.warning("budget: no price for model %r; its calls count as free", model)
            return
        self.usd += cost

    @property
    def reached(self) -> bool:
        return self.usd >= self.limit


def run_limit(configurable: Mapping, default: float | None) -> float | None:
    """``configurable["max_run_usd"]`` when it is a number, else ``default``."""
    value = configurable.get(BUDGET_KEY)
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    return default


__all__ = ["BUDGET_KEY", "RunSpend", "run_limit"]
