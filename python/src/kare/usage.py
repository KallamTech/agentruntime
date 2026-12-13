"""Token totals, timing and cost from a run's stream (SPEC §9)."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Mapping

TOKEN_KEYS = ("input_tokens", "output_tokens", "cached_tokens", "reasoning_tokens")

PROVIDER_PREFIXES = (
    "litellm_proxy/",
    "vercel_ai_gateway/openai/",
    "vercel_ai_gateway/anthropic/",
    "vercel_ai_gateway/google/",
    "vercel_ai_gateway/deepseek/",
    "vercel_ai_gateway/zai/",
    "vercel_ai_gateway/",
    "openai/",
    "anthropic/",
    "google/",
    "deepseek/",
    "zai/",
    "microsoft/",
    "litellm/",
)


@dataclass(frozen=True)
class Price:
    """US dollars per million tokens; ``cache_read`` None: half the input price."""

    input: float
    output: float
    cache_read: float | None = None


def price_of(
    model: str, prices: Mapping[str, Price], aliases: Mapping[str, str] | None = None
) -> Price | None:
    """``model``'s price: by its full id exactly, else without its provider prefix, through
    ``aliases``, exactly, else the longest price key it contains."""
    key = (model or "").lower()
    # A price kept under the full id (a gateway's "openai/gpt-5") is found as it is.
    if key in prices:
        return prices[key]
    for prefix in PROVIDER_PREFIXES:
        if key.startswith(prefix):
            key = key[len(prefix) :]
            break
    key = (aliases or {}).get(key, key)
    if key in prices:
        return prices[key]
    best = ""
    for name in prices:
        if name in key and len(name) > len(best):
            best = name
    return prices[best] if best else None


def cost_of(
    input_tokens: int,
    output_tokens: int,
    model: str,
    prices: Mapping[str, Price],
    *,
    cached_tokens: int = 0,
    aliases: Mapping[str, str] | None = None,
) -> float | None:
    """US dollars for one model's tokens; None without a price."""
    price = price_of(model, prices, aliases)
    if price is None:
        return None
    cache_rate = price.input * 0.5 if price.cache_read is None else price.cache_read
    total = (
        (input_tokens - cached_tokens) / 1_000_000 * price.input
        + cached_tokens / 1_000_000 * cache_rate
        + output_tokens / 1_000_000 * price.output
    )
    return round(total, 6)


def _empty() -> dict[str, int]:
    return {"calls": 0, **{key: 0 for key in TOKEN_KEYS}}


@dataclass
class UsageLedger:
    """Sums the tokens of ``model_call`` and ``usage`` events per model; other events are ignored."""

    models: dict[str, dict[str, int]] = field(default_factory=dict)
    started_at: float = field(default_factory=time.time)
    first_token_at: float | None = None

    def add(self, event: dict) -> None:
        if not isinstance(event, dict) or event.get("type") not in ("model_call", "usage"):
            return
        row = self.models.setdefault(str(event.get("model") or ""), _empty())
        row["calls"] += 1
        for key in TOKEN_KEYS:
            row[key] += int(event.get(key) or 0)

    def token(self) -> None:
        """The answer's first token arrived (later calls change nothing)."""
        if self.first_token_at is None:
            self.first_token_at = time.time()

    def feed(self, kind: str, payload: Any) -> None:
        """One item of a run's stream, as ``astream`` yields it."""
        if kind == "token":
            self.token()
        elif kind == "custom":
            self.add(payload)

    @property
    def latency_ms(self) -> int | None:
        if self.first_token_at is None:
            return None
        return int((self.first_token_at - self.started_at) * 1000)

    @property
    def duration_ms(self) -> int:
        return int((time.time() - self.started_at) * 1000)

    def by_model(self) -> dict[str, dict[str, int]]:
        return {model: dict(row) for model, row in self.models.items()}

    def total(self) -> dict[str, int]:
        total = _empty()
        for row in self.models.values():
            for key, value in row.items():
                total[key] += value
        return total

    def costs(
        self, prices: Mapping[str, Price], aliases: Mapping[str, str] | None = None
    ) -> dict[str, float | None]:
        return {
            model: cost_of(
                row["input_tokens"],
                row["output_tokens"],
                model,
                prices,
                cached_tokens=row["cached_tokens"],
                aliases=aliases,
            )
            for model, row in self.models.items()
        }

    def cost(
        self, prices: Mapping[str, Price], aliases: Mapping[str, str] | None = None
    ) -> float | None:
        """US dollars for every model; None when one of them has no price."""
        costs = self.costs(prices, aliases)
        if any(value is None for value in costs.values()):
            return None
        return round(sum(value for value in costs.values() if value is not None), 6)


__all__ = ["PROVIDER_PREFIXES", "Price", "TOKEN_KEYS", "UsageLedger", "cost_of", "price_of"]
