"""Token-based compaction with tool-pair-safe cut points.

The chat graph compacts ``state['messages']`` when the window crosses
:data:`COMPACT_TOKEN_THRESHOLD`. This module decides *what to drop*:

- Counts tokens via :mod:`tiktoken` (cl100k_base; close enough for
  every provider we route to given that this is a heuristic, not a
  billing line).
- Walks backwards from the end of the window, accumulating tokens.
- Snaps the cut to a :class:`HumanMessage` boundary so an
  ``AIMessage(tool_calls=[...])`` is never separated from its matching
  ``ToolMessage`` results — providers reject orphan tool messages.

If no cut respects the budget (e.g. a single tool exchange already
exceeds it), returns ``cut=0`` and the caller skips compaction for
this turn rather than corrupt the tool-call pairing.
"""

from __future__ import annotations

import hashlib
import logging
from collections import OrderedDict
from functools import lru_cache
from typing import Iterable

import tiktoken
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage

from agentruntime.media import media_tokens

log = logging.getLogger(__name__)


# Trigger compaction once the message window grows past this. Sized
# for large-context models (Gemini 1M+). Leaves room for system
# prompt, user message, response budget, and tool overhead.
COMPACT_TOKEN_THRESHOLD = 200_000

# What the post-compact tail must hold at minimum — keep recent
# context rich. The actual tail is usually larger because the cut
# snaps to a safe boundary.
KEEP_TOKEN_BUDGET = 100_000

# After a compaction whose memory save failed, wait this many new messages
# (about three tool rounds) before trying again instead of every round.
COMPACT_RETRY_AFTER_MESSAGES = 6
# After this many failed compactions in a row, the next keeps what it drops in the result store.
COMPACT_GIVE_UP_AFTER = 2

# Per-message overhead added to content tokens (role/format wrapping
# in the OpenAI chat format). Same fudge OpenAI's tokenization guide
# uses; close enough for our budgeting heuristic.
_PER_MESSAGE_OVERHEAD = 4

# LRU bound for the text→tokens cache. tiktoken.encode is the only
# expensive call in this module (~10-30µs per kB at the C layer);
# memoising it on the message text means a 200-message window with
# stable history pays the encode cost once per message, not once per
# turn the message survives. Bounded so a long-running process can't
# leak tokens for content it'll never see again.
_TEXT_CACHE_SIZE = 4096

# Longer strings are cached by digest instead: a 100kB tool dump times the
# cache size would hold ~400MB of strings, but the same result is counted
# again at every later model call of the turn.
_CACHE_LENGTH_LIMIT = 32_000

_ENCODER_NAME = "cl100k_base"
_encoder: tiktoken.Encoding | None = None


def _get_encoder() -> tiktoken.Encoding:
    """Return the singleton tiktoken encoder.

    NOTE: changing the encoding requires invalidating the cache via
    ``_count_text_cached.cache_clear()`` — the cache key includes the
    encoder name so a refactor that introduced model-conditional
    encoding would still be correct, but only if both sides agree on
    the name passed through.
    """
    global _encoder
    if _encoder is None:
        _encoder = tiktoken.get_encoding(_ENCODER_NAME)
    return _encoder


@lru_cache(maxsize=_TEXT_CACHE_SIZE)
def _count_text_cached(encoder_name: str, text: str) -> int:
    """Token count for a text fragment, memoised on (encoder, text).

    Keyed on both the encoder name and the raw string so any future
    refactor that introduces model-conditional encoding doesn't
    silently return stale counts. Bounded by ``_TEXT_CACHE_SIZE``.
    """
    # ``encoder_name`` is part of the key but the lookup uses the
    # module singleton — they always match today. The parameter
    # exists to make the cache key explicit and to fail loudly if
    # someone wires a different name without changing the encoder.
    assert encoder_name == _ENCODER_NAME, (
        f"encoder mismatch: cache key {encoder_name!r} vs module {_ENCODER_NAME!r}"
    )
    return len(_get_encoder().encode(text, disallowed_special=()))


_big_counts: OrderedDict[bytes, int] = OrderedDict()
_BIG_CACHE_SIZE = 1024


def _count_text(text: str) -> int:
    if not text:
        return 0
    text = str(text)
    if len(text) <= _CACHE_LENGTH_LIMIT:
        return _count_text_cached(_ENCODER_NAME, text)
    # Keyed by digest so the cache holds no copy of the text.
    key = hashlib.blake2b(text.encode("utf-8", "surrogatepass"), digest_size=16).digest()
    count = _big_counts.get(key)
    if count is None:
        count = len(_get_encoder().encode(text, disallowed_special=()))
        _big_counts[key] = count
        if len(_big_counts) > _BIG_CACHE_SIZE:
            _big_counts.popitem(last=False)
    else:
        _big_counts.move_to_end(key)
    return count


def _message_text(msg: BaseMessage) -> str:
    content = getattr(msg, "content", "") or ""
    if isinstance(content, list):
        content = "".join(
            part.get("text", "") if isinstance(part, dict) else str(part) for part in content
        )
    return str(content)


def message_tokens(msg: BaseMessage) -> int:
    """Token count for one message (content + tool_calls + overhead).

    The underlying text→tokens lookup is LRU-cached, so repeated
    calls on the same content are effectively free. Within a turn
    ``find_cut_point`` and ``total_tokens`` count each message's
    tokens once; across turns, messages whose content is unchanged
    (the typical case for everything but the most recent turn) hit
    the cache.
    """
    n = _count_text(_message_text(msg)) + media_tokens(getattr(msg, "content", None))
    tool_calls = getattr(msg, "tool_calls", None) or []
    for tc in tool_calls:
        # name + args JSON-ish blob; cheap approximation.
        name = tc.get("name") or ""
        args = tc.get("args") or {}
        n += _count_text(f"{name} {args}")
    return n + _PER_MESSAGE_OVERHEAD


def total_tokens(messages: Iterable[BaseMessage]) -> int:
    return sum(message_tokens(m) for m in messages)


def _is_safe_cut_point(messages: list[BaseMessage], i: int) -> bool:
    """Check if index i is a safe place to cut (won't orphan tool calls).

    Safe cut points:
    - HumanMessage (start of a turn)
    - AIMessage that follows a ToolMessage (start of next tool iteration)

    Unsafe:
    - AIMessage with tool_calls not followed by matching ToolMessages
    - ToolMessage (would orphan preceding AIMessage's tool_calls)
    """
    msg = messages[i]
    if isinstance(msg, HumanMessage):
        return True
    if isinstance(msg, AIMessage):
        # Safe if this AIMessage follows a ToolMessage (completed pair)
        # or if it's the first message
        if i == 0:
            return True
        prev = messages[i - 1]
        if isinstance(prev, ToolMessage):
            return True
    return False


def find_cut_point(
    messages: list[BaseMessage], *, keep_token_budget: int = KEEP_TOKEN_BUDGET
) -> int:
    """Return the index ``i`` such that ``messages[:i]`` should be dropped.

    The cut is at a safe boundary that won't orphan tool-call pairs:
    - HumanMessage (start of a turn)
    - AIMessage that follows a ToolMessage (completed tool exchange)

    This guarantees we never split a tool-call pair: dropping everything
    before such a boundary keeps complete tool exchanges intact.

    Returns 0 — meaning "don't compact" — when:
    - ``messages`` is empty.
    - No safe boundary collects ``keep_token_budget`` tokens in its tail.
    - The only candidate boundary is index 0 (compaction would be a no-op).
    """
    if not messages:
        return 0
    tokens = 0
    cut = 0
    for i in range(len(messages) - 1, -1, -1):
        tokens += message_tokens(messages[i])
        if tokens >= keep_token_budget and _is_safe_cut_point(messages, i):
            cut = i
            break
    return cut


def turn_start(messages: list[BaseMessage], cut: int) -> int | None:
    """Index of the user message opening the turn ``cut`` falls inside; None at a turn boundary."""
    if cut <= 0 or isinstance(messages[cut], HumanMessage):
        return None
    for i in range(cut - 1, -1, -1):
        if isinstance(messages[i], HumanMessage):
            return i
    return None


def current_turn(messages: list[BaseMessage]) -> list[BaseMessage]:
    """The messages from the last user message on (all of them when there is none)."""
    for i in range(len(messages) - 1, -1, -1):
        if isinstance(messages[i], HumanMessage):
            return messages[i:]
    return list(messages)


def should_compact(
    messages: list[BaseMessage],
    *,
    threshold: int = COMPACT_TOKEN_THRESHOLD,
    keep_token_budget: int = KEEP_TOKEN_BUDGET,
) -> tuple[bool, int]:
    """Decide whether to compact and where to cut.

    Returns ``(should_run, cut_index)``. ``should_run`` is True only
    when the total exceeds :data:`COMPACT_TOKEN_THRESHOLD` AND a safe
    cut point exists that actually drops something.

    When the window has grown past the threshold but no safe cut
    exists (one giant tool exchange), we log a warning so the
    stuck-growing case is observable — silent unbounded growth is
    the harder failure mode to debug.
    """
    total = total_tokens(messages)
    if total <= threshold:
        return False, 0
    cut = find_cut_point(messages, keep_token_budget=keep_token_budget)
    if cut <= 0:
        log.warning(
            "compact: window over threshold (%d tokens, %d messages) "
            "but no safe boundary leaves >= %d tokens in the tail — "
            "letting the window grow rather than corrupt a tool-call pair",
            total,
            len(messages),
            keep_token_budget,
        )
        return False, 0
    return True, cut
