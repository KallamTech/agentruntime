"""Per-session retrieved-context index for the chat agent.

The agent's message history inlines every bulky tool result (search
chunks, pages read, summaries…). When the
model re-fetches the same item — across loop iterations, re-phrased
searches, or after an HITL pause — the identical body used to be appended
again, bloating tokens and breaking the cacheable prefix.

This object tracks IDENTITY only: which items have already been served
this session. The content itself stays in the append-only message stream
(one growing region → cache-friendly; sent once, then served from cache).
A re-fetch of an already-seen key returns a short reference via
:meth:`reference` instead of re-inlining the body.

Mirrors :class:`agentruntime.citations.SourceCollector`: rebuilt from state
at the top of ``call_tools`` (:func:`from_state`), mutated by tools during
execution, serialized back into ``state["retrieved_context"]``
(:meth:`serialize`). The state field is checkpointed, so the index
persists across turns and HITL pauses (per-session). Compaction clears it
(the bodies it points at leave the window).
"""

from __future__ import annotations

import hashlib
from collections import OrderedDict
from typing import Optional

# Bound the per-session index so a long-lived session can't grow it
# without limit. Holds only keys + light metadata (no bodies), so this is
# generous. Eviction is LRU — the least-recently-referenced item drops and
# simply becomes re-fetchable.
_MAX_KEYS = 500


def format_retrieved_index(index_lines: list[str] | None) -> str:
    """The "already retrieved this session" block the engine appends to the memory context."""
    if not index_lines:
        return ""
    listing = "\n".join(f"- {line}" for line in index_lines)
    return f"""

## Already retrieved this session

This content has already been fetched and is in the conversation above.
Reference it directly; do NOT fetch it again:

{listing}"""


class RetrievedContext:
    """Dedup index of content already retrieved this session."""

    def __init__(self) -> None:
        # key -> {"kind", "label", "refs", "turn"}; insertion-ordered so
        # we can evict least-recently-used from the front.
        self._items: "OrderedDict[str, dict]" = OrderedDict()

    # ----- identity helpers -------------------------------------------

    @staticmethod
    def chunk_key(document_id, page) -> str:
        """Key for a page/chunk read — the covering-chunk page, not the
        slide number the model may have requested."""
        return f"document:{document_id}:p:{page}"

    @staticmethod
    def summary_key(document_id) -> str:
        return f"summary:{document_id}"

    @staticmethod
    def web_key(url) -> str:
        return f"web:{url}"

    @staticmethod
    def hash_args(*parts) -> str:
        """Stable short hash of arbitrary args (e.g. timeline filters)."""
        raw = "|".join(str(p) for p in parts)
        return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12]

    # ----- core -------------------------------------------------------

    def seen(self, key: str) -> bool:
        return key in self._items

    def register(self, key: str, *, kind: str, label: str, turn: Optional[int] = None) -> bool:
        """Record ``key`` as retrieved.

        Returns ``True`` if it's new (the caller should emit the full
        content), ``False`` if it was already served this session (the
        caller should emit :meth:`reference` instead). A repeat bumps the
        ref-count but keeps the item's place, so eviction is first-in-first-out.
        """
        if key in self._items:
            # Bump in place — keep first-seen order so the rendered index
            # stays byte-stable across turns (cache-friendly). We don't
            # move-to-end on re-reference.
            self._items[key]["refs"] = int(self._items[key].get("refs", 1)) + 1
            return False
        self._items[key] = {"kind": kind, "label": label, "refs": 1, "turn": turn}
        # Evict oldest by insertion when over the cap (re-fetchable after).
        while len(self._items) > _MAX_KEYS:
            self._items.popitem(last=False)
        return True

    def labels(self) -> set[str]:
        return {str(item.get("label") or "") for item in self._items.values()} - {""}

    def forget_labels(self, labels) -> int:
        """Drop the entries with these labels; returns how many went.

        For content that is no longer visible to the model (its tool result was
        trimmed from the model's view): a repeat fetch must return the body
        again rather than point at text that is gone.
        """
        labels = set(labels)
        if not labels:
            return 0
        stale = [key for key, item in self._items.items() if item.get("label") in labels]
        for key in stale:
            del self._items[key]
        return len(stale)

    def retain(self, keep) -> None:
        """Keep only the items for which ``keep(item)`` is true, in order."""
        for key in [key for key, item in self._items.items() if not keep(item)]:
            del self._items[key]

    def reference(self, key: str) -> str:
        """Short pointer for an already-retrieved item (keeps the label so
        citation markers like ``[Exhibit 49, Page 6]`` still resolve)."""
        item = self._items.get(key)
        label = (item or {}).get("label") or key
        return (
            f"{label}: already retrieved earlier this session; its content is "
            f"above in the conversation. Do not re-read; use what you have."
        )

    def index_lines(self) -> list[str]:
        """Compact ``kind: label`` lines (labels only, no bodies) for
        prior-turn prompt awareness."""
        return [f"{it['kind']}: {it['label']}" for it in self._items.values()]

    # ----- (de)serialization ------------------------------------------

    @classmethod
    def from_state(cls, value) -> "RetrievedContext":
        """Rebuild from the serialized ``state['retrieved_context']``."""
        obj = cls()
        if isinstance(value, dict):
            items = value.get("items")
            if isinstance(items, list):
                for it in items:
                    if isinstance(it, dict) and it.get("key"):
                        obj._items[str(it["key"])] = {
                            "kind": it.get("kind") or "",
                            "label": it.get("label") or "",
                            "refs": int(it.get("refs") or 1),
                            "turn": it.get("turn"),
                        }
        return obj

    def serialize(self) -> dict:
        """Serialize the index (order preserved) for state persistence."""
        return {
            "items": [
                {
                    "key": k,
                    "kind": v["kind"],
                    "label": v["label"],
                    "refs": v["refs"],
                    "turn": v.get("turn"),
                }
                for k, v in self._items.items()
            ]
        }

    def __len__(self) -> int:
        return len(self._items)
