"""Chat attachments inlined into the user message each was sent with, the same way every call."""

from __future__ import annotations

import asyncio
import html
import logging
import re
from collections import OrderedDict
from typing import Any, Awaitable, Callable

from langchain_core.messages import HumanMessage

log = logging.getLogger(__name__)

TEXT_KINDS = ("pdf", "docx", "xlsx", "csv", "text")
KINDS = (*TEXT_KINDS, "image")
_TAG = re.compile(r"<(\s*/?\s*attachment)", re.IGNORECASE)


def image_block(b64: str, media_type: str) -> dict:
    """An OpenAI-style ``image_url`` part with a base64 data URL."""
    return {
        "type": "image_url",
        "image_url": {"url": f"data:{media_type};base64,{b64}", "detail": "auto"},
    }


def _escape(value: Any) -> str:
    return html.escape(str(value or ""), quote=True)


def fence(text: str) -> str:
    """``text`` with anything that would open or close an attachment block defused."""
    return _TAG.sub(r"&lt;\1", text)


def render(loaded: list[dict], vision: bool) -> tuple[str, list[dict]]:
    """The text briefing and image parts for ``loaded`` payloads (each with its ``att``)."""
    texts: list[str] = []
    images: list[dict] = []
    for entry in loaded:
        att = entry["att"]
        attrs = (
            f'id="{_escape(att.get("id"))}" kind="{_escape(entry["kind"])}" '
            f'filename="{_escape(att.get("filename"))}"'
        )
        kind = entry["kind"]
        if kind in TEXT_KINDS:
            body = (entry.get("parsed_text") or "").strip()
            if body:
                texts.append(f"<attachment {attrs}>\n{fence(body)}\n</attachment>")
            else:
                texts.append(
                    f'<attachment {attrs} unavailable="true" reason="no extractable text" />'
                )
        elif kind == "pdf_scanned":
            if entry.get("unavailable"):
                reason = (
                    "scanned PDF and current model has no vision"
                    if not vision
                    else "scanned PDF could not be rendered"
                )
                texts.append(
                    f'<attachment {attrs} unavailable="true" reason="{_escape(reason)}" />'
                )
                continue
            pages = entry.get("images") or []
            total = entry.get("total_pages") or len(pages)
            note = f"scanned PDF, {len(pages)} of {total} pages rendered as images"
            texts.append(f'<attachment {attrs} note="{_escape(note)}" />')
            images += [image_block(page["b64"], page["media_type"]) for page in pages]
        elif kind == "image":
            if entry.get("unavailable"):
                reason = (
                    "current model has no vision"
                    if not vision
                    else "image bytes could not be loaded"
                )
                texts.append(
                    f'<attachment {attrs} unavailable="true" reason="{_escape(reason)}" />'
                )
                continue
            texts.append(f"<attachment {attrs} />")
            images.append(image_block(entry["b64"], entry["media_type"]))
    return "\n".join(texts), images


def with_attachments(message: HumanMessage, briefing: str, images: list[dict]) -> HumanMessage:
    content = message.content
    if images:
        blocks: list = [{"type": "text", "text": briefing}] if briefing else []
        blocks += images
        if isinstance(content, list):
            blocks += content
        elif content:
            blocks.append({"type": "text", "text": content})
        new: Any = blocks
    elif isinstance(content, list):
        new = [{"type": "text", "text": briefing}, *content]
    else:
        new = "\n\n".join([briefing] + ([content] if content else []))
    return message.model_copy(update={"content": new})


def _size(entry: dict) -> int:
    return (
        len(entry.get("parsed_text") or "")
        + len(entry.get("b64") or "")
        + sum(len(page.get("b64") or "") for page in entry.get("images") or [])
    )


class Attachments:
    """Inlines attachments with ``load(attachment, vision)``, keeping the latest ``kept`` payloads
    and no more than ``kept_chars`` characters of them."""

    def __init__(
        self,
        load: Callable[[dict, bool], Awaitable[dict | None]],
        kept: int = 16,
        kept_chars: int = 64 * 1024 * 1024,
    ):
        self.load = load
        self.kept = kept
        self.kept_chars = kept_chars
        self._payloads: OrderedDict[tuple[str, bool], dict] = OrderedDict()
        self._chars = 0

    async def _cached(self, att: dict, vision: bool) -> dict | None:
        key = (str(att.get("id")), vision)
        if key in self._payloads:
            self._payloads.move_to_end(key)
            return self._payloads[key]
        try:
            loaded = await self.load(att, vision)
        except Exception:
            log.exception("attachment %s could not be loaded", att.get("id"))
            return None
        if loaded is None:
            return None
        entry = {**loaded, "att": att}
        size = _size(entry)
        if not entry.get("retry") and size <= self.kept_chars:
            self._payloads[key] = entry
            self._chars += size
            while len(self._payloads) > self.kept or self._chars > self.kept_chars:
                self._chars -= _size(self._payloads.popitem(last=False)[1])
        return entry

    async def inline(self, messages: list, attachments: list[dict], vision: bool) -> list:
        """``messages`` with each attachment in the user message it was sent with."""
        humans = [i for i, m in enumerate(messages) if isinstance(m, HumanMessage)]
        if not attachments or not humans:
            return messages
        by_message = {
            str(messages[i].additional_kwargs.get("message_id")): i
            for i in humans
            if messages[i].additional_kwargs.get("message_id")
        }
        placed: dict[int, list[dict]] = {}
        for att in attachments:
            if (att.get("kind") or "").lower() not in KINDS or not att.get("id"):
                continue
            index = by_message.get(str(att.get("message_id") or ""), humans[0])
            placed.setdefault(index, []).append(att)
        out = list(messages)
        for index, atts in placed.items():
            found = await asyncio.gather(*(self._cached(a, vision) for a in atts))
            briefing, images = render([e for e in found if e is not None], vision)
            if briefing or images:
                out[index] = with_attachments(out[index], briefing, images)
        return out


__all__ = ["Attachments", "fence", "image_block", "render", "with_attachments"]
