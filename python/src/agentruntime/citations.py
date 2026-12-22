"""Source tracking for chat responses.

Collects document and web sources during tool execution and
provides them for persistence after the response completes.
"""

import logging
import re
import threading
import time
from dataclasses import dataclass
from functools import cached_property
from typing import Dict, List, Optional, Tuple

from agentruntime.url_canonical import canonicalize as _canonicalize_url
from agentruntime.url_canonical import strip_trailing_punct

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class CitationFormat:
    """How tool output and answers name a document: ``[<label> N, Page M]``.

    ``label`` is the host's word for a document ("Exhibit", "Document", …).
    Source rows use the ``document_id`` / ``pages`` keys whatever the label.
    """

    label: str = "Document"

    @cached_property
    def id_key(self) -> str:
        """What the model calls a document's id (``exhibit_id`` for "Exhibit")."""
        return f"{self.label.lower().replace(' ', '_')}_id"

    @cached_property
    def _word(self) -> str:
        return re.escape(self.label)

    @cached_property
    def with_pages(self) -> re.Pattern:
        return re.compile(rf"\[{self._word}\s+(\d{{1,15}}),?\s*Pages?\s+([\d,\s]+?)\]")

    @cached_property
    def bare(self) -> re.Pattern:
        return re.compile(rf"\[{self._word}\s+(\d{{1,15}})\s*\](?!\s*,?\s*Pages?)")

    @cached_property
    def header(self) -> re.Pattern:
        return re.compile(rf"^\[{self._word} \d[^\]\n]*\]", re.MULTILINE)

    @cached_property
    def header_with_content(self) -> re.Pattern:
        """A header whose body is not an "(already retrieved …)" pointer."""
        return re.compile(rf"^(\[{self._word} \d[^\]\n]*\])(?!\n\(already )", re.MULTILINE)

    @cached_property
    def inline(self) -> re.Pattern:
        """Every citation form an answer may use, one capture group per form.

        - doc with pages, square brackets        → groups 1, 2
        - doc with pages, parens                 → groups 3, 4
        - doc, no pages, square brackets         → group 5
        - doc, no pages, parens                  → group 6
        - doc with title, square brackets        → group 7
        - doc with title, parens                 → group 8
        - URL wrapped as [URL: https://...]      → group 9
        - bare URL, not a markdown link target   → group 10
        - bare numeric [N] (fallback)            → group 11

        Models write the parens and titled forms naturally in prose, and the
        bare ``[N]`` academic style despite being asked for the bracket form.
        """
        w = self._word
        return re.compile(
            rf"\[{w}\s+(\d{{1,15}}),?\s*Pages?\s+([\d,\s]+?)\]"
            r"|"
            rf"\({w}\s+(\d{{1,15}}),?\s*Pages?\s+([\d,\s]+?)\)"
            r"|"
            rf"\[{w}\s+(\d{{1,15}})\s*\]"
            r"|"
            rf"\({w}\s+(\d{{1,15}})\s*\)"
            r"|"
            rf'\[{w}\s+(\d{{1,15}})\s*-\s*"[^"]*"\s*\]'
            r"|"
            rf'\({w}\s+(\d{{1,15}})\s*-\s*"[^"]*"\s*\)'
            r"|"
            r"\[URL:\s*(https?://[^\s\)\]\"']+)\s*\]"
            r"|"
            r"(?<!\]\()(https?://[^\s\)\]\"']+)"
            r"|"
            r"\[(\d{1,15})\]"
        )

    def name(self, doc_id: int) -> str:
        return f"{self.label} {doc_id}"


DEFAULT_FORMAT = CitationFormat()
_NUMBER = re.compile(r"\d{1,15}")


def _as_int(value) -> Optional[int]:
    """Models send ids and pages as ``5`` or ``"5"``."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str) and _NUMBER.fullmatch(value.strip()):
        return int(value.strip())
    return None


def _numbers(listed: str) -> List[int]:
    return [n for n in map(_as_int, listed.split(",")) if n is not None]


class SourceCollector:
    """Tracks document and web sources across tool invocations."""

    def __init__(
        self,
        known_documents: Optional[set[int]] = None,
        fmt: CitationFormat = DEFAULT_FORMAT,
    ):
        self.fmt = fmt
        self._document_sources: List[Dict] = []
        self._web_sources: List[Dict] = []
        # Dedup at (document_id, sorted-pages-tuple) granularity so each
        # distinct page-set is its own row — required for inline
        # citations to resolve [N] to a specific document-and-page row.
        self._doc_idx_by_key: dict[tuple[int, tuple[int, ...]], int] = {}
        self._seen_web_urls: set = set()
        # None = lenient (accept any document_id); set = strict (drop
        # any document the host doesn't know, ``CitationPolicy.known_documents``).
        # Without it, example citations a tool echoes back (e.g. sample
        # ``[Document 35, …]`` markers in instructions) get scanned by
        # ``extract_document_sources`` and surface as phantom rows.
        self._known_documents: Optional[set[int]] = known_documents

    def _accepts_document(self, document_id: int) -> bool:
        if self._known_documents is None:
            return True
        if document_id in self._known_documents:
            return True
        log.warning(
            "Dropped hallucinated / example document citation: document_id=%s not known",
            document_id,
        )
        return False

    def add_document_source(self, document_id: int, page_numbers: List[int] = None):
        """Add a document source keyed by (document_id, page-set).

        Repeated calls with the same document + same pages are a no-op.
        Different page-sets on the same document produce distinct rows.
        Document ids not known (when ``known_documents`` was
        provided at construction) are silently dropped.
        """
        if not self._accepts_document(document_id):
            return
        self._append_document_source(document_id, page_numbers)

    def _append_document_source(self, document_id: int, page_numbers: List[int] = None):
        sorted_pages = sorted({p for p in (page_numbers or []) if isinstance(p, int)})
        key = (document_id, tuple(sorted_pages))
        if key in self._doc_idx_by_key:
            return
        self._doc_idx_by_key[key] = len(self._document_sources)
        self._document_sources.append({"document_id": document_id, "page_numbers": sorted_pages})

    def add_web_source(self, url: str, title: str = None):
        """Add a web source, deduplicating by canonical URL.

        Uses :func:`agentruntime.url_canonical.canonicalize` so
        ``https://Example.com/foo/?utm_source=x`` and
        ``https://example.com/foo`` collapse into one row.
        """
        if not url:
            return
        key = _canonicalize_url(url) or url
        if key in self._seen_web_urls:
            return
        self._seen_web_urls.add(key)
        # Persist the canonical form as the row's URL, which keeps the
        # sources free of tracking-param clones.
        self._web_sources.append({"url": key, "title": title})

    def extract_document_sources(self, tool_output: str):
        """Extract ``[Document X, Page Y]`` / ``[Document X, Pages Y, Z, W]``
        / bare ``[Document X]`` patterns.

        A search tool may format multi-page hits as ``[Document 3, Page 1, 2, 3]``
        (singular ``Page`` with a comma-separated list), so the with-pages
        pattern greedily captures the trailing ``[\\d, ]+`` tail and splits.

        Bare ``[Document N]`` (no page clause) is required for documents
        that have no page references at all (e.g. corporate By-Laws).
        Without this second pass the source row never lands in
        ``sources`` and :py:func:`finalize_inline_citations` leaves the
        marker as raw text, since its with-pages regex requires
        ``Pages …`` to be present.

        One row per (document, page-set) — the
        :py:func:`finalize_inline_citations` step assigns distinct chip
        numbers per cited page even when those pages belong to the same
        row, so the array-per-row shape stays intact.
        """
        for match in self.fmt.with_pages.finditer(tool_output):
            document_id = int(match.group(1))
            pages_raw = match.group(2)
            page_numbers = _numbers(pages_raw)
            if page_numbers:
                self.add_document_source(document_id, page_numbers)

        # Bare ``[Document N]`` — documents with no page references
        # (e.g. By-Laws). Negative lookahead skips the with-pages form
        # already handled above so the same bracket isn't extracted
        # twice. Stored with an empty page list; downstream
        # ``finalize_inline_citations`` and ``_find_doc_row`` already
        # treat an empty pages list as "no page-level claim".
        for match in self.fmt.bare.finditer(tool_output):
            self.add_document_source(int(match.group(1)), [])

    def extract_web_sources(self, tool_output: str):
        """Extract URLs from tool output."""
        url_pattern = r"https?://[^\s\)\]\"']+"
        for match in re.finditer(url_pattern, tool_output):
            self.add_web_source(match.group(0))

    def add_explicit_sources(self, sources: List[Dict], *, trusted: bool = False):
        """Add sources from the explicit citation tool or a rehydrated row.

        Pages stay together: one row per (document, page-set). Distinct
        chip numbers per cited page are produced downstream by
        :py:func:`finalize_inline_citations` via a per-citation index,
        without inflating the row count.

        ``trusted=True`` bypasses the known-documents check — for
        rehydration paths where the row was validated at write time
        and the document may have since been deleted.
        """
        for source in sources:
            if not isinstance(source, dict):
                continue
            # Value, not key presence — a rehydrated get_all() row
            # carries both keys with None values; key-presence would
            # send document_id=None into the doc branch and self-seed a
            # ghost that get_all re-emits every turn.
            document_id = _as_int(source.get("document_id", source.get(self.fmt.id_key)))
            url = source.get("url")
            if document_id is not None:
                # Tool path passes ``page_numbers``; rehydrated
                # kitchen-sink row passes ``pages``. Accept either.
                raw_pages = source.get("page_numbers")
                if raw_pages is None:
                    raw_pages = source.get("pages")
                if raw_pages is None:
                    raw_pages = []
                elif not isinstance(raw_pages, list):
                    raw_pages = [raw_pages]
                normalized_pages = [p for p in map(_as_int, raw_pages) if p is not None]
                if trusted:
                    self._append_document_source(document_id, normalized_pages)
                else:
                    self.add_document_source(document_id, normalized_pages)
            elif url:
                self.add_web_source(url, source.get("title"))

    def get_all(self) -> List[Dict]:
        """Return all collected sources in the unified DB/SSE shape.

        Each row:

          - ``document_id`` (nullable) | ``url`` (nullable) — exactly one set
          - ``pages: int[]`` — always a list (empty for web)
          - ``title``, ``snippet`` — nullable metadata
          - ``position: int`` — 0-indexed insertion order

        Document sources appear first, then web sources, preserving the
        order each was added.

        Empty-pages doc rows are suppressed when a populated row for the
        same document already exists: the empty row would surface as a
        redundant "Also referenced" duplicate in the panel without
        adding any information. The empty-pages row is kept only when
        it's the sole record for that document.
        """
        all_sources: List[Dict] = []
        for doc in self._document_sources:
            all_sources.append(
                {
                    "document_id": doc["document_id"],
                    "pages": doc.get("page_numbers", []) or [],
                    "url": None,
                    "title": None,
                    "snippet": None,
                    "position": len(all_sources),
                }
            )
        for web in self._web_sources:
            all_sources.append(
                {
                    "document_id": None,
                    "pages": [],
                    "url": web["url"],
                    "title": web.get("title"),
                    "snippet": None,
                    "position": len(all_sources),
                }
            )
        return all_sources

    def get_document_sources(self) -> List[Dict]:
        return list(self._document_sources)

    def get_web_sources(self) -> List[Dict]:
        return list(self._web_sources)


def finalize_inline_citations(
    text: str,
    sources: List[Dict],
    known_documents: Optional[set[int]] = None,
    *,
    fmt: CitationFormat = DEFAULT_FORMAT,
) -> Tuple[str, List[Dict], List[Dict]]:
    """Rewrite verbose citation markers in ``text`` to numbered ``[N]``.

    ``sources`` is the kitchen-sink list from
    :py:meth:`SourceCollector.get_all` — one row per (document, page-set)
    or per URL. When a bracket references a document not in ``sources``,
    a minimal source row is auto-registered so the citation still
    resolves. Brackets that don't match any row AND can't be
    auto-registered (e.g. URLs not in sources) are left in the text and
    logged at WARNING.

    Chip numbers are assigned per **citation**, not per row: two
    brackets at different specific pages of the same row each get their
    own ``[N]``, so a reader can tell page 3 of a document apart from
    page 7. Brackets that point at the exact same ``(source, page)``
    share a number.

    Returns ``(rewritten_text, ordered_sources, inline_citations)``:
      - ``ordered_sources`` — same rows, repositioned cited-first in
        appearance order, ``position`` reassigned to match the index
      - ``inline_citations`` — one entry per chip number, in chip
        order. Each is
        ``{"source_position": int, "page": int | None, "pages": List[int]}``
        where ``page`` is the specific page the inline bracket pointed
        at — first of the bracket's page set — used by the frontend
        chip's click-through (``None`` for URLs and for brackets with
        no page). ``pages`` is the full bracket's page set (empty for
        no-page brackets), used by the draft-tail renderer so an
        ``[Document N, Pages 4, 5]`` bracket keeps ``(Pages 4, 5)`` in
        the bibliography instead of collapsing to just ``(Page 4)``.
        ``inline_citations[N-1]`` is what powers chip ``[N]``.
    """
    if not text:
        return (
            text or "",
            _reposition([], list(range(len(sources))), sources),
            [],
        )

    # Citation-level state. ``cited_rows`` is the order rows are first
    # mentioned (for the cited-first reorder). ``chip_by_key`` dedups
    # at the (row_idx, page-tuple) granularity so the same exact
    # citation repeated downstream re-uses its chip number, but a
    # different page of the same row gets a new one.
    cited_rows: List[int] = []
    chip_by_key: Dict[Tuple[int, Tuple[int, ...]], int] = {}
    inline_citations: List[Dict] = []
    parts: List[str] = []
    cursor = 0

    for match in fmt.inline.finditer(text):
        parts.append(text[cursor : match.start()])
        cursor = match.end()

        trailing = ""
        bracket_pages: set[int] = set()
        document_id: Optional[int] = None
        # ``allow_auto_register`` gates the fallback that manufactures a
        # source row for a citation that references a document
        # not already in ``sources``. Only the explicit ``Document N``
        # forms are trustworthy enough to auto-register — a bare
        # ``[N]`` is ambiguous (footnote marker, list number, chip
        # index from a rewritten reply the model is quoting back) and
        # any hallucinated N there would slip through as a row pointing
        # at a document that doesn't exist.
        allow_auto_register = False
        # Doc with pages — square brackets or parens variant. Both forms
        # share the same row lookup; bracketed vs parens is a surface
        # detail that doesn't affect which source is meant.
        if match.group(1) is not None or match.group(3) is not None:
            document_id = int(match.group(1) or match.group(3))
            pages_raw = match.group(2) or match.group(4) or ""
            bracket_pages = set(_numbers(pages_raw))
            row_idx = _find_doc_row(sources, document_id, bracket_pages)
            unmatched_repr = match.group(0)
            allow_auto_register = True
        elif match.group(5) is not None or match.group(6) is not None:
            document_id = int(match.group(5) or match.group(6))
            row_idx = _find_doc_row(sources, document_id, set())
            unmatched_repr = match.group(0)
            allow_auto_register = True
        elif match.group(7) is not None or match.group(8) is not None:
            # Document with title — e.g. (Document 3127 - "Title here")
            document_id = int(match.group(7) or match.group(8))
            row_idx = _find_doc_row(sources, document_id, set())
            unmatched_repr = match.group(0)
            allow_auto_register = True
        elif match.group(9) is not None:
            url = strip_trailing_punct(match.group(9))
            row_idx = _find_url_row(sources, url)
            unmatched_repr = match.group(0)
        elif match.group(10) is not None:
            url_raw = match.group(10)
            url = strip_trailing_punct(url_raw)
            trailing = url_raw[len(url) :]
            row_idx = _find_url_row(sources, url)
            unmatched_repr = url
        elif match.group(11) is not None:
            # Bare [N] — resolve as document_id lookup only. Footnote-index
            # remap isn't safe: state["sources"] accumulates across turns
            # (see nodes.consume_pending), so a positional
            # remap would silently retarget onto prior-turn rows.
            document_id = int(match.group(11))
            row_idx = _find_doc_row(sources, document_id, set())
            unmatched_repr = match.group(0)
        else:
            parts.append(match.group(0))
            continue

        # Auto-register unmatched document citations, but only when the
        # document is known to the host. Skipping the check
        # (``known_documents is None``) preserves the pre-existing
        # lenient behavior for callers that don't have the set;
        # passing an empty set is a strict "no" and
        # blocks every unmatched cite (useful in tests).
        if row_idx is None and document_id is not None and allow_auto_register:
            if known_documents is not None and document_id not in known_documents:
                log.warning(
                    "Dropped hallucinated document citation: document_id=%d not known",
                    document_id,
                )
                parts.append(match.group(0))
                continue
            log.info(
                "Auto-registering unmatched document citation: document_id=%d, pages=%s",
                document_id,
                list(bracket_pages),
            )
            row_idx = len(sources)
            sources.append(
                {
                    "document_id": document_id,
                    "pages": sorted(bracket_pages),
                    "url": None,
                    "title": None,
                    "snippet": None,
                    "position": row_idx,
                }
            )

        if row_idx is None:
            log.warning(
                "Unmatched inline citation in chat response: %r",
                unmatched_repr,
            )
            parts.append(match.group(0))
            continue

        # Citation dedup key: (row_idx, sorted-pages-tuple). Empty tuple
        # means "no specific page" (URL chips, bracketed document-only
        # citations). Same key → re-use the chip number; new key → mint
        # a fresh chip.
        page_key = tuple(sorted(bracket_pages))
        cite_key = (row_idx, page_key)
        chip = chip_by_key.get(cite_key)
        if chip is None:
            if row_idx not in cited_rows:
                cited_rows.append(row_idx)
            chip = len(inline_citations) + 1
            chip_by_key[cite_key] = chip
            inline_citations.append(
                {
                    "source_position": cited_rows.index(row_idx),
                    "page": page_key[0] if page_key else None,
                    "pages": list(page_key),
                }
            )
        parts.append(f"[{chip}]{trailing}")

    parts.append(text[cursor:])
    rewritten = "".join(parts)
    ordered = _reposition(cited_rows, list(range(len(sources))), sources)
    return rewritten, ordered, inline_citations


# Bracketed and bare URL forms the model may drop into prose without
# calling ``cite_sources`` for them. Mirrors the URL alternatives of
# ``CitationFormat.inline`` but standalone so callers can pre-register
# these URLs into ``sources`` before running ``finalize_inline_citations``
# — otherwise the finalizer would leave the ``[URL: …]`` bracket verbose
# (unmatched URLs have no auto-register branch in the finalizer, unlike
# unmatched documents).
_INLINE_URL_PATTERN = re.compile(
    r"\[URL:\s*(https?://[^\s\)\]\"']+)\s*\]" r"|" r"(https?://[^\s\)\]\"']+)"
)


def register_inline_urls(sources: List[Dict], content: str) -> List[Dict]:
    """Append a source row for every URL mentioned inline in ``content``
    that isn't already in ``sources``. Without this pre-pass the
    :py:func:`finalize_inline_citations` rewriter has nothing to match a
    ``[URL: …]`` bracket against, and the verbose form stays in the
    user-visible output.

    Hosts call it on the final answer, and on any other model text they
    save with citations (a drafted document, for one). Each new row carries the canonical URL only; title stays ``None`` and shows
    the URL itself in the tail's rendered link text.
    """
    if not content:
        return list(sources)
    existing_urls = {
        _canonicalize_url(s["url"]) or strip_trailing_punct(s["url"])
        for s in sources
        if s.get("url")
    }
    appended = list(sources)
    seen_new: set[str] = set()
    for match in _INLINE_URL_PATTERN.finditer(content):
        raw = match.group(1) or match.group(2)
        if not raw:
            continue
        url = _canonicalize_url(raw) or strip_trailing_punct(raw)
        if not url or url in existing_urls or url in seen_new:
            continue
        seen_new.add(url)
        appended.append(
            {
                "document_id": None,
                "pages": [],
                "url": url,
                "title": None,
                "snippet": None,
                "position": len(appended),
            }
        )
    return appended


def _escape_md_link_text(text: str) -> str:
    """Escape ``[`` and ``]`` in link-text so a title with brackets
    (e.g. ``"Foo [2024]"``) doesn't prematurely close the ``[…](url)``
    span at the first ``]``."""
    return text.replace("\\", "\\\\").replace("[", "\\[").replace("]", "\\]")


def _escape_md_link_url(url: str) -> str:
    """Escape unbalanced ``(`` / ``)`` in a link URL. Most renderers
    tolerate parens in URLs when they balance, but a stray ``)``
    closes the link span; escaping is the cheap, safe path."""
    return url.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def render_inline_citations_tail(
    inline_citations: List[Dict],
    ordered: List[Dict],
    *,
    fmt: CitationFormat = DEFAULT_FORMAT,
) -> str:
    """Render a draft's ``## Sources`` tail one line per chip.

    Sibling of :py:func:`render_sources_markdown` but keyed off the
    finalizer's ``inline_citations`` companion list instead of the
    ``ordered`` rows directly. Each entry in ``inline_citations``
    corresponds to exactly one ``[N]`` chip in the prose (deduped at
    the ``(row, page)`` granularity by
    :py:func:`finalize_inline_citations`), so the tail this produces
    has one line per chip by construction — chip count and tail-entry
    count agree even when a single collector row is cited at multiple
    pages.

    The row-per-page-set renderer is still correct for chat replies
    (there the frontend uses chip-indexed lookup off
    ``inline_citations`` for click-through, and the sources panel
    dedups its own rows). This helper exists specifically for the
    draft path, where the markdown artifact bakes the tail in and
    there's no out-of-band mapping to reconcile against.

    ``page`` on each entry is the specific page the reader clicked
    into for that chip; if it's ``None`` (URL chips, or bare document
    brackets without a page) we fall back to the row's ``pages``
    list — same shape ``render_sources_markdown`` would have
    produced for a per-row entry.
    """
    if not inline_citations:
        return ""
    lines: List[str] = ["## Sources", ""]
    for chip_idx, entry in enumerate(inline_citations, start=1):
        pos = entry.get("source_position")
        if pos is None or pos < 0 or pos >= len(ordered):
            continue
        src = ordered[pos]
        document_id = src.get("document_id")
        url = src.get("url")
        title = src.get("title")
        # Prefer the chip's full ``pages`` set — an
        # ``[Document N, Pages 4, 5]`` bracket keeps ``(Pages 4, 5)``
        # in the tail instead of collapsing to the first-page label
        # the frontend uses for click-through. Fall back to the row's
        # ``pages`` for entries that pre-date the ``pages`` field
        # (finalizer only started emitting it in the same commit as
        # this renderer).
        cited_pages = entry.get("pages") or []
        if not cited_pages and entry.get("page") is not None:
            cited_pages = [entry["page"]]
        if not cited_pages:
            cited_pages = list(src.get("pages") or [])
        if document_id is not None:
            # Prefer the document's title when the row carries one
            # (the host fills it in). Falls back to the raw
            # ``Document {N}`` reference when the collector row carries
            # no title — a deleted document or a display-name-lookup
            # failure keeps the citation identifiable.
            label = title if title else fmt.name(document_id)
            if cited_pages:
                page_str = ", ".join(str(p) for p in cited_pages)
                label = f"{label} (Page{'s' if len(cited_pages) > 1 else ''} {page_str})"
            lines.append(f"- [{chip_idx}] {label}")
        elif url:
            if title:
                lines.append(
                    f"- [{chip_idx}] [{_escape_md_link_text(title)}]({_escape_md_link_url(url)})"
                )
            else:
                lines.append(f"- [{chip_idx}] {url}")
    return "\n".join(lines)


def render_sources_markdown(sources: List[Dict], *, fmt: CitationFormat = DEFAULT_FORMAT) -> str:
    """Render a bullet list of sources for the tail of a draft.

    Each entry leads with the same ``[N]`` marker the reader sees inline
    (chip ``[3]`` in the prose → line ``- [3] …`` in the tail), so the
    mapping between prose and bibliography is visible at a glance
    without relying on the reader counting numbered-list positions.

    Empty ``sources`` returns an empty string; callers should not append
    a header when there's nothing to list.
    """
    if not sources:
        return ""
    # Counter increments only per emitted line so a malformed row
    # (neither document_id nor url) can't create a gap between the
    # ``[N]`` chips in the prose and the ``[N]`` entries in the tail.
    lines: List[str] = ["## Sources", ""]
    idx = 0
    for src in sources:
        document_id = src.get("document_id")
        url = src.get("url")
        title = src.get("title")
        pages = src.get("pages") or []
        if document_id is not None:
            label = fmt.name(document_id)
            if title:
                label = f"{label}: {title}"
            if pages:
                page_str = ", ".join(str(p) for p in pages)
                label = f"{label} (Page{'s' if len(pages) > 1 else ''} {page_str})"
            idx += 1
            lines.append(f"- [{idx}] {label}")
        elif url:
            idx += 1
            if title:
                lines.append(
                    f"- [{idx}] [{_escape_md_link_text(title)}]({_escape_md_link_url(url)})"
                )
            else:
                lines.append(f"- [{idx}] {url}")
    return "\n".join(lines)


def _find_doc_row(
    sources: List[Dict],
    document_id: int,
    bracket_pages: set,
) -> Optional[int]:
    """First row of ``document_id`` whose pages overlap the bracket's.

    Source rows hold a multi-page ``pages: int[]`` array; one row per
    logical citation. The finalizer hands each *specific* cited page
    its own chip number via the ``inline_citations`` companion list, so
    a single row backs many chips and we just need to locate the right
    row here.

    Special cases:
      - empty ``bracket_pages`` (e.g. ``[Document 3]`` with no page) →
        first row of the document
      - row with empty pages list → matches any bracket of that
        document, since the row makes no page-level claim. When the
        bracket carries a specific page and the row is empty, merge
        the bracket's page into the row so the source panel shows the
        actual page anchor instead of "document only" — the chip's
        inline_citations entry already carries the page, and without
        this backfill the row and chip disagreed on-screen.
    """
    for idx, row in enumerate(sources):
        if row.get("document_id") != document_id:
            continue
        row_pages = set(row.get("pages") or [])
        if not bracket_pages:
            return idx
        if not row_pages:
            row["pages"] = sorted(bracket_pages)
            return idx
        if row_pages & bracket_pages:
            return idx
    return None


def _find_url_row(sources: List[Dict], url: str) -> Optional[int]:
    """Match by canonical URL. URLs in prose may carry trailing sentence
    punctuation, tracking params, or a differently-cased host from what
    the tool registered — :func:`agentruntime.url_canonical.canonicalize`
    collapses all of that to one key."""
    url_norm = _canonicalize_url(url) or strip_trailing_punct(url)
    for idx, row in enumerate(sources):
        row_url = row.get("url") or ""
        row_norm = _canonicalize_url(row_url) or strip_trailing_punct(row_url)
        if row_norm == url_norm:
            return idx
    return None


def _reposition(
    cited_order: List[int],
    all_indices: List[int],
    sources: List[Dict],
) -> List[Dict]:
    cited_set = set(cited_order)
    new_order = cited_order + [i for i in all_indices if i not in cited_set]
    result: List[Dict] = []
    for new_pos, src_idx in enumerate(new_order):
        row = dict(sources[src_idx])
        row["position"] = new_pos
        result.append(row)
    return result


def _drop_ghost_sources(sources: List[Dict]) -> List[Dict]:
    """Rows with neither a document id nor a URL can't be saved or cited."""
    kept = [s for s in sources if s.get("document_id") is not None or s.get("url")]
    if len(kept) != len(sources):
        log.warning(
            "finalize_answer: dropped %d source row(s) with no document or URL",
            len(sources) - len(kept),
        )
    return kept


def _suppress_empty_doc_duplicates(sources: List[Dict]) -> List[Dict]:
    """A document row with no pages goes when a row of the same document has pages."""
    paged = {
        s["document_id"] for s in sources if s.get("document_id") is not None and s.get("pages")
    }
    return [
        s
        for s in sources
        if s.get("document_id") is None or s.get("pages") or s["document_id"] not in paged
    ]


def finalize_answer(
    text: str, sources: List[Dict], *, citations, configurable: dict
) -> Tuple[str, List[Dict], List[Dict]]:
    """The final answer with numbered ``[N]`` markers, its source rows and inline citations."""
    try:
        known = citations.known_documents(configurable)
    except Exception:
        log.exception("finalize_answer: loading the known documents failed; allowing any")
        known = None
    rows = _suppress_empty_doc_duplicates(_drop_ghost_sources(list(sources or [])))
    if known is not None:
        rows = [s for s in rows if s.get("document_id") is None or s["document_id"] in known]
    rows = register_inline_urls([{**s, "position": i} for i, s in enumerate(rows)], text or "")
    return finalize_inline_citations(text, rows, known_documents=known, fmt=citations.format)


class CachedDocuments:
    """``Citations`` whose known documents come from ``load(configurable)``, cached for ``ttl`` s."""

    def __init__(self, load, ttl: float = 60.0, format: CitationFormat = DEFAULT_FORMAT, key=None):
        self.load = load
        self.ttl = ttl
        self.format = format
        self.key = key or (lambda configurable: str(configurable.get("thread_id") or ""))
        self._cache: dict[str, tuple[float, Optional[set[int]]]] = {}
        self._lock = threading.Lock()

    def known_documents(self, configurable: dict) -> Optional[set[int]]:
        key = self.key(configurable)
        now = time.monotonic()
        with self._lock:
            entry = self._cache.get(key)
            if entry is not None and now - entry[0] < self.ttl:
                return entry[1]
        try:
            loaded = self.load(configurable)
        except Exception:
            log.exception("CachedDocuments: loading failed; allowing any document")
            return None
        ids = None if loaded is None else {int(i) for i in loaded}
        with self._lock:
            self._cache[key] = (now, ids)
        return ids
