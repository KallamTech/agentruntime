"""Drafting (SPEC §33, §36).

Long documents, tables, spreadsheets and programs the agent writes as versioned drafts instead of
in the chat, and edits the user accepts or rejects while a document or program is open.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import re
import sqlite3
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from typing import (
    Any,
    Awaitable,
    Callable,
    Iterable,
    Literal,
    Optional,
    Protocol,
    Sequence,
    TypeVar,
    Union,
)

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from agentruntime.code import LANGUAGES, CodeLimits, Sandbox, checked, format_result
from agentruntime.draft_kinds import (
    CODE,
    DOCUMENT,
    KINDS,
    SPREADSHEET,
    TABLE,
    TEXT_KINDS,
    UNKNOWN_KIND,
    DraftError,
    DraftExport,
    apply_grid_edit,
    check_content,
    check_language,
    export_draft,
    format_spreadsheet,
    format_table,
    kind_label,
    workbook_content,
)
from agentruntime.host import ToolPolicy, ToolRequest
from agentruntime.modules import ToolModule
from agentruntime.schema import fetch, pg_text, run, setup_connection
from agentruntime.search import _open, _transaction
from agentruntime.spreadsheets import SheetSource, find_source

Cell = Union[str, int, float, bool, None]

MAX_DRAFT_CHARS = 200_000
MAX_TITLE_CHARS = 200
MAX_DESCRIPTION_CHARS = 300
LIST_LIMIT = 50
DRAFTS_TABLE = "kare_drafts"
VERSIONS_TABLE = "kare_draft_versions"
PROPOSALS_TABLE = "kare_draft_proposals"
DRAFTING_MODULE = "drafting"
WRITE_DRAFT = "write_draft"
EDIT_DRAFT = "edit_draft"
READ_DRAFT = "read_draft"
LIST_DRAFTS = "list_drafts"
RUN_DRAFT = "run_draft"
OPERATIONS = ("replace", "append", "replace_selection")

DRAFTING_GUIDANCE = (
    "Write long documents (memos, letters, contracts, reports) as drafts: create one with "
    "write_draft and change it with edit_draft, never in the chat. Your chat reply stays brief, a "
    "sentence or two on what you wrote or changed, and never contains the draft's body or a "
    "section-by-section outline of it. Draft content is markdown: each heading, paragraph and list "
    "on its own lines, blocks separated by a blank line. Use replace with the full document to "
    "rewrite it and append to add to its start or end. When the user has a draft open, your edits "
    "to it are proposals the user accepts or rejects, and replace_selection replaces the text they "
    "selected. The draft content you are shown is its current state: an earlier edit that isn't in "
    "it was rejected or lost, so propose it again rather than telling the user to look for a "
    "pending change. A question about the open draft is answered in the chat, without editing it."
    " Tables, spreadsheets and programs are drafts too: write_draft with kind table (columns and"
    " rows), spreadsheet (sheets of rows of cells; a cell that starts with = is a formula such as"
    " =SUM(B2:B9), which stays live in the workbook the user downloads) or code (the source and its"
    " language). Change a table or spreadsheet with set_cells or append_rows, or replace it whole;"
    " those edits apply at once. A spreadsheet's look (number formats, bold, alignment, fill, column"
    " widths, frozen panes) and its named ranges are set with format."
)

WRITE_DESCRIPTION = (
    "Create a draft the user reads beside the chat: a long document (memo, letter, contract, "
    "report), a table, a spreadsheet or a program. kind: document (the default; content is the "
    "whole document in markdown), table (columns and rows), spreadsheet (sheets, each a name and "
    "rows of cells; a cell that starts with = is a formula; formats, widths and freeze set its look) "
    "or code (content is the source, language its language). Don't repeat the content in your reply."
)

FROM_FILE = (
    " from_file starts a spreadsheet from an Excel file (its id or a table alias): its formulas, values,"
    " number formats and named ranges."
)

EDIT_DESCRIPTION = (
    "Change a draft. A document or code: replace (content is the whole new text), append "
    "(content is added at position start or end) or replace_selection (content replaces the text "
    "the user selected in the open draft); edits to the draft the user has open are proposed to "
    "them to accept or reject, others apply at once. A table or spreadsheet: replace (columns and "
    "rows, or sheets), append_rows (rows added at the end of the table, or of sheet) or set_cells "
    "(cells: in a table by row number and column name, in a spreadsheet by reference such as B4 "
    "on sheet, the first when absent) or format (formats, widths, freeze on sheet, and names); these "
    "apply at once. Give a short description of the change."
)

READ_DESCRIPTION = (
    "Read a draft: its latest version, or an earlier one by number. A table or spreadsheet comes "
    "as a grid with row numbers (and a spreadsheet's column letters), formulas as written."
)

LIST_DESCRIPTION = (
    "List the drafts: id, title, kind and latest version, most recently changed first."
)

RUN_DESCRIPTION = (
    "Run a code draft in the sandbox and get back what it printed: its latest version, or an "
    "earlier one by number. It runs sealed off: no files, no network."
)

NO_SELECTION = (
    "replace_selection works on text the user has selected in the open draft, and there is none. "
    "Use replace or append, or ask the user to select the passage."
)


@dataclass(frozen=True)
class Selection:
    """Code points into the base version's content."""

    start: int
    end: int


@dataclass(frozen=True)
class ComposeSelection:
    start: int
    end: int
    text: str
    """The selected text, as the user saw it."""


@dataclass(frozen=True)
class Compose:
    """The draft the user has open, and what they selected in it."""

    draft: str
    selection: ComposeSelection | None = None


@dataclass(frozen=True)
class DraftEdit:
    operation: str
    content: str = ""
    position: str | None = None
    """For append; default end."""
    selection: Selection | None = None
    """For replace_selection."""
    description: str = ""
    columns: list | None = None
    """A table's, for replace."""
    rows: list | None = None
    """A table's for replace; the rows append_rows adds."""
    sheets: list | None = None
    """A spreadsheet's, for replace: ``[{name, rows}]``."""
    sheet: str | None = None
    """The sheet append_rows and set_cells change; the first when None."""
    cells: list | None = None
    """For set_cells: ``{row, column, value}`` in a table, ``{cell, value}`` in a spreadsheet."""
    formats: list | None = None
    """For format: ``{cells, number?, bold?, align?, fill?}`` added to the sheet's formats."""
    widths: dict | None = None
    """For format: column letters to widths; a None width removes one."""
    freeze: str | None = None
    """For format: the cell the sheet's panes freeze above and left of; A1 unfreezes."""
    names: list | None = None
    """For replace, the workbook's ``{name, ref}``; for format, names set (a None ref removes)."""


@dataclass(frozen=True)
class DraftVersion:
    draft: str
    version: int
    title: str
    content: Any
    """Markdown or source text; ``{columns, rows}`` for a table, ``{sheets}`` for a spreadsheet."""
    description: str
    by: str
    at: str
    """ISO 8601, UTC, milliseconds."""
    kind: str = DOCUMENT
    language: str | None = None
    """A code draft's."""


@dataclass(frozen=True)
class DraftInfo:
    id: str
    title: str
    version: int
    updated: str
    by: str
    kind: str = DOCUMENT
    language: str | None = None


@dataclass(frozen=True)
class VersionInfo:
    version: int
    description: str
    by: str
    at: str


@dataclass(frozen=True)
class Proposal:
    id: str
    draft: str
    base: int
    """The version it was proposed on."""
    operation: str
    position: str | None
    selection: Selection | None
    content: str
    description: str
    by: str
    at: str


def _collapse(text: str) -> str:
    return " ".join(text.split())


def _clean_title(title: str) -> str:
    clean = _collapse(title)
    if not clean:
        raise DraftError("A draft needs a title.")
    if len(clean) > MAX_TITLE_CHARS:
        raise DraftError(f"A title is limited to {MAX_TITLE_CHARS} characters.")
    return clean


def _clean_description(description: str | None) -> str:
    return _collapse(description or "")[:MAX_DESCRIPTION_CHARS].strip()


def _clean_by(by: str) -> str:
    who = by.strip()
    if not who:
        raise DraftError("An edit needs someone who made it.")
    return who


def _check_content(content: str) -> str:
    if not content.strip():
        raise DraftError("The draft would be empty.")
    if len(content) > MAX_DRAFT_CHARS:
        raise DraftError(
            f"A draft is limited to {MAX_DRAFT_CHARS} characters; this one would have"
            f" {len(content)}."
        )
    return content


_BREAKS = "\r\n"


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def apply_edit(content: Any, edit: Any, kind: str = DOCUMENT) -> Any:
    """The content ``edit`` makes of ``content``; raises a DraftError when it can't apply."""
    if kind not in TEXT_KINDS:
        return apply_grid_edit(kind, content, edit)
    operation = edit.operation
    if operation not in OPERATIONS:
        raise DraftError(
            f"Unknown operation {operation}: use replace, append or replace_selection."
        )
    if operation == "replace_selection":
        selection = edit.selection
        if selection is None:
            raise DraftError("replace_selection needs a selection.")
        start, end, n = selection.start, selection.end, len(content)
        if not (_is_int(start) and _is_int(end) and 0 <= start <= end <= n):
            raise DraftError(
                f"The selection {start} to {end} is outside the draft, which has {n} characters."
            )
        return _check_content(content[:start] + edit.content + content[end:])
    if not edit.content.strip():
        raise DraftError("The content is empty.")
    if operation == "replace":
        return _check_content(edit.content)
    position = edit.position or "end"
    if position not in ("start", "end"):
        raise DraftError("position is start or end.")
    if not content.strip():
        return _check_content(edit.content)
    first, second = (content, edit.content) if position == "end" else (edit.content, content)
    return _check_content(first.rstrip(_BREAKS) + "\n\n" + second.lstrip(_BREAKS))


def iso_time(at: datetime) -> str:
    """``at`` as stored: ISO 8601 in UTC with milliseconds."""
    utc = at.astimezone(timezone.utc)
    return utc.strftime("%Y-%m-%dT%H:%M:%S") + f".{utc.microsecond // 1000:03d}Z"


_ID = re.compile(r"[0-9]+")
_MAX_ID = 2**63 - 1


def _row_id(id: Any) -> int | None:
    text = str(id).strip()
    if not _ID.fullmatch(text):
        return None
    key = int(text)
    return key if key <= _MAX_ID else None


def _now() -> datetime:
    return datetime.now(timezone.utc)


T = TypeVar("T")
Maybe = Union[T, Awaitable[T]]


async def _maybe(value: Any) -> Any:
    return await value if inspect.isawaitable(value) else value


class DraftStore(Protocol):
    """Where drafts are kept (SPEC §33.1): ``SqliteDraftStore``, ``PostgresDraftStore`` or a
    host's own. Each method may return its value or an awaitable of it."""

    def create(
        self,
        title: str,
        content: Any,
        by: str,
        description: str = "",
        *,
        kind: str = DOCUMENT,
        language: str | None = None,
    ) -> Maybe[DraftVersion]: ...

    def list(self, *, drafts: Iterable[str] | None = None) -> Maybe[list[DraftInfo]]: ...

    def get(self, id: str, version: int | None = None) -> Maybe[DraftVersion | None]: ...

    def versions(self, id: str) -> Maybe[list[VersionInfo]]: ...

    def apply(self, id: str, edit: DraftEdit, by: str) -> Maybe[DraftVersion]: ...

    def propose(self, id: str, edit: DraftEdit, by: str) -> Maybe[Proposal]: ...

    def pending(self, id: str) -> Maybe[list[Proposal]]: ...

    def decide(self, proposal_id: str, accept: bool, by: str) -> Maybe[DraftVersion | None]: ...

    def rename(self, id: str, title: str) -> Maybe[None]: ...

    def remove(self, id: str) -> Maybe[bool]: ...


def _new_draft(
    title: str, content: Any, by: str, description: str, kind: str, language: str | None
) -> tuple[str, Any, str, str, str | None]:
    """The checked title, content, author, description and language of a new draft."""
    if kind not in KINDS:
        raise DraftError(UNKNOWN_KIND.format(kind=kind))
    clean = _clean_title(title)
    who = _clean_by(by)
    if kind in TEXT_KINDS:
        if not isinstance(content, str) or not content.strip():
            raise DraftError("The content is empty.")
        _check_content(content)
    else:
        content = check_content(kind, content)
    language = check_language(language) if kind == CODE else None
    return clean, content, who, _clean_description(description), language


def _proposed(base: DraftVersion, edit: DraftEdit) -> tuple[str | None, Selection | None, str]:
    """The position, selection and description of an edit proposed on ``base``."""
    if base.kind not in TEXT_KINDS:
        raise DraftError(f"Edits to a {base.kind} apply at once; they aren't proposed.")
    apply_edit(base.content, edit)
    position = (edit.position or "end") if edit.operation == "append" else None
    selection = (
        Selection(edit.selection.start, edit.selection.end)
        if edit.operation == "replace_selection" and edit.selection is not None
        else None
    )
    return position, selection, _clean_description(edit.description)


def _moved(proposal: Proposal, current: DraftVersion) -> bool:
    return proposal.selection is not None and proposal.base != current.version


def _check_selection(
    proposal: Proposal, before: DraftVersion | None, current: DraftVersion
) -> None:
    selection = proposal.selection or Selection(0, 0)
    start, end = selection.start, selection.end
    if before is None or before.content[start:end] != current.content[start:end]:
        raise DraftError(
            f"Draft {proposal.draft} changed since proposal {proposal.id} and the selected text is"
            " no longer where it was. Propose the edit again."
        )


def _version_of(draft: str, row: Any) -> DraftVersion:
    kind = row["kind"]
    return DraftVersion(
        draft,
        row["version"],
        row["title"],
        row["content"] if kind in TEXT_KINDS else json.loads(row["content"]),
        row["description"],
        row["by"],
        row["at"],
        kind,
        row["language"],
    )


def _info_of(row: Any) -> DraftInfo:
    return DraftInfo(
        str(row["id"]),
        row["title"],
        row["version"],
        row["at"],
        row["by"],
        row["kind"],
        row["language"],
    )


def _proposal_of(row: Any) -> Proposal:
    selection = None
    if row["sel_start"] is not None:
        selection = Selection(row["sel_start"], row["sel_end"])
    return Proposal(
        str(row["id"]),
        str(row["draft"]),
        row["base"],
        row["operation"],
        row["position"],
        selection,
        row["content"],
        row["description"],
        row["by"],
        row["at"],
    )


def _no_draft(id: str) -> DraftError:
    return DraftError(f"No draft {str(id).strip()}.")


class SqliteDraftStore:
    """Drafts, their versions and the edits proposed to them, in a SQLite file."""

    def __init__(self, path: str, *, clock: Callable[[], datetime] = _now) -> None:
        self.clock = clock
        self.db = _open(path)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(f"""
            CREATE TABLE IF NOT EXISTS {DRAFTS_TABLE} (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL,
                version INTEGER NOT NULL,
                kind TEXT NOT NULL DEFAULT 'document',
                language TEXT
            );
            CREATE TABLE IF NOT EXISTS {VERSIONS_TABLE} (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                draft INTEGER NOT NULL,
                version INTEGER NOT NULL,
                content TEXT NOT NULL,
                description TEXT NOT NULL,
                by TEXT NOT NULL,
                at TEXT NOT NULL,
                UNIQUE (draft, version)
            );
            CREATE TABLE IF NOT EXISTS {PROPOSALS_TABLE} (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                draft INTEGER NOT NULL,
                base INTEGER NOT NULL,
                operation TEXT NOT NULL,
                position TEXT,
                sel_start INTEGER,
                sel_end INTEGER,
                content TEXT NOT NULL,
                description TEXT NOT NULL,
                by TEXT NOT NULL,
                at TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS {PROPOSALS_TABLE}_draft ON {PROPOSALS_TABLE} (draft);
        """)
        have = {r["name"] for r in self.db.execute(f"PRAGMA table_info({DRAFTS_TABLE})")}
        if "kind" not in have:
            self.db.executescript(f"""
                ALTER TABLE {DRAFTS_TABLE} ADD COLUMN kind TEXT NOT NULL DEFAULT 'document';
                ALTER TABLE {DRAFTS_TABLE} ADD COLUMN language TEXT;
            """)

    def _now(self) -> str:
        return iso_time(self.clock())

    def create(
        self,
        title: str,
        content: Any,
        by: str,
        description: str = "",
        *,
        kind: str = DOCUMENT,
        language: str | None = None,
    ) -> DraftVersion:
        """A new draft at version 1."""
        clean, content, who, note, language = _new_draft(
            title, content, by, description, kind, language
        )
        at = self._now()

        def write() -> DraftVersion:
            draft = self.db.execute(
                f"INSERT INTO {DRAFTS_TABLE} (title, version, kind, language) VALUES (?, 1, ?, ?)",
                (clean, kind, language),
            ).lastrowid
            self.db.execute(
                f"INSERT INTO {VERSIONS_TABLE} (draft, version, content, description, by, at)"
                " VALUES (?, 1, ?, ?, ?, ?)",
                (draft, _stored(kind, content), note, who, at),
            )
            return DraftVersion(str(draft), 1, clean, content, note, who, at, kind, language)

        return _transaction(self.db, write)

    def list(self, *, drafts: Iterable[str] | None = None) -> list[DraftInfo]:
        """The drafts, most recently changed first."""
        ids = None
        if drafts is not None:
            ids = json.dumps([i for i in (_row_id(d) for d in drafts) if i is not None])
        rows = self.db.execute(
            "SELECT d.id, d.title, d.version, d.kind, d.language, v.at, v.by"
            f" FROM {DRAFTS_TABLE} d"
            f" JOIN {VERSIONS_TABLE} v ON v.draft = d.id AND v.version = d.version"
            " WHERE (? IS NULL OR d.id IN (SELECT value FROM json_each(?)))"
            " ORDER BY v.id DESC",
            (ids, ids),
        )
        return [_info_of(r) for r in rows]

    def get(self, id: str, version: int | None = None) -> DraftVersion | None:
        """A version of the draft, its latest when ``version`` is None; None when there is none."""
        key = _row_id(id)
        if key is None:
            return None
        row = self.db.execute(
            "SELECT d.title, d.kind, d.language, v.version, v.content, v.description, v.by, v.at"
            f" FROM {DRAFTS_TABLE} d"
            f" JOIN {VERSIONS_TABLE} v ON v.draft = d.id AND v.version = COALESCE(?, d.version)"
            " WHERE d.id = ?",
            (version, key),
        ).fetchone()
        return None if row is None else _version_of(str(key), row)

    def versions(self, id: str) -> list[VersionInfo]:
        """The draft's versions, oldest first; none for an unknown draft."""
        key = _row_id(id)
        if key is None:
            return []
        rows = self.db.execute(
            f"SELECT version, description, by, at FROM {VERSIONS_TABLE} WHERE draft = ?"
            " ORDER BY version",
            (key,),
        )
        return [VersionInfo(r["version"], r["description"], r["by"], r["at"]) for r in rows]

    def _current(self, id: str) -> DraftVersion:
        found = self.get(id)
        if found is None:
            raise _no_draft(id)
        return found

    def _write(self, base: DraftVersion, content: Any, description: str, by: str) -> DraftVersion:
        version = base.version + 1
        at = self._now()
        self.db.execute(
            f"INSERT INTO {VERSIONS_TABLE} (draft, version, content, description, by, at)"
            " VALUES (?, ?, ?, ?, ?, ?)",
            (int(base.draft), version, _stored(base.kind, content), description, by, at),
        )
        self.db.execute(
            f"UPDATE {DRAFTS_TABLE} SET version = ? WHERE id = ?", (version, int(base.draft))
        )
        return DraftVersion(
            base.draft,
            version,
            base.title,
            content,
            description,
            by,
            at,
            base.kind,
            base.language,
        )

    def apply(self, id: str, edit: DraftEdit, by: str) -> DraftVersion:
        """Apply the edit to the latest version, making the next one."""
        who = _clean_by(by)

        def write() -> DraftVersion:
            base = self._current(id)
            content = apply_edit(base.content, edit, base.kind)
            return self._write(base, content, _clean_description(edit.description), who)

        return _transaction(self.db, write)

    def propose(self, id: str, edit: DraftEdit, by: str) -> Proposal:
        """Keep the edit, checked against the latest version, for the user to accept or
        reject."""
        who = _clean_by(by)

        def write() -> Proposal:
            base = self._current(id)
            position, selection, description = _proposed(base, edit)
            at = self._now()
            pid = self.db.execute(
                f"INSERT INTO {PROPOSALS_TABLE} (draft, base, operation, position, sel_start,"
                " sel_end, content, description, by, at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    int(base.draft),
                    base.version,
                    edit.operation,
                    position,
                    selection.start if selection else None,
                    selection.end if selection else None,
                    edit.content,
                    description,
                    who,
                    at,
                ),
            ).lastrowid
            return Proposal(
                str(pid),
                base.draft,
                base.version,
                edit.operation,
                position,
                selection,
                edit.content,
                description,
                who,
                at,
            )

        return _transaction(self.db, write)

    def pending(self, id: str) -> list[Proposal]:
        """The draft's proposals waiting for a decision, oldest first."""
        key = _row_id(id)
        if key is None:
            return []
        rows = self.db.execute(
            f"SELECT * FROM {PROPOSALS_TABLE} WHERE draft = ? ORDER BY id", (key,)
        )
        return [_proposal_of(r) for r in rows]

    def decide(self, proposal_id: str, accept: bool, by: str) -> DraftVersion | None:
        """Accept (the new version) or reject (None) a pending proposal; either way it is no
        longer pending."""
        who = _clean_by(by)
        key = _row_id(proposal_id)

        def write() -> DraftVersion | None:
            row = None
            if key is not None:
                row = self.db.execute(
                    f"SELECT * FROM {PROPOSALS_TABLE} WHERE id = ?", (key,)
                ).fetchone()
            if row is None:
                raise DraftError(f"No pending proposal {str(proposal_id).strip()}.")
            p = _proposal_of(row)
            if not accept:
                self.db.execute(f"DELETE FROM {PROPOSALS_TABLE} WHERE id = ?", (key,))
                return None
            current = self._current(p.draft)
            if _moved(p, current):
                _check_selection(p, self.get(p.draft, p.base), current)
            content = apply_edit(current.content, p)
            self.db.execute(f"DELETE FROM {PROPOSALS_TABLE} WHERE id = ?", (key,))
            return self._write(current, content, p.description, who)

        return _transaction(self.db, write)

    def rename(self, id: str, title: str) -> None:
        clean = _clean_title(title)
        key = _row_id(id)
        changed = 0
        if key is not None:
            changed = self.db.execute(
                f"UPDATE {DRAFTS_TABLE} SET title = ? WHERE id = ?", (clean, key)
            ).rowcount
        if not changed:
            raise _no_draft(id)

    def remove(self, id: str) -> bool:
        """Delete the draft, its versions and its proposals; whether it existed."""
        key = _row_id(id)
        if key is None:
            return False

        def write() -> bool:
            self.db.execute(f"DELETE FROM {VERSIONS_TABLE} WHERE draft = ?", (key,))
            self.db.execute(f"DELETE FROM {PROPOSALS_TABLE} WHERE draft = ?", (key,))
            return self.db.execute(f"DELETE FROM {DRAFTS_TABLE} WHERE id = ?", (key,)).rowcount > 0

        return _transaction(self.db, write)

    def close(self) -> None:
        self.db.close()


def _pg_edit(edit: DraftEdit) -> DraftEdit:
    return replace(edit, content=pg_text(edit.content), description=pg_text(edit.description))


_PG_VERSION = (
    'SELECT d.title, d.kind, d.language, v.version, v.content, v.description, v."by", v.at'
    f" FROM {DRAFTS_TABLE} d"
    f" JOIN {VERSIONS_TABLE} v ON v.draft = d.id AND v.version = COALESCE(%s::bigint, d.version)"
    " WHERE d.id = %s"
)


class PostgresDraftStore:
    """Drafts in Postgres, in the same tables as ``SqliteDraftStore`` (SPEC §33.1).

    ``pool`` is a psycopg ``AsyncConnectionPool``; ``setup()`` creates the tables. Postgres text
    can't hold U+0000, so it is dropped from what the store keeps.
    """

    def __init__(self, pool, *, clock: Callable[[], datetime] = _now) -> None:
        self._pool = pool
        self.clock = clock

    async def setup(self) -> None:
        async with setup_connection(self._pool) as conn:
            await conn.execute(f"""
                CREATE TABLE IF NOT EXISTS {DRAFTS_TABLE} (
                    id bigint GENERATED BY DEFAULT AS IDENTITY PRIMARY KEY,
                    title text NOT NULL,
                    version integer NOT NULL,
                    kind text NOT NULL DEFAULT 'document',
                    language text
                )""")
            await conn.execute(f"""
                CREATE TABLE IF NOT EXISTS {VERSIONS_TABLE} (
                    id bigint GENERATED BY DEFAULT AS IDENTITY PRIMARY KEY,
                    draft bigint NOT NULL,
                    version integer NOT NULL,
                    content text NOT NULL,
                    description text NOT NULL,
                    "by" text NOT NULL,
                    at text NOT NULL,
                    UNIQUE (draft, version)
                )""")
            await conn.execute(f"""
                CREATE TABLE IF NOT EXISTS {PROPOSALS_TABLE} (
                    id bigint GENERATED BY DEFAULT AS IDENTITY PRIMARY KEY,
                    draft bigint NOT NULL,
                    base integer NOT NULL,
                    operation text NOT NULL,
                    position text,
                    sel_start bigint,
                    sel_end bigint,
                    content text NOT NULL,
                    description text NOT NULL,
                    "by" text NOT NULL,
                    at text NOT NULL
                )""")
            await conn.execute(
                f"CREATE INDEX IF NOT EXISTS {PROPOSALS_TABLE}_draft ON {PROPOSALS_TABLE} (draft)"
            )

    def _now(self) -> str:
        return iso_time(self.clock())

    async def create(
        self,
        title: str,
        content: Any,
        by: str,
        description: str = "",
        *,
        kind: str = DOCUMENT,
        language: str | None = None,
    ) -> DraftVersion:
        clean, content, who, note, language = _new_draft(
            pg_text(title), pg_text(content), pg_text(by), pg_text(description), kind, language
        )
        at = self._now()
        async with self._pool.connection() as conn, conn.transaction():
            (row,) = await fetch(
                conn,
                f"INSERT INTO {DRAFTS_TABLE} (title, version, kind, language)"
                " VALUES (%s, 1, %s, %s) RETURNING id",
                (clean, kind, language),
            )
            await conn.execute(
                f'INSERT INTO {VERSIONS_TABLE} (draft, version, content, description, "by", at)'
                " VALUES (%s, 1, %s, %s, %s, %s)",
                (row["id"], _stored(kind, content), note, who, at),
            )
        return DraftVersion(str(row["id"]), 1, clean, content, note, who, at, kind, language)

    async def list(self, *, drafts: Iterable[str] | None = None) -> list[DraftInfo]:
        ids = None
        if drafts is not None:
            ids = [i for i in (_row_id(d) for d in drafts) if i is not None]
        async with self._pool.connection() as conn:
            rows = await fetch(
                conn,
                'SELECT d.id, d.title, d.version, d.kind, d.language, v.at, v."by"'
                f" FROM {DRAFTS_TABLE} d"
                f" JOIN {VERSIONS_TABLE} v ON v.draft = d.id AND v.version = d.version"
                " WHERE (%s::bigint[] IS NULL OR d.id = ANY(%s::bigint[]))"
                " ORDER BY v.id DESC",
                (ids, ids),
            )
        return [_info_of(r) for r in rows]

    async def _version(self, conn, id: str, version: int | None = None) -> DraftVersion | None:
        key = _row_id(id)
        if key is None:
            return None
        rows = await fetch(conn, _PG_VERSION, (version, key))
        return _version_of(str(key), rows[0]) if rows else None

    async def get(self, id: str, version: int | None = None) -> DraftVersion | None:
        async with self._pool.connection() as conn:
            return await self._version(conn, id, version)

    async def versions(self, id: str) -> list[VersionInfo]:
        key = _row_id(id)
        if key is None:
            return []
        async with self._pool.connection() as conn:
            rows = await fetch(
                conn,
                f'SELECT version, description, "by", at FROM {VERSIONS_TABLE} WHERE draft = %s'
                " ORDER BY version",
                (key,),
            )
        return [VersionInfo(r["version"], r["description"], r["by"], r["at"]) for r in rows]

    async def _current(self, conn, id: str) -> DraftVersion:
        key = _row_id(id)
        if key is not None:
            await conn.execute(f"SELECT 1 FROM {DRAFTS_TABLE} WHERE id = %s FOR UPDATE", (key,))
        found = await self._version(conn, id)
        if found is None:
            raise _no_draft(id)
        return found

    async def _write(
        self, conn, base: DraftVersion, content: Any, description: str, by: str
    ) -> DraftVersion:
        version = base.version + 1
        at = self._now()
        await conn.execute(
            f'INSERT INTO {VERSIONS_TABLE} (draft, version, content, description, "by", at)'
            " VALUES (%s, %s, %s, %s, %s, %s)",
            (int(base.draft), version, _stored(base.kind, content), description, by, at),
        )
        await conn.execute(
            f"UPDATE {DRAFTS_TABLE} SET version = %s WHERE id = %s", (version, int(base.draft))
        )
        return DraftVersion(
            base.draft,
            version,
            base.title,
            content,
            description,
            by,
            at,
            base.kind,
            base.language,
        )

    async def apply(self, id: str, edit: DraftEdit, by: str) -> DraftVersion:
        who = _clean_by(pg_text(by))
        edit = _pg_edit(edit)
        async with self._pool.connection() as conn, conn.transaction():
            base = await self._current(conn, id)
            content = apply_edit(base.content, edit, base.kind)
            return await self._write(conn, base, content, _clean_description(edit.description), who)

    async def propose(self, id: str, edit: DraftEdit, by: str) -> Proposal:
        who = _clean_by(pg_text(by))
        edit = _pg_edit(edit)
        async with self._pool.connection() as conn, conn.transaction():
            base = await self._current(conn, id)
            position, selection, description = _proposed(base, edit)
            content = edit.content
            at = self._now()
            (row,) = await fetch(
                conn,
                f"INSERT INTO {PROPOSALS_TABLE} (draft, base, operation, position, sel_start,"
                ' sel_end, content, description, "by", at)'
                " VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s) RETURNING id",
                (
                    int(base.draft),
                    base.version,
                    edit.operation,
                    position,
                    selection.start if selection else None,
                    selection.end if selection else None,
                    content,
                    description,
                    who,
                    at,
                ),
            )
        return Proposal(
            str(row["id"]),
            base.draft,
            base.version,
            edit.operation,
            position,
            selection,
            content,
            description,
            who,
            at,
        )

    async def pending(self, id: str) -> list[Proposal]:
        key = _row_id(id)
        if key is None:
            return []
        async with self._pool.connection() as conn:
            rows = await fetch(
                conn, f"SELECT * FROM {PROPOSALS_TABLE} WHERE draft = %s ORDER BY id", (key,)
            )
        return [_proposal_of(r) for r in rows]

    async def decide(self, proposal_id: str, accept: bool, by: str) -> DraftVersion | None:
        who = _clean_by(pg_text(by))
        key = _row_id(proposal_id)
        async with self._pool.connection() as conn, conn.transaction():
            rows = []
            if key is not None:
                rows = await fetch(
                    conn, f"SELECT * FROM {PROPOSALS_TABLE} WHERE id = %s FOR UPDATE", (key,)
                )
            if not rows:
                raise DraftError(f"No pending proposal {str(proposal_id).strip()}.")
            p = _proposal_of(rows[0])
            if not accept:
                await conn.execute(f"DELETE FROM {PROPOSALS_TABLE} WHERE id = %s", (key,))
                return None
            current = await self._current(conn, p.draft)
            if _moved(p, current):
                _check_selection(p, await self._version(conn, p.draft, p.base), current)
            content = apply_edit(current.content, p)
            await conn.execute(f"DELETE FROM {PROPOSALS_TABLE} WHERE id = %s", (key,))
            return await self._write(conn, current, content, p.description, who)

    async def rename(self, id: str, title: str) -> None:
        clean = _clean_title(pg_text(title))
        key = _row_id(id)
        changed = 0
        if key is not None:
            async with self._pool.connection() as conn:
                changed = await run(
                    conn, f"UPDATE {DRAFTS_TABLE} SET title = %s WHERE id = %s", (clean, key)
                )
        if not changed:
            raise _no_draft(id)

    async def remove(self, id: str) -> bool:
        key = _row_id(id)
        if key is None:
            return False
        async with self._pool.connection() as conn, conn.transaction():
            await conn.execute(f"SELECT 1 FROM {DRAFTS_TABLE} WHERE id = %s FOR UPDATE", (key,))
            await conn.execute(f"DELETE FROM {VERSIONS_TABLE} WHERE draft = %s", (key,))
            await conn.execute(f"DELETE FROM {PROPOSALS_TABLE} WHERE draft = %s", (key,))
            return await run(conn, f"DELETE FROM {DRAFTS_TABLE} WHERE id = %s", (key,)) > 0


_DONE = {
    "replace": "whole draft replaced",
    "start": "added at the start",
    "end": "added at the end",
    "replace_selection": "selection replaced",
}


def _what(edit: DraftEdit) -> str:
    return _DONE[(edit.position or "end") if edit.operation == "append" else edit.operation]


def _stored(kind: str, content: Any) -> str:
    if kind in TEXT_KINDS:
        return content
    return json.dumps(content, ensure_ascii=False, separators=(",", ":"))


def format_draft(version: DraftVersion, latest: int | None = None) -> str:
    """A version as ``read_draft`` shows it."""
    latest = version.version if latest is None else latest
    kind = version.kind
    label = "" if kind == DOCUMENT else f"{kind_label(kind, version.language)}, "
    body = version.content
    if kind == TABLE:
        body = format_table(version.content)
    elif kind == SPREADSHEET:
        body = format_spreadsheet(version.content)
    return (
        f"Draft {version.draft}: {version.title} ({label}version {version.version} of {latest})"
        f"\n\n{body}"
    )


def _count(n: int, one: str, many: str) -> str:
    return f"1 {one}" if n == 1 else f"{n} {many}"


def _what_grid(kind: str, edit: DraftEdit) -> str:
    if edit.operation == "replace":
        return f"whole {kind} replaced"
    if edit.operation == "format":
        return "formatting changed"
    if edit.operation == "append_rows":
        return _count(len(edit.rows or []), "row added", "rows added")
    return _count(len(edit.cells or []), "cell set", "cells set")


class _Format(BaseModel):
    cells: str = Field(description="A cell or range, such as B2:B9.")
    number: Optional[str] = Field(default=None, description="A number format, such as #,##0.00.")
    bold: Optional[bool] = None
    align: Optional[Literal["left", "center", "right"]] = None
    fill: Optional[str] = Field(default=None, description="A color, such as #FFEE88.")


class _Name(BaseModel):
    name: str
    ref: Optional[str] = Field(default=None, description="Such as Model!$B$1.")


class _Sheet(BaseModel):
    name: str = Field(description="The sheet's name, at most 31 characters.")
    rows: list[list[Cell]] = Field(
        description="Its rows, each a list of cells from column A; a cell starting with = is a"
        " formula."
    )
    formats: Optional[list[_Format]] = None
    widths: Optional[dict[str, float]] = Field(
        default=None, description='Column widths, such as {"A": 24}.'
    )
    freeze: Optional[str] = Field(
        default=None, description="Freeze the rows above and columns left of this cell."
    )


class _SheetValues(BaseModel):
    name: str = Field(description="The sheet's name.")
    rows: list[list[Cell]] = Field(description="Its rows, from column A; = starts a formula.")


class _CellPatch(BaseModel):
    row: Optional[int] = Field(default=None, description="A table's row number, from 1.")
    column: Optional[str] = Field(default=None, description="A table's column name.")
    cell: Optional[str] = Field(default=None, description="A spreadsheet's cell, such as B4.")
    value: Cell = Field(description="The new value: text, a number, true, false or null.")


class _WriteArgs(BaseModel):
    title: str = Field(description="The draft's title.")
    kind: Optional[Literal["document", "table", "spreadsheet", "code"]] = Field(
        default=None, description="document (default), table, spreadsheet or code."
    )
    content: Optional[str] = Field(
        default=None, description="A document's markdown, or a program's source."
    )
    language: Optional[str] = Field(
        default=None, description="For code: its language, such as python."
    )
    columns: Optional[list[str]] = Field(default=None, description="For a table: column names.")
    rows: Optional[list[list[Cell]]] = Field(
        default=None, description="For a table: its rows, each a list of cells."
    )
    sheets: Optional[list[_Sheet]] = Field(default=None, description="For a spreadsheet.")
    names: Optional[list[_Name]] = Field(
        default=None, description="For a spreadsheet: named ranges."
    )
    description: Optional[str] = Field(
        default=None, description="What this first version is, in a few words."
    )


class _WriteFromArgs(_WriteArgs):
    from_file: Optional[str] = Field(
        default=None, description="For a spreadsheet: an Excel file to start from."
    )


class _EditArgs(BaseModel):
    draft: str = Field(description="The draft's id.")
    operation: Literal[
        "replace", "append", "replace_selection", "append_rows", "set_cells", "format"
    ] = Field(
        description="Documents and code: replace, append or replace_selection. Tables and"
        " spreadsheets: replace, append_rows or set_cells; spreadsheets also format."
    )
    content: Optional[str] = Field(
        default=None,
        description="Documents and code: the whole text, the part to add, or the selection's"
        " replacement.",
    )
    position: Optional[Literal["start", "end"]] = Field(
        default=None, description="For append: start or end (default)."
    )
    columns: Optional[list[str]] = Field(default=None, description="replace: a table's columns.")
    rows: Optional[list[list[Cell]]] = Field(
        default=None, description="replace: a table's rows; append_rows: the rows to add."
    )
    sheets: Optional[list[_SheetValues]] = Field(
        default=None,
        description="replace: a spreadsheet's sheets; each keeps the look of the sheet it replaces.",
    )
    sheet: Optional[str] = Field(
        default=None, description="The spreadsheet's sheet to change; the first when absent."
    )
    cells: Optional[list[_CellPatch]] = Field(default=None, description="set_cells: the cells.")
    formats: Optional[list[_Format]] = Field(
        default=None, description="format: formats added to the sheet."
    )
    widths: Optional[dict[str, Optional[float]]] = Field(
        default=None, description="format: column widths; null removes one."
    )
    freeze: Optional[str] = Field(default=None, description="format: a cell; A1 unfreezes.")
    names: Optional[list[_Name]] = Field(
        default=None,
        description="replace: the named ranges; format: names to set, an empty ref removes one.",
    )
    description: Optional[str] = Field(default=None, description="The change, in a few words.")


class _ReadArgs(BaseModel):
    draft: str = Field(description="The draft's id.")
    version: Optional[int] = Field(
        default=None, description="A version number; the latest when absent."
    )


class _ListArgs(BaseModel):
    pass


def _arg_text(args: Any, key: str) -> str:
    value = args.get(key) if isinstance(args, dict) else None
    return str("" if value is None else value)[:80]


def _agent(configurable: dict) -> str:
    return "agent"


def _plain(items: list | None) -> list | None:
    if items is None:
        return None
    return [i.model_dump() if isinstance(i, BaseModel) else i for i in items]


_Workbooks = Sequence[SheetSource] | None


async def _from_file(
    workbooks: Callable[[dict], Any], configurable: dict, given: str, file_limits: Any
) -> dict | str:
    from agentruntime.files import DEFAULT_LIMITS, FileError, read_cells

    listed = workbooks(configurable)
    if inspect.isawaitable(listed):
        listed = await listed
    found = find_source(listed or [], given)
    if found is None:
        return f'No spreadsheet "{given.strip()}".'
    source = found[0]
    if source.kind != "xlsx":
        return f'"{source.title}" is a CSV file; a spreadsheet draft starts from an Excel file.'
    data = source.data()
    if inspect.isawaitable(data):
        data = await data
    try:
        book = await asyncio.to_thread(
            read_cells, bytes(data), file_limits or DEFAULT_LIMITS, serials=True
        )
    except FileError as err:
        return f'"{source.title}" could not be read: {err}'
    return {"content": workbook_content(book), "title": source.title}


def drafting_module(
    store: DraftStore,
    *,
    drafts: Callable[[dict], Iterable[str] | None] | None = None,
    compose: Callable[[dict], Compose | None] | None = None,
    by: Callable[[dict], str] = _agent,
    on_create: Callable[[dict, DraftInfo], Awaitable[None] | None] | None = None,
    sandbox: Sandbox | None = None,
    code_limits: CodeLimits | None = None,
    workbooks: Callable[[dict], _Workbooks | Awaitable[_Workbooks]] | None = None,
    file_limits: Any = None,
) -> ToolModule:
    """The ``drafting`` module: write_draft, edit_draft, read_draft and list_drafts over a
    store, and run_draft when given a sandbox. ``workbooks(configurable)`` gives the Excel files a
    spreadsheet draft may start from (write_draft's from_file)."""
    limits = code_limits or CodeLimits()

    def build(request: ToolRequest) -> list:
        configurable = request.configurable
        listed = drafts(configurable) if drafts is not None else None
        visible = None
        if listed is not None:
            visible = {i for i in (_row_id(d) for d in listed) if i is not None}
        author = by(configurable)
        open_draft = compose(configurable) if compose is not None else None

        def sees(draft: str) -> bool:
            key = _row_id(draft)
            return key is not None and (visible is None or key in visible)

        def missing(draft: str) -> str:
            return f"No draft {str(draft).strip()}."

        async def write_draft(
            title: str,
            kind: str | None = None,
            content: str | None = None,
            language: str | None = None,
            columns: list | None = None,
            rows: list | None = None,
            sheets: list | None = None,
            names: list | None = None,
            description: str | None = None,
            from_file: str | None = None,
        ) -> str:
            kind = kind or (SPREADSHEET if from_file is not None else DOCUMENT)
            given: Any = content or ""
            if kind == TABLE:
                given = {"columns": columns, "rows": rows}
            elif kind == SPREADSHEET:
                given = {"sheets": _plain(sheets), "names": _plain(names)}
            if from_file is not None:
                if kind != SPREADSHEET:
                    return "from_file starts a spreadsheet draft."
                if sheets is not None:
                    return "Give from_file or sheets, not both."
                assert workbooks is not None
                loaded = await _from_file(workbooks, configurable, from_file, file_limits)
                if isinstance(loaded, str):
                    return loaded
                given = loaded["content"]
                description = description or f'From "{loaded["title"]}"'

            try:
                made = await _maybe(
                    store.create(
                        title, given, author, description or "", kind=kind, language=language
                    )
                )
            except DraftError as err:
                return str(err)
            if visible is not None:
                visible.add(int(made.draft))
            if on_create is not None:
                info = DraftInfo(
                    made.draft, made.title, 1, made.at, made.by, made.kind, made.language
                )
                result = on_create(configurable, info)
                if inspect.isawaitable(result):
                    await result
            return f"Draft {made.draft} created: {made.title} (version 1)."

        async def edit_draft(
            draft: str,
            operation: str,
            content: str | None = None,
            position: str | None = None,
            columns: list | None = None,
            rows: list | None = None,
            sheets: list | None = None,
            sheet: str | None = None,
            cells: list | None = None,
            formats: list | None = None,
            widths: dict | None = None,
            freeze: str | None = None,
            names: list | None = None,
            description: str | None = None,
        ) -> str:
            current = await _maybe(store.get(draft)) if sees(draft) else None
            if current is None:
                return missing(draft)
            if current.kind not in TEXT_KINDS:
                change = DraftEdit(
                    operation,
                    description=description or "",
                    columns=columns,
                    rows=rows,
                    sheets=_plain(sheets),
                    sheet=sheet,
                    cells=_plain(cells),
                    formats=_plain(formats),
                    widths=widths,
                    freeze=freeze,
                    names=_plain(names),
                )
                try:
                    made = await _maybe(store.apply(draft, change, author))
                except DraftError as err:
                    return str(err)
                return (
                    f"Draft {made.draft} updated to version {made.version}"
                    f" ({_what_grid(current.kind, change)})."
                )
            composing = open_draft is not None and _row_id(open_draft.draft) == _row_id(draft)
            selection = None
            if operation == "replace_selection":
                chosen = open_draft.selection if composing and open_draft is not None else None
                if chosen is None or not chosen.text.strip():
                    return NO_SELECTION
                if current.content[chosen.start : chosen.end] != chosen.text:
                    return (
                        f"The user's selection no longer matches draft {current.draft}. Ask them"
                        " to select the passage again, or use replace."
                    )
                selection = Selection(chosen.start, chosen.end)
            change = DraftEdit(
                operation,
                content or "",
                (position or "end") if operation == "append" else None,
                selection,
                description or "",
            )
            try:
                if composing:
                    proposal = await _maybe(store.propose(draft, change, author))
                    return (
                        f"Proposal {proposal.id} on draft {proposal.draft} ({_what(change)}) is"
                        " waiting for the user to accept or reject it."
                    )
                made = await _maybe(store.apply(draft, change, author))
            except DraftError as err:
                return str(err)
            return f"Draft {made.draft} updated to version {made.version} ({_what(change)})."

        async def version_of(draft: str, version: int | None) -> DraftVersion | str:
            latest = await _maybe(store.get(draft)) if sees(draft) else None
            if latest is None:
                return missing(draft)
            if version is None:
                return latest
            found = await _maybe(store.get(draft, version))
            if found is None:
                return (
                    f"Draft {latest.draft} has no version {version}; its latest is"
                    f" {latest.version}."
                )
            return found

        async def read_draft(draft: str, version: int | None = None) -> str:
            found = await version_of(draft, version)
            if isinstance(found, str):
                return found
            latest = found if version is None else await _maybe(store.get(draft))
            return format_draft(found, latest.version if latest else found.version)

        async def list_drafts() -> str:
            found = await _maybe(
                store.list(drafts=None if visible is None else [str(i) for i in visible])
            )
            if not found:
                return "No drafts yet."
            lines = [
                f"{d.id}: {d.title} ("
                + ("" if d.kind == DOCUMENT else f"{kind_label(d.kind, d.language)}, ")
                + f"version {d.version})"
                for d in found[:LIST_LIMIT]
            ]
            if len(found) > LIST_LIMIT:
                lines.append(f"({len(found) - LIST_LIMIT} more not listed)")
            return "\n".join(lines)

        async def run_draft(draft: str, version: int | None = None) -> str:
            found = await version_of(draft, version)
            if isinstance(found, str):
                return found
            if found.kind != CODE:
                return f"Draft {found.draft} is a {found.kind}; run_draft runs code drafts."
            try:
                checked(found.language or "", found.content, limits, LANGUAGES)
            except ValueError as err:
                return str(err)
            assert sandbox is not None
            return format_result(await sandbox.run(found.language, found.content, limits), limits)

        tools = [
            StructuredTool.from_function(
                coroutine=write_draft,
                name=WRITE_DRAFT,
                description=WRITE_DESCRIPTION + (FROM_FILE if workbooks is not None else ""),
                args_schema=_WriteFromArgs if workbooks is not None else _WriteArgs,
            ),
            StructuredTool.from_function(
                coroutine=edit_draft,
                name=EDIT_DRAFT,
                description=EDIT_DESCRIPTION,
                args_schema=_EditArgs,
            ),
            StructuredTool.from_function(
                coroutine=read_draft,
                name=READ_DRAFT,
                description=READ_DESCRIPTION,
                args_schema=_ReadArgs,
            ),
            StructuredTool.from_function(
                coroutine=list_drafts,
                name=LIST_DRAFTS,
                description=LIST_DESCRIPTION,
                args_schema=_ListArgs,
            ),
        ]
        if sandbox is not None:
            tools.append(
                StructuredTool.from_function(
                    coroutine=run_draft,
                    name=RUN_DRAFT,
                    description=RUN_DESCRIPTION,
                    args_schema=_ReadArgs,
                )
            )
        return tools

    return ToolModule(
        name=DRAFTING_MODULE,
        build=build,
        policy=ToolPolicy(concurrent=frozenset({READ_DRAFT, LIST_DRAFTS})),
        labels={
            WRITE_DRAFT: lambda args: f"Writing {_arg_text(args, 'title')}",
            EDIT_DRAFT: lambda args: f"Editing draft {_arg_text(args, 'draft')}",
            READ_DRAFT: lambda args: f"Reading draft {_arg_text(args, 'draft')}",
            LIST_DRAFTS: lambda args: "Listing drafts",
            RUN_DRAFT: lambda args: f"Running draft {_arg_text(args, 'draft')}",
        },
    )


__all__ = [
    "CODE",
    "DOCUMENT",
    "DRAFTING_GUIDANCE",
    "DRAFTING_MODULE",
    "EDIT_DRAFT",
    "KINDS",
    "LIST_DRAFTS",
    "MAX_DESCRIPTION_CHARS",
    "MAX_DRAFT_CHARS",
    "MAX_TITLE_CHARS",
    "READ_DRAFT",
    "RUN_DRAFT",
    "SPREADSHEET",
    "TABLE",
    "WRITE_DRAFT",
    "Compose",
    "ComposeSelection",
    "DraftEdit",
    "DraftError",
    "DraftExport",
    "DraftInfo",
    "DraftStore",
    "DraftVersion",
    "PostgresDraftStore",
    "Proposal",
    "Selection",
    "SqliteDraftStore",
    "VersionInfo",
    "apply_edit",
    "drafting_module",
    "export_draft",
    "format_draft",
    "iso_time",
    "workbook_content",
]
