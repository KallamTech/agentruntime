"""Conformance cases: the engine's behaviour as data, for this and any other implementation.

Each case in ``cases/`` is a JSON file: a host (scripted tools, policy,
limits, memory, enhancer, guard, digester, sub-agents), the models' scripted
replies, and the steps a client takes (user messages, resumes, task asks).
``expect`` holds what the engine must do: every request it sends each model,
the thread's messages afterwards, and per step the events it streams and the
pause it ends on. ``SPEC.md`` §13 describes the format; ``run_case`` is the
Python runner, and ``python -m agentruntime.conformance --record`` rewrites
the expectations from it.
"""

from __future__ import annotations

import asyncio
import base64
import dataclasses
import hashlib
import inspect
import json
import os
import tempfile
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Sequence
from urllib.parse import urlsplit

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    ToolMessage,
)
from langchain_core.tools import StructuredTool
from pydantic import Field, create_model

from agentruntime.attachments import Attachments
from agentruntime.aux_model import AuxModel
from agentruntime.browser import BrowserError, PageView, browser_module
from agentruntime.citations import CachedDocuments, CitationFormat, SourceCollector, finalize_answer
from agentruntime.classify import ModelClassifier
from agentruntime.code import CodeLimits, CodeResult, code_module
from agentruntime.code.toolmaker import INPUT_FILE, MadeCapability, MadeTool, toolmaker_module
from agentruntime.confirm import approved
from agentruntime.context_window import clean_schema
from agentruntime.digest import ModelDigester
from agentruntime.drafting import (
    Compose,
    ComposeSelection,
    DraftEdit,
    DraftError,
    PostgresDraftStore,
    Selection,
    SqliteDraftStore,
    apply_edit,
    drafting_module,
    export_draft,
)
from agentruntime.enhancer import ModelEnhancer
from agentruntime.followups import FollowUps
from agentruntime.graph import create_agent_runtime
from agentruntime.guard import BulkRule, ExposureGuard
from agentruntime.guidance import Guide, guidance_module
from agentruntime.guidance import describe as describe_guides
from agentruntime.helpers import segment, starter_prompts
from agentruntime.host import Choice, EngineLimits, Route, ToolPolicy, ToolRequest, YesNo
from agentruntime.knowledge import (
    Extraction,
    GraphExtractor,
    PostgresGraphStore,
    Relation,
    SqliteGraphStore,
    knowledge_module,
)
from agentruntime.loops import NarrowCallRule
from agentruntime.mcp import (
    McpNetwork,
    McpPolicy,
    McpServer,
    McpUrlBlocked,
    check_hop,
    discover,
    tool_metadata,
    unique_slugs,
)
from agentruntime.memories import (
    InMemoryMemoryStore,
    known_memories,
    memory_module,
    recall_description,
    save_memories,
    store_description,
)
from agentruntime.memory_extract import DEFAULT_KINDS, MemoryExtractor, memory_key
from agentruntime.messages import from_json, to_json
from agentruntime.model_search import ModelSearch
from agentruntime.modules import ModularTools, ToolModule, describe_groups, module_of
from agentruntime.plan import format_plan_block, plan_module
from agentruntime.results import MemoryResultStore
from agentruntime.router import ClassifierRouter, escalation_module
from agentruntime.runtime import Resume, interrupt
from agentruntime.search import (
    ModelReranker,
    PageIndex,
    PageRef,
    RerankCandidate,
    RerankResult,
    SqliteMemoryStore,
    fuse_rankings,
    page_passages,
    search_words,
)
from agentruntime.speech import Recording, transcription_module
from agentruntime.subagents import SubAgent, subagent
from agentruntime.summary import ModelSummarizer
from agentruntime.task import Task, TaskSession
from agentruntime.testing import (
    RecordingPlanStore,
    RecordingRunStore,
    ScriptedChatModel,
    StaticModels,
    StaticPrompts,
    captured_into,
    make_host,
)
from agentruntime.thinking import THINKING_KEY
from agentruntime.threads import MemoryThreadStore
from agentruntime.titles import Titles
from agentruntime.tools import SCRATCHPAD
from agentruntime.tools.stop_job import create_stop_job_tool
from agentruntime.turn_notes import TurnNotes
from agentruntime.usage import Price
from agentruntime.vision import (
    PageImage,
    PageReader,
    PostgresVisualStore,
    SqliteVisualStore,
    VisionDocument,
    VisionError,
    vision_module,
)
from agentruntime.voice import VoiceRelay, voice_session_config
from agentruntime.web import PAGE_CHARS, SearchResult, site_of, web_module

CASES = Path(
    os.environ.get("AGENTRUNTIME_CONFORMANCE_CASES")
    or Path(__file__).resolve().parents[4] / "conformance" / "cases"
)
THREAD_ID = "t"
MAIN_MODEL = "scripted"
# Diagnostics whose fields are timings; not part of the contract.
_UNCHECKED_EVENTS = frozenset({"context_window", "run_timing", "model_call"})
# Ids the engine or the client mints (uuids, queue entries).
_MINTED_KEYS = frozenset({"stepId", "parentStepId", "messageId", "runId"})
_TYPES = {"string": str, "integer": int, "number": float, "boolean": bool, "array": list}

# The thread store of the running case, for tools that send a user message mid-run.
_threads: list[MemoryThreadStore | None] = [None]
# Calls of ``hold`` tools and ``hold`` replies waiting for a ``release`` action, by name.
_holds: dict[str, list[asyncio.Event]] = {}
# The request the tools were last built for, for ``retrieve`` tools.
_built: list[Any] = [None]


async def _held(name: str) -> None:
    """Waits under ``name`` until a ``release`` action lets it go."""
    gate = asyncio.Event()
    _holds.setdefault(name, []).append(gate)
    await gate.wait()


class _CaseChatModel(ScriptedChatModel):
    """The case's replies in order; one with ``hold`` is kept back until a ``release`` names it."""

    holds: list[str | None] = Field(default_factory=list)

    async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
        name = self.holds.pop(0) if self.holds else None
        result = await super()._agenerate(messages, stop, run_manager, **kwargs)
        if name:
            await _held(name)
        return result


def _scripted(replies: list[dict]) -> _CaseChatModel:
    return _CaseChatModel(
        responses=[_reply(r) for r in replies], holds=[r.get("hold") for r in replies]
    )


def _fields(params: dict) -> dict:
    return {name: (_TYPES[kind], Field(description=name)) for name, kind in params.items()}


def _tool(spec: dict) -> StructuredTool:
    outputs = list(spec.get("results") or [])
    calls = {"n": 0}

    async def run(**args: Any) -> Any:
        calls["n"] += 1
        if "enqueue" in spec and _threads[0] is not None:
            entry = {"id": f"i{calls['n']}", "message": spec["enqueue"]}
            await _threads[0].enqueue(THREAD_ID, entry)
        if spec.get("stall"):
            await asyncio.Event().wait()
        if spec.get("hold"):
            await _held(spec["name"])
        if "retrieve" in spec and _built[0] is not None:
            item = spec["retrieve"]
            _built[0].retrieved_context.register(
                item["key"], kind=item["kind"], label=item["label"]
            )
        if "error" in spec:
            raise RuntimeError(spec["error"])
        if "pause" in spec:
            args["answer"] = interrupt(
                {"type": "input_request", "prompt": spec["pause"].format(**args)}
            )
        if "parts" in spec:
            return [dict(p) for p in spec["parts"]]
        template = outputs[min(calls["n"], len(outputs)) - 1] if outputs else spec["result"]
        return template.format(**args)

    return StructuredTool.from_function(
        coroutine=run,
        name=spec["name"],
        description=spec.get("description") or spec["name"],
        args_schema=create_model(f"{spec['name']}_args", **_fields(spec.get("params") or {})),
    )


def _reply(spec: dict) -> AIMessage | Exception:
    if "error" in spec:
        return RuntimeError(spec["error"])
    extra = {THINKING_KEY: spec["thinking"]} if spec.get("thinking") else {}
    usage = spec.get("usage")
    return AIMessage(
        usage_metadata=(
            {
                "input_tokens": usage["input_tokens"],
                "output_tokens": usage["output_tokens"],
                "total_tokens": usage["input_tokens"] + usage["output_tokens"],
            }
            if usage
            else None
        ),
        content=spec.get("content", ""),
        tool_calls=[
            {"name": c["name"], "args": c.get("args", {}), "id": c["id"]}
            for c in spec.get("tool_calls", [])
        ],
        invalid_tool_calls=[
            {"type": "invalid_tool_call", "error": "bad JSON", **c}
            for c in spec.get("invalid_tool_calls", [])
        ],
        additional_kwargs=extra,
    )


@dataclass
class _ByModel(StaticModels):
    others: dict | None = None
    window: int | None = None
    prewarms: list = field(default_factory=list)

    def chat_model(self, model_id: str, effort: str):
        return (self.others or {}).get(model_id, self.model)

    def context_window(self, model_id: str) -> int | None:
        return self.window

    async def prewarm(self, model_id: str, effort: str, messages: list, tools: list) -> None:
        self.prewarms.append(
            {
                "effort": effort,
                "tools": [t["function"]["name"] for t in tools],
                "messages": [message_json(m) for m in messages],
            }
        )


class _Memory:
    """Absorbs everything; the prompts then say how much was folded."""

    def __init__(self, prompts: StaticPrompts):
        self.prompts = prompts
        self.folded = 0

    async def absorb(self, configurable, store, dropped, subgraph_research) -> bool:
        self.folded += len(dropped)
        self.prompts.memory = f"Memory: {self.folded} earlier messages folded."
        return True


@dataclass
class _Enhancement:
    needs_enhancement: bool
    enhanced_prompt: str
    rationale: str


class _Enhancer:
    def __init__(self, spec: dict):
        self.spec = spec

    async def propose(self, original, recent, configurable):
        return _Enhancement(True, self.spec["proposal"], self.spec.get("rationale", ""))


@dataclass
class _Exposure:
    tainted: bool = False


class _Guard:
    """Gates the listed tools behind one confirmation; ``{"approved": bool}`` answers it."""

    def __init__(self, spec: dict):
        self.spec = spec

    def exposure(self, tool_calls, configurable, messages, *, content_seen):
        return _Exposure(tainted=content_seen)

    def gated(self, name: str) -> bool:
        return name in self.spec["gated"]

    def gate(self, name, args, exposure, *, outbound):
        return (
            self.spec.get("title", "Allow this action?"),
            self.spec["prompt"].format(name=name, **args),
            self.spec.get("declined", "The user declined this action."),
        )

    async def confirm(self, tool_call_id, title, prompt):
        answer = interrupt(
            {
                "type": "input_request",
                "title": title,
                "prompt": prompt,
                "tool_call_id": tool_call_id,
            }
        )
        if isinstance(answer, dict):
            return bool(answer.get("approved")), str(answer.get("response") or "")
        return False, str(answer or "")

    def wrap(self, name, result, *, external, configurable, cache):
        template = self.spec.get("wrap")
        if not template or not isinstance(result, str):
            return result
        if not (external or self.is_content_tool(name)):
            return result
        return template.format(text=result)

    def is_content_tool(self, name: str) -> bool:
        return name in self.spec.get("content_tools", [])


class _Digester:
    async def digest(self, tool, args, content, question):
        return f"Digest of {tool} for: {question}"


async def _folded(prior: str, dropped: list) -> str:
    """The scripted summary: the prior one, then how many messages this compaction folded."""
    return (
        f"{prior}; {len(dropped)} messages folded" if prior else f"{len(dropped)} messages folded"
    )


@dataclass(frozen=True)
class _Summarizer:
    heading: str = "## Earlier in this conversation"

    async def summarize(self, prior, dropped, configurable):
        return await _folded(prior, dropped)


@dataclass
class _Recorded:
    """What the case's turn hooks, memory, titles and ``on_usage`` received."""

    turns: list = field(default_factory=list)
    memories: list = field(default_factory=list)
    titles: list = field(default_factory=list)
    usage: list = field(default_factory=list)
    escalations: list = field(default_factory=list)
    followups: list = field(default_factory=list)
    code_runs: list = field(default_factory=list)
    toolmaker_runs: list = field(default_factory=list)
    made_tools: list = field(default_factory=list)
    made_capabilities: list | None = None
    transcribed: list = field(default_factory=list)
    memory_store: InMemoryMemoryStore | None = None
    web_requests: list = field(default_factory=list)
    web_searches: list = field(default_factory=list)
    web_sites: list = field(default_factory=list)
    model_search_requests: list = field(default_factory=list)
    web_progress: list = field(default_factory=list)
    web_usage: list = field(default_factory=list)
    browser_actions: list = field(default_factory=list)
    browser_sites: list = field(default_factory=list)


@dataclass
class _ScriptedSandbox:
    """Returns the case's results in order, the last repeated, and records what it was given."""

    results: list
    recorded: _Recorded

    async def run(self, language, code, limits, files=None):
        runs = self.recorded.code_runs
        given = {"files": {name: len(data) for name, data in files.items()}} if files else {}
        runs.append({"language": language, "code": code, **given})
        return CodeResult(**self.results[min(len(runs), len(self.results)) - 1])


@dataclass
class _ScriptedTranscriber:
    """Gives the transcript the case has for the audio's text, or raises the case's error."""

    spec: dict
    recorded: _Recorded

    async def transcribe(self, audio, *, filename=None, language=None):
        heard = audio.decode()
        self.recorded.transcribed.append(heard)
        if "error" in self.spec:
            raise RuntimeError(self.spec["error"])
        return self.spec.get("transcripts", {}).get(heard, "")


@dataclass
class _CaseRecordings:
    recordings: list

    def list(self, configurable):
        return [Recording(r["id"], r["title"]) for r in self.recordings]

    async def audio(self, configurable, id):
        audio = next((r.get("audio") for r in self.recordings if r["id"] == id), None)
        return None if audio is None else audio.encode()


def _transcription_module(spec: dict, recorded: _Recorded):
    return transcription_module(
        _ScriptedTranscriber(spec, recorded), _CaseRecordings(spec.get("recordings", []))
    )


def _code_module(spec: dict, recorded: _Recorded):
    options: dict = {"languages": tuple(spec["languages"])} if "languages" in spec else {}
    if "files" in spec:
        options["files"] = lambda configurable: spec["files"]
    return code_module(
        _ScriptedSandbox(spec["results"], recorded), CodeLimits(**spec.get("limits", {})), **options
    )


@dataclass
class _ToolmakerSandbox:
    """Like ``_ScriptedSandbox``, recording the text of each run's input."""

    results: list
    recorded: _Recorded

    async def run(self, language, code, limits, files=None):
        runs = self.recorded.toolmaker_runs
        runs.append({"language": language, "code": code, "input": files[INPUT_FILE].decode()})
        return CodeResult(**self.results[min(len(runs), len(self.results)) - 1])


@dataclass
class _Shelf:
    """A shelf over one of the recorded lists, keeping the newest of each name last."""

    recorded: _Recorded
    key: str
    kind: type

    def list(self, configurable):
        return [self.kind(**made) for made in getattr(self.recorded, self.key)]

    def save(self, configurable, made):
        kept = [m for m in getattr(self.recorded, self.key) if m["name"] != made.name]
        setattr(self.recorded, self.key, [*kept, asdict(made)])


def _toolmaker_module(spec: dict, recorded: _Recorded):
    recorded.made_tools = list(spec.get("tools") or [])
    capabilities = None
    if "capabilities" in spec:
        recorded.made_capabilities = list(spec["capabilities"])
        capabilities = _Shelf(recorded, "made_capabilities", MadeCapability)
    options = {
        k: spec[k] for k in ("making", "approve", "max_tools", "max_capabilities") if k in spec
    }
    if "languages" in spec:
        options["languages"] = tuple(spec["languages"])
    guides = {
        name: Guide(g["description"], g["text"]) for name, g in (spec.get("guides") or {}).items()
    }
    return toolmaker_module(
        _ToolmakerSandbox(spec["results"], recorded),
        _Shelf(recorded, "made_tools", MadeTool),
        capabilities=capabilities,
        guides=guides,
        limits=CodeLimits(**spec.get("limits", {})),
        reserved=tuple(spec.get("reserved") or ()),
        **options,
    )


@dataclass
class _CaseSearch:
    """Returns the case's results (or raises its error) and records each query."""

    spec: Any
    recorded: _Recorded

    async def search(self, query: str) -> list[SearchResult]:
        self.recorded.web_searches.append(query)
        if isinstance(self.spec, dict):
            raise RuntimeError(self.spec["error"])
        return [SearchResult(**r) for r in self.spec]


@dataclass
class _CaseSites:
    sites: list

    def allowed(self, configurable: dict, site: str) -> bool:
        return site in self.sites

    def allow(self, configurable: dict, site: str) -> None:
        self.sites.append(site)


_SENT_BY_CLIENT = frozenset(
    {"host", "content-length", "user-agent", "accept-encoding", "connection"}
)


def _sse(frames: list) -> bytes:
    """Each frame as an event (an object) or as written (a string)."""
    out = []
    for frame in frames:
        if isinstance(frame, str):
            out.append(frame)
        else:
            out.append(f"event: {frame.get('type', '')}\ndata: {json.dumps(frame)}\n\n")
    return "".join(out).encode("utf-8")


def _case_model_search(spec: dict, recorded: _Recorded) -> ModelSearch:
    """A ``ModelSearch`` over a fake streaming endpoint giving the case's replies in order."""
    import httpx

    replies = spec["replies"]

    def handle(request: httpx.Request) -> httpx.Response:
        sent = recorded.model_search_requests
        headers = {k: v for k, v in request.headers.items() if k not in _SENT_BY_CLIENT}
        sent.append(
            {"url": str(request.url), "headers": headers, "body": json.loads(request.content)}
        )
        reply = replies[min(len(sent), len(replies)) - 1]
        if "frames" in reply:
            return httpx.Response(reply.get("status", 200), content=_sse(reply["frames"]))
        return httpx.Response(reply["status"], content=json.dumps(reply.get("body", {})).encode())

    options = {k: spec[k] for k in ("url", "effort") if k in spec}
    return ModelSearch(
        spec["kind"],
        spec["model"],
        api_key=spec.get("api_key", "test-key"),
        on_progress=recorded.web_progress.append,
        on_usage=lambda used: recorded.web_usage.append(asdict(used)),
        client=httpx.AsyncClient(transport=httpx.MockTransport(handle)),
        **options,
    )


def _web_module(spec: dict, recorded: _Recorded):
    pages = spec.get("pages") or {}
    dns = spec.get("dns") or {}

    async def send(hop, method, headers, body, policy):
        recorded.web_requests.append(hop.url)
        page = pages.get(hop.url) or {"status": 404}
        kind = {"content-type": "text/html; charset=utf-8"}
        return _MockReply(
            page["status"],
            {**kind, **(page.get("headers") or {})},
            page.get("body", "").encode("utf-8"),
        )

    async def resolve(host: str, port: int) -> list[str]:
        return list(dns.get(host, ["93.184.216.34"]))

    sites = spec.get("sites")
    if sites is not None:
        recorded.web_sites.extend(sites)
    search = _CaseSearch(spec["search"], recorded) if "search" in spec else None
    if "model_search" in spec:
        search = _case_model_search(spec["model_search"], recorded)
    return web_module(
        search,
        sites=_CaseSites(recorded.web_sites) if sites is not None else None,
        network=McpNetwork(send=send, resolve=resolve, proxy_for=lambda url: None),
        page_chars=spec.get("page_chars", PAGE_CHARS),
    )


class _CaseBrowser:
    """The case's pages as a browser: one page, kept on its site, every action recorded."""

    def __init__(self, spec: dict, recorded: _Recorded):
        self.pages = spec.get("pages") or {}
        self.owner = spec.get("owner")
        self.actions = recorded.browser_actions
        self.trail: list[str] = []
        self.blocked = ""

    def _view(self) -> PageView:
        page = self.pages[self.trail[-1]]
        blocked, self.blocked = self.blocked, ""
        return PageView(self.trail[-1], page.get("title", ""), page.get("text", ""), blocked)

    def _page(self) -> dict:
        if not self.trail:
            raise BrowserError("no_page")
        return self.pages[self.trail[-1]]

    def _ref(self, ref: str) -> dict:
        refs = self._page().get("refs") or {}
        if ref not in refs:
            raise BrowserError("gone")
        return refs[ref]

    def _go(self, target: str | None) -> PageView:
        if target is not None:
            if site_of(target) != site_of(self.trail[-1]):
                self.blocked = target
            elif target not in self.pages:
                raise BrowserError("failed", "the site answered 404")
            else:
                self.trail.append(target)
        return self._view()

    async def open(self, url: str) -> PageView:
        self.actions.append(["open", url])
        page = self.pages.get(url)
        if page is None:
            raise BrowserError("failed", "the site answered 404")
        target = page.get("moved", url)
        if site_of(target) != site_of(url):
            return PageView("about:blank", "", "", target)
        self.trail.append(target)
        return self._view()

    async def view(self) -> PageView | None:
        return self._view() if self.trail else None

    async def click(self, ref: str) -> PageView:
        self.actions.append(["click", ref])
        return self._go(self._ref(ref).get("to"))

    async def fill(self, ref: str, text: str, submit: bool) -> PageView:
        self.actions.append(["fill", ref, text, submit])
        found = self._ref(ref)
        if found.get("secret"):
            raise BrowserError("secret")
        return self._go(found.get("to") if submit else None)

    async def select(self, ref: str, option: str) -> PageView:
        self.actions.append(["select", ref, option])
        if option not in (self._ref(ref).get("options") or []):
            raise BrowserError("failed", f"there is no option {option}")
        return self._view()

    async def press(self, key: str) -> PageView:
        self.actions.append(["press", key])
        return self._go((self._page().get("keys") or {}).get(key))

    async def back(self) -> PageView:
        self.actions.append(["back"])
        self._page()
        if len(self.trail) < 2:
            raise BrowserError("failed", "there is no earlier page")
        self.trail.pop()
        return self._view()

    async def show(self) -> None:
        self.actions.append(["show"])

    async def hide(self) -> PageView | None:
        self.actions.append(["hide"])
        if self.owner:
            self.trail.append(self.owner)
            self.owner = None
        return await self.view()


def _browser_module(spec: dict, recorded: _Recorded):
    dns = spec.get("dns") or {}

    async def resolve(host: str, port: int) -> list[str]:
        return list(dns.get(host, ["93.184.216.34"]))

    sites = spec.get("sites")
    if sites is not None:
        recorded.browser_sites.extend(sites)
    return browser_module(
        _CaseBrowser(spec, recorded),
        sites=_CaseSites(recorded.browser_sites) if sites is not None else None,
        network=McpNetwork(resolve=resolve, proxy_for=lambda url: None),
        page_chars=spec.get("page_chars", PAGE_CHARS),
        handover=spec.get("handover", True),
    )


@dataclass
class _TurnRecorder:
    recorded: _Recorded

    async def after_turn(self, turn) -> None:
        self.recorded.turns.append(
            {
                "thread_id": turn.thread_id,
                "run_id": turn.run_id,
                "turn": turn.turn,
                "question": turn.question,
                "answer": turn.answer,
                "content_seen": turn.content_seen,
            }
        )


class _Classifier:
    """Gives the scripted answers to the questions it is asked."""

    def __init__(self, spec: dict):
        self.spec = spec

    async def classify(self, text, questions):
        if "error" in self.spec:
            raise RuntimeError(self.spec["error"])
        answers = self.spec.get("answers") or {}
        return {key: dict(answers[key]) for key in questions if key in answers}


class _Router:
    def __init__(self, spec: dict):
        self.spec = spec

    async def route(self, text, requested, configurable):
        if "error" in self.spec:
            raise RuntimeError(self.spec["error"])
        return Route(self.spec["effort"], self.spec.get("rewrite"))


def _classifier(spec: dict, models):
    if "model" in spec:
        return ModelClassifier(AuxModel(models, spec["model"]))
    return _Classifier(spec)


def _router(spec: dict, classifier):
    if not spec.get("classifier"):
        return _Router(spec)
    options = {
        k: spec[k] for k in ("criteria", "threshold", "upgrade_only", "rewrite_at") if k in spec
    }
    if "rewrite" in spec:
        options["rewrite"] = YesNo(spec["rewrite"])
    return ClassifierRouter(classifier, **options)


def _label(template: str):
    return lambda args: template.format(**(args or {}))


def _describer(template):
    text = template if isinstance(template, str) else "Document {id}: uploaded"
    return lambda ids, configurable, cache: [text.replace("{id}", str(i)) for i in ids]


def _exposure_guard(spec: dict, models) -> ExposureGuard:
    return ExposureGuard(
        content_free=frozenset(spec.get("content_free") or []),
        outbound=frozenset(spec.get("outbound") or []),
        bulk={k: BulkRule(*v) for k, v in (spec.get("bulk") or {}).items()},
        memory_tools=frozenset(spec.get("memory_tools") or []),
        describe=_describer(spec["describe"]) if spec.get("describe") else None,
        classifier=_classifier(spec["classifier"], models) if spec.get("classifier") else None,
    )


def _guard_check(guard: ExposureGuard, check: dict) -> Any:
    from agentruntime.guard import TurnExposure, host_of

    if "exposure" in check:
        c = check["exposure"]
        found = guard.exposure(
            c.get("tool_calls") or [],
            c.get("configurable") or {},
            [from_json(m) for m in c.get("messages") or []],
            content_seen=bool(c.get("content_seen")),
        )
        return {
            "tainted": found.tainted,
            "seen_text": found.seen_text,
            "allowed_hosts": sorted(found.allowed_hosts),
        }
    if "gate" in check:
        c = check["gate"]
        exposure = TurnExposure(
            c.get("tainted", True), c.get("seen_text", ""), frozenset(c.get("allowed_hosts") or [])
        )
        found = guard.gate(
            c["tool"], c.get("args") or {}, exposure, outbound=bool(c.get("outbound"))
        )
        return list(found) if found else None
    if "wrap" in check:
        c = check["wrap"]
        return guard.wrap(
            c["tool"], c["result"], external=bool(c.get("external")), configurable={}, cache={}
        )
    if "host" in check:
        return host_of(check["host"])
    if "wrap_digest" in check:
        from agentruntime.guard import wrap_digest

        return wrap_digest(check["wrap_digest"]["digest"], check["wrap_digest"]["source"])
    if "batch" in check:
        from agentruntime.runtime import _run_local

        c = check["batch"]
        calls = [
            {"name": call["tool"], "args": call.get("args") or {}, "id": f"b{i}"}
            for i, call in enumerate(c["calls"])
        ]
        seen = (
            [ToolMessage(content=c["seen"], name="case_search", tool_call_id="s")]
            if c.get("seen")
            else []
        )
        token = _run_local.set({})
        try:
            exposure = guard.exposure(
                [],
                {"web_allowed_hosts": c.get("allowed_hosts") or []},
                [*seen, AIMessage(content="", tool_calls=calls)],
                content_seen=c.get("tainted", True),
            )
            gates = []
            for call, raw in zip(calls, c["calls"], strict=True):
                found = guard.gate(
                    call["name"], call["args"], exposure, outbound=bool(raw.get("outbound"))
                )
                gates.append(list(found) if found else None)
            return {"gates": gates, "offer": guard.allowable_hosts()}
        finally:
            _run_local.reset(token)
    raise CaseError(f"unknown guard check {check!r}")


def _enhancer(spec: dict, models):
    if "model" not in spec:
        return _Enhancer(spec)
    options = {k: spec[k] for k in ("rewrite_at",) if k in spec}
    if "gate" in spec:
        options["gate"] = YesNo(spec["gate"])
    if "context" in spec:
        options["context"] = lambda configurable: spec["context"]
    return ModelEnhancer(AuxModel(models, spec["model"]), **options)


class _PlanPrompts(StaticPrompts):
    def plan_block(self, plan: list[dict]) -> str:
        return format_plan_block(plan)


class _Requests:
    """The tool provider, remembering the request the tools were last built for."""

    def __init__(self, inner):
        self.inner = inner
        self.policy = inner.policy

    async def tools(self, request):
        _built[0] = request
        return await self.inner.tools(request)

    def label(self, name, args):
        return self.inner.label(name, args)

    def new_turn(self, configurable):
        self.inner.new_turn(configurable)

    async def deferred_module(self, name, request):
        find = getattr(self.inner, "deferred_module", None)
        return await find(name, request) if find is not None else None


def _task(spec: dict, tools: dict[str, StructuredTool], extra: Sequence = ()) -> Task:
    output = create_model("Output", **_fields(spec["output"])) if spec.get("output") else None
    return Task(
        instructions=spec["instructions"],
        modules=[module_of("tools", [tools[n] for n in spec.get("tools") or []]), *extra],
        model=spec.get("model"),
        output=output,
        name=spec.get("name", "task"),
        limits=EngineLimits(**spec["limits"]) if spec.get("limits") else None,
        summarize=_folded if spec.get("summarize") else None,
        module_context=bool(spec.get("module_context")),
    )


def message_json(message: BaseMessage) -> dict:
    """The message as the thread document stores it (§6.3), less its generated id."""
    return {k: v for k, v in to_json(message).items() if k != "id"}


def event_json(event: dict) -> dict:
    return {k: v for k, v in event.items() if k not in _MINTED_KEYS}


def _calls(model: ScriptedChatModel) -> list[dict]:
    return [
        {
            "tools": binding["tools"],
            "tool_choice": binding["tool_choice"],
            "messages": [message_json(m) for m in call],
        }
        for binding, call in zip(model.call_bindings, model.calls, strict=True)
    ]


def _host(case: dict, main: ScriptedChatModel, others: dict, tools: dict, recorded: _Recorded):
    host = _parts(case, main, others, tools, recorded)
    return dataclasses.replace(host, tools=_Requests(host.tools))


def _parts(case: dict, main: ScriptedChatModel, others: dict, tools: dict, recorded: _Recorded):
    spec = case.get("host") or {}
    prompts = _PlanPrompts() if spec.get("plan") else StaticPrompts()
    models = _ByModel(main, MAIN_MODEL, others, window=spec.get("context_window"))
    components: dict[str, Any] = {
        "models": models,
        "prompts": prompts,
        "limits": EngineLimits(**(spec.get("limits") or {})),
    }
    if spec.get("memory"):
        components["memory"] = _Memory(prompts)
    if spec.get("enhancer"):
        components["enhancer"] = _enhancer(spec["enhancer"], models)
    if spec.get("classifier"):
        components["classifier"] = _classifier(spec["classifier"], models)
    if spec.get("router"):
        components["router"] = _router(spec["router"], components.get("classifier"))
    if spec.get("guard"):
        components["guard"] = _Guard(spec["guard"])
    if spec.get("exposure_guard"):
        components["guard"] = _exposure_guard(spec["exposure_guard"], models)
    digester = spec.get("digester")
    if isinstance(digester, dict):
        components["digester"] = ModelDigester(
            AuxModel(models, digester["model"]), instructions=digester.get("instructions")
        )
    elif digester:
        components["digester"] = _Digester()
    summarizer = spec.get("summarizer")
    if isinstance(summarizer, dict):
        options = {k: summarizer[k] for k in ("instructions", "max_tokens") if k in summarizer}
        components["summarizer"] = ModelSummarizer(AuxModel(models, summarizer["model"]), **options)
    elif summarizer:
        components["summarizer"] = _Summarizer()
    hooks: list = []
    if spec.get("turn_hooks"):
        hooks.append(_TurnRecorder(recorded))
    if spec.get("memory_extract"):
        extract = spec["memory_extract"]

        options = {"kinds": extract["kinds"]} if "kinds" in extract else {}
        if extract.get("store"):
            kept = spec.get("memories") or {}
            scope = _memory_scope(kept)
            embedder = _LetterEmbedder("letters") if "similarity" in extract else None

            async def known(turn, limit):
                return await known_memories(recorded.memory_store, scope)(turn, limit)

            async def save(configurable, memories):
                recorded.memories.extend(dict(m) for m in memories)
                guard = (
                    {"embed": embedder.embed, "similarity": extract["similarity"]}
                    if embedder
                    else {}
                )
                await save_memories(recorded.memory_store, scope, **guard)(configurable, memories)

            options["known"] = known
        else:

            async def save(configurable, memories):
                recorded.memories.extend(memories)

        hooks.append(MemoryExtractor(AuxModel(models, extract["model"]), save, **options))
    if spec.get("followups"):
        follow = spec["followups"]

        async def save_followups(configurable, found):
            recorded.followups.append(found)

        options = {"count": follow["count"]} if "count" in follow else {}
        hooks.append(FollowUps(AuxModel(models, follow["model"]), save_followups, **options))
    if spec.get("turn_notes") and spec.get("memory_extract") and spec.get("followups"):
        extractor = next(h for h in hooks if isinstance(h, MemoryExtractor))
        follow_ups = next(h for h in hooks if isinstance(h, FollowUps))
        both = TurnNotes(AuxModel(models, spec["turn_notes"]["model"]), extractor, follow_ups)
        hooks[hooks.index(extractor)] = both
        hooks.remove(follow_ups)
    components["turn_hooks"] = tuple(hooks)
    if spec.get("titles"):

        async def save_title(configurable, title):
            recorded.titles.append(title)

        titles = spec["titles"]
        components["titles"] = Titles(
            AuxModel(models, titles["model"]), save_title, turns=titles.get("turns", 2)
        )
    if spec.get("on_usage"):
        components["on_usage"] = lambda event, configurable: recorded.usage.append(dict(event))
    if spec.get("runs"):
        components["runs"] = RecordingRunStore()
    if spec.get("plan"):
        components["runs"] = RecordingPlanStore()
    if spec.get("loop_rules"):
        components["loop_rules"] = tuple(NarrowCallRule(**rule) for rule in spec["loop_rules"])
    if spec.get("prices"):
        components["prices"] = {model: Price(**price) for model, price in spec["prices"].items()}
    if spec.get("jobs"):
        tools = {**tools, "stop_job": create_stop_job_tool()}
    policy = ToolPolicy(**{k: frozenset(v) for k, v in (spec.get("policy") or {}).items()})
    if not any(
        spec.get(k)
        for k in (
            "subagents",
            "scratchpad",
            "escalation",
            "plan",
            "labels",
            "code",
            "toolmaker",
            "guidance",
            "memories",
            "transcription",
            "deferred",
            "web",
            "browser",
        )
    ):
        return make_host(main, list(tools.values()), policy=policy, **components)
    deferred = spec.get("deferred") or {}
    grouped = {n for group in deferred.values() for n in group["tools"]}
    offered = [tools[n] for n in spec.get("offered", list(tools)) if n not in grouped]
    agents = [
        subagent(
            SubAgent(
                name=a["name"],
                description=a["description"],
                task=_task(a, tools),
                takes=frozenset(a.get("takes") or []),
            )
        )
        for a in spec.get("subagents") or []
    ]
    labels = {name: _label(template) for name, template in (spec.get("labels") or {}).items()}
    extra = [SCRATCHPAD] if spec.get("scratchpad") else []
    if spec.get("escalation"):

        async def save_escalation(configurable, reason):
            recorded.escalations.append(reason)

        extra.append(escalation_module(spec["escalation"]["criteria"], save_escalation))
    if spec.get("code"):
        extra.append(_code_module(spec["code"], recorded))
    if spec.get("toolmaker"):
        extra.append(_toolmaker_module(spec["toolmaker"], recorded))
    if spec.get("guidance"):
        guides = {
            name: Guide(guide["description"], guide["text"])
            for name, guide in spec["guidance"].items()
        }
        extra.append(guidance_module(guides))
    if spec.get("memories"):
        extra.append(_memory_module(spec["memories"], recorded))
    if spec.get("transcription"):
        extra.append(_transcription_module(spec["transcription"], recorded))
    if spec.get("web"):
        extra.append(_web_module(spec["web"], recorded))
    if spec.get("browser"):
        extra.append(_browser_module(spec["browser"], recorded))
    if spec.get("plan"):
        options = dict(spec["plan"]) if isinstance(spec["plan"], dict) else {}
        if "classifier" in options:
            options["classifier"] = _classifier(options["classifier"], components["models"])
        extra.append(plan_module(**options))
    groups = [
        module_of(
            name,
            [tools[n] for n in group["tools"]],
            deferred=True,
            summary=group.get("summary", ""),
        )
        for name, group in deferred.items()
    ]
    provider = ModularTools(
        [module_of("tools", offered, labels=labels), *agents, *extra, *groups], policy=policy
    )
    return make_host(main, provider, **components)


def _memory_scope(spec: dict):
    scope = spec.get("scope", "s1")
    return lambda configurable: configurable.get("memory_scope", scope)


def _memory_module(spec: dict, recorded: _Recorded):
    recorded.memory_store = InMemoryMemoryStore()
    return _task_memory_module(spec)


def _task_memory_module(spec: dict):
    options = {"kinds": spec["kinds"]} if "kinds" in spec else {}
    return memory_module(
        _memory_scope(spec),
        writable=lambda configurable: spec.get("writable", True),
        **options,
    )


async def _run_task(case: dict, host, tools: dict, store) -> tuple[list, dict]:
    memories = (case.get("host") or {}).get("memories")
    extra = [_task_memory_module(memories)] if case["task"].get("memory") else []
    task = _task(case["task"], tools, extra)
    session = TaskSession(host, task, thread_id=THREAD_ID, store=store)
    steps = []
    for step in case["steps"]:
        events: list = []
        with captured_into(events):
            result = await session.ask(step["ask"])
        steps.append(
            {
                "events": [
                    event_json(e)
                    for e in result.events + events
                    if e.get("type") not in _UNCHECKED_EVENTS
                ],
                "text": result.text,
                "output": result.output.model_dump() if result.output else None,
            }
        )
    return steps, (await session.runtime.aget_state(session._config())).values


def _matches(on: str | dict, event: dict) -> bool:
    if isinstance(on, str):
        return event.get("type") == on
    return all(event.get(k) == v for k, v in on.items())


class CaseError(Exception):
    """The case itself didn't run as written; never recorded as the engine's behaviour."""


async def _act(action: dict, runtime, config: dict, sent: list) -> None:
    if action.get("stop"):
        await runtime.request_stop(config, config["configurable"]["run_id"])
    if "send" in action:
        sent.append(action["send"])
        if await runtime.send(config, {"id": f"s{len(sent)}", "message": action["send"]}) is None:
            raise CaseError(f"send found no live run: {action}")
    if "deliver" in action:
        sent.append(action["deliver"])
        if (
            await runtime.send(config, {"id": f"s{len(sent)}", "delivery": action["deliver"]})
            is None
        ):
            raise CaseError(f"deliver found no live run: {action}")
    if "release" in action:
        while not _holds.get(action["release"]):
            await asyncio.sleep(0)
        _holds[action["release"]].pop(0).set()


async def _age(threads: MemoryThreadStore, seconds: float) -> None:
    document, version = await threads.load(THREAD_ID)
    document["values"]["last_model_call_at"] -= seconds
    await threads.save(THREAD_ID, json.dumps(document), version + 1)


async def _run_chat(case: dict, host, tools: dict, store=None) -> tuple[list, dict]:
    results = MemoryResultStore() if (case.get("host") or {}).get("results") else None
    threads = MemoryThreadStore()
    runtime = create_agent_runtime(threads, host=host, store=store, results=results)
    steps = []
    values: dict = {}
    sent: list[str] = []
    run_id = "r0"
    for index, step in enumerate(case["steps"], 1):
        _threads[0] = threads
        if not step.get("continue"):
            run_id = f"r{index}"
        config = {
            "configurable": {
                "thread_id": THREAD_ID,
                "run_id": run_id,
                **(case.get("configurable") or {}),
                **(step.get("configurable") or {}),
            }
        }
        if step.get("prewarm"):
            steps.append({"prewarmed": await runtime.prewarm(config)})
            continue
        if "user" in step:
            turn_input: Any = {"messages": [HumanMessage(content=step["user"])]}
        elif "deliver" in step:
            turn_input = {"deliveries": [{"id": f"d{index}", "delivery": step["deliver"]}]}
        elif step.get("continue"):
            turn_input = None
        else:
            turn_input = Resume(step["resume"])
        if step.get("after_idle"):
            await _age(threads, step["after_idle"])
        actions = list(step.get("when") or [])
        events = []
        raised = False
        try:
            async for kind, payload in runtime.astream(turn_input, config):
                if kind != "custom":
                    continue
                if payload.get("type") not in _UNCHECKED_EVENTS:
                    events.append(event_json(payload))
                if actions and _matches(actions[0]["on"], payload):
                    await _act(actions.pop(0), runtime, config, sent)
        except CaseError:
            raise
        except Exception:
            raised = True
        finally:
            _threads[0] = None
        await runtime.settled()
        if actions:
            raise CaseError(f"step {index}: actions never taken: {actions}")
        state = await runtime.aget_state(config)
        run = await runtime.run_of(config)
        values = state.values
        steps.append(
            {
                "events": events if case.get("events", True) else None,
                "pause": state.pending.value if state.pending else None,
                "run": run.state if run else None,
                **({"raised": True} if raised else {}),
            }
        )
    return steps, values


async def _run_voice(case: dict, host, store=None) -> tuple[list, list, dict]:
    """The case's voice steps through a ``VoiceRelay``: each call's output, and what it said."""
    results = MemoryResultStore() if (case.get("host") or {}).get("results") else None
    threads = MemoryThreadStore()
    runtime = create_agent_runtime(threads, host=host, store=store, results=results)
    _threads[0] = threads
    said: list[dict] = []
    ids = iter(f"v{n}" for n in range(1, 1000))
    config = {"configurable": {"thread_id": THREAD_ID, **(case.get("configurable") or {})}}
    relay = VoiceRelay(
        runtime,
        config,
        lambda text, speak: said.append({"text": text, "speak": speak}),
        new_id=lambda: next(ids),
    )
    outputs: list = []
    try:
        for step in case["voice"]:
            if "release" in step:
                await _act({"release": step["release"]}, runtime, config, [])
                outputs.append(None)
            elif "held" in step:
                while not _holds.get(step["held"]):
                    await asyncio.sleep(0)
                outputs.append(None)
                continue
            elif step.get("history_context"):
                outputs.append(await relay.history_context())
            else:
                outputs.append(await relay.call(step["call"], step.get("args") or {}))
            if step.get("wait", True):
                await relay.idle()
                await runtime.settled()
    finally:
        _threads[0] = None
    return outputs, said, (await runtime.aget_state(config)).values


def _question(spec: dict) -> Choice | YesNo:
    if "options" in spec:
        return Choice(spec["instructions"], spec["options"])
    return YesNo(spec["instructions"])


def _mcp_policy(spec: dict | None) -> McpPolicy:
    return McpPolicy(**(spec or {}))


def _mcp_resolve(table: dict):
    async def resolve(host: str, port: int) -> list[str]:
        if host not in table:
            raise OSError(f"no address for {host}")
        return list(table[host])

    return resolve


def _mcp_proxy_for(hosts: list):
    def proxy_for(url: str):
        return "http://proxy.test:3128" if urlsplit(url).hostname in hosts else None

    return proxy_for


async def _mcp_check(args: dict, check: dict) -> dict:
    try:
        hop = await check_hop(
            check["url"],
            _mcp_policy({**(args.get("policy") or {}), **(check.get("policy") or {})}),
            from_loopback=check.get("from_loopback"),
            resolve=_mcp_resolve(check.get("dns", args.get("dns") or {})),
            proxy_for=_mcp_proxy_for(check.get("proxied", args.get("proxied") or [])),
        )
    except McpUrlBlocked as err:
        return {"blocked": str(err)}
    return {
        "addresses": list(hop.addresses),
        "proxy": bool(hop.proxy),
        "verify": hop.verify,
        "loopback": hop.loopback,
    }


@dataclass
class _MockReply:
    status: int
    headers: dict
    body: bytes = b""
    hang: bool = False

    async def chunks(self):
        for i in range(0, len(self.body), 1024):
            yield self.body[i : i + 1024]
        if self.hang:
            await asyncio.sleep(3600)

    async def aclose(self) -> None:
        pass


def _mcp_send(routes: dict, sent: list):
    """A scripted network: each URL redirects, is an MCP server, or isn't there."""

    async def send(hop, method, headers, body, policy):
        rpc = json.loads(body) if body else None
        sent.append(
            {
                "method": method,
                "url": hop.url,
                "rpc": rpc.get("method") if rpc else None,
                "headers": headers,
                "addresses": list(hop.addresses),
                "proxy": bool(hop.proxy),
                "verify": hop.verify,
            }
        )
        route = routes.get(hop.url)
        if route is None:
            return _MockReply(404, {})
        if "redirect" in route:
            return _MockReply(route["redirect"], {"location": route["location"]})
        if method == "DELETE":
            return _MockReply(200, {})
        if not rpc or "id" not in rpc:
            return _MockReply(202, {})
        extra: dict = {}
        if rpc["method"] == "initialize":
            result: dict = {
                "protocolVersion": "2025-06-18",
                "capabilities": {},
                "serverInfo": {"name": "mock"},
            }
            extra["mcp-session-id"] = route.get("session", "s-1")
        elif rpc["method"] == "tools/list":
            result = {"tools": route.get("tools") or []}
            if route.get("pad"):
                result["padding"] = "x" * route["pad"]
        elif route.get("hang_call"):
            return _MockReply(200, {"content-type": "application/json"}, hang=True)
        else:
            arguments = (rpc.get("params") or {}).get("arguments")
            result = {"content": [{"type": "text", "text": json.dumps(arguments, sort_keys=True)}]}
        text = json.dumps(
            {"jsonrpc": "2.0", "id": rpc["id"], "result": result},
            separators=(",", ":"),
            ensure_ascii=False,
        )
        if route.get("sse"):
            count, size = route.get("pad_lines") or (0, 0)
            padding = f"data: {' ' * size}\n" * count
            kind, payload = "text/event-stream", f"event: message\n{padding}data: {text}\n\n"
        else:
            kind, payload = "application/json", text
        return _MockReply(200, {"content-type": kind, **extra}, payload.encode("utf-8"))

    return send


async def _mcp_world(args: dict) -> dict:
    policy = _mcp_policy(args.get("policy"))
    servers = [McpServer(s["name"], s["url"], s.get("headers")) for s in args["servers"]]
    out = []
    found: dict = {}
    for slug, server in unique_slugs(servers):
        sent: list = []
        network = McpNetwork(
            send=_mcp_send(args.get("routes") or {}, sent),
            resolve=_mcp_resolve(args.get("dns") or {}),
            proxy_for=_mcp_proxy_for(args.get("proxied") or []),
        )
        tools = await discover(slug, server, policy, network)
        found.update({t.name: t for t in tools})
        out.append({"tools": [t.name for t in tools], "sent": sent})
    world: dict = {"servers": out}
    if "calls" in args:
        world["calls"] = []
        for call in args["calls"]:
            try:
                world["calls"].append(
                    {"result": await found[call["tool"]].ainvoke(call["arguments"])}
                )
            except Exception as err:
                world["calls"].append({"error": str(err)})
    return world


_fixtures: list[Path] = [CASES / "files"]


def _file_error(err: Exception) -> dict:
    from agentruntime.files import FileError

    if not isinstance(err, FileError):
        raise err
    found: dict[str, Any] = {"error": err.code}
    if err.code in ("locked", "too_large", "empty"):
        found["message"] = str(err)
    return found


def _sheet_json(sheet) -> dict:
    return {
        "name": sheet.name,
        "index": sheet.index,
        "header": sheet.header,
        "preamble": sheet.preamble,
        "display": sheet.display,
        "first_data_row": sheet.first_data_row,
        "column_formulas": sheet.column_formulas,
    }


def _cell_value_json(value: Any) -> Any:
    from agentruntime.files import format_cell

    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    return {"date": format_cell(value)}


def _workbook_json(book: Any) -> dict:
    return {
        "sheets": [
            {
                "name": sheet.name,
                "index": sheet.index,
                "cells": [
                    [c.ref, _cell_value_json(c.value), c.formula, c.format] for c in sheet.cells
                ],
            }
            for sheet in book.sheets
        ],
        "names": [[n.name, n.ref, n.sheet] for n in book.names],
    }


def _payload_json(payload: dict | None) -> dict | None:
    if payload is None:
        return None
    out = dict(payload)
    if "images" in out:
        out["images"] = [
            {"media_type": i["media_type"], "png": base64.b64decode(i["b64"])[:8] == PNG}
            for i in out["images"]
        ]
    if "b64" in out:
        out["b64"] = hashlib.sha256(base64.b64decode(out["b64"])).hexdigest()[:16]
    return out


PNG = b"\x89PNG\r\n\x1a\n"


async def _files_check(check: dict) -> Any:
    from agentruntime import files

    op = check["op"]
    data = (_fixtures[0] / check["file"]).read_bytes() if "file" in check else None
    limits = files.Limits(**(check.get("limits") or {}))
    try:
        if op == "detect":
            kind, mime = files.detect(check.get("filename"), check.get("mime"), data)
            return {"kind": kind, "mime": mime}
        if op == "format_cell":
            return files.format_cell(check.get("value"), check.get("number_format"))
        if op == "parse":
            parsed = files.parse(data, check["kind"], limits)
            if check["kind"] == "pdf":
                flat = " ".join(parsed.pop("parsed_text").split())
                parsed["found"] = [phrase in flat for phrase in check.get("phrases") or []]
            return parsed
        if op == "sheets":
            return [_sheet_json(s) for s in files.read_sheets(data, check["kind"], limits)]
        if op == "cells":
            book = files.read_cells(data, limits, serials=bool(check.get("serials")))
            return _workbook_json(book)
        if op == "move_formula":
            from agentruntime.files.formulas import is_aggregate, move_formula

            return {
                "moved": move_formula(check["formula"], check["rows"], check["columns"]),
                "aggregate": is_aggregate(check["formula"]),
            }
        if op == "render":
            pages, total = files.render_pages(data, check.get("max_pages"), None, limits)
            return {"total": total, "pages": [p[:8] == PNG for p in pages]}
        if op == "scan":
            with tempfile.TemporaryDirectory(prefix="agentruntime-folder-") as root:
                for path, content in check["tree"].items():
                    target = Path(root, path)
                    if content is None:
                        target.mkdir(parents=True, exist_ok=True)
                        continue
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_text(content, encoding="utf-8")
                options = {
                    k: check[k] for k in ("max_files", "max_bytes", "depth", "ignore") if k in check
                }
                scan = files.scan_folder(root, **options)
                return {
                    "files": [{"path": f["path"], "size": f["size"]} for f in scan["files"]],
                    "too_large": scan["too_large"],
                    "more": scan["more"],
                    "unread": scan["unread"],
                }
        if op == "changes":
            return files.folder_changes(
                check["known"], check["found"], check.get("unread", []), check.get("more", False)
            )
        if op == "load":
            fixtures = _fixtures[0]

            async def fetch(att: dict) -> bytes | None:
                if att.get("fetch_error"):
                    raise OSError("storage down")
                name = att.get("file")
                return (fixtures / name).read_bytes() if name else None

            async def parsed_text(att: dict) -> str | None:
                return att.get("parsed_text")

            load = files.loader(fetch, parsed_text if check.get("host_text") else None, limits)
            return _payload_json(await load(check["att"], bool(check.get("vision"))))
    except Exception as err:
        return _file_error(err)
    raise CaseError(f"unknown files op {op!r}")


class _LetterEmbedder:
    """Each text as its counts of the letters a to z, lower-cased."""

    def __init__(self, model: str) -> None:
        self.model = model
        self.failing = False
        self.calls: list[list[str]] = []

    async def embed(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        if self.failing:
            raise RuntimeError("the embedder is down")
        return [[float(t.lower().count(chr(c))) for c in range(97, 123)] for t in texts]


def _memory_json(entry: dict | None) -> dict | None:
    return None if entry is None else {k: entry[k] for k in ("key", "type", "content")}


class _CaseReranker:
    """Records each call. ``words`` scores a candidate by how many of the query's words it has,
    the shorter first among equals, and returns its top ``top_n`` in the candidates' order;
    ``failing`` raises; ``bad`` names a candidate there isn't; ``model`` is a ``ModelReranker``."""

    def __init__(self, spec: Any, aux: AuxModel) -> None:
        self.kind = spec if isinstance(spec, str) else "model"
        self.model = (
            ModelReranker(aux, **{k: spec[k] for k in ("max_chars",) if k in spec})
            if isinstance(spec, dict)
            else None
        )
        self.calls: list[dict] = []

    async def rerank(self, query: str, candidates: list, top_n: int) -> list:
        self.calls.append(
            {"query": query, "candidates": [asdict(c) for c in candidates], "top_n": top_n}
        )
        if self.model is not None:
            return await self.model.rerank(query, candidates, top_n)
        if self.kind == "failing":
            raise RuntimeError("the reranker is down")
        if self.kind == "bad":
            return [RerankResult(len(candidates), 1.0)]
        words = set(search_words(query))
        scores = [
            len(words & set(search_words(c.text))) - len(c.text) / 1_000_000 for c in candidates
        ]
        best = sorted(range(len(candidates)), key=lambda i: -scores[i])[:top_n]
        return [RerankResult(i, scores[i]) for i in sorted(best)]


def _hit_json(hit: Any) -> dict:
    out = dataclasses.asdict(hit)
    if out["passage"] is None:
        del out["passage"]
    return out


async def _search_case(args: dict, aux: AuxModel) -> list:
    embedder = _LetterEmbedder(args.get("model", "letters")) if args.get("embedder", True) else None
    pages = PageIndex(":memory:", embedder=embedder)
    memories = SqliteMemoryStore(":memory:", embedder=embedder)
    reranker = _CaseReranker(args["reranker"], aux) if "reranker" in args else None
    out: list[Any] = []
    try:
        for op in args["ops"]:
            name = op["op"]
            if name == "fuse":
                out.append(fuse_rankings(op["rankings"], **({"k": op["k"]} if "k" in op else {})))
            elif name == "put":
                out.append(await pages.put(op["doc"], op["title"], op["pages"]))
            elif name == "remove":
                out.append(pages.remove(op["doc"]))
            elif name == "search":
                rankings = [[PageRef(**r) for r in refs] for refs in op.get("rankings", [])]
                options = {k: op[k] for k in ("pool", "passages", "passage_chars") if k in op}
                if op.get("rerank"):
                    options["reranker"] = reranker
                hits = await pages.search(
                    op["query"], op.get("limit", 4), rankings=rankings, **options
                )
                out.append([_hit_json(h) for h in hits])
            elif name == "rerank":
                candidates = [RerankCandidate(**c) for c in op["candidates"]]
                try:
                    found = await reranker.rerank(op["query"], candidates, op["top_n"])
                    out.append([asdict(r) for r in found])
                except Exception as err:
                    out.append({"error": str(err)})
            elif name == "reranked":
                out.append(reranker.calls[:])
                reranker.calls.clear()
            elif name == "passages":
                options = {"max_chars": op["max_chars"]} if "max_chars" in op else {}
                out.append(page_passages(op["text"], **options))
            elif name == "stale":
                out.append(pages.stale())
            elif name == "reembed":
                out.append(await pages.reembed(op.get("batch", 32)))
            elif name == "model":
                embedder.model = op["name"]
                out.append(None)
            elif name == "failing":
                embedder.failing = op["value"]
                out.append(None)
            elif name == "embedded":
                out.append(embedder.calls[:])
                embedder.calls.clear()
            elif name == "memory_put":
                out.append(await memories.put(op["scope"], op["memories"]))
            elif name == "memory_search":
                options = {k: op[k] for k in ("types", "limit") if k in op}
                found = await memories.search(op["scope"], op["query"], **options)
                out.append([_memory_json(e) for e in found])
            elif name == "memory_list":
                options = {k: op[k] for k in ("limit", "offset") if k in op}
                out.append([_memory_json(e) for e in await memories.list(op["scope"], **options)])
            elif name == "memory_get":
                out.append(_memory_json(await memories.get(op["scope"], op["key"])))
            elif name == "memory_delete":
                out.append(await memories.delete(op["scope"], op["key"]))
            elif name == "memory_delete_scope":
                out.append(await memories.delete_scope(op["scope"]))
            elif name == "memory_stale":
                out.append(memories.stale())
            elif name == "memory_reembed":
                out.append(await memories.reembed(op.get("batch", 32)))
            else:
                raise CaseError(f"unknown search op {name!r}")
    finally:
        pages.close()
        memories.close()
    return out


def _json(value: Any) -> Any:
    return None if value is None else dataclasses.asdict(value)


async def _awaited(value: Any) -> Any:
    return await value if inspect.isawaitable(value) else value


async def _knowledge_case(args: dict, aux: AuxModel, pool: Any = None) -> list:
    graph = SqliteGraphStore(":memory:") if pool is None else PostgresGraphStore(pool)
    if pool is not None:
        await graph.setup()
    module = knowledge_module(
        graph,
        docs=lambda c: c.get("docs"),
        writable=lambda c: c.get("writable", True),
        by=lambda c: c.get("by", "agent"),
    )

    def tools(op: dict) -> list:
        request = ToolRequest(
            configurable=op.get("configurable") or {},
            store=None,
            sources=SourceCollector(),
            effort="fast",
        )
        return module.build(request)

    out: list[Any] = []
    try:
        for op in args["ops"]:
            name = op["op"]
            docs = op.get("docs")
            if name == "extract":
                options = {k: op[k] for k in ("max_entities", "max_relations") if k in op}
                found = await GraphExtractor(aux, **options).extract(op["title"], op["text"])
                out.append(_json(found))
            elif name == "put":
                await _awaited(
                    graph.put(op["doc"], op["page"], Extraction(op["entities"], op["relations"]))
                )
                out.append(None)
            elif name == "add":
                try:
                    await _awaited(
                        graph.add(Relation(op["source"], op["relation"], op["target"]), op["by"])
                    )
                    out.append(None)
                except ValueError as err:
                    out.append({"error": str(err)})
            elif name == "remove":
                out.append(await _awaited(graph.remove(op["doc"])))
            elif name == "about":
                options = {"limit": op["limit"]} if "limit" in op else {}
                out.append(_json(await _awaited(graph.about(op["name"], docs=docs, **options))))
            elif name == "overview":
                options = {"limit": op["limit"]} if "limit" in op else {}
                out.append(_json(await _awaited(graph.overview(docs=docs, **options))))
            elif name == "named":
                out.append(await _awaited(graph.named(op["text"], docs=docs)))
            elif name == "mentioning":
                options = {"limit": op["limit"]} if "limit" in op else {}
                found = await _awaited(graph.mentioning(op["names"], docs=docs, **options))
                out.append([_json(ref) for ref in found])
            elif name == "extracted":
                out.append(await _awaited(graph.extracted(op["doc"], op["page"])))
            elif name == "pending":
                found = await _awaited(graph.pending([(d["doc"], d["pages"]) for d in op["docs"]]))
                out.append([_json(ref) for ref in found])
            elif name == "tools":
                out.append([t.name for t in tools(op)])
            elif name == "call":
                found = next(t for t in tools(op) if t.name == op["tool"])
                try:
                    out.append(await found.ainvoke(op["args"]))
                except ValueError as err:
                    out.append({"error": str(err)})
            elif name == "label":
                out.append(module.labels[op["tool"]](op["args"]))
            else:
                raise CaseError(f"unknown knowledge op {name!r}")
    finally:
        if pool is None:
            graph.close()
    return out


def _page_image(image: dict) -> PageImage:
    return PageImage(bytes.fromhex(image["hex"]), image["page"])


async def _vision_case(args: dict, aux: AuxModel, pool: Any = None) -> list:
    options = {k: args[k] for k in ("max_pages", "max_image_bytes") if k in args}
    reader = PageReader(aux, **options)
    store = SqliteVisualStore(":memory:") if pool is None else PostgresVisualStore(pool)
    if pool is not None:
        await store.setup()
    documents = args.get("documents") or {}
    stored = args.get("images") or {}
    loads: list[dict] = []

    def document(configurable: dict, doc: str) -> VisionDocument | None:
        found = documents.get(doc)
        return None if found is None else VisionDocument(found["title"], found["pages"])

    def images(configurable: dict, doc: str, pages: list[int]) -> list[PageImage]:
        loads.append({"doc": doc, "pages": list(pages)})
        held = stored.get(doc) or {}
        return [_page_image({"page": p, "hex": held[str(p)]}) for p in pages if str(p) in held]

    module = vision_module(
        reader, store, images=images, document=document, docs=lambda c: c.get("docs")
    )

    def tools(op: dict) -> list:
        request = ToolRequest(
            configurable=op.get("configurable") or {},
            store=None,
            sources=SourceCollector(),
            effort="fast",
        )
        return module.build(request)

    async def run(op: dict) -> Any:
        name = op["op"]
        if name == "transcribe":
            return await reader.transcribe(op["title"], _page_image(op["image"]))
        if name == "describe":
            return await reader.describe(op["title"], _page_image(op["image"]))
        if name == "look":
            found = [_page_image(i) for i in op["images"]]
            return await reader.look(op["title"], found, op["question"])
        if name == "put":
            await _awaited(
                store.put(
                    op["doc"],
                    op["page"],
                    text=op.get("text"),
                    caption=op.get("caption"),
                    model=op["model"],
                )
            )
            return None
        if name == "get":
            return _json(await _awaited(store.get(op["doc"], op["page"])))
        if name == "pages":
            return await _awaited(store.pages(op["doc"]))
        if name == "remove":
            return await _awaited(store.remove(op["doc"]))
        if name == "pending":
            found = await _awaited(
                store.pending([(d["doc"], d["pages"]) for d in op["docs"]], op["what"])
            )
            return [_json(ref) for ref in found]
        if name == "loads":
            return list(loads)
        if name == "tools":
            return [t.name for t in tools(op)]
        if name == "call":
            return await next(t for t in tools(op) if t.name == op["tool"]).ainvoke(op["args"])
        if name == "label":
            return module.labels[op["tool"]](op["args"])
        raise CaseError(f"unknown vision op {name!r}")

    out: list[Any] = []
    try:
        for op in args["ops"]:
            try:
                out.append(await run(op))
            except VisionError as err:
                out.append({"error": str(err)})
    finally:
        if pool is None:
            store.close()
    return out


def _draft_edit(edit: dict) -> DraftEdit:
    selection = edit.get("selection")
    return DraftEdit(
        edit["operation"],
        edit.get("content", ""),
        edit.get("position"),
        None if selection is None else Selection(selection["start"], selection["end"]),
        edit.get("description", ""),
        edit.get("columns"),
        edit.get("rows"),
        edit.get("sheets"),
        edit.get("sheet"),
        edit.get("cells"),
        edit.get("formats"),
        edit.get("widths"),
        edit.get("freeze"),
        edit.get("names"),
    )


class _EchoSandbox:
    """Prints the language and the code it was given."""

    async def run(self, language, code, limits, files=None):
        return CodeResult("exited", 0, f"{language}:\n{code}", "", False)


def _draft_export(version: Any, cells: bool = False) -> dict:
    from agentruntime import files

    found = export_draft(version)
    out: dict = {"media_type": found.media_type, "extension": found.extension}
    if found.extension == "xlsx":
        sheets = files.read_sheets(found.data, "xlsx", files.Limits(isolate=False))
        out["sheets"] = [_sheet_json(s) for s in sheets]
        if cells:
            out["cells"] = _workbook_json(files.read_cells(found.data, files.Limits(isolate=False)))
    else:
        out["text"] = found.data.decode("utf-8")
    return out


def _compose(configurable: dict) -> Compose | None:
    found = configurable.get("compose")
    if found is None:
        return None
    selection = found.get("selection")
    return Compose(found["draft"], None if selection is None else ComposeSelection(**selection))


async def _drafting_case(args: dict, pool: Any = None) -> list:
    ticks = [0]
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)

    def clock() -> datetime:
        ticks[0] += 1
        return start + timedelta(seconds=ticks[0] - 1)

    store: Any = (
        SqliteDraftStore(":memory:", clock=clock)
        if pool is None
        else PostgresDraftStore(pool, clock=clock)
    )
    if pool is not None:
        await store.setup()
    created: list = []
    module = drafting_module(
        store,
        drafts=lambda c: c.get("drafts"),
        compose=_compose,
        by=lambda c: c.get("by", "agent"),
        on_create=lambda c, info: created.append(_json(info)),
        sandbox=_EchoSandbox() if args.get("sandbox") else None,
        workbooks=(
            (lambda c: [_sheet_source(w) for w in args["workbooks"]])
            if "workbooks" in args
            else None
        ),
    )

    def tools(op: dict) -> list:
        request = ToolRequest(
            configurable=op.get("configurable") or {},
            store=None,
            sources=SourceCollector(),
            effort="fast",
        )
        return module.build(request)

    async def run(op: dict) -> Any:
        name = op["op"]
        if name == "create":
            return _json(
                await _awaited(
                    store.create(
                        op["title"],
                        op.get("content"),
                        op["by"],
                        op.get("description", ""),
                        kind=op.get("kind", "document"),
                        language=op.get("language"),
                    )
                )
            )
        if name == "export":
            found = await _awaited(store.get(op["id"], op.get("version")))
            return None if found is None else _draft_export(found, bool(op.get("cells")))
        if name == "list":
            return [_json(d) for d in await _awaited(store.list(drafts=op.get("drafts")))]
        if name == "get":
            return _json(await _awaited(store.get(op["id"], op.get("version"))))
        if name == "versions":
            return [_json(v) for v in await _awaited(store.versions(op["id"]))]
        if name == "apply":
            return _json(await _awaited(store.apply(op["id"], _draft_edit(op["edit"]), op["by"])))
        if name == "propose":
            return _json(await _awaited(store.propose(op["id"], _draft_edit(op["edit"]), op["by"])))
        if name == "pending":
            return [_json(p) for p in await _awaited(store.pending(op["id"]))]
        if name == "decide":
            return _json(await _awaited(store.decide(op["proposal"], op["accept"], op["by"])))
        if name == "rename":
            return await _awaited(store.rename(op["id"], op["title"]))
        if name == "remove":
            return await _awaited(store.remove(op["id"]))
        if name == "apply_edit":
            return apply_edit(op["content"], _draft_edit(op["edit"]), op.get("kind", "document"))
        if name == "created":
            return list(created)
        if name == "tools":
            return [t.name for t in tools(op)]
        if name == "label":
            return module.labels[op["tool"]](op["args"])
        raise CaseError(f"unknown drafting op {name!r}")

    out: list[Any] = []
    try:
        for op in args["ops"]:
            if op["op"] == "call":
                found = next(t for t in tools(op) if t.name == op["tool"])
                try:
                    out.append(await found.ainvoke(op["args"]))
                except ValueError as err:
                    out.append({"error": str(err)})
                continue
            try:
                out.append(await run(op))
            except DraftError as err:
                out.append({"error": str(err)})
    finally:
        if pool is None:
            store.close()
    return out


def _sheet_source(spec: dict) -> Any:
    from agentruntime.spreadsheets import SheetSource

    path = _fixtures[0] / spec["file"]
    kind = spec.get("kind") or path.suffix.lstrip(".")
    return SheetSource(spec["id"], spec.get("title", spec["file"]), kind, path.read_bytes)


async def _spreadsheets_case(args: dict) -> list:
    from agentruntime import files
    from agentruntime.spreadsheets import (
        SheetTables,
        SpreadsheetQueryError,
        show_value,
        spreadsheet_module,
    )

    tables = SheetTables(files.Limits(**args["limits"]) if "limits" in args else None)
    module = spreadsheet_module(
        tables,
        sources=lambda c: c.get("sources"),
        list=lambda c: None if c.get("listed") is None else [_sheet_source(s) for s in c["listed"]],
    )

    def tools(op: dict) -> list:
        request = ToolRequest(
            configurable=op.get("configurable") or {},
            store=None,
            sources=SourceCollector(),
            effort="fast",
        )
        return module.build(request)

    out: list[Any] = []
    try:
        for op in args["ops"]:
            name = op["op"]
            if name == "load":
                try:
                    found = await tables.load(_sheet_source(op))
                    out.append([asdict(t) for t in found])
                except Exception as err:
                    out.append({"error": str(err)})
            elif name == "remove":
                tables.remove(op["id"])
                out.append(None)
            elif name == "tables":
                out.append([asdict(t) for t in tables.tables(op.get("sources"))])
            elif name == "query":
                options = {"limit": op["limit"]} if "limit" in op else {}
                try:
                    found = tables.query(op["sql"], sources=op.get("sources"), **options)
                    found.rows = [
                        [show_value(v) if isinstance(v, bytes) else v for v in row]
                        for row in found.rows
                    ]
                    out.append(asdict(found))
                except SpreadsheetQueryError as err:
                    out.append({"error": str(err)})
            elif name == "tools":
                out.append([t.name for t in tools(op)])
            elif name == "call":
                found = next(t for t in tools(op) if t.name == op["tool"])
                out.append(await found.ainvoke(op.get("args") or {}))
            elif name == "label":
                out.append(module.labels[op["tool"]](op.get("args") or {}))
            else:
                raise CaseError(f"unknown spreadsheets op {name!r}")
    finally:
        tables.close()
    return out


async def _run_helper(case: dict, aux: AuxModel, pool: Any = None) -> Any:
    args = case.get("args") or {}
    name = case["helper"]
    if name == "classify":
        questions = {k: _question(q) for k, q in args["questions"].items()}
        return dict(await ModelClassifier(aux).classify(args["text"], questions))
    if name == "approved":
        return await approved(ModelClassifier(aux), args["question"], args["reply"])
    if name == "guard":
        guard = _exposure_guard(args["config"], aux.models)
        return [_guard_check(guard, check) for check in args["checks"]]
    if name == "attachments":
        payloads = args.get("payloads") or {}

        async def load(att, vision):
            found = payloads.get(str(att.get("id")))
            return dict(found) if found is not None else None

        messages = [from_json(m) for m in args["messages"]]
        out = await Attachments(load).inline(
            messages, args["attachments"], bool(args.get("vision"))
        )
        return [message_json(m) for m in out]
    if name == "finalize_answer":
        known = args.get("known_documents")
        citations = CachedDocuments(
            lambda configurable: known, format=CitationFormat(label=args.get("label", "Document"))
        )
        text, sources, inline = finalize_answer(
            args["text"], args["sources"], citations=citations, configurable={}
        )
        return {"text": text, "sources": sources, "inline": inline}
    if name == "starter_prompts":
        options = {k: args[k] for k in ("count", "max_chars") if k in args}
        return await starter_prompts(aux, args["corpus"], **options)
    if name == "segment":
        options = {k: args[k] for k in ("min_messages", "window") if k in args}
        return await segment(aux, args["messages"], args.get("cached"), **options)
    if name == "mcp_check":
        return [await _mcp_check(args, check) for check in args["checks"]]
    if name == "mcp_tools":
        server = McpServer("server", args.get("url", "https://mcp.example/mcp"))
        return tool_metadata(args["slug"], args["tools"], server)
    if name == "mcp_world":
        return await _mcp_world(args)
    if name == "files":
        return [await _files_check(check) for check in args["checks"]]
    if name == "plan_block":
        return {
            "with_status": format_plan_block(args["plan"]),
            "without_status": format_plan_block(args["plan"], with_status=False),
        }
    if name == "voice_session":
        return voice_session_config(**args)
    if name == "search":
        return await _search_case(args, aux)
    if name == "knowledge":
        return await _knowledge_case(args, aux, pool)
    if name == "drafting":
        return await _drafting_case(args, pool)
    if name == "vision":
        return await _vision_case(args, aux, pool)
    if name == "spreadsheets":
        return await _spreadsheets_case(args)
    if name == "guidance":
        guides = {key: Guide(about, "") for key, about in args["guides"].items()}
        return {"description": describe_guides(guides)}
    if name == "open_tools":
        modules = [
            ToolModule(g["name"], build=lambda request: [], deferred=True, summary=g["summary"])
            for g in args["groups"]
        ]
        return {"description": describe_groups(modules)}
    if name == "tool_schema":
        return clean_schema(args["schema"])
    if name == "memory_tools":
        kinds = args.get("kinds") or DEFAULT_KINDS
        return {"recall": recall_description(kinds), "store": store_description(kinds)}
    raise CaseError(f"unknown helper {name!r}")


STORE_HELPERS = frozenset({"knowledge", "drafting", "vision"})


async def _on_postgres(case: dict, dsn: str) -> dict:
    """The helper case run again on the Postgres stores, in a schema of its own."""
    from psycopg import AsyncConnection
    from psycopg_pool import AsyncConnectionPool

    schema = f"agentruntime_case_{uuid.uuid4().hex}"
    main = _scripted(case.get("model") or [])
    others = {name: _scripted(replies) for name, replies in (case.get("models") or {}).items()}
    async with await AsyncConnection.connect(dsn, autocommit=True) as admin:
        await admin.execute(f"CREATE SCHEMA {schema}")
        try:
            pool = AsyncConnectionPool(
                dsn,
                min_size=1,
                max_size=4,
                kwargs={"autocommit": True, "options": f"-c search_path={schema}"},
                open=False,
            )
            await pool.open()
            try:
                aux = AuxModel(_ByModel(main, MAIN_MODEL, others), "aux")
                output = await _run_helper(case, aux, pool)
            finally:
                await pool.close()
        finally:
            await admin.execute(f"DROP SCHEMA {schema} CASCADE")
    return {"other_model_calls": {n: _calls(m) for n, m in others.items()}, "output": output}


async def run_case(case: dict) -> dict:
    """What the engine does for ``case``, in the shape of its ``expect``."""
    _holds.clear()
    _built[0] = None
    recorded = _Recorded()
    main = _scripted(case.get("model") or [])
    others = {name: _scripted(replies) for name, replies in (case.get("models") or {}).items()}
    if "helper" in case:
        output = await _run_helper(case, AuxModel(_ByModel(main, MAIN_MODEL, others), "aux"))
        found = {"other_model_calls": {n: _calls(m) for n, m in others.items()}, "output": output}
        dsn = os.environ.get("AGENTRUNTIME_TEST_DSN")
        if dsn and case["helper"] in STORE_HELPERS:
            on_postgres = await _on_postgres(case, dsn)
            if on_postgres != found:
                found["postgres"] = on_postgres
        return found
    tools = {t["name"]: _tool(t) for t in (case.get("host") or {}).get("tools") or []}
    host = _host(case, main, others, tools, recorded)
    memories = (case.get("host") or {}).get("memories")
    for entry in (memories or {}).get("entries") or []:
        memory = {"key": memory_key(entry["type"], entry["content"]), **entry}
        await recorded.memory_store.put(memories.get("scope", "s1"), [memory])
    voice = None
    if "task" in case:
        steps, values = await _run_task(case, host, tools, recorded.memory_store)
    elif "voice" in case:
        outputs, said, values = await _run_voice(case, host, store=recorded.memory_store)
        voice = {"voice": outputs, "said": said}
    else:
        steps, values = await _run_chat(case, host, tools, store=recorded.memory_store)
    spec = case.get("host") or {}
    expect: dict[str, Any] = {"model_calls": _calls(main)}
    if others:
        expect["other_model_calls"] = {name: _calls(m) for name, m in others.items()}
    expect["messages"] = [message_json(m) for m in values.get("messages") or []]
    if voice is not None:
        expect.update(voice)
    else:
        expect["steps"] = steps
    runs = host.runs if isinstance(host.runs, RecordingRunStore) else None
    if runs is not None:
        expect["tool_steps"] = [
            {"step_key": s["step_key"], "status": s["status"]} for s in runs.tool_steps
        ]
    if spec.get("summarizer") or (case.get("task") or {}).get("summarize"):
        expect["summary"] = values.get("summary")
    if spec.get("turn_hooks"):
        expect["turn_hooks"] = recorded.turns
    if spec.get("memory_extract"):
        expect["memories"] = recorded.memories
    if spec.get("titles"):
        expect["titles"] = recorded.titles
    if spec.get("on_usage"):
        expect["on_usage"] = recorded.usage
    if spec.get("escalation"):
        expect["escalations"] = recorded.escalations
    if spec.get("code"):
        expect["code_runs"] = recorded.code_runs
    if spec.get("toolmaker"):
        expect["toolmaker_runs"] = recorded.toolmaker_runs
        expect["made"] = {"tools": recorded.made_tools}
        if recorded.made_capabilities is not None:
            expect["made"]["capabilities"] = recorded.made_capabilities
    if spec.get("plan"):
        expect["plan"] = host.runs.rows()
    if spec.get("followups"):
        expect["followups"] = recorded.followups
    if spec.get("memories"):
        listed = await recorded.memory_store.list(spec["memories"].get("scope", "s1"))
        expect["memory_store"] = [
            {k: entry[k] for k in ("key", "type", "content")} for entry in listed
        ]
    if spec.get("transcription"):
        expect["transcribed"] = recorded.transcribed
    if spec.get("deferred"):
        expect["open_modules"] = values.get("open_modules") or {}
    if spec.get("web"):
        expect["web_requests"] = recorded.web_requests
        if "search" in spec["web"]:
            expect["web_searches"] = recorded.web_searches
        if "sites" in spec["web"]:
            expect["web_sites"] = recorded.web_sites
        if "model_search" in spec["web"]:
            expect["model_search_requests"] = recorded.model_search_requests
            expect["web_progress"] = recorded.web_progress
            expect["web_usage"] = recorded.web_usage
    if spec.get("browser"):
        expect["browser_actions"] = recorded.browser_actions
        if "sites" in spec["browser"]:
            expect["browser_sites"] = recorded.browser_sites
    if any(step.get("prewarm") for step in case.get("steps") or []):
        expect["prewarm_calls"] = host.models.prewarms
    return expect


def load_cases(cases: Path | None = None) -> list[tuple[Path, dict]]:
    folder = cases or CASES
    _fixtures[0] = folder / "files"
    if not folder.is_dir():
        raise FileNotFoundError(
            f"no conformance cases at {folder}: pass --cases or set AGENTRUNTIME_CONFORMANCE_CASES"
        )
    return [(p, json.loads(p.read_text())) for p in sorted(folder.glob("*.json"))]
