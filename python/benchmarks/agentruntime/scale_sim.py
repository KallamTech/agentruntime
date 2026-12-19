"""Long conversations at scale, through the real engine with a scripted model.

The runtime, the result store and its window, view-time trimming, cold folds
and compaction are the real ones; only the model's choices are scripted and
the documents are generated. Every model call is priced with a prompt-cache
model: the part of the request that repeats a prefix the same model was sent
within its cache lifetime is cached, the rest is read fresh.

Used by ``test_scale.py`` (properties at a size CI can run) and
``scripts/simulate_context_scale.py`` (the numbers at full size).
"""

from __future__ import annotations

import hashlib
import json
import random
import time
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import Annotated
from unittest.mock import patch

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.tools import InjectedToolCallId, StructuredTool
from pydantic import BaseModel, ConfigDict, Field

from agentruntime.compaction import message_tokens
from agentruntime.graph import create_agent_runtime
from agentruntime.host import EngineLimits, ToolPolicy
from agentruntime.results import RECALL_TOOL, REFERENCE_MARK, MemoryResultStore
from agentruntime.testing import (
    ScriptedChatModel,
    StaticModels,
    StaticPrompts,
    captured_into,
    make_host,
)
from agentruntime.threads import MemoryThreadStore

PAGE_CHARS = 2_400
SECONDS_PER_CALL = 12.0
HOURS = 3600.0

_PARTIES = [
    "the Supplier",
    "the Buyer",
    "Northgate Steel Ltd",
    "Brightwater Holdings",
    "the Contractor",
    "the Employer",
    "the Landlord",
    "the Tenant",
    "Kite Systems GmbH",
    "the Guarantor",
]
_ACTS = [
    "delivered",
    "invoiced",
    "withheld payment for",
    "disputed",
    "accepted",
    "rejected",
    "inspected",
    "certified",
    "terminated the order for",
    "requested an extension for",
]
_THINGS = [
    "the second batch of reinforcement bars",
    "the revised drawings",
    "the variation order",
    "the retention amount",
    "the interim certificate",
    "the defects list",
    "the steel beams",
    "the commissioning report",
    "the warranty bond",
    "the payment schedule",
]
_CLAUSES = [
    "subject to clause {a}.{b} of the agreement",
    "citing the notice provisions in clause {a}.{b}",
    "with a cure period of {n} days",
    "after the meeting minuted on {d}",
    "for a sum of EUR {m},{k:03d}",
    "as recorded in the site diary entry of {d}",
]


def _date(rng: random.Random) -> str:
    return f"{rng.randint(1, 28):02d}/{rng.randint(1, 12):02d}/20{rng.randint(21, 26)}"


def _sentence(rng: random.Random) -> str:
    clause = rng.choice(_CLAUSES).format(
        a=rng.randint(1, 30),
        b=rng.randint(1, 9),
        n=rng.choice((7, 14, 30, 60, 90)),
        d=_date(rng),
        m=rng.randint(1, 900),
        k=rng.randint(0, 999),
    )
    return f"On {_date(rng)} {rng.choice(_PARTIES)} {rng.choice(_ACTS)} {rng.choice(_THINGS)}, {clause}."


def prose(seed: str, chars: int) -> str:
    rng = random.Random(seed)
    out, size = [], 0
    while size < chars:
        sentence = _sentence(rng)
        out.append(sentence)
        size += len(sentence) + 1
    return " ".join(out)


@dataclass
class Corpus:
    """A generated case file: ``documents`` documents of 2 to 60 pages."""

    documents: int = 150
    seed: int = 11

    def __post_init__(self) -> None:
        rng = random.Random(self.seed)
        self.pages = {d: rng.randint(2, 60) for d in range(1, self.documents + 1)}

    def page(self, document: int, page: int) -> str:
        return f"[Document {document}, Page {page}]\n" + prose(
            f"{self.seed}:{document}:{page}", PAGE_CHARS
        )

    def hits(self, query: str, count: int) -> list[tuple[int, int]]:
        rng = random.Random(f"{self.seed}:{query}")
        found: dict[tuple[int, int], None] = {}
        while len(found) < count:
            document = rng.randint(1, self.documents)
            found.setdefault((document, rng.randint(1, self.pages[document])), None)
        return list(found)

    def search(self, query: str, hits: int) -> str:
        return "\n\n".join(self.page(d, p) for d, p in self.hits(query, hits))

    def read(self, document: int, pages: Sequence[int]) -> str:
        return "\n\n".join(self.page(document, p) for p in pages)

    def listing(self) -> str:
        return "\n".join(
            f"Document {d}: {self.pages[d]} pages, {prose(f'title:{d}', 60)}" for d in self.pages
        )

    def tools(self) -> list[StructuredTool]:
        def search(query: str, hits: int = 6) -> str:
            """Search the case documents; returns the matching pages in full."""
            return self.search(query, hits)

        def read_pages(document: int, pages: list[int]) -> str:
            """Read pages of one document in full."""
            return self.read(document, pages)

        def list_documents() -> str:
            """List every document in the case."""
            return self.listing()

        return [StructuredTool.from_function(func=f) for f in (search, read_pages, list_documents)]


TOOL_POLICY = ToolPolicy(trimmable=frozenset({"search", "read_pages", "list_documents"}))


@dataclass(frozen=True)
class Call:
    tool: str
    args: dict


@dataclass(frozen=True)
class Turn:
    question: str
    # Tool rounds: each round is one model reply calling these tools in parallel.
    rounds: tuple[tuple[Call, ...], ...] = ()
    # Seconds between the end of the previous turn and this one.
    gap: float = 120.0
    answer_chars: int = 1_600
    model: str | None = None
    # ``(turn, round, index)`` of earlier calls whose stored results this turn
    # recalls first; dropped where there is no result store.
    recalls: tuple[tuple[int, int, int], ...] = ()


def call_id(turn: int, round_: int, index: int) -> str:
    return f"t{turn}r{round_}c{index}"


def research(
    turns: int,
    *,
    hits: int = 6,
    gap: float = 120.0,
    gaps: dict[int, float] | None = None,
    models: dict[int, str] | None = None,
    recall_every: int = 0,
    seed: int = 3,
) -> list[Turn]:
    """Turns that search, read a few pages and answer; one in three searches twice."""
    rng = random.Random(seed)
    out = []
    for t in range(turns):
        first = [Call("search", {"query": f"topic {t} part a", "hits": hits})]
        if t % 3 == 0:
            first.append(Call("search", {"query": f"topic {t} part b", "hits": hits}))
        document = rng.randint(1, 150)
        rounds = [tuple(first), (Call("read_pages", {"document": document, "pages": [1, 2, 3]}),)]
        recalls = ()
        if recall_every and t >= recall_every and t % recall_every == 0:
            recalls = ((t - recall_every, 0, 0),)
        out.append(
            Turn(
                question=f"Question {t}: what happened with topic {t}?",
                rounds=tuple(rounds),
                gap=(gaps or {}).get(t, gap if t else 0.0),
                model=(models or {}).get(t),
                recalls=recalls,
            )
        )
    return out


def daily(days: int, per_day: int, *, hits: int = 6, overnight: float = 16 * HOURS) -> list[Turn]:
    """``per_day`` warm turns a day, the cache gone overnight."""
    gaps = {d * per_day: overnight for d in range(1, days)}
    return research(days * per_day, hits=hits, gaps=gaps)


def marathon(rounds: int, *, hits: int = 8) -> list[Turn]:
    """One turn that searches and reads ``rounds`` times."""
    calls = []
    for r in range(rounds):
        if r % 2:
            calls.append((Call("read_pages", {"document": r % 150 + 1, "pages": [1, 2]}),))
        else:
            calls.append((Call("search", {"query": f"long question step {r}", "hits": hits}),))
    return [Turn("Go through everything about the delays.", rounds=tuple(calls), gap=0.0)]


@dataclass
class _Models(StaticModels):
    ttls: dict[str, float] = field(default_factory=dict)

    def cache_ttl_seconds(self, model_id: str) -> float | None:
        return self.ttls.get(model_id)


@dataclass
class _Memory:
    """Compaction's memory: a summary of about one token per twenty dropped."""

    prompts: StaticPrompts
    absorbed: list[int] = field(default_factory=list)

    async def absorb(self, configurable, store, dropped, subgraph_research) -> bool:
        tokens = sum(message_tokens(m) for m in dropped)
        self.absorbed.append(tokens)
        summary = prose(f"summary:{len(self.absorbed)}", min(6_000, tokens // 5))
        self.prompts.memory = (self.prompts.memory + "\n" + summary).strip()[-12_000:]
        return True


@dataclass(frozen=True)
class Policy:
    name: str
    results: bool = True
    limits: EngineLimits = EngineLimits()


POLICIES = {
    "baseline": Policy("baseline", results=False),
    "window1": Policy("window1", limits=EngineLimits(result_window_turns=1)),
    "window2": Policy("window2", limits=EngineLimits(result_window_turns=2)),
    "window1_fold": Policy(
        "window1_fold", limits=EngineLimits(result_window_turns=1, rest_compact_tokens=40_000)
    ),
    # The default: results stay in full while the cache is warm and are replaced on a cold turn.
    "cold_only": Policy("cold_only"),
}


@dataclass(frozen=True)
class Pricing:
    model: str
    ttl: float
    input: float
    cached: float
    output: float
    # Anthropic bills writing to the cache at a premium over plain input.
    write: float = 1.0


PRICING = {
    "large": Pricing("large", 3600, 4e-6, 4e-7, 1.5e-5),
    "small": Pricing("small", 3600, 2e-7, 2e-8, 7.5e-7),
    "large-5min": Pricing("large-5min", 300, 2e-6, 2e-7, 1e-5, write=1.25),
}


def _fingerprint(message: BaseMessage) -> str:
    body = json.dumps(
        [
            type(message).__name__,
            message.content,
            getattr(message, "tool_calls", None) or [],
            getattr(message, "tool_call_id", None),
        ],
        sort_keys=True,
        default=str,
    )
    return hashlib.blake2b(body.encode(), digest_size=16).hexdigest()


@dataclass
class PromptCache:
    """Prompt caching as measured through an OpenAI-compatible proxy, per model, gone after ``ttl``.

    System messages count as one instructions block; the rest is the input. A
    request with the same instructions as a live earlier one has those cached,
    and on top the whole input of the longest earlier request whose input is a
    prefix of its own. A shared prefix that is not a whole earlier request is
    not cached. Tool schemas are cached with any hit. Steps of ``block`` tokens
    once ``minimum`` is reached.
    """

    ttls: dict[str, float]
    schema_tokens: int
    minimum: int = 1_024
    block: int = 128
    _live: list[list] = field(default_factory=list)

    def read(
        self,
        model: str,
        prints: list[str],
        tokens: list[int],
        at: float,
        system: list[bool] | None = None,
    ) -> int:
        ttl = self.ttls[model]
        self._live = [e for e in self._live if at - e[3] < ttl]
        system = system or [i == 0 for i in range(len(prints))]
        instructions = tuple(p for p, s in zip(prints, system, strict=True) if s)
        given = [(p, t) for p, t, s in zip(prints, tokens, system, strict=True) if not s]
        inputs = tuple(p for p, _ in given)
        cached = 0
        for entry in self._live:
            if entry[0] != model or entry[1] != instructions:
                continue
            entry[3] = at
            hit = sum(t for t, s in zip(tokens, system, strict=True) if s)
            earlier = entry[2]
            if inputs[: len(earlier)] == earlier:
                hit += sum(t for _, t in given[: len(earlier)])
            cached = max(cached, self.schema_tokens + hit)
        self._live.append([model, instructions, inputs, at])
        if cached < self.minimum:
            return 0
        return cached - cached % self.block


@dataclass
class CallStat:
    turn: int
    at: float
    model: str
    tokens: int
    cached: int
    output: int

    @property
    def uncached(self) -> int:
        return self.tokens - self.cached


@dataclass
class Run:
    policy: str
    calls: list[CallStat]
    compactions: list[int]
    evicted_by_turn: dict[int, int]
    recalls: dict[str, bool]
    final_tokens: int

    @property
    def evicted(self) -> int:
        return sum(self.evicted_by_turn.values())

    def turn_calls(self, turn: int) -> list[CallStat]:
        return [c for c in self.calls if c.turn == turn]

    @property
    def peak(self) -> int:
        return max(c.tokens for c in self.calls)

    @property
    def total_input(self) -> int:
        return sum(c.tokens for c in self.calls)

    @property
    def total_uncached(self) -> int:
        return sum(c.uncached for c in self.calls)

    @property
    def cost(self) -> float:
        """Dollars, each call at its own model's prices."""
        total = 0.0
        for c in self.calls:
            p = PRICING[c.model]
            total += c.uncached * p.input * p.write + c.cached * p.cached + c.output * p.output
        return total


class _Model(ScriptedChatModel):
    """Scripted, except that it recalls a result only once it is no longer shown in full."""

    replied: list[AIMessage] = Field(default_factory=list)

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        upcoming = self.responses[0] if self.responses else None
        if upcoming is not None and _needless_recall(upcoming, messages):
            self.responses.pop(0)
        result = super()._generate(messages, stop, run_manager, **kwargs)
        self.replied.append(result.generations[0].message)
        return result


def _needless_recall(reply: AIMessage, messages: Sequence[BaseMessage]) -> bool:
    calls = reply.tool_calls or []
    if not calls or any(c["name"] != RECALL_TOOL for c in calls):
        return False
    shown = {
        m.tool_call_id
        for m in messages
        if isinstance(m, ToolMessage) and not str(m.content).startswith(REFERENCE_MARK)
    }
    return all(c["args"]["ref"] in shown for c in calls)


def _rough_tokens(text: str) -> int:
    return max(1, len(text) // 4)


def _script(turns: Sequence[Turn], results: bool) -> list[list[AIMessage]]:
    """The model's replies, turn by turn."""
    out = []
    for t, turn in enumerate(turns):
        replies = []
        if results and turn.recalls:
            replies.append(
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": RECALL_TOOL,
                            "args": {"ref": call_id(*ref)},
                            "id": f"t{t}recall{i}",
                        }
                        for i, ref in enumerate(turn.recalls)
                    ],
                )
            )
        for r, round_ in enumerate(turn.rounds):
            replies.append(
                AIMessage(
                    content="",
                    tool_calls=[
                        {"name": c.tool, "args": dict(c.args), "id": call_id(t, r, i)}
                        for i, c in enumerate(round_)
                    ],
                )
            )
        cites = " ".join(f"[Document {t % 150 + 1}, Page {p}]" for p in (1, 2))
        replies.append(AIMessage(content=prose(f"answer:{t}", turn.answer_chars) + " " + cites))
        out.append(replies)
    return out


@dataclass
class _Driven:
    calls: list[CallStat]
    evicted_by_turn: dict[int, int]
    absorbed: list[int]
    sent: list[list[BaseMessage]]
    final: list[BaseMessage]


async def _drive(
    steps: Sequence[tuple[str, list[AIMessage], float, str]],
    policy: Policy,
    tools: list,
    *,
    tool_policy: ToolPolicy,
    system_tokens: int,
    schema_tokens: int,
    ttls: dict[str, float],
    digester=None,
    citations=None,
) -> _Driven:
    """Run ``(question, replies, gap, model)`` turns through one thread; price every call."""
    scripted = _Model(responses=[])
    prompts = StaticPrompts(system=prose("system", system_tokens * 4))
    memory = _Memory(prompts)
    store = MemoryResultStore() if policy.results else None
    extra = {"citations": citations} if citations is not None else {}
    runtime = create_agent_runtime(
        MemoryThreadStore(),
        host=make_host(
            scripted,
            tools,
            policy=tool_policy,
            prompts=prompts,
            models=_Models(scripted, model_name=steps[0][3], ttls=ttls),
            memory=memory,
            limits=policy.limits,
            digester=digester,
            **extra,
        ),
        results=store,
    )
    cache = PromptCache(ttls=ttls, schema_tokens=schema_tokens)
    calls: list[CallStat] = []
    evicted_by_turn: dict[int, int] = {}
    clock = time.time()
    events: list = []
    values: dict = {"messages": []}
    for t, (question, replies, gap, model_id) in enumerate(steps):
        clock += gap
        scripted.responses.extend(replies)
        first = len(scripted.calls)
        config = {"configurable": {"thread_id": "scale", "model": model_id}}
        with (
            patch("agentruntime.nodes.consume_pending.time.time", return_value=clock),
            patch("agentruntime.nodes.agent.time.time", return_value=clock),
            captured_into(events),
        ):
            values = await runtime.ainvoke({"messages": [HumanMessage(content=question)]}, config)
        answered = scripted.replied[first:]
        for k, (sent, reply) in enumerate(zip(scripted.calls[first:], answered, strict=True)):
            at = clock + k * SECONDS_PER_CALL
            prints = [_fingerprint(m) for m in sent]
            tokens = [message_tokens(m) for m in sent]
            total = schema_tokens + sum(tokens)
            output = _rough_tokens(str(reply.content)) + 40 * len(reply.tool_calls or [])
            system = [isinstance(m, SystemMessage) for m in sent]
            calls.append(
                CallStat(
                    t, at, model_id, total, cache.read(model_id, prints, tokens, at, system), output
                )
            )
        clock += len(answered) * SECONDS_PER_CALL
        windows = [e for e in events if e.get("type") == "context_window"]
        if windows:
            evicted_by_turn[t] = windows[0].get("evicted") or 0
        events.clear()
    return _Driven(
        calls, evicted_by_turn, list(memory.absorbed), scripted.calls, list(values["messages"])
    )


async def simulate(
    turns: Sequence[Turn],
    policy: Policy,
    *,
    model: str = "large",
    corpus: Corpus | None = None,
    system_tokens: int = 10_000,
    schema_tokens: int = 12_000,
    ttls: dict[str, float] | None = None,
) -> Run:
    """Drive generated ``turns`` through one thread and price every model call."""
    corpus = corpus or Corpus()
    steps = [
        (turn.question, replies, turn.gap, turn.model or model)
        for turn, replies in zip(turns, _script(turns, policy.results), strict=True)
    ]
    driven = await _drive(
        steps,
        policy,
        corpus.tools(),
        tool_policy=TOOL_POLICY,
        system_tokens=system_tokens,
        schema_tokens=schema_tokens,
        ttls=ttls or {name: p.ttl for name, p in PRICING.items()},
    )
    recalls = {}
    if policy.results:
        for t, turn in enumerate(turns):
            for i, ref in enumerate(turn.recalls):
                seen = _tool_output(driven.sent, f"t{t}recall{i}")
                if seen is not None:
                    recalls[f"t{t}recall{i}"] = seen == _original(corpus, turns, ref)
    final = sum(message_tokens(m) for m in driven.final)
    return Run(policy.name, driven.calls, driven.absorbed, driven.evicted_by_turn, recalls, final)


@dataclass
class TraceTurn:
    """One recorded turn: the question, every model reply and every tool output by call id."""

    question: str
    replies: list[AIMessage]
    outputs: dict[str, str]
    gap: float = 120.0
    model: str | None = None


class _ByCallId(BaseModel):
    model_config = ConfigDict(extra="allow")
    tool_call_id: Annotated[str, InjectedToolCallId]


def _recorded_tools(trace: Sequence[TraceTurn], skip: set[str]) -> list[StructuredTool]:
    outputs = {k: v for turn in trace for k, v in turn.outputs.items()}
    names = {c["name"] for turn in trace for reply in turn.replies for c in reply.tool_calls or []}

    def recorded(name: str) -> StructuredTool:
        def run(tool_call_id: str, **_: object) -> str:
            return outputs.get(tool_call_id, f"(no recorded output for {name})")

        return StructuredTool.from_function(
            func=run, name=name, description=f"Recorded {name}.", args_schema=_ByCallId
        )

    return [recorded(name) for name in sorted(names - skip)]


@dataclass
class _RecordedDigests:
    """The digest recorded for a result's text, else a stand-in of typical length."""

    by_content: dict[str, str]

    async def digest(self, tool, args, content, question) -> str | None:
        return self.by_content.get(content) or prose(f"digest:{hash(content)}", 280)


async def replay(
    trace: Sequence[TraceTurn],
    policy: Policy,
    *,
    tool_policy: ToolPolicy,
    model: str = "large",
    citations=None,
    digests: dict[str, str] | None = None,
    system_tokens: int = 10_000,
    schema_tokens: int = 12_000,
    ttls: dict[str, float] | None = None,
) -> Run:
    """Replay a recorded chat under ``policy``: the same replies and tool outputs, call for call.

    The model's choices are fixed, so the difference between policies is the
    context alone. Pausing tools replay their recorded answer instead of pausing.
    ``recall_result`` is the engine's own where the policy has a store.
    """
    steps = [(t.question, list(t.replies), t.gap, t.model or model) for t in trace]
    skip = {RECALL_TOOL} if policy.results else set()
    driven = await _drive(
        steps,
        policy,
        _recorded_tools(trace, skip),
        tool_policy=replace(tool_policy, pausing=frozenset()),
        system_tokens=system_tokens,
        schema_tokens=schema_tokens,
        ttls=ttls or {name: p.ttl for name, p in PRICING.items()},
        digester=_RecordedDigests(digests or {}) if policy.results else None,
        citations=citations,
    )
    final = sum(message_tokens(m) for m in driven.final)
    return Run(policy.name, driven.calls, driven.absorbed, driven.evicted_by_turn, {}, final)


def _tool_output(sent_calls: list[list[BaseMessage]], tool_call_id: str) -> str | None:
    for sent in sent_calls:
        for message in sent:
            if isinstance(message, ToolMessage) and message.tool_call_id == tool_call_id:
                return message.content
    return None


def _original(corpus: Corpus, turns: Sequence[Turn], ref: tuple[int, int, int]) -> str:
    t, r, i = ref
    call = turns[t].rounds[r][i]
    tool = {tool.name: tool for tool in corpus.tools()}[call.tool]
    return tool.invoke(call.args)


async def compare(
    turns: Sequence[Turn], policies: Sequence[str] = tuple(POLICIES), **options
) -> dict[str, Run]:
    return {name: await simulate(turns, POLICIES[name], **options) for name in policies}


def with_model(turns: Sequence[Turn], model: str) -> list[Turn]:
    return [replace(turn, model=turn.model or model) for turn in turns]
