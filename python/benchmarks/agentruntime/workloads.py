"""Synthetic but realistically sized inputs: legal-style tool dumps, long histories, cited answers."""

from __future__ import annotations

import random

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

WORDS = (
    "the lessee shall indemnify landlord against claims arising under clause section agreement "
    "payment invoice amount due date termination notice period renewal option schedule exhibit"
).split()


def prose(chars: int, seed: int = 0) -> str:
    rng = random.Random(seed)
    out, size = [], 0
    while size < chars:
        word = rng.choice(WORDS)
        if rng.random() < 0.05:
            word = f"{rng.randint(1000, 99999):,}.{rng.randint(10, 99)}"
        out.append(word)
        size += len(word) + 1
    return " ".join(out)[:chars]


def search_result(doc: int, pages: int, chars_per_page: int, seed: int) -> str:
    return "\n\n---\n\n".join(
        f"[Document {doc}, Page {p}]\n{prose(chars_per_page, seed * 100 + p)}"
        for p in range(1, pages + 1)
    )


def history(rounds: int, result_chars: int, turns: int = 1) -> list:
    """``turns`` user turns, each with ``rounds`` tool calls whose results are ``result_chars`` long."""
    messages: list = []
    n = 0
    for turn in range(turns):
        messages.append(HumanMessage(content=f"Question {turn}: {prose(200, turn)}", id=f"h{turn}"))
        for _ in range(rounds):
            n += 1
            messages.append(
                AIMessage(
                    content="",
                    id=f"a{n}",
                    tool_calls=[{"name": "search", "args": {"query": f"q{n}"}, "id": f"c{n}"}],
                )
            )
            pages = max(1, result_chars // 4000)
            messages.append(
                ToolMessage(
                    content=search_result(n % 40 + 1, pages, result_chars // pages, n),
                    name="search",
                    tool_call_id=f"c{n}",
                    id=f"t{n}",
                )
            )
        messages.append(AIMessage(content=prose(1500, turn), id=f"f{turn}"))
    return messages


def sources(n: int) -> list[dict]:
    return [
        {
            "exhibit_id": i % 200 + 1,
            "pages": [i % 30 + 1],
            "url": None,
            "title": None,
            "snippet": None,
            "position": i,
        }
        for i in range(n)
    ]


def cited_answer(citations: int, seed: int = 0) -> str:
    rng = random.Random(seed)
    parts = []
    for _ in range(citations):
        doc, page = rng.randint(1, 200), rng.randint(1, 30)
        parts.append(f"{prose(120, rng.randint(0, 10**6))} [Document {doc}, Page {page}].")
    return " ".join(parts)


def urls(n: int) -> list[str]:
    return [
        f"HTTPS://Example{i % 50}.com/path/{i}/?utm_source=x&id={i}&ref=feed#frag" for i in range(n)
    ]
