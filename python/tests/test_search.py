import asyncio
import json
import logging
import sqlite3
import sys

import httpx
import pytest

from agentruntime.search import (
    EMBED_BATCH,
    EmbeddingError,
    HttpEmbedder,
    HttpReranker,
    PageHit,
    PageIndex,
    RerankCandidate,
    RerankError,
    RerankResult,
    SqliteMemoryStore,
    fuse_rankings,
    search_words,
)


class Letters:
    def __init__(self, model: str = "letters") -> None:
        self.model = model
        self.calls: list[list[str]] = []
        self.failing = False

    async def embed(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        if self.failing:
            raise RuntimeError("down")
        return [[float(t.lower().count(chr(c))) for c in range(97, 123)] for t in texts]


class Fixed:
    def __init__(self, embed) -> None:
        self.model = "m"
        self._embed = embed

    async def embed(self, texts: list[str]) -> list[list[float]]:
        return self._embed(texts)


def test_fuses_by_reciprocal_rank():
    assert fuse_rankings([["a", "b"], ["b", "c"]]) == ["b", "a", "c"]
    assert fuse_rankings([["a"], ["b"]]) == ["a", "b"]


def test_reads_letters_and_digits_lower_cased_once_each():
    assert search_words("Rent_due: RENT 12 Éte") == ["rent", "due", "12", "éte"]
    assert search_words(" ?! ") == []


async def test_keeps_pages_in_the_file_and_shares_it_with_the_memory_store(tmp_path):
    path = str(tmp_path / "search.db")
    index = PageIndex(path)
    await index.put("d1", "Notes", ["alpha beta", "gamma"])
    memories = SqliteMemoryStore(path)
    await memories.put("s", [{"key": "k", "type": "fact", "content": "alpha memory"}])
    index.close()
    memories.close()
    again = PageIndex(path)
    assert await again.search("gamma") == [PageHit("d1", "Notes", 2, "gamma")]
    again.close()
    store = SqliteMemoryStore(path)
    assert [e["key"] for e in await store.search("s", "alpha")] == ["k"]
    store.close()


async def test_logs_a_failed_embedding_and_keeps_the_pages_stale(caplog):
    embedder = Letters()
    embedder.failing = True
    index = PageIndex(":memory:", embedder=embedder)
    with caplog.at_level(logging.WARNING, logger="agentruntime.search"):
        await index.put("d", "T", ["one", "two"])
    assert index.stale() == 2
    assert "embedding the pages of d failed" in caplog.text
    assert [h.page for h in await index.search("two")] == [2]
    with pytest.raises(RuntimeError, match="down"):
        await index.reembed()
    embedder.failing = False
    assert await index.reembed(1) == 2
    assert embedder.calls[-2:] == [["one"], ["two"]]
    index.close()


async def test_embeds_at_most_a_batch_at_a_time_and_skips_vectors_of_another_length():
    embedder = Letters()
    index = PageIndex(":memory:", embedder=embedder)
    await index.put("d", "T", [f"page {i}" for i in range(EMBED_BATCH + 1)])
    assert [len(c) for c in embedder.calls] == [EMBED_BATCH, 1]
    other = PageIndex(
        ":memory:", embedder=Fixed(lambda t: [[1, 2] if x == "page" else [1, 2, 3] for x in t])
    )
    await other.put("d", "T", ["page"])
    assert await other.search("zzz") == []
    assert await other.search("x", 0) == []
    index.close()
    other.close()


async def test_treats_a_wrong_number_of_vectors_as_a_failed_embedding():
    index = PageIndex(":memory:", embedder=Fixed(lambda t: []))
    await index.put("d", "T", ["x"])
    assert index.stale() == 1
    with pytest.raises(EmbeddingError, match="returned 0 vectors for 1 texts"):
        await index.reembed()
    bad = PageIndex(":memory:", embedder=Fixed(lambda t: [["x"] for _ in t]))
    await bad.put("d", "T", ["x"])
    with pytest.raises(EmbeddingError, match="not a list of numbers"):
        await bad.reembed()
    index.close()
    bad.close()


async def test_keeps_created_at_when_a_key_is_written_again():
    store = SqliteMemoryStore(":memory:", embedder=Letters())
    await store.put("s", [{"key": "k", "type": "fact", "content": "first"}])
    first = await store.get("s", "k")
    await asyncio.sleep(0.005)
    await store.put("s", [{"key": "k", "type": "fact", "content": "second"}])
    second = await store.get("s", "k")
    assert second["created_at"] == first["created_at"]
    assert second["updated_at"] > first["updated_at"]
    assert await store.search("s", "x", limit=0) == []
    await store.put("s", [])
    store.close()
    words = SqliteMemoryStore(":memory:")
    await words.put("s", [{"key": "k", "type": "fact", "content": "first"}])
    await words.put("s", [{"key": "k", "type": "fact", "content": "second"}])
    assert await words.search("s", "first") == []
    assert [e["content"] for e in await words.search("s", "second")] == ["second"]
    words.close()


def fake_client(status: int, body, raw: bool = False):
    calls: list[httpx.Request] = []

    def handle(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        content = body.encode() if raw else json.dumps(body).encode()
        return httpx.Response(status, content=content)

    return calls, httpx.AsyncClient(transport=httpx.MockTransport(handle))


async def test_posts_model_and_input_with_dimensions_and_a_key_only_when_set():
    calls, client = fake_client(
        200, {"data": [{"index": 1, "embedding": [3, 4]}, {"index": 0, "embedding": [1, 2]}]}
    )
    embedder = HttpEmbedder(url="http://ollama:11434/v1/", model="nomic", client=client)
    assert await embedder.embed(["a", "b"]) == [[1.0, 2.0], [3.0, 4.0]]
    assert str(calls[0].url) == "http://ollama:11434/v1/embeddings"
    assert json.loads(calls[0].content) == {"model": "nomic", "input": ["a", "b"]}
    assert "authorization" not in calls[0].headers

    calls, client = fake_client(200, {"data": [{"embedding": [1]}]})
    keyed = HttpEmbedder(url="https://x/v1", model="m", api_key="k", dimensions=8, client=client)
    await keyed.embed(["a"])
    assert json.loads(calls[0].content) == {"model": "m", "input": ["a"], "dimensions": 8}
    assert calls[0].headers["authorization"] == "Bearer k"
    assert await keyed.embed([]) == []
    assert len(calls) == 1


async def test_azure_openai_takes_its_key_as_api_key_for_embeddings_and_reranking():
    calls, client = fake_client(200, {"data": [{"embedding": [1]}]})
    azure = "https://acme.openai.azure.com/openai/v1"
    await HttpEmbedder(url=azure, model="m", api_key="k", client=client).embed(["a"])
    assert calls[0].headers["api-key"] == "k"
    assert "authorization" not in calls[0].headers
    calls, client = fake_client(200, {"results": []})
    await HttpReranker(url=azure, model="m", api_key="k", client=client).rerank(
        "q", [RerankCandidate("1", 1, "a")], 1
    )
    assert calls[0].headers["api-key"] == "k"
    assert "authorization" not in calls[0].headers


async def test_http_embedder_fails_clearly():
    def make(status, body, raw=False):
        return HttpEmbedder(url="https://x", model="m", client=fake_client(status, body, raw)[1])

    with pytest.raises(EmbeddingError, match="answered 500: boom"):
        await make(500, "boom", True).embed(["a"])
    with pytest.raises(EmbeddingError, match="^the embedding service answered 401$"):
        await make(401, "", True).embed(["a"])
    with pytest.raises(EmbeddingError, match="unreadable reply"):
        await make(200, "not json", True).embed(["a"])
    with pytest.raises(EmbeddingError, match="returned 0 vectors for 1 texts"):
        await make(200, {"data": []}).embed(["a"])
    with pytest.raises(EmbeddingError, match="not a list of numbers"):
        await make(200, {"data": [{"embedding": ["x"]}]}).embed(["a"])

    def refuse(request):
        raise httpx.ConnectError("refused")

    down = HttpEmbedder(
        url="https://x", model="m", client=httpx.AsyncClient(transport=httpx.MockTransport(refuse))
    )
    with pytest.raises(EmbeddingError, match="could not reach the embedding service"):
        await down.embed(["a"])

    def slow(request):
        raise httpx.ReadTimeout("slow")

    late = HttpEmbedder(
        url="https://x",
        model="m",
        timeout_seconds=60,
        client=httpx.AsyncClient(transport=httpx.MockTransport(slow)),
    )
    with pytest.raises(EmbeddingError, match="took longer than 60 seconds"):
        await late.embed(["a"])


def _has_sqlite_vec() -> bool:
    try:
        import sqlite_vec

        db = sqlite3.connect(":memory:")
        db.enable_load_extension(True)
        db.load_extension(sqlite_vec.loadable_path())
        return True
    except Exception:
        return False


needs_sqlite_vec = pytest.mark.skipif(not _has_sqlite_vec(), reason="sqlite-vec not installed")


class Seeded:
    """Vectors from a text's first word, so texts that share it tie; ``zero`` is all zeros."""

    def __init__(self, model: str = "seeded", dim: int = 8) -> None:
        self.model = model
        self.dim = dim

    async def embed(self, texts: list[str]) -> list[list[float]]:
        out = []
        for text in texts:
            word = text.split(" ")[0]
            if word == "zero":
                out.append([0.0] * self.dim)
                continue
            seed = 7
            for c in word:
                seed = (seed * 31 + ord(c)) % 2**32
            vector = []
            for _ in range(self.dim):
                seed = (seed * 1103515245 + 12345) % 2**32
                vector.append(seed / 2**31 - 1)
            out.append(vector)
        return out


def _pages(doc: int) -> list[str]:
    return [
        f"same {doc}" if i % 7 == 0 else "zero" if i == 3 else f"p{doc}x{i} text" for i in range(30)
    ]


async def _expect_same(a: PageIndex, b: PageIndex) -> None:
    for query in ["q1 zz", "q2 zz", "same zz", "p3x5 zz", "zero zz"]:
        for limit in [1, 5, 12, 60]:
            assert await a.search(query, limit) == await b.search(query, limit)


@needs_sqlite_vec
async def test_the_index_ranks_pages_as_brute_force_does_and_catches_up(tmp_path):
    path = str(tmp_path / "vec.db")
    embedder = Seeded()
    plain = PageIndex(path, embedder=embedder)
    for d in range(1, 7):
        await plain.put(f"d{d}", "T", _pages(d))
    indexed = PageIndex(path, embedder=embedder, vector_index="sqlite-vec")
    assert indexed.vector_index == "sqlite-vec"
    assert plain.vector_index == "none"
    sql: list[str] = []
    indexed.db.set_trace_callback(sql.append)
    assert len(await indexed.search("q1 zz", 3)) == 3
    indexed.db.set_trace_callback(None)
    assert any("embedding MATCH" in s for s in sql)
    assert all("json_each" in s for s in sql if "SELECT id, vector" in s)
    await _expect_same(indexed, plain)
    await plain.put("d2", "T", ["fresh text", "zero"])
    plain.remove("d3")
    await indexed.put("d7", "T", _pages(7))
    await _expect_same(indexed, plain)
    other = PageIndex(path, embedder=Seeded("other", 4), vector_index="sqlite-vec")
    await other.put("d8", "T", ["p8 text", "q1 text"])
    assert [h.page for h in await other.search("q1 zz", 2)] == [2, 1]
    await _expect_same(indexed, plain)
    assert await other.reembed() > 0
    other_plain = PageIndex(path, embedder=Seeded("other", 4))
    await _expect_same(other, other_plain)
    for store in (plain, indexed, other, other_plain):
        store.close()


@needs_sqlite_vec
async def test_the_index_ranks_memories_as_brute_force_does(tmp_path):
    path = str(tmp_path / "mem.db")
    embedder = Seeded()
    plain = SqliteMemoryStore(path, embedder=embedder)
    indexed = SqliteMemoryStore(path, embedder=embedder, vector_index="sqlite-vec")
    for scope in ["a", "b"]:
        await indexed.put(
            scope,
            [
                {
                    "key": f"k{i}",
                    "type": ["fact", "pref", "task"][i % 3],
                    "content": f"same {i}" if i % 9 == 0 else f"m{i}{scope} note",
                }
                for i in range(40)
            ],
        )
    await plain.put("a", [{"key": "k1", "type": "task", "content": "same again"}])
    await plain.delete("b", "k2")
    for scope in ["a", "b"]:
        for types in [None, ["fact"], ["pref", "task"]]:
            for limit in [1, 6, 30]:
                for query in ["q1 zz", "same zz", "m4a zz"]:
                    got = await indexed.search(scope, query, types=types, limit=limit)
                    assert got == await plain.search(scope, query, types=types, limit=limit)
    plain.close()
    indexed.close()


def test_refuses_an_unknown_vector_index():
    with pytest.raises(ValueError, match="unknown vector index: 'faiss'"):
        PageIndex(":memory:", vector_index="faiss")  # type: ignore[arg-type]


async def test_falls_back_to_brute_force_when_the_extension_cant_load(caplog, monkeypatch):
    monkeypatch.setitem(sys.modules, "sqlite_vec", None)
    with caplog.at_level(logging.WARNING, logger="agentruntime.search"):
        index = PageIndex(":memory:", embedder=Seeded(), vector_index="sqlite-vec")
    assert index.vector_index == "none"
    assert [r.getMessage() for r in caplog.records] == [
        "search: the sqlite-vec index is unavailable; ranking by brute force:"
        " import of sqlite_vec halted; None in sys.modules"
    ]
    await index.put("d", "T", ["p1 a", "p2 b"])
    assert [h.page for h in await index.search("p1 zz", 1)] == [1]
    index.close()


async def test_http_reranker_posts_the_common_shape_and_reads_results_or_data():
    calls, client = fake_client(
        200,
        {"results": [{"index": 1, "relevance_score": 0.9}, {"index": 0, "relevance_score": 0.1}]},
    )
    reranker = HttpReranker(url="https://api.cohere.com/v2/", model="rerank-v4", client=client)
    found = await reranker.rerank(
        "q", [RerankCandidate("1", 1, "a"), RerankCandidate("1", 2, "b")], 2
    )
    assert found == [RerankResult(1, 0.9), RerankResult(0, 0.1)]
    assert str(calls[0].url) == "https://api.cohere.com/v2/rerank"
    assert json.loads(calls[0].content) == {
        "model": "rerank-v4",
        "query": "q",
        "documents": ["a", "b"],
        "top_n": 2,
    }
    assert "authorization" not in calls[0].headers

    calls, client = fake_client(200, {"data": [{"index": 0, "score": 2}, "junk"]})
    keyed = HttpReranker(url="http://tei", model="m", api_key="k", client=client)
    assert await keyed.rerank("q", [RerankCandidate("1", 1, "a")], 1) == [
        RerankResult(0, 2),
        RerankResult(None, None),  # type: ignore[arg-type]
    ]
    assert calls[0].headers["authorization"] == "Bearer k"
    assert await keyed.rerank("q", [], 1) == []
    assert len(calls) == 1


async def test_http_reranker_fails_clearly():
    def make(status, body, raw=False):
        return HttpReranker(url="https://x", model="m", client=fake_client(status, body, raw)[1])

    one = [RerankCandidate("1", 1, "a")]
    with pytest.raises(RerankError, match="^the rerank service answered 500: boom$"):
        await make(500, "boom", True).rerank("q", one, 1)
    with pytest.raises(RerankError, match="^the rerank service answered 401$"):
        await make(401, "", True).rerank("q", one, 1)
    with pytest.raises(RerankError, match="unreadable reply"):
        await make(200, "not json", True).rerank("q", one, 1)
    with pytest.raises(RerankError, match="unreadable reply"):
        await make(200, {"results": "no"}).rerank("q", one, 1)

    def refuse(request):
        raise httpx.ConnectError("refused")

    down = HttpReranker(
        url="https://x", model="m", client=httpx.AsyncClient(transport=httpx.MockTransport(refuse))
    )
    with pytest.raises(RerankError, match="could not reach the rerank service"):
        await down.rerank("q", one, 1)

    def slow(request):
        raise httpx.ReadTimeout("slow")

    late = HttpReranker(
        url="https://x",
        model="m",
        timeout_seconds=2.5,
        client=httpx.AsyncClient(transport=httpx.MockTransport(slow)),
    )
    with pytest.raises(RerankError, match="took longer than 2.5 seconds"):
        await late.rerank("q", one, 1)


class Scripted:
    def __init__(self, results) -> None:
        self.results = results

    async def rerank(self, query, candidates, top_n):
        return self.results


async def test_a_reranker_reply_that_cant_be_used_keeps_the_fused_order(caplog):
    index = PageIndex(":memory:")
    await index.put("d", "T", ["rent rent", "rent and more words"])
    fused = await index.search("rent", 2)
    for results, error in [
        ("nope", "no list of results"),
        ([RerankResult(True, 1.0)], "not one of the candidates"),
        ([RerankResult(1.5, 1.0)], "not one of the candidates"),  # type: ignore[arg-type]
        ([RerankResult(0, float("nan"))], "score that is not a number"),
        ([RerankResult(0, "1")], "score that is not a number"),  # type: ignore[arg-type]
    ]:
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="agentruntime.search"):
            assert await index.search("rent", 2, reranker=Scripted(results)) == fused
        assert error in caplog.records[0].getMessage()
    both = [RerankResult(1.0, 3), RerankResult(1, 2), RerankResult(0, 2.5)]  # type: ignore[arg-type]
    assert await index.search("rent", 2, reranker=Scripted(both)) == fused[::-1]
    index.close()
