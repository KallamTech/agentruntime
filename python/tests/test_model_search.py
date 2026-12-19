"""Searching through a model (SPEC §28.4): what the conformance cases can't show."""

import asyncio
import json

import pytest

httpx = pytest.importorskip("httpx")

from agentruntime.model_search import ModelSearch, linked_pages, model_search_service  # noqa: E402
from agentruntime.web import SearchAnswer, SearchError, SearchResult, format_results  # noqa: E402

DONE = {
    "type": "response.completed",
    "response": {
        "output": [
            {
                "type": "message",
                "content": [{"type": "output_text", "text": "Canberra.", "annotations": []}],
            }
        ]
    },
}


def frame(event: dict) -> bytes:
    return f"data: {json.dumps(event)}\n\n".encode()


def client(handler) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


def streaming(*chunks: bytes, hang: bool = False):
    async def body():
        for chunk in chunks:
            yield chunk
        if hang:
            await asyncio.sleep(3600)

    def handle(request):
        return httpx.Response(200, stream=_Stream(body()))

    return handle


class _Stream(httpx.AsyncByteStream):
    def __init__(self, chunks):
        self.chunks = chunks

    async def __aiter__(self):
        async for chunk in self.chunks:
            yield chunk


def test_refuses_bad_setups():
    with pytest.raises(SearchError, match="unknown model search bing"):
        ModelSearch("bing", "m", api_key="k")
    with pytest.raises(SearchError, match="must start with http"):
        ModelSearch("azure", "m", api_key="k")
    with pytest.raises(SearchError, match="needs a key"):
        ModelSearch("openai", "m")
    with pytest.raises(SearchError, match="give the model"):
        ModelSearch("openai", "  ", api_key="k")


def test_the_gateway_searches_the_way_each_model_can():
    assert model_search_service("https://ai-gateway.vercel.sh/v1/") == (
        "gateway",
        "https://ai-gateway.vercel.sh/v1",
    )

    def via(model):
        return ModelSearch("gateway", model, api_key="k").request("q")

    url, headers, body = via("openai/gpt-5-mini")
    assert url == "https://ai-gateway.vercel.sh/v1/responses"
    assert headers["authorization"] == "Bearer k" and body["tools"] == [{"type": "web_search"}]
    url, headers, body = via("anthropic/claude-sonnet-4.5")
    assert url == "https://ai-gateway.vercel.sh/v1/messages"
    assert headers["x-api-key"] == "k" and body["tool_choice"] == {"type": "any"}
    url, headers, body = via("google/gemini-2.5-flash")
    assert url == "https://ai-gateway.vercel.sh/v1/chat/completions"
    assert body["tools"] == [{"type": "vercel:perplexity_search"}]
    assert body["tool_choice"] == "required"
    assert "Markdown link" in body["messages"][0]["content"]


async def test_reads_the_gateways_searched_answer_its_pages_from_its_links():
    used = []
    chunks = [
        frame({"choices": [{"delta": {"content": "Canberra is the capital "}}]}),
        frame(
            {
                "choices": [
                    {
                        "delta": {
                            "provider_metadata": {
                                "gateway": {"gatewayToolCalls": {"perplexity_search": 1}}
                            }
                        }
                    }
                ]
            }
        ),
        frame(
            {
                "choices": [
                    {
                        "delta": {
                            "content": "([Canberra](https://en.wikipedia.org/wiki/Canberra))."
                        },
                        "finish_reason": "stop",
                    }
                ]
            }
        ),
        frame({"choices": [], "usage": {"prompt_tokens": 120, "completion_tokens": 30}}),
        b"data: [DONE]\n\n",
    ]
    search = ModelSearch(
        "gateway",
        "google/gemini-2.5-flash",
        api_key="k",
        on_usage=used.append,
        client=client(streaming(*chunks)),
    )
    found = await search.search("q")
    assert found.results == [
        SearchResult(title="Canberra", url="https://en.wikipedia.org/wiki/Canberra", snippet="")
    ]
    assert "Canberra is the capital" in found.summary
    assert (used[0].input_tokens, used[0].output_tokens, used[0].searches) == (120, 30, 1)
    assert linked_pages(
        "[a](https://x.example/1) and [b](https://x.example/1), [c](http://y.example) [no](ftp://z)"
    ) == [
        SearchResult(title="a", url="https://x.example/1", snippet=""),
        SearchResult(title="c", url="http://y.example", snippet=""),
    ]


async def test_takes_the_pages_anthropics_search_found_when_the_answer_cites_none():
    chunks = [
        frame({"type": "message_start", "message": {"usage": {"input_tokens": 10}}}),
        frame(
            {
                "type": "content_block_start",
                "index": 0,
                "content_block": {"type": "server_tool_use"},
            }
        ),
        frame(
            {
                "type": "content_block_start",
                "index": 1,
                "content_block": {
                    "type": "web_search_tool_result",
                    "content": [
                        {
                            "type": "web_search_result",
                            "url": "https://en.wikipedia.org/wiki/Canberra",
                            "title": "Canberra",
                        }
                    ],
                },
            }
        ),
        frame(
            {
                "type": "content_block_start",
                "index": 2,
                "content_block": {"type": "text", "text": ""},
            }
        ),
        frame(
            {
                "type": "content_block_delta",
                "index": 2,
                "delta": {"type": "text_delta", "text": "Canberra."},
            }
        ),
        frame({"type": "message_stop"}),
    ]
    search = ModelSearch(
        "gateway", "anthropic/claude-sonnet-4.5", api_key="k", client=client(streaming(*chunks))
    )
    found = await search.search("q")
    assert found == SearchAnswer(
        "Canberra.",
        [SearchResult(title="Canberra", url="https://en.wikipedia.org/wiki/Canberra", snippet="")],
    )


def test_azure_sends_its_key_as_api_key():
    search = ModelSearch("azure", "gpt", url="https://r.openai.azure.com/openai/v1//", api_key="k")
    url, headers, body = search.request("q")
    assert url == "https://r.openai.azure.com/openai/v1/responses"
    assert headers["api-key"] == "k" and "authorization" not in headers
    assert "reasoning" not in body


async def test_frames_split_across_chunks_and_crlf():
    event = frame(DONE).replace(b"\n", b"\r\n")
    search = ModelSearch(
        "openai", "gpt", api_key="k", client=client(streaming(event[:7], event[7:30], event[30:]))
    )
    assert await search.search("q") == SearchAnswer("Canberra.", [])


async def test_a_stalled_stream_fails_with_the_wait():
    seen = []
    search = ModelSearch(
        "openai",
        "gpt",
        api_key="k",
        timeout_seconds=0.05,
        on_progress=seen.append,
        client=client(
            streaming(frame({"type": "response.output_text.delta", "delta": "x"}), hang=True)
        ),
    )
    with pytest.raises(SearchError, match="sent nothing for 0.05 seconds"):
        await search.search("q")
    assert seen == [{"type": "writing", "chars": 1}]


async def test_a_reply_that_never_starts_fails_with_the_wait():
    async def handle(request):
        await asyncio.sleep(3600)

    search = ModelSearch("openai", "gpt", api_key="k", timeout_seconds=1, client=client(handle))
    search.timeout_seconds = 0.05
    with pytest.raises(SearchError, match="sent nothing"):
        await search.search("q")


async def test_unreachable_and_broken_streams():
    def refuse(request):
        raise httpx.ConnectError("refused")

    search = ModelSearch("openai", "gpt", api_key="k", client=client(refuse))
    with pytest.raises(SearchError, match="could not reach the model service"):
        await search.search("q")

    async def broken():
        yield frame({"type": "response.output_text.delta", "delta": "x"})
        raise httpx.ReadError("reset")

    search = ModelSearch(
        "openai",
        "gpt",
        api_key="k",
        client=client(lambda r: httpx.Response(200, stream=_Stream(broken()))),
    )
    with pytest.raises(SearchError, match="ended early"):
        await search.search("q")


async def test_a_failing_progress_hook_is_ignored_and_usage_is_reported():
    def boom(event):
        raise RuntimeError("hook")

    used = []
    search = ModelSearch(
        "openai",
        "gpt",
        api_key="k",
        on_progress=boom,
        on_usage=used.append,
        client=client(
            streaming(frame({"type": "response.web_search_call.in_progress"}), frame(DONE))
        ),
    )
    assert (await search.search("q")).summary == "Canberra."
    assert [(u.input_tokens, u.output_tokens, u.searches) for u in used] == [(0, 0, 0)]


@pytest.mark.parametrize(
    ("status", "body", "said"),
    [
        (403, b"{}", "the model service rejected the key"),
        (400, b"not json", "the model service answered 400"),
        (400, b'{"error": {"message": "  "}}', "the model service answered 400"),
        (502, b'{"error": "bad gateway"}', "the model service answered 502: bad gateway"),
    ],
)
async def test_status_bodies(status, body, said):
    search = ModelSearch(
        "openai",
        "gpt",
        api_key="k",
        client=client(lambda r: httpx.Response(status, content=body)),
    )
    with pytest.raises(SearchError) as caught:
        await search.search("q")
    assert str(caught.value) == said


async def test_a_redirect_is_not_followed():
    def handle(request):
        return httpx.Response(307, headers={"location": "https://elsewhere.example/"})

    search = ModelSearch("openai", "gpt", api_key="k", client=client(handle))
    with pytest.raises(SearchError, match="answered 307"):
        await search.search("q")


def test_format_results_with_a_summary():
    page = SearchResult("Title", "https://a.example/", "Snippet")
    assert format_results(SearchAnswer("  Canberra   is it.  ", [page])) == (
        "Summary: Canberra is it.\n\n[1] Title\nhttps://a.example/\nSnippet"
    )
    assert format_results(SearchAnswer("Only an answer", [])) == "Summary: Only an answer"
    assert format_results(SearchAnswer(" ", [])) == "The search found nothing."
    assert format_results(SearchAnswer("x" * 7000, [])) == "Summary: " + "x" * 6000


def test_model_search_service_tells_what_a_service_speaks_from_its_address():
    from agentruntime.model_search import model_search_service

    assert model_search_service("https://api.openai.com/v1/") == (
        "openai",
        "https://api.openai.com/v1",
    )
    assert model_search_service(" https://api.anthropic.com/v1 ") == (
        "anthropic",
        "https://api.anthropic.com",
    )
    assert model_search_service("https://generativelanguage.googleapis.com/v1beta/openai/") == (
        "gemini",
        "https://generativelanguage.googleapis.com",
    )
    assert model_search_service("https://acme.openai.azure.com/openai/v1") == (
        "azure",
        "https://acme.openai.azure.com/openai/v1",
    )
    assert model_search_service("not a url") == ("openai", "not a url")
