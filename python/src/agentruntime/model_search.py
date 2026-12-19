"""Web search through a model with built-in web search (SPEC §28.4). Needs ``kallam-agentruntime[mcp]``.

The model searches, answers and cites the pages it used: its answer is the summary and its
citations are the results, so ``web_search`` reads the same whichever service is behind it.
"""

from __future__ import annotations

import asyncio
import json
import re
from dataclasses import dataclass
from typing import Any, Callable
from urllib.parse import quote, urlsplit

from agentruntime.runtime import report_progress
from agentruntime.web import (
    MAX_RESULTS,
    MAX_SNIPPET,
    SearchAnswer,
    SearchError,
    SearchResult,
    _plain,
)

MODEL_SEARCH_KINDS = ("openai", "azure", "anthropic", "gemini", "gateway")
MODEL_SEARCH_INSTRUCTIONS = (
    "Search the web to answer this. Answer briefly from what you find and cite the pages you used."
)
_DEFAULT_URLS = {
    "openai": "https://api.openai.com/v1",
    "anthropic": "https://api.anthropic.com",
    "gemini": "https://generativelanguage.googleapis.com",
    "gateway": "https://ai-gateway.vercel.sh/v1",
}
_MESSAGE_CHARS = 300
_LINK_SOURCES = "End with the pages you used, each as a Markdown link: [title](https://…)."
_LINK = re.compile(r"\[([^\]\n]{1,300})\]\((https?://[^\s)]{1,2000})\)")


def linked_pages(text: str) -> list[SearchResult]:
    """The pages an answer links to as Markdown, ``[title](https://…)``, each once, in order."""
    pages: list[SearchResult] = []
    for m in _LINK.finditer(text):
        url = m.group(2)
        if any(p.url == url for p in pages) or len(pages) >= MAX_RESULTS:
            continue
        pages.append(SearchResult(title=m.group(1).strip() or url, url=url, snippet=""))
    return pages


def model_search_service(address: str) -> tuple[str, str]:
    """What a model service speaks, from its address alone: ``(kind, url)``.

    Anthropic's and Google's own APIs by their hosts (their address without a version path),
    Azure OpenAI by its, and anything else (OpenAI, a LiteLLM proxy, a gateway) as ``openai``.
    """
    url = address.strip().rstrip("/")
    try:
        parts = urlsplit(url)
        host = (parts.hostname or "").lower()
    except ValueError:
        return "openai", url
    if not parts.scheme or not host:
        return "openai", url
    origin = f"{parts.scheme}://{parts.netloc}"
    if host == "api.anthropic.com":
        return "anthropic", origin
    if host == "ai-gateway.vercel.sh":
        return "gateway", f"{origin}/v1"
    if host == "generativelanguage.googleapis.com":
        return "gemini", origin
    if host.endswith(".openai.azure.com") or host.endswith(".cognitiveservices.azure.com"):
        return "azure", url
    return "openai", url


@dataclass(frozen=True)
class SearchUsage:
    input_tokens: int
    output_tokens: int
    searches: int


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _int(value: Any) -> int:
    return value if _is_int(value) else 0


def _dict(value: Any) -> dict:
    return value if isinstance(value, dict) else {}


def _list(value: Any) -> list:
    return value if isinstance(value, list) else []


def _str(value: Any) -> str:
    return value if isinstance(value, str) else ""


def _message(value: Any) -> str:
    return _plain(_str(value))[:_MESSAGE_CHARS]


def _seconds(value: float) -> str:
    return str(int(value)) if float(value).is_integer() else str(value)


class _Pages:
    """The cited pages, one per URL in the order first cited, at most ``MAX_RESULTS``."""

    def __init__(self) -> None:
        self.results: list[SearchResult] = []

    def cite(self, url: Any, title: Any, snippet: str) -> int | None:
        if not isinstance(url, str) or not url:
            return None
        for n, r in enumerate(self.results, 1):
            if r.url == url:
                return n
        if len(self.results) >= MAX_RESULTS:
            return None
        name = title if isinstance(title, str) and title else url
        self.results.append(SearchResult(title=name, url=url, snippet=snippet[:MAX_SNIPPET]))
        return len(self.results)


class _Reply:
    ended = False

    def __init__(self, progress: Callable[[dict], None]):
        self.progress = progress
        self.text = ""

    def wrote(self, delta: Any) -> None:
        if isinstance(delta, str) and delta:
            self.text += delta
            self.progress({"type": "writing", "chars": len(self.text)})

    def cited(self, item: dict) -> None:
        self.progress(
            {"type": "citation", "url": _str(item.get("url")), "title": _str(item.get("title"))}
        )


def _failed(message: Any) -> SearchError:
    return SearchError(f"the model failed: {_message(message) or 'no reason given'}")


class _ResponsesReply(_Reply):
    def __init__(self, progress):
        super().__init__(progress)
        self.response: dict = {}

    def feed(self, event: dict) -> None:
        kind = event.get("type")
        if kind == "response.web_search_call.in_progress":
            self.progress({"type": "searching"})
        elif kind == "response.output_text.delta":
            self.wrote(event.get("delta"))
        elif kind == "response.output_text.annotation.added":
            annotation = _dict(event.get("annotation"))
            if annotation.get("type") == "url_citation":
                self.cited(annotation)
        elif kind in ("response.completed", "response.incomplete"):
            self.response = _dict(event.get("response"))
            self.ended = True
        elif kind == "response.failed":
            raise _failed(_dict(_dict(event.get("response")).get("error")).get("message"))
        elif kind == "error":
            raise _failed(event.get("message") or _dict(event.get("error")).get("message"))

    def answer(self) -> SearchAnswer:
        pages = _Pages()
        parts = []
        for item in _list(self.response.get("output")):
            if _dict(item).get("type") != "message":
                continue
            for part in _list(item.get("content")):
                part = _dict(part)
                if part.get("type") == "output_text" and isinstance(part.get("text"), str):
                    parts.append(_cited_part(part["text"], _list(part.get("annotations")), pages))
        return SearchAnswer("\n\n".join(parts), pages.results)

    def usage(self) -> SearchUsage:
        used = _dict(self.response.get("usage"))
        searches = sum(
            _dict(i).get("type") == "web_search_call" for i in _list(self.response.get("output"))
        )
        return SearchUsage(
            _int(used.get("input_tokens")), _int(used.get("output_tokens")), searches
        )


def _cited_part(text: str, annotations: list, pages: _Pages) -> str:
    """The part with each citation's span as its page's number; snippets are the text cited."""
    spans = []
    for a in annotations:
        a = _dict(a)
        start, end = a.get("start_index"), a.get("end_index")
        if a.get("type") != "url_citation" or not _is_int(start) or not _is_int(end):
            continue
        if 0 <= start <= end <= len(text):
            spans.append(a)
    spans.sort(key=lambda a: a["start_index"])
    out, at = [], 0
    for a in spans:
        start = a["start_index"]
        if start < at:
            continue
        snippet = text[max(at, text.rfind("\n", 0, start) + 1) : start].strip()
        n = pages.cite(a.get("url"), a.get("title"), snippet)
        out += [text[at:start], f"[{n}]" if n else ""]
        at = a["end_index"]
    return "".join(out) + text[at:]


class _AnthropicReply(_Reply):
    def __init__(self, progress):
        super().__init__(progress)
        self.blocks: dict[Any, dict] = {}
        self.used: dict = {}
        # The pages its searches found, for an answer that cites none (a gateway may not pass
        # citations on).
        self.found: list[dict] = []

    def feed(self, event: dict) -> None:
        kind = event.get("type")
        if kind == "content_block_start":
            block = _dict(event.get("content_block"))
            self.blocks[event.get("index")] = {
                "type": block.get("type"),
                "text": _str(block.get("text")),
                "citations": list(_list(block.get("citations"))),
            }
            if block.get("type") == "server_tool_use":
                self.progress({"type": "searching"})
            if block.get("type") == "web_search_tool_result":
                self.found.extend(_dict(r) for r in _list(block.get("content")))
        elif kind == "content_block_delta":
            block = self.blocks.get(event.get("index"))
            delta = _dict(event.get("delta"))
            if block is None:
                return
            if delta.get("type") == "text_delta" and isinstance(delta.get("text"), str):
                block["text"] += delta["text"]
                self.wrote(delta["text"])
            elif delta.get("type") == "citations_delta":
                citation = _dict(delta.get("citation"))
                block["citations"].append(citation)
                self.cited(citation)
        elif kind == "message_start":
            self.used.update(_dict(_dict(event.get("message")).get("usage")))
        elif kind == "message_delta":
            self.used.update(_dict(event.get("usage")))
        elif kind == "message_stop":
            self.ended = True
        elif kind == "error":
            raise _failed(_dict(event.get("error")).get("message"))

    def answer(self) -> SearchAnswer:
        pages = _Pages()
        summary = ""
        for block in self.blocks.values():
            if block["type"] != "text":
                continue
            marks: list[int] = []
            for c in block["citations"]:
                c = _dict(c)
                if c.get("type") == "web_search_result_location":
                    n = pages.cite(c.get("url"), c.get("title"), _str(c.get("cited_text")))
                    if n and n not in marks:
                        marks.append(n)
            summary += block["text"] + "".join(f" [{n}]" for n in marks)
        if not pages.results:
            for r in self.found:
                if r.get("type") == "web_search_result":
                    pages.cite(r.get("url"), r.get("title"), "")
        return SearchAnswer(summary, pages.results)

    def usage(self) -> SearchUsage:
        searches = _dict(self.used.get("server_tool_use")).get("web_search_requests")
        return SearchUsage(
            _int(self.used.get("input_tokens")),
            _int(self.used.get("output_tokens")),
            _int(searches),
        )


class _GeminiReply(_Reply):
    ended = True

    def __init__(self, progress):
        super().__init__(progress)
        self.grounding: dict = {}
        self.used: dict = {}

    def feed(self, event: dict) -> None:
        if "error" in event:
            raise _failed(_dict(event.get("error")).get("message"))
        candidate = _dict((_list(event.get("candidates")) or [None])[0])
        for part in _list(_dict(candidate.get("content")).get("parts")):
            if _dict(part).get("thought") is not True:
                self.wrote(_dict(part).get("text"))
        if isinstance(candidate.get("groundingMetadata"), dict):
            self.grounding = candidate["groundingMetadata"]
        if isinstance(event.get("usageMetadata"), dict):
            self.used = event["usageMetadata"]

    def answer(self) -> SearchAnswer:
        pages = _Pages()
        supports = [_dict(s) for s in _list(self.grounding.get("groundingSupports"))]
        for i, chunk in enumerate(_list(self.grounding.get("groundingChunks"))):
            web = _dict(_dict(chunk).get("web"))
            snippet = next(
                (
                    _str(_dict(s.get("segment")).get("text"))
                    for s in supports
                    if any(_is_int(x) and x == i for x in _list(s.get("groundingChunkIndices")))
                ),
                "",
            )
            pages.cite(web.get("uri"), web.get("title"), snippet)
        return SearchAnswer(self.text, pages.results)

    def usage(self) -> SearchUsage:
        out = _int(self.used.get("candidatesTokenCount")) + _int(
            self.used.get("thoughtsTokenCount")
        )
        searches = len(_list(self.grounding.get("webSearchQueries")))
        return SearchUsage(_int(self.used.get("promptTokenCount")), out, searches)


class _ChatReply(_Reply):
    """Vercel's AI Gateway over Chat Completions with its own search tool
    (``vercel:perplexity_search``): the Gateway searches and the model answers; it names no pages."""

    def __init__(self, progress):
        super().__init__(progress)
        self.used: dict = {}
        self.searched = 0

    def feed(self, event: dict) -> None:
        if event.get("error"):
            raise _failed(_dict(event.get("error")).get("message") or event.get("error"))
        if _dict(event.get("usage")):
            self.used = _dict(event.get("usage"))
        for raw in _list(event.get("choices")):
            choice = _dict(raw)
            delta = _dict(choice.get("delta"))
            self.wrote(delta.get("content"))
            gateway = _dict(_dict(delta.get("provider_metadata")).get("gateway"))
            counted = sum(_int(v) for v in _dict(gateway.get("gatewayToolCalls")).values())
            if counted:
                self.searched = counted
                self.progress({"type": "searching"})
            if choice.get("finish_reason"):
                self.ended = True

    def answer(self) -> SearchAnswer:
        return SearchAnswer(self.text.strip(), [])

    def usage(self) -> SearchUsage:
        # The search is required of it: it ran once at least, when the Gateway didn't count it.
        return SearchUsage(
            _int(self.used.get("prompt_tokens")),
            _int(self.used.get("completion_tokens")),
            self.searched or 1,
        )


_REPLIES = {
    "openai": _ResponsesReply,
    "azure": _ResponsesReply,
    "anthropic": _AnthropicReply,
    "gemini": _GeminiReply,
    "chat": _ChatReply,
}


def _status_error(status: int, raw: bytes) -> SearchError:
    if status in (401, 403):
        return SearchError("the model service rejected the key")
    if status == 429:
        return SearchError("the model service is limiting requests")
    try:
        error = _dict(json.loads(raw)).get("error")
    except ValueError:
        error = None
    message = _message(_dict(error).get("message") if isinstance(error, dict) else error)
    return SearchError(f"the model service answered {status}" + (f": {message}" if message else ""))


class ModelSearch:
    """Searches by asking a model with built-in web search; ``timeout_seconds`` bounds each wait
    for the reply, not the whole search. ``client`` (an ``httpx.AsyncClient``) replaces the
    network in tests."""

    def __init__(
        self,
        kind: str,
        model: str,
        url: str | None = None,
        api_key: str | None = None,
        timeout_seconds: float = 60.0,
        effort: str | None = None,
        on_progress: Callable[[dict], Any] | None = None,
        on_usage: Callable[[SearchUsage], Any] | None = None,
        client: Any = None,
    ):
        if kind not in MODEL_SEARCH_KINDS:
            raise SearchError(f"unknown model search {kind}")
        address = (url or _DEFAULT_URLS.get(kind) or "").rstrip("/")
        if not re.match(r"https?://", address):
            raise SearchError("the model service's address must start with http:// or https://")
        if not api_key:
            raise SearchError("this search service needs a key")
        if not (model or "").strip():
            raise SearchError("give the model to search with")
        self.kind = kind
        self.model = model
        # The Gateway: an OpenAI model searches by the Responses API, an Anthropic one by
        # Anthropic's Messages API (both name their pages); any other by the Gateway's own tool.
        provider = model.strip().lower().split("/")[0]
        self.route = (
            kind
            if kind != "gateway"
            else "openai"
            if provider == "openai"
            else "anthropic"
            if provider == "anthropic"
            else "chat"
        )
        if kind == "gateway" and self.route == "anthropic":
            address = re.sub(r"/v1$", "", address)
        self.url = address
        self.api_key = api_key
        self.timeout_seconds = timeout_seconds
        self.effort = effort
        self.on_progress = on_progress
        self.on_usage = on_usage
        self.client = client

    def request(self, query: str) -> tuple[str, dict, dict]:
        """URL, headers and JSON body of the search for ``query``."""
        headers = {"content-type": "application/json", "accept": "text/event-stream"}
        if self.route == "chat":
            headers["authorization"] = f"Bearer {self.api_key}"
            body = {
                "model": self.model,
                "messages": [
                    # The Gateway's search names no pages: the model lists those it used, as links.
                    {"role": "system", "content": f"{MODEL_SEARCH_INSTRUCTIONS} {_LINK_SOURCES}"},
                    {"role": "user", "content": query},
                ],
                "tools": [{"type": "vercel:perplexity_search"}],
                "tool_choice": "required",
                "stream": True,
                "stream_options": {"include_usage": True},
            }
            return f"{self.url}/chat/completions", headers, body
        if self.route in ("openai", "azure"):
            body: dict = {
                "model": self.model,
                "instructions": MODEL_SEARCH_INSTRUCTIONS,
                "input": query,
                "tools": [{"type": "web_search"}],
                "stream": True,
                "store": False,
            }
            if self.effort:
                body["reasoning"] = {"effort": self.effort}
            if self.route == "openai":
                headers["authorization"] = f"Bearer {self.api_key}"
            else:
                headers["api-key"] = self.api_key
            return f"{self.url}/responses", headers, body
        if self.route == "anthropic":
            headers |= {"x-api-key": self.api_key, "anthropic-version": "2023-06-01"}
            body = {
                "model": self.model,
                "max_tokens": 4096,
                "system": MODEL_SEARCH_INSTRUCTIONS,
                "messages": [{"role": "user", "content": query}],
                "tools": [{"type": "web_search_20250305", "name": "web_search", "max_uses": 5}],
                # It searches: left to choose, a model answers what it knows without looking.
                "tool_choice": {"type": "any"},
                "stream": True,
            }
            return f"{self.url}/v1/messages", headers, body
        headers["x-goog-api-key"] = self.api_key
        body = {
            "systemInstruction": {"parts": [{"text": MODEL_SEARCH_INSTRUCTIONS}]},
            "contents": [{"role": "user", "parts": [{"text": query}]}],
            "tools": [{"google_search": {}}],
        }
        model = quote(self.model, safe="!*'()")
        return f"{self.url}/v1beta/models/{model}:streamGenerateContent?alt=sse", headers, body

    def _progress(self, event: dict) -> None:
        if self.on_progress is None:
            return
        try:
            self.on_progress(event)
        except Exception:
            pass

    async def search(self, query: str) -> SearchAnswer:
        import httpx

        url, headers, body = self.request(query)
        reply = _REPLIES[self.route](self._progress)
        stalled = SearchError(
            f"the model service sent nothing for {_seconds(self.timeout_seconds)} seconds"
        )
        client = self.client or httpx.AsyncClient(trust_env=False)
        try:
            request = client.build_request(
                "POST",
                url,
                headers=headers,
                content=json.dumps(body).encode(),
                timeout=self.timeout_seconds,
            )
            try:
                response = await asyncio.wait_for(
                    client.send(request, stream=True, follow_redirects=False),
                    self.timeout_seconds,
                )
            except (asyncio.TimeoutError, httpx.ReadTimeout):
                raise stalled from None
            except Exception:
                raise SearchError("could not reach the model service") from None
            try:
                if response.status_code != 200:
                    try:
                        raw = await asyncio.wait_for(response.aread(), self.timeout_seconds)
                    except Exception:
                        raw = b""
                    raise _status_error(response.status_code, raw)
                await self._read(response, reply, stalled)
            finally:
                await response.aclose()
        finally:
            if self.client is None:
                await client.aclose()
        if not reply.ended:
            raise SearchError("the model service's reply ended early")
        if self.on_usage is not None:
            self.on_usage(reply.usage())
        answer = reply.answer()
        # A service that cites in the text instead (a gateway): its Markdown links are its pages.
        if answer.results:
            return answer
        return SearchAnswer(answer.summary, linked_pages(answer.summary))

    async def _read(self, response: Any, reply: _Reply, stalled: SearchError) -> None:
        import httpx

        chunks = response.aiter_text().__aiter__()
        buffer, data = "", []
        while True:
            try:
                chunk = await asyncio.wait_for(chunks.__anext__(), self.timeout_seconds)
            except StopAsyncIteration:
                break
            except (asyncio.TimeoutError, httpx.ReadTimeout):
                raise stalled from None
            except Exception:
                raise SearchError("the model service's reply ended early") from None
            *lines, buffer = (buffer + chunk).split("\n")
            for line in lines:
                if _line(line.removesuffix("\r"), data, reply):
                    return
        _line(buffer.removesuffix("\r"), data, reply)
        _line("", data, reply)


def _line(line: str, data: list[str], reply: _Reply) -> bool:
    """Reads one line of the stream; true once it says ``[DONE]``."""
    if line.startswith("data:"):
        data.append(line[6:] if line.startswith("data: ") else line[5:])
        return False
    if line or not data:
        return False
    frame = "\n".join(data)
    data.clear()
    report_progress()
    if frame == "[DONE]":
        return True
    try:
        event = json.loads(frame)
    except ValueError:
        return False
    if isinstance(event, dict):
        reply.feed(event)
    return False


__all__ = [
    "MODEL_SEARCH_INSTRUCTIONS",
    "MODEL_SEARCH_KINDS",
    "ModelSearch",
    "SearchUsage",
]
