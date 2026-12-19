"""ChatOpenAI that survives the proxy's mid-stream fallback during a tool call.

When a model stalls partway through a streamed response, a proxy with
fallbacks (LiteLLM's router, for one) keeps the same SSE response open and continues it with the fallback model's
output. If the stall lands inside a tool call there is no text to continue, so
the fallback starts over and streams its *own* tool call — at index 0 again.
LangChain merges tool-call chunks by index, so the two calls are concatenated:
``edit_document`` + ``complete_step`` arrived as the unknown tool
``edit_documentcomplete_step``, its arguments half of one call glued to the
other.

A new tool-call ``id`` at an index that is already streaming a different id
means exactly that restart, so everything held for that index so far belongs
to the abandoned call and is dropped.

The same stall without a fallback (upstream connection dropped) just ends the
stream, and LangChain's lenient JSON parser turns the half-written arguments
into a *valid* call — half a document handed to ``edit_document``. A stream
whose tool-call arguments are not complete JSON is therefore raised as a
connection error, which the agent already retries.

It also keeps the reasoning deltas langchain-openai drops (``thinking``).
It speaks Chat Completions, so ``use_responses_api`` defaults to ``False``:
langchain-openai 1.x would otherwise send newer models to the Responses API.
Needs the ``openai`` extra.
"""

from __future__ import annotations

import json
import logging
from typing import Any, AsyncIterator, Iterator

import httpx
import openai
from langchain_core.messages import AIMessageChunk
from langchain_core.outputs import ChatGenerationChunk
from langchain_openai import ChatOpenAI

from agentruntime.thinking import THINKING_KEY

log = logging.getLogger(__name__)


def _without_index(chunk: ChatGenerationChunk, index: int | None) -> ChatGenerationChunk:
    message = chunk.message
    kept = [tc for tc in message.tool_call_chunks if tc.get("index") != index]
    # ChatOpenAI also mirrors the raw deltas into additional_kwargs, and an
    # AIMessageChunk with no tool_call_chunks rebuilds them from there — so the
    # abandoned call has to go from both places.
    additional_kwargs = dict(message.additional_kwargs)
    if "tool_calls" in additional_kwargs:
        raw = [tc for tc in additional_kwargs["tool_calls"] if tc.get("index") != index]
        if raw:
            additional_kwargs["tool_calls"] = raw
        else:
            del additional_kwargs["tool_calls"]
    # Rebuild rather than mutate: tool_calls are derived from the chunks when
    # the message is constructed.
    rebuilt = AIMessageChunk(
        content=message.content,
        additional_kwargs=additional_kwargs,
        response_metadata=message.response_metadata,
        usage_metadata=message.usage_metadata,
        id=message.id,
        tool_call_chunks=kept,
    )
    return ChatGenerationChunk(message=rebuilt, generation_info=chunk.generation_info)


class _AbandonedToolCallFilter:
    """Holds tool-call chunks until the stream ends, dropping abandoned calls.

    Holding them costs the UI nothing: the token callbacks have already fired
    inside ``ChatOpenAI._stream`` by the time a chunk reaches this filter,
    which only feeds the aggregation into the final message.
    """

    def __init__(self) -> None:
        self.held: list[ChatGenerationChunk] = []
        self._streaming_id: dict[int | None, str] = {}

    def raise_if_truncated(self) -> None:
        """A stream that stopped inside a tool call must not reach the tools.

        ``finish_reason`` can't tell: the proxy closes a stream whose upstream
        died with a fabricated ``"stop"``. Complete calls have complete JSON
        arguments; a cut-off one doesn't.
        """
        arguments: dict[int | None, str] = {}
        for chunk in self.held:
            for tc in chunk.message.tool_call_chunks:
                arguments[tc.get("index")] = arguments.get(tc.get("index"), "") + (
                    tc.get("args") or ""
                )
        for index, raw in arguments.items():
            if not raw:
                continue
            try:
                # strict=False like LangChain's own parser: models do emit raw
                # newlines inside string arguments.
                json.loads(raw, strict=False)
            except ValueError:
                raise openai.APIConnectionError(
                    message=f"model stream ended in the middle of a tool call (index {index})",
                    request=httpx.Request("POST", "stream://chat/completions"),
                ) from None

    def accept(self, chunk: ChatGenerationChunk) -> bool:
        """Take ``chunk`` if it carries tool-call data. False = pass it through."""
        tool_call_chunks = getattr(chunk.message, "tool_call_chunks", None)
        if not tool_call_chunks:
            return False
        for tc in tool_call_chunks:
            index, call_id = tc.get("index"), tc.get("id")
            if not call_id:
                continue
            previous = self._streaming_id.get(index)
            if previous is not None and previous != call_id:
                log.warning(
                    "Dropping tool call %s abandoned mid-stream at index %s (restarted as %s %r)",
                    previous,
                    index,
                    call_id,
                    tc.get("name"),
                )
                self.held = [_without_index(held, index) for held in self.held]
            self._streaming_id[index] = call_id
        self.held.append(chunk)
        return True


class FallbackSafeChatOpenAI(ChatOpenAI):
    use_responses_api: bool | None = False

    def _convert_chunk_to_generation_chunk(
        self, chunk: dict, default_chunk_class: type, base_generation_info: dict | None
    ) -> ChatGenerationChunk | None:
        generation = super()._convert_chunk_to_generation_chunk(
            chunk, default_chunk_class, base_generation_info
        )
        choices = chunk.get("choices") or chunk.get("chunk", {}).get("choices") or []
        delta = (choices[0].get("delta") or {}) if choices else {}
        thinking = delta.get(THINKING_KEY)
        if generation is not None and isinstance(thinking, str) and thinking:
            generation.message.additional_kwargs[THINKING_KEY] = thinking
        return generation

    def _stream(self, *args: Any, **kwargs: Any) -> Iterator[ChatGenerationChunk]:
        calls = _AbandonedToolCallFilter()
        for chunk in super()._stream(*args, **kwargs):
            if not calls.accept(chunk):
                yield chunk
        calls.raise_if_truncated()
        yield from calls.held

    async def _astream(self, *args: Any, **kwargs: Any) -> AsyncIterator[ChatGenerationChunk]:
        calls = _AbandonedToolCallFilter()
        async for chunk in super()._astream(*args, **kwargs):
            if not calls.accept(chunk):
                yield chunk
        calls.raise_if_truncated()
        for chunk in calls.held:
            yield chunk
