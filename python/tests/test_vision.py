import base64

import pytest
from langchain_core.messages import AIMessage

from agentruntime.aux_model import AuxModel
from agentruntime.citations import CitationFormat, SourceCollector
from agentruntime.host import ToolRequest
from agentruntime.search import PageIndex
from agentruntime.testing import ScriptedChatModel, StaticModels
from agentruntime.vision import (
    LOOK_INSTRUCTIONS,
    READ_PAGE_IMAGES,
    READ_PAGE_VISUALS,
    TRANSCRIBE_INSTRUCTIONS,
    VISUALS_LIMIT,
    PageImage,
    PageReader,
    PageVisual,
    SqliteVisualStore,
    VisionDocument,
    VisionError,
    image_type,
    vision_module,
)

PNG = b"\x89PNG\r\n\x1a\n"


def _aux(*replies):
    model = ScriptedChatModel(
        responses=[r if isinstance(r, Exception) else AIMessage(r) for r in replies]
    )
    return model, AuxModel(StaticModels(model), "aux")


def _png(page: int, body: bytes = b"x") -> PageImage:
    return PageImage(PNG + body, page)


def _tools(module, configurable=None) -> dict:
    request = ToolRequest(
        configurable=configurable or {}, store=None, sources=SourceCollector(), effort="fast"
    )
    return {t.name: t for t in module.build(request)}


def test_image_type_reads_the_content():
    assert image_type(PNG) == "image/png"
    assert image_type(b"\xff\xd8\xff\xe0") == "image/jpeg"
    assert image_type(b"GIF87a...") == "image/gif"
    assert image_type(b"RIFF\0\0\0\0WEBPVP8 ") == "image/webp"
    assert image_type(b"RIFF\0\0\0\0WAVE") is None
    assert image_type(b"") is None


async def test_reader_sends_a_data_uri_after_the_title_and_page():
    model, aux = _aux("  Page text  ")
    assert await PageReader(aux).transcribe(" Deed ", _png(3)) == "Page text"
    system, user = model.calls[0]
    assert system.content == TRANSCRIBE_INSTRUCTIONS
    assert user.content[0] == {"type": "text", "text": "Title: Deed\n\nPage 3:"}
    data = base64.b64encode(PNG + b"x").decode()
    assert user.content[1] == {
        "type": "image_url",
        "image_url": {"url": f"data:image/png;base64,{data}", "detail": "auto"},
    }


async def test_reader_looks_at_several_pages_and_raises_transport_errors():
    model, aux = _aux("On page 2.", RuntimeError("down"))
    reader = PageReader(aux, max_pages=2)
    assert await reader.look("T", [_png(1), _png(2)], "Where?") == "On page 2."
    assert model.calls[0][0].content == LOOK_INSTRUCTIONS
    assert len(model.calls[0][1].content) == 5
    with pytest.raises(RuntimeError, match="down"):
        await reader.look("T", [_png(1)], "Where?")


async def test_reader_refuses_images_before_calling_the_model():
    model, aux = _aux()
    reader = PageReader(aux, max_pages=0, max_image_bytes=9)
    assert reader.max_pages == 1
    with pytest.raises(VisionError, match="an image may have at most 9"):
        await reader.describe("T", _png(1, b"too long"))
    with pytest.raises(VisionError, match="At most 1 pages"):
        await reader.look("T", [_png(1), _png(2)], "q")
    with pytest.raises(VisionError, match="Page 2 is not"):
        await reader.transcribe("T", PageImage(b"text", 2))
    assert model.calls == []


def test_store_shares_a_file_with_a_page_index_across_reopening(tmp_path):
    path = str(tmp_path / "agentruntime.db")
    index = PageIndex(path)
    store = SqliteVisualStore(path)
    store.put("d", 1, text="Hello", model="ocr")
    store.close()
    index.close()
    again = SqliteVisualStore(path)
    assert again.get("d", 1) == PageVisual("Hello", None, "ocr")
    again.close()


async def test_pending_drives_resumable_ingestion():
    _, aux = _aux("one", "two", "three")
    reader = PageReader(aux)
    store = SqliteVisualStore(":memory:")
    docs = [("d", 3)]
    store.put("d", 2, text="done before", model="ocr")
    for ref in store.pending(docs, "text"):
        text = await reader.transcribe("D", _png(ref.page))
        store.put(ref.doc, ref.page, text=text, model="aux")
    assert store.pending(docs, "text") == []
    assert len(store.pending(docs, "caption")) == 3
    assert store.get("d", 3).text == "two"
    with pytest.raises(VisionError):
        store.pending(docs, None)
    with pytest.raises(VisionError):
        store.put("d", True, text="x", model="m")
    store.close()


async def test_module_awaits_the_host_and_caps_the_caption_listing():
    store = SqliteVisualStore(":memory:")
    for page in range(1, VISUALS_LIMIT + 3):
        store.put("7", page, caption=f"c{page}", model="m")
    _, aux = _aux("Seen.")

    async def document(configurable, doc):
        return VisionDocument("Big", 100)

    async def images(configurable, doc, pages):
        return [_png(p) for p in pages]

    module = vision_module(
        PageReader(aux),
        store,
        images=images,
        document=document,
        format=CitationFormat("Exhibit"),
    )
    assert READ_PAGE_IMAGES in module.policy.repeat_free
    assert READ_PAGE_VISUALS in module.policy.concurrent
    tools = _tools(module)
    listed = await tools[READ_PAGE_VISUALS].ainvoke({"document": "7"})
    assert len(listed.split("\n")) == VISUALS_LIMIT + 2
    assert "[Exhibit 7, Page 1]: c1" in listed
    assert listed.endswith("(2 more pages are described; ask for specific pages)")
    found = await tools[READ_PAGE_IMAGES].ainvoke({"document": "7", "pages": [9], "question": "q"})
    assert found == 'Pages [Exhibit 7, Page 9] of "Big":\n\nSeen.'
    store.close()


async def test_module_fails_the_call_when_loading_the_images_fails():
    store = SqliteVisualStore(":memory:")
    _, aux = _aux()

    def images(configurable, doc, pages):
        raise RuntimeError("storage down")

    module = vision_module(
        PageReader(aux),
        store,
        images=images,
        document=lambda configurable, doc: VisionDocument("T", 1),
    )
    with pytest.raises(RuntimeError, match="storage down"):
        await _tools(module)[READ_PAGE_IMAGES].ainvoke(
            {"document": "1", "pages": [1], "question": "q"}
        )
    store.close()
