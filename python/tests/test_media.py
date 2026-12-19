"""Image token estimates from the image header, in token counts and the context breakdown."""

import base64
import struct
import zlib

from langchain_core.messages import HumanMessage, ToolMessage

from agentruntime.compaction import message_tokens
from agentruntime.context_window import breakdown
from agentruntime.media import image_size, image_tokens, media_tokens


def _png(width, height):
    def chunk(kind, data):
        return (
            struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
        )

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IEND", b"")


def _jpeg(width, height):
    app0 = b"\xff\xe0" + struct.pack(">H", 16) + b"JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00"
    sof = b"\xff\xc0" + struct.pack(">HBHHB", 11, 8, height, width, 1) + b"\x01\x11\x00"
    return b"\xff\xd8" + app0 + sof + b"\xff\xd9"


def _block(data, mime="image/png", **extra):
    url = f"data:{mime};base64,{base64.b64encode(data).decode()}"
    return {"type": "image_url", "image_url": {"url": url, **extra}}


def test_the_size_is_read_from_png_and_jpeg_headers_in_any_block_shape():
    assert image_size(_block(_png(1600, 900))) == (1600, 900)
    assert image_size(_block(_jpeg(640, 480), "image/jpeg")) == (640, 480)
    anthropic = {
        "type": "image",
        "source": {
            "type": "base64",
            "media_type": "image/png",
            "data": base64.b64encode(_png(300, 200)).decode(),
        },
    }
    assert image_size(anthropic) == (300, 200)
    assert image_size({"type": "image_url", "image_url": {"url": "https://x/y.png"}}) == (
        1024,
        1024,
    )


def test_tokens_follow_the_tile_rule():
    assert image_tokens(512, 512) == 255
    assert image_tokens(1024, 1024) == 765
    # 4000×1000 fits to 2048×512, then 512 is already below 768: 4×1 tiles.
    assert image_tokens(4000, 1000) == 765
    assert image_tokens(4000, 4000, "low") == 85


def test_images_count_in_token_totals_and_have_their_own_part():
    page = _block(_png(1700, 2200))
    human = HumanMessage(content=[{"type": "text", "text": "Read this scan."}, page], id="h")
    tool = ToolMessage(
        content=[{"type": "text", "text": "Page 1"}, page], tool_call_id="t", name="read"
    )

    assert media_tokens(human.content) == image_tokens(1700, 2200) == 765
    assert message_tokens(human) > 765

    window = breakdown([human, tool])
    assert window["parts"]["images"] == 2 * 765
    assert window["media_blocks"] == 2
    assert window["parts"]["user"] < 20
