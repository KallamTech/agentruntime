"""Token estimates for images in messages.

Providers bill an image by its size, not by its base64 length, and the text
counter sees none of it. The estimate follows OpenAI's tile rule: fit the
image within 2048×2048, scale its short side to 768, then 170 tokens per
512-pixel tile plus 85; ``detail: low`` is 85. Anthropic's rule (width ×
height / 750, long side up to 1,568) lands in the same range. The size is read
from the image header of a base64 data URL or block. A URL image, whose
size is unknown here, counts as 1024×1024 (765 tokens).
"""

from __future__ import annotations

import base64
import binascii
import math
import struct
from collections import OrderedDict

MEDIA_TYPES = frozenset({"image_url", "image", "file", "input_image", "input_file"})
_IMAGE_TYPES = frozenset({"image_url", "image", "input_image"})
_UNKNOWN = (1024, 1024)
_HEADER_B64_CHARS = 87_384  # 64 KiB of image bytes, enough for any header
_sizes: OrderedDict[tuple, tuple[int, int]] = OrderedDict()
_SIZES_KEPT = 512


def image_tokens(width: int, height: int, detail: str | None = None) -> int:
    if detail == "low":
        return 85
    scale = min(1.0, 2048 / max(width, height))
    width, height = width * scale, height * scale
    scale = min(1.0, 768 / min(width, height))
    width, height = width * scale, height * scale
    return 85 + 170 * math.ceil(width / 512) * math.ceil(height / 512)


def _size_from_bytes(data: bytes) -> tuple[int, int] | None:
    if data[:8] == b"\x89PNG\r\n\x1a\n" and len(data) >= 24:
        return struct.unpack(">II", data[16:24])
    if data[:6] in (b"GIF87a", b"GIF89a") and len(data) >= 10:
        return struct.unpack("<HH", data[6:10])
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP" and len(data) >= 30:
        chunk = data[12:16]
        if chunk == b"VP8X":
            w = int.from_bytes(data[24:27], "little") + 1
            h = int.from_bytes(data[27:30], "little") + 1
            return w, h
        if chunk == b"VP8 ":
            w, h = struct.unpack("<HH", data[26:30])
            return w & 0x3FFF, h & 0x3FFF
        if chunk == b"VP8L":
            bits = int.from_bytes(data[21:25], "little")
            return (bits & 0x3FFF) + 1, ((bits >> 14) & 0x3FFF) + 1
    if data[:2] == b"\xff\xd8":
        i = 2
        while i + 9 < len(data):
            if data[i] != 0xFF:
                i += 1
                continue
            marker = data[i + 1]
            if 0xC0 <= marker <= 0xCF and marker not in (0xC4, 0xC8, 0xCC):
                h, w = struct.unpack(">HH", data[i + 5 : i + 9])
                return w, h
            i += 2 + struct.unpack(">H", data[i + 2 : i + 4])[0]
    return None


def _base64_of(part: dict) -> str | None:
    if part.get("type") == "image_url":
        url = part.get("image_url")
        url = url.get("url") if isinstance(url, dict) else url
    elif part.get("type") == "input_image":
        url = part.get("image_url")
    else:
        source = part.get("source") or {}
        return source.get("data") if source.get("type") == "base64" else part.get("data")
    if isinstance(url, str) and url.startswith("data:") and "," in url:
        return url.split(",", 1)[1]
    return None


def image_size(part: dict) -> tuple[int, int]:
    """Pixel size of an image content block; 1024×1024 when it cannot be read."""
    data = _base64_of(part)
    if not data:
        return _UNKNOWN
    key = (len(data), data[:64], data[-64:])
    if key in _sizes:
        _sizes.move_to_end(key)
        return _sizes[key]
    head = data[:_HEADER_B64_CHARS]
    try:
        size = _size_from_bytes(base64.b64decode(head[: len(head) - len(head) % 4]))
    except (binascii.Error, ValueError, struct.error):
        size = None
    size = size if size and all(size) else _UNKNOWN
    _sizes[key] = size
    if len(_sizes) > _SIZES_KEPT:
        _sizes.popitem(last=False)
    return size


def media_parts(content) -> list[dict]:
    if not isinstance(content, list):
        return []
    return [p for p in content if isinstance(p, dict) and p.get("type") in MEDIA_TYPES]


def media_tokens(content) -> int:
    """Estimated tokens of the images in a message's content; other files count 0."""
    total = 0
    for part in media_parts(content):
        if part.get("type") not in _IMAGE_TYPES:
            continue
        url = part.get("image_url")
        detail = url.get("detail") if isinstance(url, dict) else part.get("detail")
        total += image_tokens(*image_size(part), detail)
    return total
