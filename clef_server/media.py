"""Decode images sent over HTTP/WS (data URLs, raw base64, or http(s) URLs) into PIL images."""

from __future__ import annotations

import asyncio
import base64
import binascii
import io
from typing import Any

import httpx

from .config import Settings
from .errors import InputError


async def _fetch(url: str, settings: Settings) -> bytes:
    if not settings.allow_image_urls:
        raise InputError("image URLs are disabled on this server; send base64 data instead")
    try:
        async with httpx.AsyncClient(timeout=10.0, follow_redirects=True) as client:
            async with client.stream("GET", url) as response:
                response.raise_for_status()
                chunks = []
                size = 0
                async for chunk in response.aiter_bytes():
                    size += len(chunk)
                    if size > settings.max_image_bytes:
                        raise InputError(f"image at {url} exceeds {settings.max_image_bytes} bytes")
                    chunks.append(chunk)
                return b"".join(chunks)
    except httpx.HTTPError as exc:
        raise InputError(f"could not fetch image {url}: {exc}") from exc


def _decode_base64(value: str) -> bytes:
    if value.startswith("data:"):
        if "," not in value:
            raise InputError("malformed data URL")
        value = value.split(",", 1)[1]
    try:
        return base64.b64decode(value, validate=False)
    except (binascii.Error, ValueError) as exc:
        raise InputError("image is not valid base64") from exc


def _open(data: bytes, settings: Settings) -> Any:
    from PIL import Image, UnidentifiedImageError

    if len(data) > settings.max_image_bytes:
        raise InputError(f"image exceeds {settings.max_image_bytes} bytes")
    try:
        image = Image.open(io.BytesIO(data))
        image.load()
    except (UnidentifiedImageError, OSError) as exc:
        raise InputError("could not decode image") from exc
    return image.convert("RGB")


async def load_image(value: str, settings: Settings) -> Any:
    if not isinstance(value, str) or not value:
        raise InputError("images must be non-empty strings")
    if value.startswith(("http://", "https://")):
        data = await _fetch(value, settings)
    else:
        data = _decode_base64(value)
    return await asyncio.to_thread(_open, data, settings)


async def load_images(values: list[str], settings: Settings) -> list[Any]:
    if len(values) > settings.max_images:
        raise InputError(f"at most {settings.max_images} images per request")
    return list(await asyncio.gather(*(load_image(v, settings) for v in values)))


async def load_videos(videos: list[list[str]], settings: Settings) -> list[list[Any]]:
    return [await load_images(frames, settings) for frames in videos]
