"""Protect starts video exports at the keyframe before ``start``: frames must be shifted to match."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

import keystone.worker as worker_mod
from keystone.config import Config
from keystone.ram_tags import RamTagVocabulary
from keystone.worker import MediaClip, WorkerService, export_lead_seconds

EXPORT = "https://192.0.2.10:7444/internal/aiprocessors/video/export?camera=c&start=1000000&end=1015000&format=mp4"


@pytest.mark.parametrize(
    ("url", "headers", "lead"),
    [
        (EXPORT, {"x-start-timestamp": "995736"}, 4.264),  # export starts 4.264 s early
        (EXPORT, {"x-start-timestamp": "1000000"}, 0.0),
        (EXPORT, {}, 0.0),  # older Protect: no header, no shift
        (EXPORT, {"x-start-timestamp": "garbage"}, 0.0),
        (EXPORT, {"x-start-timestamp": "1"}, 0.0),  # implausible: ignore
        (EXPORT.replace("start=1000000&", ""), {"x-start-timestamp": "995736"}, 0.0),
    ],
)
def test_export_lead_seconds(url, headers, lead):
    assert export_lead_seconds(url, headers) == pytest.approx(lead)


@pytest.fixture
def worker(tmp_path):
    return WorkerService(
        Config(state_dir=tmp_path),
        SimpleNamespace(mac="abc"),
        SimpleNamespace(enabled=False),
        SimpleNamespace(),
        RamTagVocabulary(),
        SimpleNamespace(notify=AsyncMock()),
        client_ssl_context=None,
        media_fingerprint="",
    )


async def test_fetch_bytes_tags_exports_with_their_lead(worker):
    worker._fetch_media = AsyncMock(return_value=(b"mp4", {"x-start-timestamp": "995736"}))
    clip = await worker._fetch_bytes(EXPORT)
    assert isinstance(clip, MediaClip) and clip == b"mp4" and clip.lead_s == pytest.approx(4.264)

    worker._fetch_media = AsyncMock(return_value=(b"jpg", {"x-start-timestamp": "995736"}))
    image = await worker._fetch_bytes("https://192.0.2.10:7444/internal/files/image?start=1000000")
    assert not isinstance(image, MediaClip)


async def test_extract_frame_seeks_past_the_lead(worker, monkeypatch):
    seeks: list[str] = []

    async def fake_exec(*args, **_kwargs):
        seeks.append(args[args.index("-ss") + 1])
        Path(args[-1]).write_bytes(b"jpg")
        return SimpleNamespace(returncode=0, communicate=AsyncMock(return_value=(b"", b"")))

    monkeypatch.setattr(worker_mod.asyncio, "create_subprocess_exec", fake_exec)
    clip = MediaClip(b"mp4")
    clip.lead_s = 4.264
    assert await worker._extract_frame(clip, 2.292) == b"jpg"
    assert await worker._extract_frame(b"mp4", 2.292) == b"jpg"
    assert seeks == ["6.556", "2.292"]
