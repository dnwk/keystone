from __future__ import annotations

import json
from io import BytesIO

import numpy as np
import pytest
from PIL import Image

from keystone.config import VisionConfig
from keystone.motion import (
    MOVING,
    STATIONARY,
    UNKNOWN,
    assess_vehicle_motion,
    combine,
    motion_note,
    moving_track_window,
    spread_timestamps,
    track_motion,
    vehicle_tracks,
    write_caption_debug,
)
from keystone.vlm import VisionClient
from keystone.worker import extract_meta_regions

_RNG = np.random.default_rng(7)
_BACKGROUND = _RNG.integers(60, 120, size=(360, 640), dtype=np.uint8)
_CAR = _RNG.integers(0, 255, size=(80, 160), dtype=np.uint8)


def _frame(car_x: int | None, *, brightness: int = 0) -> bytes:
    """640x360 grey frame of textured road, with a textured car at pixel column car_x."""
    img = _BACKGROUND.astype(np.int16).copy()
    if car_x is not None:
        img[200:280, car_x : car_x + 160] = _CAR
    img = np.clip(img + brightness, 0, 255).astype(np.uint8)
    buf = BytesIO()
    Image.fromarray(img).convert("RGB").save(buf, format="JPEG", quality=92)
    return buf.getvalue()


def _box(car_x: int) -> list[float]:
    """The car's xywh on Protect's 0..1000 grid for a 640x360 frame."""
    return [car_x / 640 * 1000, 200 / 360 * 1000, 160 / 640 * 1000, 80 / 360 * 1000]


def _meta(samples: list[tuple[int, int]], tracker: int = 5, kind: str = "vehicle") -> list[dict]:
    return [
        {"ts": ts, "roi": [{"trackerId": tracker, "coord": _box(x), "objectType": kind, "confidence": 0.9}]}
        for ts, x in samples
    ]


def test_vehicle_tracks_merges_sources_and_ignores_other_classes():
    body = {
        "thumbnailMeta": _meta([(1000, 100)]) + _meta([(1000, 300)], tracker=9, kind="person"),
        "vehicleMeta": [{"ts": 2000, "roi": [{"trackerId": 5, "coord": _box(200)}]}],
    }
    tracks = vehicle_tracks(body, 0, 5000, extract_meta_regions)
    assert list(tracks) == [5]
    assert [ts for ts, _c in tracks[5]] == [1000, 2000]


def test_track_motion_moving_with_direction():
    tracks = vehicle_tracks({"thumbnailMeta": _meta([(0, 40), (1000, 240), (2000, 440)])}, 0, 5000, extract_meta_regions)
    state, travel, direction, span = track_motion(tracks[5])
    assert (state, direction, span) == (MOVING, "left to right", 2000)
    assert travel > 600


def test_track_motion_stationary_needs_time():
    jitter = [(0, 300), (800, 302), (1600, 299), (2400, 301)]
    tracks = vehicle_tracks({"thumbnailMeta": _meta(jitter)}, 0, 5000, extract_meta_regions)
    assert track_motion(tracks[5])[0] == STATIONARY
    short = vehicle_tracks({"thumbnailMeta": _meta(jitter[:2])}, 0, 5000, extract_meta_regions)
    assert track_motion(short[5])[0] == UNKNOWN
    single = vehicle_tracks({"thumbnailMeta": _meta(jitter[:1])}, 0, 5000, extract_meta_regions)
    assert track_motion(single[5])[0] == UNKNOWN


def test_unchanged_box_alone_never_claims_parked():
    """An unchanged single box is also what an empty or mistimed box looks like: say nothing."""
    tracks = vehicle_tracks({"thumbnailMeta": _meta([(1000, 300)])}, 0, 5000, extract_meta_regions)
    for frames in (
        {0: _frame(300), 1000: _frame(300, brightness=25), 2000: _frame(300)},  # parked car
        {0: _frame(None), 2000: _frame(None)},  # Protect box over an empty road
    ):
        [m] = assess_vehicle_motion(tracks, frames)
        assert m.tracker_state == UNKNOWN and m.frame_state in (STATIONARY, UNKNOWN)
        assert m.state == UNKNOWN and motion_note([m]) == ""


def test_parked_car_tracked_still_is_stationary():
    jitter = [(0, 300), (800, 302), (1600, 299), (2400, 301)]
    tracks = vehicle_tracks({"thumbnailMeta": _meta(jitter)}, 0, 5000, extract_meta_regions)
    frames = {0: _frame(300), 1200: _frame(300, brightness=25), 2400: _frame(300)}
    [m] = assess_vehicle_motion(tracks, frames)
    assert (m.tracker_state, m.frame_state, m.state) == (STATIONARY, STATIONARY, STATIONARY)
    assert "stayed in place for 2.4s" in motion_note([m])


def test_passing_car_single_box_is_moving_from_frames():
    tracks = vehicle_tracks({"thumbnailMeta": _meta([(1000, 240)])}, 0, 5000, extract_meta_regions)
    frames = {0: _frame(40), 1000: _frame(240), 2000: _frame(440)}
    [m] = assess_vehicle_motion(tracks, frames)
    assert (m.frame_state, m.state) == (MOVING, MOVING)
    note = motion_note([m])
    assert "MOVING" in note and "not sitting parked" in note


def test_car_that_pulls_in_and_stops():
    samples = [(0, 40), (700, 240), (1400, 400), (2000, 402), (2600, 401), (3000, 400)]
    tracks = vehicle_tracks({"thumbnailMeta": _meta(samples)}, 0, 5000, extract_meta_regions)
    frames = {ts: _frame(x) for ts, x in samples}
    [m] = assess_vehicle_motion(tracks, frames)
    assert m.state == MOVING and m.stopped_at_end
    assert "then stopped" in motion_note([m])


def test_disagreement_stays_unknown_and_says_nothing():
    assert combine(MOVING, STATIONARY) == UNKNOWN
    assert combine(STATIONARY, UNKNOWN) == STATIONARY
    assert combine(UNKNOWN, MOVING) == MOVING
    assert combine(UNKNOWN, STATIONARY) == UNKNOWN
    # Tracker says the box stood still for 2.4 s, but something crossed it in the frames.
    jitter = [(0, 300), (800, 302), (1600, 299), (2400, 301)]
    tracks = vehicle_tracks({"thumbnailMeta": _meta(jitter)}, 0, 5000, extract_meta_regions)
    frames = {0: _frame(300), 2400: _frame(None)}
    [m] = assess_vehicle_motion(tracks, frames)
    assert m.state == UNKNOWN
    assert motion_note([m]) == ""


def test_flat_frames_are_no_evidence():
    tracks = vehicle_tracks({"thumbnailMeta": _meta([(1000, 300)])}, 0, 5000, extract_meta_regions)
    black = BytesIO()
    Image.new("RGB", (640, 360)).save(black, format="JPEG")
    [m] = assess_vehicle_motion(tracks, {0: black.getvalue(), 2000: black.getvalue()})
    assert m.state == UNKNOWN and m.frame_change is None


def test_moving_track_window_and_spread():
    body = {
        "thumbnailMeta": _meta([(4000, 40), (5000, 240), (6000, 440)])
        + _meta([(1000, 300), (3000, 301)], tracker=8)
    }
    tracks = vehicle_tracks(body, 0, 10_000, extract_meta_regions)
    assert moving_track_window(tracks) == (4000, 6000)
    # Frames bracketing a late key moment miss most of the track: spread them over it.
    assert spread_timestamps((4000, 6000), [7000, 8000, 9000], 3) == [4000, 5000, 6000]
    # Frames already covering the track are kept.
    assert spread_timestamps((4000, 6000), [4200, 5000, 5800], 3) == [4200, 5000, 5800]


def test_write_caption_debug_keeps_newest(tmp_path):
    for idx in range(4):
        sub = tmp_path / f"20260101-00000{idx}-old"
        sub.mkdir()
    write_caption_debug(str(tmp_path), 3, {"eventId": "abcdef123456", "description": "x"}, [b"jpg1", b"jpg2"])
    dirs = sorted(p.name for p in tmp_path.iterdir())
    assert len(dirs) == 3
    newest = tmp_path / dirs[-1]
    assert newest.name.endswith("-abcdef12")
    assert json.loads((newest / "info.json").read_text())["description"] == "x"
    assert (newest / "F2.jpg").read_bytes() == b"jpg2"


@pytest.mark.asyncio
async def test_describe_adds_motion_note_to_user_prompt():
    client = VisionClient(VisionConfig(provider="openai-compatible", base_url="http://192.0.2.1", model="m"))
    seen: dict[str, str] = {}

    async def fake_openai(system_prompt, user_prompt, images, *, max_tokens):
        seen["user"] = user_prompt
        return '{"description": "Silver sedan drives past", "tags": ["car"]}'

    client._call_openai = fake_openai  # type: ignore[method-assign]
    note = "Verified vehicle motion (from Protect object tracking and frame comparison): x."
    await client.describe([_frame(40), _frame(240)], motion_note=note)
    assert seen["user"].endswith(note)
    await client.describe([_frame(40), _frame(240)])
    assert "Verified vehicle motion" not in seen["user"]
