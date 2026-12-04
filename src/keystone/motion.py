"""Verify whether vehicles in a Protect event were moving, before the VLM is asked to caption.

A vision model shown a few frames tends to call any car at a curb "parked", even when Protect
triggered on it driving past. Two independent checks give the caption a measured answer:

* **tracker**: how far Protect's own bounding box for the vehicle moved during the event
  (``thumbnailMeta`` / ``vehicleMeta`` / ``roiMeta``, coordinates on a 0..1000 grid);
* **frames**: whether the pixels inside the vehicle's box changed between decoded frames
  (a parked car looks the same; a car that drove through leaves road behind).

Each check says ``moving``, ``stationary`` or ``unknown``. They are combined per vehicle,
and a disagreement stays ``unknown``, so the caption only gets a claim both can support.
``stationary`` additionally needs the tracker: an unchanged box region only shows that
nothing moved there, which is also what an empty box (a false or mistimed detection) shows,
so frames alone never claim that a vehicle is parked.
"""

from __future__ import annotations

import json
import logging
import shutil
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import asdict, dataclass
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

LOG = logging.getLogger(__name__)

MOVING = "moving"
STATIONARY = "stationary"
UNKNOWN = "unknown"

_VEHICLE_SOURCES = ("thumbnailMeta", "vehicleMeta", "roiMeta")

# Tracker thresholds, in 0..1000 grid units. A vehicle moved if its box centre travelled at
# least max(40, 30% of its own size); it stood still if, over >= 1.5 s, it moved no more than
# max(15, 8% of its size). Box jitter on a parked car is usually a few units.
TRACK_MOVE_MIN = 40.0
TRACK_MOVE_FRACTION = 0.30
TRACK_STILL_MAX = 15.0
TRACK_STILL_FRACTION = 0.08
TRACK_STILL_MIN_SPAN_MS = 1500
TRACK_SIZE_CHANGE = 1.5  # box area ratio that counts as approaching / receding
TRACK_END_WINDOW_MS = 1000  # a moving vehicle "stopped" if still over its last second of samples

# Frame thresholds on the change between two grey crops of the vehicle's box taken at least
# FRAME_MIN_GAP_MS apart: RMS of the mean-removed difference over the sum of their standard
# deviations. 0 = identical; ~0.7 = unrelated texture; ~1 = car vs plain road. Removing the
# mean ignores brightness shifts; a 30% contrast (IR gain) change scores about 0.13.
FRAME_MIN_GAP_MS = 800
FRAME_STILL_MAX_CHANGE = 0.2
FRAME_MOVE_MIN_CHANGE = 0.45
FRAME_MIN_STD = 4.0  # grey levels; when both crops are flatter (night, glare) there is no evidence
_CROP_SIDE = 32


@dataclass
class VehicleMotion:
    tracker: int
    state: str
    tracker_state: str
    frame_state: str
    samples: int
    span_ms: int
    travel: float  # box-centre travel, in 0..1000 grid units
    direction: str | None
    position: str
    frame_change: float | None
    stopped_at_end: bool = False

    def summary(self) -> str:
        change = f" change={self.frame_change:.2f}" if self.frame_change is not None else ""
        return (
            f"{self.position}:{self.state}(tracker={self.tracker_state} n={self.samples} "
            f"span={self.span_ms}ms travel={self.travel:.0f}; frames={self.frame_state}{change})"
        )

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["travel"] = round(self.travel, 1)
        if self.frame_change is not None:
            d["frame_change"] = round(self.frame_change, 3)
        return d


def vehicle_tracks(
    body: Mapping[str, Any],
    start_ms: int,
    end_ms: int,
    extract: Callable[[Any], list[tuple[int, int, list[float], str | None, float]]],
) -> dict[int, list[tuple[int, list[float]]]]:
    """Vehicle tracker id -> chronological (ts, xywh_1000) samples inside the window."""
    tracks: dict[int, dict[int, list[float]]] = {}
    for source in _VEHICLE_SOURCES:
        for tracker, ts, coord, kind, _conf in extract(body.get(source)):
            k = (kind or "").strip().lower()
            if not k and source == "vehicleMeta":
                k = "vehicle"
            if k != "vehicle" or not (start_ms <= ts <= end_ms):
                continue
            tracks.setdefault(tracker, {}).setdefault(ts, coord)
    return {tr: sorted(samples.items()) for tr, samples in tracks.items()}


def _centre(coord: list[float]) -> tuple[float, float]:
    x, y, w, h = coord
    return x + w / 2.0, y + h / 2.0


def _position(coord: list[float]) -> str:
    cx, cy = _centre(coord)
    horiz = "left" if cx < 333 else ("right" if cx > 667 else "centre")
    vert = "top" if cy < 333 else ("bottom" if cy > 667 else "middle")
    return "centre" if (horiz, vert) == ("centre", "middle") else f"{vert} {horiz}".replace("middle ", "")


def _travel(samples: list[tuple[int, list[float]]]) -> float:
    first = _centre(samples[0][1])
    return max(
        float(np.hypot(cx - first[0], cy - first[1])) for cx, cy in (_centre(c) for _ts, c in samples)
    )


def _is_still(travel: float, size: float) -> bool:
    return travel <= max(TRACK_STILL_MAX, TRACK_STILL_FRACTION * size)


def stopped_at_end(samples: list[tuple[int, list[float]]]) -> bool:
    """True when the track's last TRACK_END_WINDOW_MS of boxes stayed put (pulled in and stopped)."""
    tail = [s for s in samples if s[0] >= samples[-1][0] - TRACK_END_WINDOW_MS]
    if len(tail) < 2 or tail[-1][0] - tail[0][0] < TRACK_END_WINDOW_MS * 0.7:
        return False
    return _is_still(_travel(tail), float(np.median([max(c[2], c[3]) for _ts, c in tail])))


def track_motion(samples: list[tuple[int, list[float]]]) -> tuple[str, float, str | None, int]:
    """(state, travel, direction, span_ms) from one tracker's boxes."""
    if len(samples) < 2:
        return UNKNOWN, 0.0, None, 0
    span = samples[-1][0] - samples[0][0]
    first = _centre(samples[0][1])
    travel = _travel(samples)
    size = float(np.median([max(c[2], c[3]) for _ts, c in samples]))
    direction = None
    if travel >= max(TRACK_MOVE_MIN, TRACK_MOVE_FRACTION * size):
        last = _centre(samples[-1][1])
        dx, dy = last[0] - first[0], last[1] - first[1]
        area0 = samples[0][1][2] * samples[0][1][3]
        area1 = samples[-1][1][2] * samples[-1][1][3]
        if abs(dx) >= abs(dy) and abs(dx) >= TRACK_MOVE_MIN / 2:
            direction = "left to right" if dx > 0 else "right to left"
        elif area0 > 0 and area1 / area0 >= TRACK_SIZE_CHANGE:
            direction = "toward the camera"
        elif area1 > 0 and area0 / area1 >= TRACK_SIZE_CHANGE:
            direction = "away from the camera"
        elif abs(dy) >= TRACK_MOVE_MIN / 2:
            direction = "down the frame" if dy > 0 else "up the frame"
        return MOVING, travel, direction, span
    if span >= TRACK_STILL_MIN_SPAN_MS and _is_still(travel, size):
        return STATIONARY, travel, None, span
    return UNKNOWN, travel, None, span


def _grey_crop(jpeg: bytes, coord: list[float]) -> np.ndarray | None:
    try:
        with Image.open(BytesIO(jpeg)) as img:
            width, height = img.size
            x, y, w, h = coord
            box = (
                int(x / 1000 * width),
                int(y / 1000 * height),
                int(min(1000.0, x + w) / 1000 * width),
                int(min(1000.0, y + h) / 1000 * height),
            )
            if box[2] - box[0] < 8 or box[3] - box[1] < 8:
                return None
            crop = img.convert("L").crop(box).resize((_CROP_SIDE, _CROP_SIDE), Image.Resampling.BILINEAR)
            return np.asarray(crop, dtype=np.float32)
    except Exception as exc:  # a broken frame is no evidence either way
        LOG.debug("motion crop failed: %s", exc)
        return None


def _change(a: np.ndarray, b: np.ndarray) -> float | None:
    sa, sb = float(a.std()), float(b.std())
    if max(sa, sb) < FRAME_MIN_STD:
        return None
    diff = (a - a.mean()) - (b - b.mean())
    return float(np.sqrt((diff * diff).mean())) / (sa + sb)


def frame_motion(
    frames: Mapping[int, bytes], samples: list[tuple[int, list[float]]]
) -> tuple[str, float | None]:
    """(state, change) from comparing the vehicle's box region across decoded frames.

    The region is the box Protect reported nearest the middle of the track, compared in every
    pair of frames at least FRAME_MIN_GAP_MS apart. A parked car keeps the region nearly
    identical in all pairs; a car that drove through changes it in at least one pair.
    """
    if not samples or len(frames) < 2:
        return UNKNOWN, None
    coord = samples[len(samples) // 2][1]
    crops = [(ts, c) for ts in sorted(frames) if (c := _grey_crop(frames[ts], coord)) is not None]
    changes = [
        ch
        for i, (ts_a, a) in enumerate(crops)
        for ts_b, b in crops[i + 1 :]
        if ts_b - ts_a >= FRAME_MIN_GAP_MS and (ch := _change(a, b)) is not None
    ]
    if not changes:
        return UNKNOWN, None
    worst = max(changes)
    if worst >= FRAME_MOVE_MIN_CHANGE:
        return MOVING, worst
    if worst <= FRAME_STILL_MAX_CHANGE:
        return STATIONARY, worst
    return UNKNOWN, worst


def combine(tracker_state: str, frame_state: str) -> str:
    if tracker_state == frame_state or frame_state == UNKNOWN:
        return tracker_state
    if tracker_state == UNKNOWN and frame_state == MOVING:
        return MOVING
    return UNKNOWN


def assess_vehicle_motion(
    tracks: Mapping[int, list[tuple[int, list[float]]]],
    frames: Mapping[int, bytes],
    *,
    max_vehicles: int = 4,
) -> list[VehicleMotion]:
    """Assess each vehicle track (largest boxes first), combining tracker and frame evidence."""
    ranked = sorted(
        tracks.items(),
        key=lambda item: -max(c[2] * c[3] for _ts, c in item[1]),
    )[:max_vehicles]
    results = []
    for tracker, samples in ranked:
        t_state, travel, direction, span = track_motion(samples)
        f_state, change = frame_motion(frames, samples)
        state = combine(t_state, f_state)
        results.append(
            VehicleMotion(
                tracker=tracker,
                state=state,
                tracker_state=t_state,
                frame_state=f_state,
                samples=len(samples),
                span_ms=span,
                travel=travel,
                direction=direction if state == MOVING else None,
                position=_position(samples[len(samples) // 2][1]),
                frame_change=change,
                stopped_at_end=state == MOVING and stopped_at_end(samples),
            )
        )
    return results


def moving_track_window(
    tracks: Mapping[int, list[tuple[int, list[float]]]], min_span_ms: int = 500
) -> tuple[int, int] | None:
    """(first_ts, last_ts) of the longest tracker-verified moving vehicle track, if any."""
    best: tuple[int, int] | None = None
    for samples in tracks.values():
        state, _travel, _dir, span = track_motion(samples)
        if state == MOVING and span >= min_span_ms and (best is None or span > best[1] - best[0]):
            best = (samples[0][0], samples[-1][0])
    return best


def motion_note(motions: Iterable[VehicleMotion]) -> str:
    """One prompt line stating only verified vehicle motion ('' when nothing was verified)."""
    parts = []
    for m in motions:
        if m.state == MOVING:
            how = f" {m.direction}" if m.direction else ""
            end = ", then stopped" if m.stopped_at_end else ""
            parts.append(
                f"the vehicle at the {m.position} was MOVING{how}{end} "
                "(it was driving during the event, not sitting parked)"
            )
        elif m.state == STATIONARY:
            parts.append(
                f"the vehicle at the {m.position} stayed in place for {m.span_ms / 1000:.1f}s "
                "(stationary: parked or stopped)"
            )
    if not parts:
        return ""
    return (
        "Verified vehicle motion (from Protect object tracking and frame comparison): "
        + "; ".join(parts)
        + ". Use this for moving vs parked; judge any other vehicle from the frames."
    )


def spread_timestamps(window: tuple[int, int], chosen: list[int], count: int) -> list[int]:
    """Keep ``chosen`` if it covers at least half of ``window``; else spread ``count`` frames over it."""
    first, last = window
    span = last - first
    if span <= 0 or count < 2:
        return chosen
    if chosen:
        overlap = min(last, max(chosen)) - max(first, min(chosen))
        if overlap >= span / 2:
            return chosen
    return sorted({first + i * span // (count - 1) for i in range(count)})


def write_caption_debug(directory: str, keep: int, info: Mapping[str, Any], frames: list[bytes]) -> None:
    """Save one event's VLM frames and motion evidence for review, keeping the newest ``keep``."""
    try:
        root = Path(directory)
        root.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d-%H%M%S")
        event_dir = root / f"{stamp}-{str(info.get('eventId', 'event'))[:8]}"
        event_dir.mkdir(exist_ok=True)
        for idx, frame in enumerate(frames, start=1):
            (event_dir / f"F{idx}.jpg").write_bytes(frame)
        (event_dir / "info.json").write_text(json.dumps(info, indent=1, default=str), encoding="utf-8")
        events = sorted(p for p in root.iterdir() if p.is_dir())
        for old in events[: max(0, len(events) - max(1, keep))]:
            shutil.rmtree(old, ignore_errors=True)
    except OSError as exc:  # debugging output must never break captioning
        LOG.warning("Could not write caption debug output to %s: %s", directory, exc)
