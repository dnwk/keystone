"""Tests for multi-view cross-camera context timelines and companion/entity identity propagation."""

from __future__ import annotations

import io
import json
import math
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from keystone.config import CameraContextConfig, Config, load_config
from keystone.control import DeviceStateStore
from keystone.face import FaceDetection, FaceEventResult, FaceMatch, Identity
from keystone.lpr import PlateDetection, PlateEventResult
from keystone.notifier import EventNotifier
from keystone.ram_tags import RamTagVocabulary
from keystone.vlm import VisionResult
from keystone.worker import WorkerService, _QueuedJob, _select_diverse_embeddings


def _vec(values: dict[int, float], dim: int = 16) -> list[float]:
    v = [0.0] * dim
    for idx, val in values.items():
        v[idx] = val
    norm = math.sqrt(sum(x * x for x in v))
    return [x / norm for x in v] if norm > 0 else v


def _cos_vec(cos_val: float, base_axis: int = 0, ortho_axis: int = 1, dim: int = 16) -> list[float]:
    return _vec({base_axis: cos_val, ortho_axis: math.sqrt(max(0.0, 1.0 - cos_val**2))}, dim=dim)


def _roi(tracker: int, ts: int, coord: list[int], obj: str, conf: float = 0.9) -> dict[str, Any]:
    return {
        "ts": ts,
        "roi": [{"trackerId": tracker, "coord": coord, "objectType": obj, "confidence": conf}],
    }


def _face_result(name: str | None = None, *, unknown: int = 0) -> FaceEventResult:
    import numpy as np

    res = FaceEventResult(frames_scanned=1, detections=(1 if name else 0) + unknown)
    if name:
        det = FaceDetection(
            bbox=(10.0, 10.0, 70.0, 70.0),
            score=0.95,
            landmarks=np.zeros((5, 2)),
            image_size=(640, 480),
            quality_ok=True,
        )
        res.quality_faces += 1
        res.matches.append(FaceMatch(name=name, similarity=0.82, margin=0.35, detection=det))
    res.unknown_quality_faces = unknown
    res.quality_faces += unknown
    return res


class _FakeGallery:
    def __init__(self, names: list[str]) -> None:
        self._names = list(names)
        self.names = list(names)

    def redact_names(self, text: str, replacement: str = "a person") -> str:
        import re

        if not self._names:
            return text
        pat = re.compile(
            r"\b(?:" + "|".join(re.escape(n) for n in sorted(self._names, key=len, reverse=True)) + r")(?:'s)?\b",
            re.IGNORECASE,
        )
        return pat.sub(replacement, text)

    def mentioned_names(self, text: str) -> set[str]:
        import re

        found: set[str] = set()
        for n in self._names:
            if re.search(rf"\b{re.escape(n)}(?:'s)?\b", text, re.IGNORECASE):
                found.add(n)
        return found


class _FakeRecognizer:
    ready = True

    def __init__(self, names: list[str] | None = None) -> None:
        self.gallery = _FakeGallery(names or ["Colin", "Alice"])
        self.script: list[FaceEventResult] = []
        self.calls: list[int] = []

    async def analyze_frames(self, frames):
        self.calls.append(len(frames))
        return self.script.pop(0) if self.script else FaceEventResult(frames_scanned=len(frames))


class _FakeLpr:
    last_error: str | None = None

    def __init__(self) -> None:
        self.script: list[PlateEventResult] = []

    async def analyze_frames(self, frames):
        return self.script.pop(0) if self.script else PlateEventResult(frames_scanned=len(frames))


class _ScriptedVision:
    enabled = True

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.script: list[VisionResult] = []

    async def describe(
        self,
        images,
        *,
        frame_offsets_s=None,
        hint="",
        summary_only=False,
        people=None,
        focus_objects=None,
        motion_note="",
    ):
        self.calls.append(
            {
                "hint": hint,
                "people": list(people or []),
                "focus_objects": list(focus_objects or []),
                "summary": summary_only,
                "motion_note": motion_note,
                "frame_offsets_s": frame_offsets_s,
            }
        )
        if self.script:
            return self.script.pop(0)
        return VisionResult(description="Generic scene.", tags=[], attributes={})


class _ScriptedEmbedder:
    """Returns per-(camera, crop_index) or per-region scripted embeddings."""

    def __init__(self) -> None:
        self.by_key: dict[tuple[str, int], list[float]] = {}
        self.by_camera: dict[str, list[list[float]]] = {}
        self.current_camera = ""
        self._call_idx: dict[str, int] = {}

    async def embed_image_crops(self, image_bytes: bytes, regions):
        cam = self.current_camera
        out: list[list[float]] = []
        seq = self.by_camera.get(cam)
        for _region in regions:
            idx = self._call_idx.get(cam, 0)
            self._call_idx[cam] = idx + 1
            if (cam, idx) in self.by_key:
                out.append(self.by_key[(cam, idx)])
            elif seq:
                out.append(seq[min(idx, len(seq) - 1)])
            else:
                out.append(_vec({0: 1.0}))
        return out

    async def embed_text(self, text: str) -> list[float]:
        return _vec({0: 1.0})


class _FakeNotifier:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    async def notify(self, **kwargs):
        self.calls.append(kwargs)


def _make_worker(
    tmp_path: Path,
    *,
    cameras: dict[str, CameraContextConfig] | None = None,
    faces_enabled: bool = True,
    lpr_enabled: bool = False,
    clip_enabled: bool = True,
    vehicles: dict[str, str] | None = None,
):
    cfg = Config(state_dir=tmp_path / "state")
    cfg.vision.cross_camera_context_seconds = 90
    cfg.vision.cross_camera_min_similarity = 0.62
    cfg.vision.cross_camera_relaxed_similarity = 0.35
    cfg.vision.cross_camera_max_sightings = 3
    cfg.faces.enabled = faces_enabled
    cfg.faces.propagate = True
    cfg.faces.propagation_seconds = 90
    cfg.faces.propagation_min_similarity = 0.85
    cfg.faces.propagation_min_margin = 0.05
    cfg.faces.propagation_companion_min_similarity = 0.40
    cfg.embeddings.enabled = clip_enabled
    cfg.embeddings.backend = "clip" if clip_enabled else "ollama"
    cfg.lpr.enabled = lpr_enabled
    cfg.cameras = cameras or {
        "cam_gate": CameraContextConfig(name="Gate", hint="Top is street, bottom leads to house."),
        "cam_front": CameraContextConfig(name="Front Yard (Nest)", hint="Driveway leads to garage."),
        "cam_garage": CameraContextConfig(name="Garage", hint="Interior garage facing bay door."),
        "cam_back": CameraContextConfig(name="Backyard"),
        "cam_door": CameraContextConfig(name="Front Door"),
        "cam_coop": CameraContextConfig(name="Coop"),
    }
    if vehicles:
        cfg.vehicles = vehicles
    cfg.resolve_defaults()

    recognizer = _FakeRecognizer() if faces_enabled else None
    lpr = _FakeLpr() if lpr_enabled else None
    vision = _ScriptedVision()
    embedder = _ScriptedEmbedder()
    notifier = _FakeNotifier()
    worker = WorkerService(
        cfg,
        DeviceStateStore(cfg.state_dir),
        vision,  # type: ignore[arg-type]
        embedder,  # type: ignore[arg-type]
        RamTagVocabulary(),
        notifier,  # type: ignore[arg-type]
        client_ssl_context=None,  # type: ignore[arg-type]
        media_fingerprint="",
        faces=recognizer,  # type: ignore[arg-type]
        lpr=lpr,  # type: ignore[arg-type]
    )
    posted: list[dict[str, Any]] = []

    async def fake_fetch(url: str) -> bytes:
        return b"mp4"

    async def fake_extract(mp4: bytes, offset: float, *, max_side: int | None = None) -> bytes:
        buf = io.BytesIO()
        Image.new("RGB", (64, 48)).save(buf, format="JPEG")
        return buf.getvalue()

    async def fake_post(url: str, payload: dict[str, Any], images=None, extra_json_parts=None):
        posted.append(payload)

    worker._fetch_bytes = fake_fetch  # type: ignore[method-assign]
    worker._extract_frame = fake_extract  # type: ignore[method-assign]
    worker._post_ram_callback = fake_post  # type: ignore[method-assign]
    return worker, recognizer, lpr, vision, embedder, notifier, posted


def _job(
    camera: str,
    event: str,
    start: int,
    *,
    duration: int = 6000,
    thumb_meta: list[dict[str, Any]] | None = None,
    vehicle_meta: list[dict[str, Any]] | None = None,
    person_meta: list[dict[str, Any]] | None = None,
    face_meta: list[dict[str, Any]] | None = None,
    roi_meta: list[dict[str, Any]] | None = None,
) -> _QueuedJob:
    body: dict[str, Any] = {
        "camera": camera,
        "event": event,
        "start": start,
        "end": start + duration,
        "keyMoments": [start + duration // 2],
        "reqUrl": f"/internal/aiprocessors/video/export?camera={camera}&start={start}&end={start + duration}&format=ubv",
    }
    if thumb_meta is not None:
        body["thumbnailMeta"] = thumb_meta
    if vehicle_meta is not None:
        body["vehicleMeta"] = vehicle_meta
    if person_meta is not None:
        body["personMeta"] = person_meta
    if face_meta is not None:
        body["faceMeta"] = face_meta
    if roi_meta is not None:
        body["roiMeta"] = roi_meta
    return _QueuedJob(2, 0, "recognizeKeyFrames", body, "https://h/res", 0.0, 1e12)


# ---------------------------------------------------------------------------
# Config validation & helper unit tests
# ---------------------------------------------------------------------------


def test_cross_camera_config_env_and_validation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    yml = tmp_path / "cfg.yaml"
    yml.write_text(
        f"state_dir: {tmp_path}\n"
        "device:\n  advertise_ip: 127.0.0.1\n"
        "cameras:\n"
        "  AA:BB:CC:DD:EE:FF:\n"
        "    name: Gate\n"
        "    hint: Top is street.\n"
        "vision:\n"
        "  cross_camera_relaxed_similarity: 0.42\n"
        "  cross_camera_max_sightings: 4\n"
        "faces:\n"
        "  propagation_companion_min_similarity: 0.45\n",
        encoding="utf-8",
    )
    loaded = load_config(yml)
    assert loaded.vision.cross_camera_relaxed_similarity == pytest.approx(0.42)
    assert loaded.vision.cross_camera_max_sightings == 4
    assert loaded.faces.propagation_companion_min_similarity == pytest.approx(0.45)

    # _camera_hint normalizes MAC separators/case just like _camera_label
    worker = WorkerService(
        loaded,
        DeviceStateStore(loaded.state_dir),
        vision=None,  # type: ignore[arg-type]
        embedder=None,  # type: ignore[arg-type]
        vocab=RamTagVocabulary(),
        notifier=EventNotifier(loaded.notifier),
        client_ssl_context=None,  # type: ignore[arg-type]
        media_fingerprint="",
    )
    assert "Camera layout (Gate): Top is street." == worker._camera_hint("aabbccddeeff")

    monkeypatch.setenv("KEYSTONE_VISION_CROSS_CAMERA_RELAXED_SIMILARITY", "0.38")
    monkeypatch.setenv("KEYSTONE_VISION_CROSS_CAMERA_MAX_SIGHTINGS", "5")
    monkeypatch.setenv("KEYSTONE_FACES_PROPAGATE", "false")
    monkeypatch.setenv("KEYSTONE_FACES_PROPAGATION_SECONDS", "120")
    monkeypatch.setenv("KEYSTONE_FACES_PROPAGATION_MIN_SIMILARITY", "0.88")
    monkeypatch.setenv("KEYSTONE_FACES_PROPAGATION_COMPANION_MIN_SIMILARITY", "0.50")
    env_cfg = load_config(yml)
    assert env_cfg.vision.cross_camera_relaxed_similarity == pytest.approx(0.38)
    assert env_cfg.vision.cross_camera_max_sightings == 5
    assert env_cfg.faces.propagate is False
    assert env_cfg.faces.propagation_seconds == 120
    assert env_cfg.faces.propagation_min_similarity == pytest.approx(0.88)
    assert env_cfg.faces.propagation_companion_min_similarity == pytest.approx(0.50)

    bad = Config(state_dir=tmp_path)
    bad.vision.cross_camera_max_sightings = 0
    with pytest.raises(ValueError, match="cross_camera_max_sightings"):
        bad.resolve_defaults()

    bad2 = Config(state_dir=tmp_path)
    bad2.vision.cross_camera_relaxed_similarity = 1.5
    with pytest.raises(ValueError, match="cross_camera_relaxed_similarity"):
        bad2.resolve_defaults()


def test_select_diverse_embeddings_preserves_entry_mid_exit():
    v_entry = _vec({0: 1.0})
    v_dup = _vec({0: 0.999, 1: 0.01})
    v_mid1 = _vec({0: 0.7, 1: 0.7})
    v_mid2 = _vec({1: 1.0})
    v_mid3 = _vec({1: 0.7, 2: 0.7})
    v_exit = _vec({2: 1.0})
    selected = _select_diverse_embeddings([v_entry, v_dup, v_mid1, v_mid2, v_mid3, v_exit], max_count=4)
    assert len(selected) == 4
    assert selected[0] == v_entry
    assert selected[-1] == v_exit


# ---------------------------------------------------------------------------
# End-to-end Gate -> Front Yard -> Garage scenario (vehicle + person)
# ---------------------------------------------------------------------------


async def test_gate_to_front_yard_to_garage_flows_tesla_and_colin_across_front_to_rear(tmp_path: Path):
    """Reproduces the real Gate -> Front Yard (Nest) -> Garage sequence:
    - Gate: Colin recognized through windshield (faceMeta + vehicle, no person box).
    - Front Yard: vehicle-only, front matches Gate strongly + turning crop via vehicleMeta.
    - Garage: occluded rear view (sim=0.48 against Front Yard, 0.30 against Gate) + 1 person.
    Both the chronological white Tesla Model 3 context AND Colin's identity flow into Garage.
    """
    worker, recognizer, _lpr, vision, embedder, notifier, posted = _make_worker(tmp_path)
    assert recognizer is not None

    front_tesla = _vec({0: 1.0})
    front_yard_early = _cos_vec(0.88, base_axis=0, ortho_axis=1)
    front_yard_turn = _vec({2: 1.0})  # Side/turning angle orthogonal to front!
    garage_rear = _cos_vec(0.48, base_axis=2, ortho_axis=3)  # Moderate cross-view sim vs turning crop
    garage_person = _vec({5: 1.0})

    # 1. Gate at t=0s: Colin recognized by face inside white Tesla Model 3 (no person box!)
    recognizer.script = [_face_result("Colin"), _face_result()]
    embedder.by_camera["cam_gate"] = [front_tesla]
    vision.script.append(
        VisionResult(
            description="Colin sits in white Tesla Model 3, stationary at gate.",
            tags=["white", "tesla", "sedan"],
            attributes={"vehicle_color": "white", "vehicle_make": "Tesla", "vehicle_type": "sedan"},
        )
    )
    embedder.current_camera = "cam_gate"
    await worker._run_recognize_keyframes(
        _job(
            "cam_gate",
            "ev_gate",
            1_000_000,
            duration=8000,
            thumb_meta=[_roi(10, 1_004_000, [450, 200, 350, 320], "vehicle")],
            face_meta=[_roi(11, 1_004_000, [610, 240, 50, 50], "face")],
        )
    )
    assert posted[-1]["description"] == "Colin sits in white Tesla Model 3, stationary at gate."
    # Gate's vehicle sighting carries Colin in structured linked_identities, redacted from description.
    gate_sighting = worker._recent_sightings[-1]
    assert gate_sighting.object_class == "vehicle"
    assert "Colin" not in gate_sighting.description
    assert [i.name for i in gate_sighting.linked_identities] == ["Colin"]

    # 2. Front Yard (Nest) at t=+35s: vehicle-only, early front thumbnail + late turning vehicleMeta
    embedder.by_camera["cam_front"] = [front_yard_early, front_yard_turn]
    vision.script.append(
        VisionResult(
            description="Colin drives white Tesla Model 3 down driveway, turns left, and parks near house.",
            tags=["white", "tesla", "sedan"],
            attributes={"vehicle_color": "white", "vehicle_make": "Tesla", "vehicle_type": "sedan"},
        )
    )
    embedder.current_camera = "cam_front"
    await worker._run_recognize_keyframes(
        _job(
            "cam_front",
            "ev_front",
            1_035_000,
            duration=6000,
            thumb_meta=[_roi(20, 1_037_000, [380, 200, 250, 240], "vehicle")],
            # Extra angle on the later VLM bracket frame (+1s around keyMoment 1_038_000 -> 1_039_000)
            vehicle_meta=[_roi(20, 1_039_000, [200, 250, 260, 240], "vehicle")],
        )
    )
    front_call = vision.calls[-1]
    assert 'Related sighting on Gate' in front_call["hint"]
    assert "white Tesla Model 3" in front_call["hint"]
    assert "Colin" not in front_call["hint"]
    assert len(front_call["people"]) == 1 and front_call["people"][0].startswith("Colin (identified on Gate")
    # Front Yard stored BOTH the early front view and the late turning view in the same episode.
    fy_sighting = worker._recent_sightings[-1]
    assert fy_sighting.episode_id == gate_sighting.episode_id
    assert len(fy_sighting.all_embeddings()) == 2

    # 3. Garage at t=+65s: rear view behind bike (sim=0.48 to Front Yard turn, 0.0 to Gate front) + 1 person
    embedder.by_camera["cam_garage"] = [garage_rear, garage_person]
    vision.script.append(
        VisionResult(
            description="White Tesla Model 3 enters garage, Colin in black shirt stands near driver's side door.",
            tags=["white", "tesla", "sedan", "person"],
            attributes={
                "vehicle_color": "white",
                "vehicle_make": "Tesla",
                "vehicle_type": "sedan",
                "clothing": "black shirt",
            },
        )
    )
    embedder.current_camera = "cam_garage"
    await worker._run_recognize_keyframes(
        _job(
            "cam_garage",
            "ev_garage",
            1_065_000,
            duration=8000,
            thumb_meta=[
                _roi(30, 1_069_000, [280, 320, 180, 160], "vehicle"),
                _roi(31, 1_069_000, [300, 340, 90, 220], "person"),
            ],
        )
    )
    garage_call = vision.calls[-1]
    # Both Gate AND Front Yard appear chronologically in Garage's prompt!
    assert "Related sightings (chronological):" in garage_call["hint"]
    assert garage_call["hint"].index("Gate (") < garage_call["hint"].index("Front Yard (Nest) (")
    assert "white Tesla Model 3" in garage_call["hint"]
    assert "Colin" not in garage_call["hint"]
    # Colin propagated via the matched vehicle episode, attributed back to Gate.
    assert len(garage_call["people"]) == 1
    assert "Colin (identified on Gate" in garage_call["people"][0]
    assert "matching vehicle" in garage_call["people"][0]
    assert notifier.calls[-1]["identities"][0]["name"] == "Colin"
    assert notifier.calls[-1]["identities"][0]["source"] == "propagated"
    assert notifier.calls[-1]["identities"][0]["fromCamera"] == "Gate"
    assert notifier.calls[-1]["identities"][0]["viaClass"] == "vehicle"


async def test_garage_vehicle_only_metadata_still_inherits_timeline_and_driver(tmp_path: Path):
    """Even when Garage metadata tags only `vehicle` (no `person` ROI), the unambiguous
    white Tesla sequence still provides both context and visually-conditional driver identity."""
    worker, recognizer, _lpr, vision, embedder, notifier, _ = _make_worker(tmp_path)
    assert recognizer is not None

    front_vec = _vec({0: 1.0})
    rear_vec = _cos_vec(0.46, base_axis=0, ortho_axis=1)

    recognizer.script = [_face_result("Colin")]
    embedder.by_camera["cam_gate"] = [front_vec]
    vision.script.append(
        VisionResult(
            description="Colin sits in white Tesla Model 3 at gate.",
            tags=["white", "tesla", "sedan"],
        )
    )
    embedder.current_camera = "cam_gate"
    await worker._run_recognize_keyframes(
        _job(
            "cam_gate",
            "ev1",
            1_000_000,
            thumb_meta=[_roi(1, 1_003_000, [300, 200, 300, 250], "vehicle")],
            face_meta=[_roi(2, 1_003_000, [420, 230, 50, 50], "face")],
        )
    )

    embedder.by_camera["cam_garage"] = [rear_vec]
    vision.script.append(
        VisionResult(
            description="White Tesla Model 3 enters garage and Colin stands by driver's door.",
            tags=["white", "tesla", "sedan", "person"],
        )
    )
    embedder.current_camera = "cam_garage"
    await worker._run_recognize_keyframes(
        _job(
            "cam_garage",
            "ev2",
            1_055_000,
            thumb_meta=[_roi(3, 1_058_000, [280, 320, 180, 160], "vehicle")],
        )
    )
    assert "white Tesla Model 3" in vision.calls[-1]["hint"]
    assert len(vision.calls[-1]["people"]) == 1 and "Colin" in vision.calls[-1]["people"][0]
    assert notifier.calls[-1]["identities"][0]["name"] == "Colin"


# ---------------------------------------------------------------------------
# Safety guards: tentative VLM rejection, TTL expiry, competing sightings, strangers
# ---------------------------------------------------------------------------


async def test_tentative_companion_identity_dropped_if_vlm_rejects_visual_match(tmp_path: Path):
    """When a cross-view match (0.40 <= sim < 0.62) is passed tentatively to the VLM and the VLM
    sees a visually inconsistent vehicle (doesn't use the name), it is stripped from identities."""
    worker, recognizer, _lpr, vision, embedder, notifier, _ = _make_worker(tmp_path)
    assert recognizer is not None

    recognizer.script = [_face_result("Colin"), _face_result()]
    embedder.by_camera["cam_gate"] = [_vec({0: 1.0})]
    vision.script.append(
        VisionResult(description="Colin sits in white Tesla Model 3 at gate.", tags=["white", "tesla"])
    )
    embedder.current_camera = "cam_gate"
    await worker._run_recognize_keyframes(
        _job(
            "cam_gate",
            "ev1",
            1_000_000,
            thumb_meta=[
                _roi(1, 1_003_000, [300, 200, 300, 250], "vehicle"),
                _roi(2, 1_003_000, [400, 220, 90, 140], "person"),
            ],
        )
    )

    embedder.by_camera["cam_garage"] = [_cos_vec(0.45, base_axis=0, ortho_axis=1), _vec({6: 1.0})]
    # VLM inspects frames, sees a red pickup truck (not white Tesla), and declines to name Colin.
    vision.script.append(
        VisionResult(
            description="Red pickup truck pulls into garage, person in green jacket exits.",
            tags=["red", "truck", "person"],
        )
    )
    embedder.current_camera = "cam_garage"
    await worker._run_recognize_keyframes(
        _job(
            "cam_garage",
            "ev2",
            1_040_000,
            thumb_meta=[
                _roi(3, 1_043_000, [250, 250, 300, 250], "vehicle"),
                _roi(4, 1_043_000, [300, 300, 90, 200], "person"),
            ],
        )
    )
    # Prompt offered Colin conditionally, VLM rejected it -> final identities must be empty!
    assert len(vision.calls[-1]["people"]) == 1
    assert notifier.calls[-1]["identities"] == []
    assert worker.recent_events[0]["identities"] == []


async def test_chained_propagation_expires_at_origin_ttl(tmp_path: Path):
    """Multi-hop episodes must NEVER extend propagation beyond propagation_seconds from direct recognition."""
    worker, recognizer, _lpr, vision, embedder, notifier, _ = _make_worker(tmp_path)
    assert recognizer is not None

    same_car = _vec({0: 1.0})
    recognizer.script = [_face_result("Colin"), _face_result(), _face_result()]
    for cam in ("cam_gate", "cam_front", "cam_garage", "cam_back"):
        embedder.by_camera[cam] = [same_car, _vec({4: 1.0})]

    # t=0..6s Gate (direct Colin)
    vision.script.append(VisionResult(description="Colin drives white Tesla at gate.", tags=["tesla"]))
    embedder.current_camera = "cam_gate"
    await worker._run_recognize_keyframes(
        _job(
            "cam_gate",
            "ev1",
            1_000_000,
            thumb_meta=[
                _roi(1, 1_003_000, [300, 200, 300, 250], "vehicle"),
                _roi(2, 1_003_000, [400, 220, 90, 140], "person"),
            ],
        )
    )
    # t=50..56s Front Yard (strong match -> carries Gate's origin_ms=1_006_000)
    vision.script.append(VisionResult(description="Colin drives white Tesla down driveway.", tags=["tesla"]))
    embedder.current_camera = "cam_front"
    await worker._run_recognize_keyframes(
        _job(
            "cam_front",
            "ev2",
            1_050_000,
            thumb_meta=[_roi(3, 1_053_000, [300, 200, 300, 250], "vehicle")],
        )
    )
    assert notifier.calls[-1]["identities"][0]["name"] == "Colin"

    # t=110..116s Backyard: only 54s after Front Yard, but 104s (> 90s) after Gate's direct match!
    vision.script.append(VisionResult(description="White Tesla parked.", tags=["tesla"]))
    embedder.current_camera = "cam_back"
    await worker._run_recognize_keyframes(
        _job(
            "cam_back",
            "ev3",
            1_110_000,
            thumb_meta=[
                _roi(4, 1_113_000, [300, 200, 300, 250], "vehicle"),
                _roi(5, 1_113_000, [400, 220, 90, 140], "person"),
            ],
        )
    )
    assert vision.calls[-1]["people"] == []
    assert notifier.calls[-1]["identities"] == []


async def test_competing_vehicle_and_unknown_face_and_multi_subject_block_companion_propagation(
    tmp_path: Path,
):
    worker, recognizer, _lpr, vision, embedder, _notifier, _ = _make_worker(tmp_path)
    assert recognizer is not None

    tesla_vec = _vec({0: 1.0})
    other_car = _vec({1: 1.0})

    # Seed Colin in white Tesla at Gate
    recognizer.script = [_face_result("Colin")]
    embedder.by_camera["cam_gate"] = [tesla_vec]
    vision.script.append(VisionResult(description="Colin sits in white Tesla at gate.", tags=["tesla"]))
    embedder.current_camera = "cam_gate"
    await worker._run_recognize_keyframes(
        _job(
            "cam_gate",
            "ev_gate",
            1_000_000,
            thumb_meta=[_roi(1, 1_003_000, [300, 200, 300, 250], "vehicle")],
            face_meta=[_roi(2, 1_003_000, [420, 230, 50, 50], "face")],
        )
    )

    # 1. Unknown quality face in Garage blocks propagation even at sim=1.0
    recognizer.script = [_face_result(unknown=1)]
    embedder.by_camera["cam_garage"] = [tesla_vec, _vec({4: 1.0})]
    vision.script.append(VisionResult(description="White Tesla enters garage, person exits.", tags=["tesla"]))
    embedder.current_camera = "cam_garage"
    await worker._run_recognize_keyframes(
        _job(
            "cam_garage",
            "ev_unknown_face",
            1_020_000,
            thumb_meta=[
                _roi(10, 1_023_000, [300, 200, 300, 250], "vehicle"),
                _roi(11, 1_023_000, [400, 220, 90, 140], "person"),
            ],
        )
    )
    assert vision.calls[-1]["people"] == []

    # 2. Two people in receiving camera blocks propagation
    recognizer.script = [_face_result()]
    embedder.by_camera["cam_door"] = [tesla_vec, _vec({4: 1.0}), _vec({5: 1.0})]
    vision.script.append(VisionResult(description="Two people exit white Tesla.", tags=["tesla", "person"]))
    embedder.current_camera = "cam_door"
    await worker._run_recognize_keyframes(
        _job(
            "cam_door",
            "ev_two_people",
            1_025_000,
            thumb_meta=[
                _roi(20, 1_028_000, [300, 200, 300, 250], "vehicle"),
                _roi(21, 1_028_000, [400, 220, 90, 140], "person"),
                _roi(22, 1_028_000, [520, 220, 90, 140], "person"),
            ],
        )
    )
    assert vision.calls[-1]["people"] == []

    # 3. Record a second unrelated vehicle on Front Yard (cross_view < 0.62 -> NEW episode!)
    embedder.by_camera["cam_front"] = [_cos_vec(0.38, base_axis=0, ortho_axis=1)]
    vision.script.append(VisionResult(description="Silver Honda Civic drives past.", tags=["car"]))
    embedder.current_camera = "cam_front"
    await worker._run_recognize_keyframes(
        _job(
            "cam_front",
            "ev_civic",
            1_030_000,
            thumb_meta=[_roi(30, 1_033_000, [300, 200, 300, 250], "vehicle")],
        )
    )
    # Weak cross_view sighting must NOT merge into Gate's episode
    assert worker._recent_sightings[-1].episode_id != worker._recent_sightings[0].episode_id

    # Now with a competing vehicle sighting present, a weak 0.48 match on Backyard is BLOCKED!
    recognizer.script = [_face_result()]
    embedder.by_camera["cam_back"] = [_cos_vec(0.48, base_axis=0, ortho_axis=3), _vec({6: 1.0})]
    vision.script.append(VisionResult(description="White sedan parks, person exits.", tags=["car", "person"]))
    embedder.current_camera = "cam_back"
    await worker._run_recognize_keyframes(
        _job(
            "cam_back",
            "ev_ambig",
            1_040_000,
            thumb_meta=[
                _roi(40, 1_043_000, [300, 200, 300, 250], "vehicle"),
                _roi(41, 1_043_000, [400, 220, 90, 140], "person"),
            ],
        )
    )
    assert vision.calls[-1]["people"] == []

    # 4. Two vehicles in receiving camera also blocks propagation
    recognizer.script = [_face_result()]
    embedder.by_camera["cam_coop"] = [tesla_vec, other_car, _vec({7: 1.0})]
    vision.script.append(VisionResult(description="Two vehicles and a person.", tags=["car", "person"]))
    embedder.current_camera = "cam_coop"
    await worker._run_recognize_keyframes(
        _job(
            "cam_coop",
            "ev_two_cars",
            1_045_000,
            thumb_meta=[
                _roi(50, 1_048_000, [100, 200, 250, 250], "vehicle"),
                _roi(51, 1_048_000, [500, 200, 250, 250], "vehicle"),
                _roi(52, 1_048_000, [400, 220, 90, 140], "person"),
            ],
        )
    )
    assert vision.calls[-1]["people"] == []


# ---------------------------------------------------------------------------
# General non-vehicle flows: animals, person+dog, deliveries/packages, LPR, non-CLIP
# ---------------------------------------------------------------------------


async def test_animal_context_flows_across_three_cameras_into_ir_night_view(tmp_path: Path):
    """Any object class (here: coyote/animal) flows chronologically across cameras even when
    the final night IR camera has low cross-view CLIP similarity (0.40)."""
    worker, _rec, _lpr, vision, embedder, _notifier, _ = _make_worker(tmp_path, faces_enabled=False)

    day_coyote = _vec({0: 1.0})
    front_coyote = _cos_vec(0.82, base_axis=0, ortho_axis=1)
    ir_coyote = _cos_vec(0.42, base_axis=0, ortho_axis=2)

    embedder.by_camera["cam_gate"] = [day_coyote]
    vision.script.append(VisionResult(description="Brown coyote trots past driveway gate.", tags=["coyote", "animal"]))
    embedder.current_camera = "cam_gate"
    await worker._run_recognize_keyframes(
        _job("cam_gate", "ev1", 2_000_000, thumb_meta=[_roi(1, 2_003_000, [200, 400, 160, 140], "animal")])
    )

    embedder.by_camera["cam_front"] = [front_coyote]
    vision.script.append(VisionResult(description="Brown coyote crosses front lawn toward side yard.", tags=["coyote", "animal"]))
    embedder.current_camera = "cam_front"
    await worker._run_recognize_keyframes(
        _job("cam_front", "ev2", 2_020_000, thumb_meta=[_roi(2, 2_023_000, [250, 400, 150, 130], "animal")])
    )

    embedder.by_camera["cam_back"] = [ir_coyote]
    vision.script.append(VisionResult(description="Brown coyote walks across backyard lawn.", tags=["coyote", "animal"]))
    embedder.current_camera = "cam_back"
    await worker._run_recognize_keyframes(
        _job("cam_back", "ev3", 2_045_000, thumb_meta=[_roi(3, 2_048_000, [300, 420, 140, 120], "animal")])
    )

    hint = vision.calls[-1]["hint"]
    assert "Related sightings (chronological):" in hint
    assert hint.index("Gate (") < hint.index("Front Yard (Nest) (")
    assert "Brown coyote trots past driveway gate." in hint
    assert "Brown coyote crosses front lawn toward side yard." in hint


async def test_person_with_dog_propagates_to_person_plus_dog_but_not_dog_alone(tmp_path: Path):
    """Person + animal companion link propagates Colin when Colin walks with the dog,
    but NEVER claims Colin is present when the dog runs to another camera alone."""
    worker, recognizer, _lpr, vision, embedder, notifier, _ = _make_worker(tmp_path)
    assert recognizer is not None

    dog_vec = _vec({0: 1.0})
    dog_side = _cos_vec(0.52, base_axis=0, ortho_axis=1)
    person_front = _vec({3: 1.0})
    person_back = _cos_vec(0.55, base_axis=3, ortho_axis=4)  # Too low for direct 0.85 person CLIP

    recognizer.script = [_face_result("Colin"), _face_result()]
    embedder.by_camera["cam_front"] = [person_front, dog_vec]
    vision.script.append(
        VisionResult(description="Colin walks a golden retriever down the driveway.", tags=["person", "dog"])
    )
    embedder.current_camera = "cam_front"
    await worker._run_recognize_keyframes(
        _job(
            "cam_front",
            "ev1",
            3_000_000,
            thumb_meta=[
                _roi(1, 3_003_000, [200, 200, 140, 340], "person"),
                _roi(2, 3_003_000, [360, 380, 180, 150], "animal"),
            ],
        )
    )

    # Backyard: person from behind + golden retriever -> Colin propagates via animal!
    embedder.by_camera["cam_back"] = [person_back, dog_side]
    vision.script.append(
        VisionResult(description="Colin walks golden retriever across backyard lawn.", tags=["person", "dog"])
    )
    embedder.current_camera = "cam_back"
    await worker._run_recognize_keyframes(
        _job(
            "cam_back",
            "ev2",
            3_025_000,
            thumb_meta=[
                _roi(3, 3_028_000, [220, 200, 140, 340], "person"),
                _roi(4, 3_028_000, [380, 380, 180, 150], "animal"),
            ],
        )
    )
    assert len(vision.calls[-1]["people"]) == 1
    assert "Colin" in vision.calls[-1]["people"][0] and "matching animal" in vision.calls[-1]["people"][0]
    assert notifier.calls[-1]["identities"][0]["viaClass"] == "animal"

    # Coop: golden retriever ALONE (person_trackers == 0) -> gets dog context, NOT Colin!
    embedder.by_camera["cam_coop"] = [dog_vec]
    vision.script.append(VisionResult(description="Golden retriever sniffs near chicken coop.", tags=["dog"]))
    embedder.current_camera = "cam_coop"
    await worker._run_recognize_keyframes(
        _job(
            "cam_coop",
            "ev3",
            3_045_000,
            thumb_meta=[_roi(5, 3_048_000, [300, 360, 180, 160], "animal")],
        )
    )
    assert "golden retriever" in vision.calls[-1]["hint"].lower()
    assert vision.calls[-1]["people"] == []
    assert notifier.calls[-1]["identities"] == []


async def test_delivery_van_bridges_to_courier_and_porch_package(tmp_path: Path):
    """Cross-class delivery continuity: UPS van (vehicle) at Gate bridges to courier+package
    at Front Yard and chronologically carries through to Front Door."""
    worker, _rec, _lpr, vision, embedder, _notifier, _ = _make_worker(tmp_path, faces_enabled=False)

    van_vec = _vec({0: 1.0})
    courier_vec = _vec({2: 1.0})
    box_vec = _vec({4: 1.0})

    # 1. Gate: UPS delivery van (vehicle)
    embedder.by_camera["cam_gate"] = [van_vec]
    vision.script.append(
        VisionResult(
            description="Brown UPS delivery van stops at driveway gate.",
            tags=["brown", "ups", "van", "delivery"],
            attributes={"vehicle_color": "brown", "vehicle_type": "van", "carrier": "UPS"},
        )
    )
    embedder.current_camera = "cam_gate"
    await worker._run_recognize_keyframes(
        _job("cam_gate", "ev_van", 4_000_000, thumb_meta=[_roi(1, 4_003_000, [200, 200, 400, 300], "vehicle")])
    )

    # 2. Front Yard: courier + cardboard box (orthogonal CLIP to van, bridged via carrier+package!)
    embedder.by_camera["cam_front"] = [courier_vec, box_vec]
    vision.script.append(
        VisionResult(
            description="UPS driver in brown uniform carries cardboard box toward house.",
            tags=["person", "package", "ups", "delivery"],
            attributes={"clothing": "brown uniform", "carrier": "UPS"},
        )
    )
    embedder.current_camera = "cam_front"
    await worker._run_recognize_keyframes(
        _job(
            "cam_front",
            "ev_courier",
            4_020_000,
            thumb_meta=[
                _roi(2, 4_023_000, [300, 200, 140, 340], "person"),
                _roi(3, 4_023_000, [340, 340, 100, 100], "package"),
            ],
        )
    )
    assert "Brown UPS delivery van stops at driveway gate." in vision.calls[-1]["hint"]

    # 3. Front Door: top-down package drop -> sees Gate (UPS van) AND Front Yard chronologically!
    embedder.by_camera["cam_door"] = [_cos_vec(0.75, base_axis=2, ortho_axis=5), _cos_vec(0.72, base_axis=4, ortho_axis=6)]
    vision.script.append(
        VisionResult(description="UPS driver places cardboard package on front porch.", tags=["person", "package"])
    )
    embedder.current_camera = "cam_door"
    await worker._run_recognize_keyframes(
        _job(
            "cam_door",
            "ev_door",
            4_035_000,
            thumb_meta=[
                _roi(4, 4_038_000, [320, 200, 160, 320], "person"),
                _roi(5, 4_038_000, [350, 420, 110, 110], "package"),
            ],
        )
    )
    door_hint = vision.calls[-1]["hint"]
    assert "Related sightings (chronological):" in door_hint
    assert door_hint.index("Gate (") < door_hint.index("Front Yard (Nest) (")
    assert "Brown UPS delivery van" in door_hint


async def test_lpr_vehicle_identity_propagates_to_matching_vehicle_but_never_to_person_only_camera(
    tmp_path: Path,
):
    worker, _rec, lpr, vision, embedder, notifier, _ = _make_worker(
        tmp_path,
        faces_enabled=False,
        lpr_enabled=True,
        vehicles={"8ABC123": "Colin's white Tesla Model 3"},
    )
    assert lpr is not None

    tesla_vec = _vec({0: 1.0})
    lpr.script = [
        PlateEventResult(
            plates=[
                PlateDetection(
                    text="8ABC123",
                    confidence=0.94,
                    det_score=0.91,
                    box_norm=(0.4, 0.5, 0.5, 0.55),
                    box_1000=(400, 500, 100, 50),
                    vehicle_tracker_id=1,
                )
            ],
            frames_scanned=1,
            detections=1,
        ),
        PlateEventResult(frames_scanned=1),
    ]
    embedder.by_camera["cam_gate"] = [tesla_vec]
    vision.script.append(
        VisionResult(description="Colin's white Tesla Model 3 enters gate.", tags=["white", "tesla"])
    )
    embedder.current_camera = "cam_gate"
    await worker._run_recognize_keyframes(
        _job("cam_gate", "ev1", 5_000_000, thumb_meta=[_roi(1, 5_003_000, [300, 200, 300, 250], "vehicle")])
    )

    # Front Yard: plate unreadable, vehicle matches -> propagates vehicle identity!
    embedder.by_camera["cam_front"] = [_cos_vec(0.80, base_axis=0, ortho_axis=1)]
    vision.script.append(
        VisionResult(description="Colin's white Tesla Model 3 drives down driveway.", tags=["white", "tesla"])
    )
    embedder.current_camera = "cam_front"
    await worker._run_recognize_keyframes(
        _job("cam_front", "ev2", 5_025_000, thumb_meta=[_roi(2, 5_028_000, [300, 200, 300, 250], "vehicle")])
    )
    assert len(vision.calls[-1]["people"]) == 1
    assert "Colin's white Tesla Model 3" in vision.calls[-1]["people"][0]
    assert notifier.calls[-1]["identities"][0]["kind"] == "vehicle"
    assert notifier.calls[-1]["identities"][0]["source"] == "propagated"
    assert notifier.calls[-1]["identities"][0]["plate"] == "8ABC123"

    # Front Door: person ONLY (no vehicle) -> must NEVER inherit the vehicle name!
    embedder.by_camera["cam_door"] = [tesla_vec]
    vision.script.append(VisionResult(description="Person approaches front door.", tags=["person"]))
    embedder.current_camera = "cam_door"
    await worker._run_recognize_keyframes(
        _job("cam_door", "ev3", 5_040_000, thumb_meta=[_roi(3, 5_043_000, [300, 200, 140, 320], "person")])
    )
    assert vision.calls[-1]["people"] == []


async def test_temporal_cross_camera_context_works_when_clip_is_disabled(tmp_path: Path):
    """When CLIP embeddings are disabled (or ollama text backend), recent same-class sightings
    still flow across cameras chronologically."""
    worker, _rec, _lpr, vision, _embedder, _notifier, _ = _make_worker(
        tmp_path, faces_enabled=False, clip_enabled=False
    )

    vision.script.append(
        VisionResult(description="White Tesla Model 3 turns through gate.", tags=["white", "tesla"])
    )
    await worker._run_recognize_keyframes(
        _job("cam_gate", "ev1", 6_000_000, thumb_meta=[_roi(1, 6_003_000, [300, 200, 300, 250], "vehicle")])
    )

    vision.script.append(
        VisionResult(description="White Tesla Model 3 enters garage.", tags=["white", "tesla"])
    )
    await worker._run_recognize_keyframes(
        _job("cam_garage", "ev2", 6_035_000, thumb_meta=[_roi(2, 6_038_000, [280, 320, 180, 160], "vehicle")])
    )
    assert 'Related sighting on Gate (35s earlier): "White Tesla Model 3 turns through gate."' in vision.calls[-1]["hint"]

    # Unrelated class (animal) on Backyard must NOT receive Gate's vehicle sighting
    vision.script.append(VisionResult(description="Cat crosses patio.", tags=["cat", "animal"]))
    await worker._run_recognize_keyframes(
        _job("cam_back", "ev3", 6_045_000, thumb_meta=[_roi(3, 6_048_000, [300, 300, 120, 120], "animal")])
    )
    assert "White Tesla" not in vision.calls[-1]["hint"]


async def test_person_multiview_late_crop_propagates_when_early_front_crop_differs(tmp_path: Path):
    """Storing multiple viewpoints per sighting lets Doorbell's late exit/back view match
    Hallway's back view even when Doorbell's earliest front crop was orthogonal."""
    worker, recognizer, _lpr, vision, embedder, notifier, _ = _make_worker(tmp_path)
    assert recognizer is not None

    front_person = _vec({0: 1.0})
    back_person = _vec({2: 1.0})

    recognizer.script = [_face_result("Colin"), _face_result()]
    embedder.by_camera["cam_door"] = [front_person, back_person]
    vision.script.append(VisionResult(description="Colin walks past front door.", tags=["person"]))
    embedder.current_camera = "cam_door"
    await worker._run_recognize_keyframes(
        _job(
            "cam_door",
            "ev_door",
            7_000_000,
            duration=6000,
            thumb_meta=[
                _roi(1, 7_001_000, [300, 200, 140, 340], "person", conf=0.95),
                _roi(1, 7_005_000, [320, 200, 140, 340], "person", conf=0.92),
            ],
        )
    )
    assert len(worker._recent_sightings[-1].all_embeddings()) == 2

    embedder.by_camera["cam_back"] = [_cos_vec(0.91, base_axis=2, ortho_axis=3)]
    vision.script.append(VisionResult(description="Colin walks away down hallway.", tags=["person"]))
    embedder.current_camera = "cam_back"
    await worker._run_recognize_keyframes(
        _job("cam_back", "ev_hall", 7_020_000, thumb_meta=[_roi(2, 7_023_000, [300, 200, 140, 340], "person")])
    )
    assert len(vision.calls[-1]["people"]) == 1
    assert vision.calls[-1]["people"][0].startswith("Colin (identified by face on Front Door")
    assert notifier.calls[-1]["identities"][0]["source"] == "propagated"


async def test_episode_expansion_keeps_class_relevant_hops_out_of_unrelated_cameras(tmp_path: Path):
    """When Gate (vehicle+person) -> Front Yard (vehicle-only) share an episode and an indoor
    camera sees ONLY a person matching Gate's person, episode expansion does not pull Front
    Yard's vehicle-only outdoor caption into the indoor person camera."""
    worker, recognizer, _lpr, vision, embedder, _notifier, _ = _make_worker(tmp_path)
    assert recognizer is not None

    car_vec = _vec({0: 1.0})
    person_vec = _vec({3: 1.0})

    recognizer.script = [_face_result("Colin"), _face_result()]
    embedder.by_camera["cam_gate"] = [car_vec, person_vec]
    vision.script.append(
        VisionResult(description="Colin stands beside white Tesla Model 3 at gate.", tags=["tesla", "person"])
    )
    embedder.current_camera = "cam_gate"
    await worker._run_recognize_keyframes(
        _job(
            "cam_gate",
            "ev_g",
            8_000_000,
            thumb_meta=[
                _roi(1, 8_003_000, [200, 200, 350, 250], "vehicle"),
                _roi(2, 8_003_000, [560, 200, 120, 320], "person"),
            ],
        )
    )

    embedder.by_camera["cam_front"] = [car_vec]
    vision.script.append(
        VisionResult(description="White Tesla Model 3 parked stationary on driveway.", tags=["tesla"])
    )
    embedder.current_camera = "cam_front"
    await worker._run_recognize_keyframes(
        _job("cam_front", "ev_f", 8_020_000, thumb_meta=[_roi(3, 8_023_000, [200, 200, 350, 250], "vehicle")])
    )

    embedder.by_camera["cam_door"] = [_cos_vec(0.70, base_axis=3, ortho_axis=4)]
    vision.script.append(VisionResult(description="Person in black shirt enters doorway.", tags=["person"]))
    embedder.current_camera = "cam_door"
    await worker._run_recognize_keyframes(
        _job("cam_door", "ev_d", 8_035_000, thumb_meta=[_roi(4, 8_038_000, [300, 200, 140, 340], "person")])
    )
    hint = vision.calls[-1]["hint"]
    assert "Gate (" in hint
    assert "parked stationary on driveway" not in hint


def test_identity_prompt_labels_and_vlm_corroboration_guidance():
    from keystone.vlm import _SUMMARY_SYSTEM_PROMPT, DEFAULT_SYSTEM_PROMPT

    comp_person = Identity(
        name="Colin",
        source="propagated",
        similarity=0.52,
        from_camera="Gate",
        seconds_ago=65,
        kind="person",
        via_class="vehicle",
        tentative=True,
    )
    assert comp_person.to_dict()["viaClass"] == "vehicle"
    assert "tentative" not in comp_person.to_dict()
    assert "matching vehicle" in comp_person.prompt_label()
    assert "ONLY if" in comp_person.prompt_label()

    prop_vehicle = Identity(
        name="Colin's white Tesla Model 3",
        source="propagated",
        similarity=0.81,
        from_camera="Gate",
        seconds_ago=30,
        kind="vehicle",
        plate="8ABC123",
        via_class="vehicle",
    )
    assert "plate 8ABC123" in prop_vehicle.prompt_label()
    assert "vehicle identified on Gate 30s earlier" in prop_vehicle.prompt_label()

    assert "vehicle make/model, carrier, clothing, species" in DEFAULT_SYSTEM_PROMPT
    assert "vehicle make/model, carrier, clothing, species" in _SUMMARY_SYSTEM_PROMPT


# ---------------------------------------------------------------------------
# Regression tests for independent review findings
# ---------------------------------------------------------------------------


async def test_pedestrian_walking_past_parked_car_is_not_linked_as_driver(tmp_path: Path):
    """Finding 1: A pedestrian walking past or standing beside a car must never be linked as its driver."""
    for source_desc in (
        "Colin walks past parked white sedan on driveway.",
        "Colin stands beside white sedan on driveway.",
    ):
        worker, recognizer, _lpr, vision, embedder, notifier, _ = _make_worker(tmp_path)
        assert recognizer is not None

        car_vec = _vec({0: 1.0})
        person_vec = _vec({3: 1.0})
        recognizer.script = [_face_result("Colin"), _face_result()]
        embedder.by_camera["cam_front"] = [car_vec, person_vec]
        vision.script.append(
            VisionResult(
                description=source_desc,
                tags=["person", "white", "sedan"],
            )
        )
        embedder.current_camera = "cam_front"
        await worker._run_recognize_keyframes(
            _job(
                "cam_front",
                "ev_walk",
                9_000_000,
                thumb_meta=[
                    _roi(1, 9_003_000, [500, 300, 350, 260], "vehicle"),
                    _roi(2, 9_003_000, [100, 200, 120, 340], "person"),
                ],
            )
        )

        # Later, that white sedan drives through the gate (vehicle-only) -> must NOT name Colin!
        embedder.by_camera["cam_gate"] = [car_vec]
        vision.script.append(
            VisionResult(description="White sedan drives out through gate.", tags=["white", "sedan"])
        )
        embedder.current_camera = "cam_gate"
        await worker._run_recognize_keyframes(
            _job("cam_gate", "ev_drive", 9_030_000, thumb_meta=[_roi(3, 9_033_000, [300, 200, 300, 250], "vehicle")])
        )
        assert vision.calls[-1]["people"] == []
        assert notifier.calls[-1]["identities"] == []


async def test_same_episode_conflicting_plate_reads_still_enforce_margin(tmp_path: Path):
    """Finding 2: Two vehicles with different directly read plates must compete even if visually similar."""
    worker, _rec, lpr, vision, embedder, notifier, _ = _make_worker(
        tmp_path,
        faces_enabled=False,
        lpr_enabled=True,
        vehicles={"PLATEA1": "Car A", "PLATEB2": "Car B"},
    )
    assert lpr is not None

    v_a = _cos_vec(0.990, base_axis=0, ortho_axis=1)
    v_b = _cos_vec(0.985, base_axis=0, ortho_axis=2)
    v_query = _vec({0: 1.0})

    def _plate_res(text: str) -> PlateEventResult:
        return PlateEventResult(
            plates=[
                PlateDetection(
                    text=text,
                    confidence=0.95,
                    det_score=0.92,
                    box_norm=(0.4, 0.5, 0.5, 0.55),
                    box_1000=(400, 500, 100, 50),
                    vehicle_tracker_id=1,
                )
            ],
            frames_scanned=1,
            detections=1,
        )

    lpr.script = [_plate_res("PLATEA1"), _plate_res("PLATEB2"), PlateEventResult(frames_scanned=1)]

    embedder.by_camera["cam_gate"] = [v_a]
    vision.script.append(VisionResult(description="Car A enters gate.", tags=["car"]))
    embedder.current_camera = "cam_gate"
    await worker._run_recognize_keyframes(
        _job("cam_gate", "ev_a", 10_000_000, thumb_meta=[_roi(1, 10_003_000, [300, 200, 300, 250], "vehicle")])
    )

    embedder.by_camera["cam_front"] = [v_b]
    vision.script.append(VisionResult(description="Car B enters driveway.", tags=["car"]))
    embedder.current_camera = "cam_front"
    await worker._run_recognize_keyframes(
        _job("cam_front", "ev_b", 10_010_000, thumb_meta=[_roi(2, 10_013_000, [300, 200, 300, 250], "vehicle")])
    )
    # Even if forced into the same episode, different plates must still compete against margin 0.05
    worker._recent_sightings[-1].episode_id = worker._recent_sightings[-2].episode_id

    embedder.by_camera["cam_garage"] = [v_query]
    vision.script.append(VisionResult(description="White sedan enters garage.", tags=["car"]))
    embedder.current_camera = "cam_garage"
    await worker._run_recognize_keyframes(
        _job("cam_garage", "ev_c", 10_020_000, thumb_meta=[_roi(3, 10_023_000, [300, 200, 300, 250], "vehicle")])
    )
    assert vision.calls[-1]["people"] == []
    assert notifier.calls[-1]["identities"] == []


async def test_vehicle_only_event_scans_driver_face_before_inheriting_person_name(tmp_path: Path):
    """Finding 3: A vehicle-only event must scan decoded frames for a conflicting driver face
    before inheriting a person's name from an earlier camera."""
    worker, recognizer, _lpr, vision, embedder, notifier, _ = _make_worker(tmp_path)
    assert recognizer is not None

    car_vec = _vec({0: 1.0})

    # Gate: Colin sits in white Tesla
    recognizer.script = [_face_result("Colin"), _face_result(unknown=1), _face_result("Alice")]
    embedder.by_camera["cam_gate"] = [car_vec]
    vision.script.append(VisionResult(description="Colin sits in white Tesla at gate.", tags=["tesla"]))
    embedder.current_camera = "cam_gate"
    await worker._run_recognize_keyframes(
        _job(
            "cam_gate",
            "ev_g",
            11_000_000,
            thumb_meta=[_roi(1, 11_003_000, [300, 200, 300, 250], "vehicle")],
            face_meta=[_roi(2, 11_003_000, [420, 230, 50, 50], "face")],
        )
    )

    # Front Yard (vehicle-only metadata!): stranger's clear face visible behind windshield -> BLOCKS Colin!
    embedder.by_camera["cam_front"] = [car_vec]
    vision.script.append(VisionResult(description="White Tesla drives down driveway.", tags=["tesla"]))
    embedder.current_camera = "cam_front"
    await worker._run_recognize_keyframes(
        _job("cam_front", "ev_f_unknown", 11_020_000, thumb_meta=[_roi(3, 11_023_000, [300, 200, 300, 250], "vehicle")])
    )
    assert vision.calls[-1]["people"] == []
    assert notifier.calls[-1]["identities"] == []

    # Garage (vehicle-only metadata!): Alice's face detected inside car -> supersedes Colin with Alice!
    embedder.by_camera["cam_garage"] = [car_vec]
    vision.script.append(VisionResult(description="Alice drives white Tesla into garage.", tags=["tesla"]))
    embedder.current_camera = "cam_garage"
    await worker._run_recognize_keyframes(
        _job("cam_garage", "ev_g_alice", 11_035_000, thumb_meta=[_roi(4, 11_038_000, [300, 200, 300, 250], "vehicle")])
    )
    assert vision.calls[-1]["people"] == ["Alice (identified by face recognition)"]
    assert notifier.calls[-1]["identities"][0]["name"] == "Alice"
    assert notifier.calls[-1]["identities"][0]["source"] == "face"


async def test_fresh_plate_read_does_not_extend_inherited_person_expiry(tmp_path: Path):
    """Finding 4: Direct plate recognition on hop 2 must NOT reset the inherited person's expiry."""
    worker, recognizer, lpr, vision, embedder, notifier, _ = _make_worker(
        tmp_path,
        faces_enabled=True,
        lpr_enabled=True,
        vehicles={"8ABC123": "White Tesla"},
    )
    assert recognizer is not None and lpr is not None

    car_vec = _vec({0: 1.0})
    recognizer.script = [_face_result("Colin"), _face_result(), _face_result()]
    lpr.script = [
        PlateEventResult(frames_scanned=1),
        PlateEventResult(
            plates=[
                PlateDetection(
                    text="8ABC123",
                    confidence=0.95,
                    det_score=0.92,
                    box_norm=(0.4, 0.5, 0.5, 0.55),
                    box_1000=(400, 500, 100, 50),
                    vehicle_tracker_id=3,
                )
            ],
            frames_scanned=1,
            detections=1,
        ),
        PlateEventResult(frames_scanned=1),
    ]

    # t=0..6s Gate: direct Colin face match (no plate)
    embedder.by_camera["cam_gate"] = [car_vec]
    vision.script.append(VisionResult(description="Colin sits in white Tesla at gate.", tags=["tesla"]))
    embedder.current_camera = "cam_gate"
    await worker._run_recognize_keyframes(
        _job(
            "cam_gate",
            "ev_1",
            12_000_000,
            thumb_meta=[_roi(1, 12_003_000, [300, 200, 300, 250], "vehicle")],
            face_meta=[_roi(2, 12_003_000, [420, 230, 50, 50], "face")],
        )
    )

    # t=50..56s Front Yard: inherits Colin + directly reads plate 8ABC123
    embedder.by_camera["cam_front"] = [car_vec]
    vision.script.append(VisionResult(description="Colin drives White Tesla down driveway.", tags=["tesla"]))
    embedder.current_camera = "cam_front"
    await worker._run_recognize_keyframes(
        _job("cam_front", "ev_2", 12_050_000, thumb_meta=[_roi(3, 12_053_000, [300, 200, 300, 250], "vehicle")])
    )
    assert {i["name"] for i in notifier.calls[-1]["identities"]} == {"Colin", "White Tesla"}

    # t=110..116s Garage: 54s after Front Yard's plate read (still valid for vehicle),
    # but 104s (> 90s) after Gate's direct face match (EXPIRED for Colin!).
    embedder.by_camera["cam_garage"] = [car_vec, _vec({5: 1.0})]
    vision.script.append(VisionResult(description="White Tesla enters garage, person exits.", tags=["tesla"]))
    embedder.current_camera = "cam_garage"
    await worker._run_recognize_keyframes(
        _job(
            "cam_garage",
            "ev_3",
            12_110_000,
            thumb_meta=[
                _roi(4, 12_113_000, [300, 200, 300, 250], "vehicle"),
                _roi(5, 12_113_000, [400, 220, 90, 140], "person"),
            ],
        )
    )
    assert all("Colin" not in p for p in vision.calls[-1]["people"])
    assert any("White Tesla" in p for p in vision.calls[-1]["people"])
    assert [i["name"] for i in notifier.calls[-1]["identities"]] == ["White Tesla"]


async def test_lpr_vehicle_nickname_redacted_from_free_text_context_when_propagation_disabled(
    tmp_path: Path,
):
    """Finding 5: LPR vehicle nicknames must never leak via free-text cross-camera context
    when propagation is disabled or similarity is below identity threshold."""
    worker, _rec, lpr, vision, embedder, notifier, _ = _make_worker(
        tmp_path,
        faces_enabled=False,
        lpr_enabled=True,
        vehicles={"8ABC123": "Alice's white sedan"},
    )
    assert lpr is not None
    worker.config.faces.propagate = False

    lpr.script = [
        PlateEventResult(
            plates=[
                PlateDetection(
                    text="8ABC123",
                    confidence=0.95,
                    det_score=0.92,
                    box_norm=(0.4, 0.5, 0.5, 0.55),
                    box_1000=(400, 500, 100, 50),
                    vehicle_tracker_id=1,
                )
            ],
            frames_scanned=1,
            detections=1,
        ),
        PlateEventResult(frames_scanned=1),
    ]
    embedder.by_camera["cam_gate"] = [_vec({0: 1.0})]
    vision.script.append(VisionResult(description="Alice's white sedan enters gate.", tags=["sedan"]))
    embedder.current_camera = "cam_gate"
    await worker._run_recognize_keyframes(
        _job("cam_gate", "ev_1", 13_000_000, thumb_meta=[_roi(1, 13_003_000, [300, 200, 300, 250], "vehicle")])
    )

    embedder.by_camera["cam_garage"] = [_cos_vec(0.37, base_axis=0, ortho_axis=1)]
    vision.script.append(VisionResult(description="White sedan enters garage.", tags=["sedan"]))
    embedder.current_camera = "cam_garage"
    await worker._run_recognize_keyframes(
        _job("cam_garage", "ev_2", 13_025_000, thumb_meta=[_roi(2, 13_028_000, [300, 200, 300, 250], "vehicle")])
    )
    assert "Alice" not in vision.calls[-1]["hint"]
    assert "8ABC123" not in vision.calls[-1]["hint"]
    assert vision.calls[-1]["people"] == []
    assert notifier.calls[-1]["identities"] == []


async def test_companion_similarity_floor_never_lowered_below_configured_value(tmp_path: Path):
    """Finding 6: Setting propagation_companion_min_similarity above cross_camera_min_similarity
    must still be honored as a hard floor for both person-companion and vehicle propagation."""
    worker, recognizer, lpr, vision, embedder, notifier, _ = _make_worker(
        tmp_path,
        faces_enabled=True,
        lpr_enabled=True,
        vehicles={"8ABC123": "Colin's Tesla"},
    )
    assert recognizer is not None and lpr is not None
    worker.config.vision.cross_camera_min_similarity = 0.62
    worker.config.faces.propagation_companion_min_similarity = 0.95

    recognizer.script = [_face_result("Colin"), _face_result()]
    lpr.script = [
        PlateEventResult(
            plates=[
                PlateDetection(
                    text="8ABC123",
                    confidence=0.95,
                    det_score=0.92,
                    box_norm=(0.4, 0.5, 0.5, 0.55),
                    box_1000=(400, 500, 100, 50),
                    vehicle_tracker_id=1,
                )
            ],
            frames_scanned=1,
            detections=1,
        ),
        PlateEventResult(frames_scanned=1),
    ]
    embedder.by_camera["cam_gate"] = [_vec({0: 1.0})]
    vision.script.append(VisionResult(description="Colin sits in Colin's Tesla at gate.", tags=["tesla"]))
    embedder.current_camera = "cam_gate"
    await worker._run_recognize_keyframes(
        _job(
            "cam_gate",
            "ev_1",
            14_000_000,
            thumb_meta=[_roi(1, 14_003_000, [300, 200, 300, 250], "vehicle")],
            face_meta=[_roi(2, 14_003_000, [420, 230, 50, 50], "face")],
        )
    )

    # Similarity 0.70 is above 0.62 vision threshold, but below configured 0.95 companion floor -> BLOCKED!
    embedder.by_camera["cam_garage"] = [_cos_vec(0.70, base_axis=0, ortho_axis=1), _vec({5: 1.0})]
    vision.script.append(VisionResult(description="White sedan enters garage, person exits.", tags=["sedan"]))
    embedder.current_camera = "cam_garage"
    await worker._run_recognize_keyframes(
        _job(
            "cam_garage",
            "ev_2",
            14_025_000,
            thumb_meta=[
                _roi(3, 14_028_000, [300, 200, 300, 250], "vehicle"),
                _roi(4, 14_028_000, [400, 220, 90, 140], "person"),
            ],
        )
    )
    assert vision.calls[-1]["people"] == []
    assert notifier.calls[-1]["identities"] == []


async def test_temporal_episode_tie_prefers_nearest_sighting_over_oldest(tmp_path: Path):
    """Finding 7: When multiple temporal sightings tie on tier/similarity, episode selection
    must choose the closer sighting in time rather than comparing -abs(delta_s) to episode_id."""
    worker, _rec, _lpr, vision, _embedder, _notifier, _ = _make_worker(
        tmp_path, faces_enabled=False, clip_enabled=False
    )

    # Older vehicle at t=0s (episode 1)
    vision.script.append(VisionResult(description="Red pickup truck passes gate.", tags=["truck"]))
    await worker._run_recognize_keyframes(
        _job("cam_gate", "ev_old", 15_000_000, thumb_meta=[_roi(1, 15_003_000, [300, 200, 300, 250], "vehicle")])
    )
    old_ep = worker._recent_sightings[-1].episode_id

    # Nearer distinct delivery van at t=35s on a separate camera (force distinct episode 2)
    vision.script.append(
        VisionResult(
            description="Blue Amazon delivery van stops on driveway.",
            tags=["van", "amazon", "delivery"],
            attributes={"carrier": "Amazon"},
        )
    )
    await worker._run_recognize_keyframes(
        _job("cam_front", "ev_near", 15_035_000, thumb_meta=[_roi(2, 15_038_000, [300, 200, 300, 250], "vehicle")])
    )
    near_ep = old_ep + 10
    worker._recent_sightings[-1].episode_id = near_ep

    # Third camera at t=45s sees vehicle -> nearer cam_front (10s ago) must win episode over cam_gate (45s ago)!
    vision.script.append(
        VisionResult(
            description="Blue Amazon delivery van backs near garage.",
            tags=["van", "amazon", "delivery"],
            attributes={"carrier": "Amazon"},
        )
    )
    await worker._run_recognize_keyframes(
        _job("cam_garage", "ev_mid", 15_045_000, thumb_meta=[_roi(3, 15_048_000, [300, 200, 300, 250], "vehicle")])
    )
    assert worker._recent_sightings[-1].episode_id == near_ep


# ---------------------------------------------------------------------------
# Vehicle motion verification
# ---------------------------------------------------------------------------


async def test_moving_vehicle_retargets_frames_and_tells_vlm(tmp_path: Path):
    """A car Protect tracked driving past before its key moment: frames follow the car and
    the prompt states it was moving; the debug capture records the evidence."""
    worker, _rec, _lpr, vision, _emb, _notifier, _ = _make_worker(tmp_path, faces_enabled=False)
    worker.config.vision.debug_dir = str(tmp_path / "vlm-debug")
    start = 1_000_000
    track = [_roi(7, start + 500 + i * 1000, [100 + i * 300, 500, 200, 150], "vehicle") for i in range(3)]
    await worker._run_recognize_keyframes(_job("cam_gate", "ev-move", start, thumb_meta=track))
    call = vision.calls[-1]
    assert call["frame_offsets_s"] == [0.5, 1.5, 2.5]
    assert "MOVING left to right" in call["motion_note"]
    [event_dir] = (tmp_path / "vlm-debug").iterdir()
    info = json.loads((event_dir / "info.json").read_text())
    assert info["framesRetargeted"] is True
    assert info["vehicleMotion"][0]["state"] == "moving"
    assert sorted(p.name for p in event_dir.glob("F*.jpg")) == ["F1.jpg", "F2.jpg", "F3.jpg"]


async def test_parked_vehicle_is_reported_stationary(tmp_path: Path):
    worker, _rec, _lpr, vision, _emb, _notifier, _ = _make_worker(tmp_path, faces_enabled=False)
    start = 2_000_000
    track = [_roi(8, start + 1000 + i * 1000, [600 + (i % 2) * 3, 500, 200, 150], "vehicle") for i in range(4)]
    await worker._run_recognize_keyframes(_job("cam_gate", "ev-park", start, thumb_meta=track))
    call = vision.calls[-1]
    assert "stationary" in call["motion_note"] and "MOVING" not in call["motion_note"]
    assert call["frame_offsets_s"] == [2.0, 3.0, 4.0]  # Protect's key-moment bracket is kept
