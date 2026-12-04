"""Face recognition unit tests: geometry, gallery caching, matching thresholds, VLM prompt
injection and cross-camera identity propagation. Uses synthetic data only (no real faces)."""

from __future__ import annotations

import hashlib
import io
import math
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFilter

from keystone import face as face_mod
from keystone.config import Config, FacesConfig
from keystone.face import (
    ARCFACE_TEMPLATE,
    FaceAnalyzer,
    FaceDetection,
    FaceEventResult,
    FaceGallery,
    FaceMatch,
    FaceModelSpec,
    Identity,
    PersonScore,
    ScrfdDetector,
    align_face,
    apply_affine,
    decide_match,
    ensure_face_model,
    estimate_similarity_transform,
    estimate_yaw,
    extract_native_identities,
    face_sharpness,
    invert_affine,
    laplacian_variance,
    select_reference_face,
    summarize_matches,
)
from keystone.vlm import NAME_RULES, VisionClient, build_people_line
from keystone.worker import (
    WorkerService,
    _RecentSighting,
    collect_person_boxes,
    count_person_trackers,
    event_may_contain_people,
    face_search_regions,
)

DIM = 512


def unit(seed: int | None = None, base: np.ndarray | None = None, noise: float = 0.0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = base.copy() if base is not None else rng.standard_normal(DIM)
    if noise:
        v = v / np.linalg.norm(v) + noise * rng.standard_normal(DIM) / math.sqrt(DIM)
    return (v / np.linalg.norm(v)).astype(np.float32)


def mix(a: np.ndarray, b: np.ndarray, cos: float) -> np.ndarray:
    """Unit vector with cosine ``cos`` to unit vector ``a`` (b orthogonalized against a)."""
    b = b - (b @ a) * a
    b = b / np.linalg.norm(b)
    return (cos * a + math.sqrt(max(0.0, 1 - cos * cos)) * b).astype(np.float32)


def make_det(embedding: np.ndarray | None = None, *, quality: bool = True, px: float = 80) -> FaceDetection:
    return FaceDetection(
        bbox=(10.0, 10.0, 10.0 + px, 10.0 + px * 1.2),
        score=0.9,
        landmarks=ARCFACE_TEMPLATE.copy(),
        image_size=(640, 480),
        embedding=embedding,
        sharpness=200.0,
        quality_ok=quality,
    )


# ----------------------------------------------------------------------------- geometry


def test_similarity_transform_recovers_known_transform():
    theta, scale, tx, ty = math.radians(17), 2.3, 40.0, -12.5
    rot = np.array([[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]])
    src = ARCFACE_TEMPLATE
    dst = src @ (scale * rot).T + np.array([tx, ty])
    m = estimate_similarity_transform(src, dst)
    assert np.allclose(m[:, :2], scale * rot, atol=1e-9)
    assert np.allclose(m[:, 2], [tx, ty], atol=1e-9)
    assert np.allclose(apply_affine(invert_affine(m), dst), src, atol=1e-9)


def test_similarity_transform_rejects_degenerate_input():
    with pytest.raises(ValueError):
        estimate_similarity_transform(np.zeros((5, 2)), ARCFACE_TEMPLATE)
    with pytest.raises(ValueError):
        estimate_similarity_transform(np.zeros((5, 3)), np.zeros((5, 3)))


def test_align_face_maps_landmarks_onto_arcface_template():
    # Paint 5 bright dots at rotated/scaled/translated template positions in a big image,
    # align, and check each dot lands on its 112x112 template location.
    theta, scale = math.radians(-25), 3.1
    rot = np.array([[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]])
    pts = ARCFACE_TEMPLATE @ (scale * rot).T + np.array([300.0, 250.0])
    arr = np.zeros((700, 800, 3), dtype=np.uint8)
    for x, y in pts:
        arr[int(round(y)) - 3 : int(round(y)) + 4, int(round(x)) - 3 : int(round(x)) + 4] = 255
    aligned = np.asarray(align_face(Image.fromarray(arr), pts).convert("L"), dtype=np.float32)
    assert aligned.shape == (112, 112)
    for tx, ty in ARCFACE_TEMPLATE:
        patch = aligned[int(ty) - 2 : int(ty) + 3, int(tx) - 2 : int(tx) + 3]
        assert patch.max() > 200, (tx, ty)
    assert aligned[5:15, 5:15].max() < 10  # background stays dark


def test_yaw_proxy_frontal_vs_profile():
    assert abs(estimate_yaw(ARCFACE_TEMPLATE)) < 0.05
    turned = ARCFACE_TEMPLATE.copy()
    turned[2, 0] += 15  # nose shifted toward the right eye
    assert estimate_yaw(turned) > 0.5
    turned[2, 0] -= 30
    assert estimate_yaw(turned) < -0.5
    collapsed = ARCFACE_TEMPLATE.copy()
    collapsed[1] = collapsed[0]
    assert estimate_yaw(collapsed) == 2.0


def test_laplacian_variance_detects_blur():
    flat = np.full((112, 112), 128.0)
    checker = (np.indices((112, 112)).sum(axis=0) % 2) * 255.0
    assert laplacian_variance(flat) == 0.0
    assert laplacian_variance(checker) > 1000
    assert laplacian_variance(np.zeros((2, 2))) == 0.0


def _synthetic_face_scene(
    face_size: int,
    *,
    blur_sigma: float = 0.0,
    ox: int | None = None,
    oy: int | None = None,
) -> tuple[Image.Image, tuple[float, float, float, float], np.ndarray]:
    """Render a realistic low-contrast synthetic face onto a canvas."""
    canvas = max(256, face_size * 2)
    img = Image.new("RGB", (canvas, canvas), (110, 115, 120))
    hi = Image.new("RGB", (448, 448), (110, 115, 120))
    draw = ImageDraw.Draw(hi)
    draw.ellipse((60, 30, 388, 420), fill=(175, 150, 135))
    draw.line((120, 178, 182, 174), fill=(95, 82, 75), width=8)
    draw.line((266, 174, 328, 178), fill=(95, 82, 75), width=8)
    draw.ellipse((130, 196, 178, 218), fill=(190, 185, 180))
    draw.ellipse((145, 198, 163, 216), fill=(70, 62, 58))
    draw.ellipse((270, 196, 318, 218), fill=(190, 185, 180))
    draw.ellipse((285, 198, 303, 216), fill=(70, 62, 58))
    draw.ellipse((207, 282, 220, 293), fill=(115, 95, 85))
    draw.ellipse((228, 282, 241, 293), fill=(115, 95, 85))
    draw.line((170, 365, 278, 365), fill=(125, 85, 82), width=8)

    patch = hi.resize((face_size, face_size), Image.Resampling.LANCZOS)
    if blur_sigma > 0:
        patch = patch.filter(ImageFilter.GaussianBlur(radius=blur_sigma))
    px = (canvas - face_size) // 2 if ox is None else ox
    py = (canvas - face_size) // 2 if oy is None else oy
    img.paste(patch, (px, py))
    kps = ARCFACE_TEMPLATE * (face_size / 112.0) + np.array([float(px), float(py)])
    bbox = (
        px + face_size * 0.14,
        py + face_size * 0.08,
        px + face_size * 0.86,
        py + face_size * 0.92,
    )
    return img, bbox, kps


def test_face_sharpness_avoids_upscale_collapse_on_small_faces():
    # A crisp 44 px camera face collapses below min_sharpness=15 when bilinearly upscaled
    # to 112x112, but native-resolution measurement preserves its true sharpness without
    # letting distant tiny faces out-score closer higher-resolution shots.
    img, bbox, kps = _synthetic_face_scene(44, blur_sigma=0.5)
    aligned = align_face(img, kps)
    upscaled_var = laplacian_variance(np.asarray(aligned.convert("L"), dtype=np.float32))
    native_var = face_sharpness(img, bbox)
    assert upscaled_var < 15.0
    assert native_var > 25.0

    larger_img, larger_bbox, _ = _synthetic_face_scene(90, blur_sigma=0.5)
    assert face_sharpness(larger_img, larger_bbox) >= native_var


def test_face_sharpness_rejects_blurry_noisy_and_edge_clipped_faces():
    blurry_img, blurry_bbox, _ = _synthetic_face_scene(48, blur_sigma=2.5)
    assert face_sharpness(blurry_img, blurry_bbox) < 15.0

    # Mild sensor luminance noise + JPEG compression on a blurred face must not fool the gate.
    noisy_img, noisy_bbox, _ = _synthetic_face_scene(64, blur_sigma=3.0)
    rng = np.random.default_rng(123)
    arr = np.asarray(noisy_img, dtype=np.float32)
    noise = rng.normal(0.0, 3.0, size=(arr.shape[0], arr.shape[1], 1)).astype(np.float32)
    noisy_pil = Image.fromarray(np.clip(arr + noise, 0, 255).astype(np.uint8))
    buf = io.BytesIO()
    noisy_pil.save(buf, format="JPEG", quality=85)
    buf.seek(0)
    with Image.open(buf) as decoded:
        decoded.load()
        assert face_sharpness(decoded, noisy_bbox) < 15.0

    # A blurry face partially clipped off the frame edge must not score high from
    # synthetic black border padding.
    edge_img, edge_bbox, _ = _synthetic_face_scene(48, blur_sigma=2.5, ox=-8, oy=80)
    assert face_sharpness(edge_img, edge_bbox) < 15.0


def test_face_sharpness_downscales_high_res_portraits():
    # Rectangular medium/large portraits (300 px and 600 px) with mild optical PSF stay crisp
    # when capped on the longer side at ArcFace scale, whereas defocused portraits fail.
    for size in (300, 600):
        crisp_img, crisp_bbox, _ = _synthetic_face_scene(size, blur_sigma=2.0)
        assert face_sharpness(crisp_img, crisp_bbox) > 15.0
    blurry_img, blurry_bbox, _ = _synthetic_face_scene(600, blur_sigma=16.0)
    assert face_sharpness(blurry_img, blurry_bbox) < 15.0


def test_face_sharpness_handles_degenerate_bboxes():
    img = Image.new("RGB", (100, 100), (128, 128, 128))
    assert face_sharpness(img, ()) == 0.0
    assert face_sharpness(img, (10.0, 10.0, 11.0, 11.0)) == 0.0
    assert face_sharpness(img, (50.0, 50.0, 10.0, 10.0)) == 0.0
    assert face_sharpness(img, (200.0, 200.0, 260.0, 260.0)) == 0.0
    assert face_sharpness(img, (float("nan"), 0.0, 50.0, 50.0)) == 0.0


def test_embed_detections_uses_native_sharpness_for_quality_gate():
    class _StubEmbedder:
        def __init__(self) -> None:
            self.calls: list[int] = []

        def embed(self, crops: list[Image.Image]) -> list[np.ndarray]:
            self.calls.append(len(crops))
            return [unit(i + 1) for i in range(len(crops))]

    cfg = FacesConfig(enabled=True, min_face_px=32, min_sharpness=15.0)
    analyzer = FaceAnalyzer(cfg)
    stub = _StubEmbedder()
    analyzer.embedder = stub  # type: ignore[assignment]

    for blur_sigma, expected_reason in ((0.5, ""), (2.5, "blurry")):
        img, bbox, kps = _synthetic_face_scene(48, blur_sigma=blur_sigma)
        det = FaceDetection(bbox=bbox, score=0.9, landmarks=kps, image_size=img.size, yaw=0.0)
        analyzer.embed_detections(img, [det], quality_only=True)
        expect_ok = not expected_reason
        assert det.quality_ok is expect_ok
        assert det.reject_reason == expected_reason
        assert (det.sharpness > cfg.min_sharpness) is expect_ok
        assert (det.embedding is not None) is expect_ok
        assert stub.calls == [1]  # only the crisp face invokes the embedder


# ----------------------------------------------------------------------------- SCRFD decode


class _FakeScrfdSession:
    """Emits one confident anchor at stride 8, cell (x=10, y=5), anchor 0."""

    def __init__(self, size: int = 640) -> None:
        self.size = size

    def get_inputs(self):
        return [type("I", (), {"name": "input.1", "shape": [1, 3, "?", "?"]})()]

    def get_outputs(self):
        return [type("O", (), {"name": f"o{i}"})() for i in range(9)]

    def run(self, names, feeds):
        blob = feeds["input.1"]
        assert blob.shape == (1, 3, self.size, self.size)
        outs: list[np.ndarray] = []
        counts = [(self.size // s) ** 2 * 2 for s in (8, 16, 32)]
        for n in counts:
            outs.append(np.zeros((n, 1), dtype=np.float32))
        for n in counts:
            outs.append(np.zeros((n, 4), dtype=np.float32))
        for n in counts:
            outs.append(np.zeros((n, 10), dtype=np.float32))
        w = self.size // 8
        idx = (5 * w + 10) * 2  # row 5, col 10, anchor 0
        outs[0][idx, 0] = 0.92
        outs[3][idx] = [2, 2, 3, 4]  # distances in stride units: l, t, r, b
        outs[6][idx] = [-1, -1, 1, -1, 0, 0, -1, 1, 1, 1]
        return outs


def test_scrfd_decode_maps_back_to_source_pixels():
    det = ScrfdDetector(_FakeScrfdSession())
    img = Image.new("RGB", (1280, 720))  # scale = 0.5 into the 640 canvas
    faces = det.detect(img, score_threshold=0.5)
    assert len(faces) == 1
    box, score, kps = faces[0]
    cx, cy = 10 * 8, 5 * 8
    assert score == pytest.approx(0.92)
    assert np.allclose(box, np.array([cx - 16, cy - 16, cx + 24, cy + 32]) / 0.5)
    assert np.allclose(kps[0], np.array([cx - 8, cy - 8]) / 0.5)
    assert np.allclose(kps[4], np.array([cx + 8, cy + 8]) / 0.5)


def test_scrfd_requires_keypoint_model():
    class Bad(_FakeScrfdSession):
        def get_outputs(self):
            return [type("O", (), {"name": "x"})() for _ in range(6)]

    with pytest.raises(ValueError):
        ScrfdDetector(Bad())


# ----------------------------------------------------------------------------- matching


def _scores(*pairs: tuple[str, float]) -> list[PersonScore]:
    return [PersonScore(n, s, s, s, s) for n, s in pairs]


def test_decide_match_requires_similarity_and_margin():
    det = make_det(unit(1))
    m = decide_match(_scores(("A", 0.62), ("B", 0.20)), det, min_similarity=0.45, min_margin=0.1)
    assert isinstance(m, FaceMatch) and m.name == "A" and m.margin == pytest.approx(0.42)
    # Stranger: nobody above threshold
    assert decide_match(_scores(("A", 0.31), ("B", 0.12)), det, min_similarity=0.45, min_margin=0.1) is None
    # Ambiguous: two household members too close together
    assert decide_match(_scores(("A", 0.55), ("B", 0.50)), det, min_similarity=0.45, min_margin=0.1) is None
    assert decide_match([], det, min_similarity=0.45, min_margin=0.1) is None


def test_summarize_matches_keeps_best_per_name():
    det = make_det(unit(2))
    matches = [
        FaceMatch("A", 0.50, 0.2, det),
        FaceMatch("A", 0.70, 0.3, det),
        FaceMatch("B", 0.60, 0.25, det),
    ]
    ids = summarize_matches(matches)
    assert [i.name for i in ids] == ["A", "B"]
    assert ids[0].faces == 2 and ids[0].similarity == pytest.approx(0.70) and ids[0].margin == pytest.approx(0.3)


def test_select_reference_face_rejects_ambiguous_group_photos():
    big = make_det(unit(3), px=120)
    small = make_det(unit(4), px=40)
    similar = make_det(unit(5), px=110)
    assert select_reference_face([small, big])[0] is big
    assert select_reference_face([big, similar]) == (None, "multiple_faces")
    assert select_reference_face([]) == (None, "no_face")


# ----------------------------------------------------------------------------- gallery


class _FakeAnalyzer:
    """Maps a reference image's solid colour to a deterministic embedding."""

    model_id = "fake-model"
    ready = True

    def __init__(self, palette: dict[tuple[int, int, int], np.ndarray]) -> None:
        self.palette = palette
        self.embed_calls = 0

    def prepare_sync(self) -> None:
        return None

    _SPECIAL = ((0, 0, 0), (255, 255, 255), (10, 10, 10))

    def _colour(self, img: Image.Image) -> tuple[int, int, int]:
        # Lossy formats (JPEG/WebP) shift colours slightly; snap to the nearest known colour.
        px = np.array(img.getpixel((32, 32)), dtype=float)
        known = [*self.palette, *self._SPECIAL]
        return min(known, key=lambda c: float(np.abs(np.array(c) - px).sum()))

    def detect(self, img: Image.Image, **_: Any) -> list[FaceDetection]:
        colour = self._colour(img)
        if colour == (0, 0, 0):
            return []  # "no face"
        if colour == (255, 255, 255):
            return [make_det(px=100), make_det(px=95)]  # two similar-size faces
        if colour == (10, 10, 10):
            return [make_det(px=30)]  # too small for a reference
        return [make_det(px=100)]

    def embed_detections(self, img: Image.Image, dets, *, quality_only: bool = True) -> None:
        self.embed_calls += 1
        colour = self._colour(img)
        for d in dets:
            d.embedding = self.palette.get(colour, unit(99))
            d.quality_ok = True


def _write(path: Path, colour: tuple[int, int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (64, 64), colour).save(path)


@pytest.fixture()
def gallery_setup(tmp_path: Path):
    alice = unit(10)
    bob = unit(20)
    palette = {
        (200, 0, 0): mix(alice, unit(11), 0.80),
        (201, 0, 0): mix(alice, unit(12), 0.78),
        (202, 0, 0): mix(alice, unit(13), 0.82),
        (0, 0, 200): mix(bob, unit(21), 0.80),
        (0, 0, 201): mix(bob, unit(22), 0.79),
    }
    gdir = tmp_path / "faces"
    _write(gdir / "Alice" / "a1.jpg", (200, 0, 0))
    _write(gdir / "Alice" / "a2.png", (201, 0, 0))
    _write(gdir / "Alice" / "a3.webp", (202, 0, 0))
    _write(gdir / "Bob" / "b1.jpg", (0, 0, 200))
    _write(gdir / "Bob" / "b2.jpeg", (0, 0, 201))
    _write(gdir / "Bob" / "group.jpg", (255, 255, 255))
    _write(gdir / "Bob" / "empty.jpg", (0, 0, 0))
    _write(gdir / "Bob" / "tiny.jpg", (10, 10, 10))
    _write(gdir / ".hidden" / "x.jpg", (200, 0, 0))
    (gdir / "Alice" / "notes.txt").write_text("ignored")
    cfg = FacesConfig(enabled=True, gallery_dir=str(gdir), refresh_interval_seconds=0)
    analyzer = _FakeAnalyzer(palette)
    return cfg, analyzer, gdir, alice, bob


def test_gallery_loads_people_and_rejects_bad_references(gallery_setup):
    cfg, analyzer, _gdir, _alice, _bob = gallery_setup
    g = FaceGallery(cfg, analyzer)
    assert g.sync() is True
    stats = g.stats()
    assert stats["perPerson"] == {"Alice": 3, "Bob": 2}
    assert stats["rejected"] == {
        "Bob/empty.jpg": "no_face",
        "Bob/group.jpg": "multiple_faces",
        "Bob/tiny.jpg": "small",
    }
    assert np.isclose(np.linalg.norm(g.people["Alice"].centroid), 1.0)


def test_gallery_cache_reuses_embeddings_and_refreshes_on_change(gallery_setup):
    cfg, analyzer, gdir, _alice, _bob = gallery_setup
    FaceGallery(cfg, analyzer).sync()
    first_calls = analyzer.embed_calls
    assert (gdir / ".cache" / "embeddings.json").is_file()

    g2 = FaceGallery(cfg, analyzer)
    g2.sync()
    assert analyzer.embed_calls == first_calls  # fully served from on-disk cache
    assert g2.sync() is False  # unchanged signature

    _write(gdir / "Bob" / "b3.jpg", (0, 0, 200))  # add
    (gdir / "Alice" / "a3.webp").unlink()  # remove
    g2.maybe_refresh()  # throttled: checked moments ago
    assert g2.stats()["perPerson"] == {"Alice": 3, "Bob": 2}
    g2._last_check -= 3600  # pretend the refresh interval elapsed
    g2.maybe_refresh()
    assert g2.stats()["perPerson"] == {"Alice": 2, "Bob": 3}
    assert analyzer.embed_calls == first_calls + 1  # only the new file was embedded

    # A cache from another model is ignored.
    analyzer.model_id = "other-model"
    g3 = FaceGallery(cfg, analyzer)
    g3.sync()
    assert analyzer.embed_calls > first_calls + 1


def test_gallery_matches_household_and_rejects_strangers(gallery_setup):
    cfg, analyzer, _gdir, alice, bob = gallery_setup
    g = FaceGallery(cfg, analyzer)
    g.sync()

    probe_alice = mix(alice, unit(30), 0.75)
    m = g.match(make_det(probe_alice))
    assert m is not None and m.name == "Alice" and m.similarity >= cfg.min_similarity
    assert m.runner_up == "Bob" and m.margin >= cfg.min_margin

    # Strangers / delivery drivers: random identities never clear the threshold.
    for seed in range(100, 160):
        assert g.match(make_det(unit(seed))) is None

    # Someone halfway between two household members is ambiguous -> no name.
    between = unit(base=alice + bob)
    assert g.match(make_det(between)) is None

    # Low-quality detections are never matched even if the embedding would.
    assert g.match(make_det(probe_alice, quality=False)) is None


def test_gallery_score_combines_topk_and_centroid(gallery_setup):
    cfg, analyzer, _gdir, alice, _bob = gallery_setup
    g = FaceGallery(cfg, analyzer)
    g.sync()
    probe = mix(alice, unit(31), 0.7)
    s = {p.name: p for p in g.score(probe)}["Alice"]
    sims = g.people["Alice"].templates @ probe
    assert s.best_template == pytest.approx(float(sims.max()), abs=1e-6)
    assert s.topk_mean == pytest.approx(float(np.sort(sims)[-3:].mean()), abs=1e-6)
    assert s.score == pytest.approx((s.topk_mean + s.centroid) / 2, abs=1e-6)


def test_gallery_name_redaction(gallery_setup):
    cfg, analyzer, _gdir, _a, _b = gallery_setup
    g = FaceGallery(cfg, analyzer)
    g.sync()
    assert g.redact_names("Alice walks past Bob's car") == "a person walks past a person car"
    assert g.mentioned_names("alice and BOB's dog, not Alicent") == {"Alice", "Bob"}


# ----------------------------------------------------------------------------- downloads


def test_ensure_face_model_downloads_and_verifies(tmp_path: Path, monkeypatch):
    payload = b"fake-onnx-bytes"
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("pack/model.onnx", payload)
    zip_bytes = buf.getvalue()

    class _Resp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(face_mod.urllib.request, "urlopen", lambda req, timeout: _Resp(zip_bytes))
    good = FaceModelSpec("pack", "pack/model.onnx", hashlib.sha256(payload).hexdigest())
    monkeypatch.setitem(face_mod.DETECTOR_MODELS, "test_good", good)
    path = ensure_face_model(good, tmp_path, auto_download=True)
    assert path.read_bytes() == payload
    assert not list(tmp_path.glob("*.part")) and not list(tmp_path.glob(".*.part"))

    bad = FaceModelSpec("pack2", "pack/model.onnx", "0" * 64)
    monkeypatch.setitem(face_mod.DETECTOR_MODELS, "test_bad", bad)
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        ensure_face_model(bad, tmp_path / "other", auto_download=True)
    with pytest.raises(FileNotFoundError):
        ensure_face_model(bad, tmp_path / "none", auto_download=False)


# ----------------------------------------------------------------------------- Protect payload


def test_native_identities_absent_in_current_protect_schema():
    body = {
        "thumbnailMeta": [
            {"ts": 1, "roi": {"name": "person", "coord": [1, 1, 10, 10], "trackerId": 1,
                              "attributes": {"objectType": "person"}, "confidence": 90,
                              "objectType": "person"}}
        ],
        "roiMeta": [{"ts": 1, "roi": {"name": "vehicle", "coord": [1, 1, 5, 5], "trackerId": 2, "confidence": 80}}],
    }
    assert extract_native_identities(body) == []


def test_native_identities_forward_compatible():
    body = {
        "faceMeta": [{"ts": 1, "roi": [{"trackerId": 3, "matchedName": "Alice"}, {"matchedName": "unknown"}]}],
        "vehicleMeta": [{"ts": 2, "roi": {"attributes": {"licensePlateName": "Alice's Car"}}}],
    }
    ids = extract_native_identities(body)
    assert [(i.name, i.source, i.kind) for i in ids] == [
        ("Alice", "protect", "person"),
        ("Alice's Car", "protect", "vehicle"),
    ]
    assert "license plate" in ids[1].prompt_label()
    assert ids[1].to_dict()["kind"] == "vehicle"


# ----------------------------------------------------------------------------- VLM prompt


def test_people_line_rendering():
    assert build_people_line(None) == ""
    assert build_people_line(["  ", ""]) == ""
    line = build_people_line(["Alice (identified by face recognition)"])
    assert line.startswith("Known people: Alice (identified by face recognition).")
    assert "do not name anyone else" in line


@pytest.mark.parametrize("summary_only", [False, True])
async def test_vlm_prompt_injects_names_only_when_provided(monkeypatch, summary_only):
    from keystone.config import VisionConfig

    client = VisionClient(VisionConfig(provider="ollama", model="m"))
    captured: list[tuple[str, str]] = []

    async def fake_call(system_prompt, user_prompt, images, *, schema=None, max_tokens=None):
        captured.append((system_prompt, user_prompt))
        return '{"description": "Alice walks to the door", "tags": []}'

    monkeypatch.setattr(client, "_call_ollama", fake_call)
    buf = io.BytesIO()
    Image.new("RGB", (32, 32)).save(buf, format="JPEG")
    img = buf.getvalue()

    await client.describe([img], summary_only=summary_only, hint="Camera: Front Door.")
    sys_p, user_p = captured[-1]
    assert NAME_RULES.strip() in sys_p
    assert "Known people" not in user_p

    await client.describe(
        [img], summary_only=summary_only, hint="Camera: Front Door.",
        people=["Alice (identified by face recognition)"],
    )
    _sys_p, user_p = captured[-1]
    assert "Known people: Alice (identified by face recognition)." in user_p
    assert user_p.index("Known people") < user_p.index("Context:")


def test_identity_prompt_labels():
    assert "face recognition" in Identity("Alice", "face").prompt_label()
    lbl = Identity("Alice", "propagated", 0.9, from_camera="Doorbell", seconds_ago=20).prompt_label()
    assert lbl == "Alice (identified by face on Doorbell 20s earlier; same person by appearance)"
    d = Identity("Alice", "propagated", 0.91234, from_camera="Doorbell", seconds_ago=20).to_dict()
    assert d == {"name": "Alice", "source": "propagated", "similarity": 0.9123, "fromCamera": "Doorbell", "secondsAgo": 20}


# ----------------------------------------------------------------------------- worker helpers


def _roi(tracker: int, ts: int, coord: list[float], kind: str) -> dict:
    return {"ts": ts, "roi": {"trackerId": tracker, "coord": coord, "objectType": kind, "confidence": 90}}


def test_person_box_helpers():
    body = {
        "thumbnailMeta": [_roi(1, 1000, [400, 200, 100, 400], "person"), _roi(2, 1000, [0, 0, 300, 300], "vehicle")],
        "roiMeta": [_roi(1, 1200, [410, 210, 100, 400], "person"), _roi(3, 9000, [10, 10, 10, 10], "person")],
    }
    boxes = collect_person_boxes(body, 0, 5000)
    assert {(ts, tr) for ts, tr, _c, _k in boxes} == {(1000, 1), (1200, 1)}
    assert count_person_trackers(body, 0, 5000) == 1
    assert count_person_trackers(body, 0, 10_000) == 2
    assert event_may_contain_people(body)
    assert not event_may_contain_people({"thumbnailMeta": [_roi(2, 1, [0, 0, 300, 300], "vehicle")]})
    assert event_may_contain_people({})  # no metadata -> scan anyway

    regions = face_search_regions(boxes, 1100)
    assert len(regions) == 1
    x1, y1, x2, y2 = regions[0]
    assert x1 < 0.41 and x2 > 0.51  # widened around the person
    assert y1 < 0.21 and y2 < 0.21 + 0.4  # head-and-shoulders, not the whole body
    assert face_search_regions(boxes, 5000) == []  # too far in time
    assert face_search_regions(boxes, None) == []


class _FakeRecognizer:
    """Scripted FaceRecognizer stand-in backed by a real FaceGallery for name handling."""

    def __init__(self, gallery: FaceGallery, cfg: FacesConfig) -> None:
        self.gallery = gallery
        self.config = cfg
        self.ready = True
        self.last_error = None
        self.script: list[FaceEventResult] = []
        self.calls: list[list] = []

    async def analyze_frames(self, frames):
        self.calls.append(list(frames))
        return self.script.pop(0) if self.script else FaceEventResult(frames_scanned=len(frames))


def _faces_result(*names: str, unknown: int = 0) -> FaceEventResult:
    det = make_det(unit(7))
    return FaceEventResult(
        frames_scanned=3,
        detections=len(names) + unknown,
        quality_faces=len(names) + unknown,
        matches=[FaceMatch(n, 0.6, 0.3, det) for n in names],
        unknown_quality_faces=unknown,
    )


class _Store:
    mac = "02AABBCCDDEE"


class _Vocab:
    def map_event_tags(self, **_: Any) -> list[dict]:
        return []


class _Notifier:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    async def notify(self, **kwargs: Any) -> None:
        self.calls.append(kwargs)


class _Vision:
    enabled = True

    def __init__(self) -> None:
        self.calls: list[dict] = []
        self.reply = "A person walks to the door."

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
        from keystone.vlm import VisionResult

        self.calls.append(
            {
                "hint": hint,
                "people": list(people or []),
                "summary": summary_only,
                "focus_objects": list(focus_objects or []),
            }
        )
        if people:
            name = people[0].split(" (")[0]
            return VisionResult(description=f"{name} walks to the door.", tags=["person", name.lower()])
        return VisionResult(description=self.reply, tags=["person"])


class _Embedder:
    """CLIP stand-in: vector chosen per camera so tests control cross-camera similarity."""

    def __init__(self) -> None:
        self.by_camera: dict[str, list[float]] = {}
        self.current = ""

    async def embed_image_crops(self, image_bytes, regions):
        vec = self.by_camera.get(self.current, [1.0] + [0.0] * 767)
        return [list(vec) for _ in regions]

    async def embed_text(self, text):
        return [1.0] + [0.0] * 767


def _clip_vec(cos_to_e0: float, axis: int = 1) -> list[float]:
    v = [0.0] * 768
    v[0] = cos_to_e0
    v[axis] = math.sqrt(max(0.0, 1 - cos_to_e0**2))
    return v


@pytest.fixture()
def worker_env(gallery_setup, tmp_path: Path):
    cfg_faces, analyzer, _gdir, _a, _b = gallery_setup
    gallery = FaceGallery(cfg_faces, analyzer)
    gallery.sync()
    config = Config(state_dir=tmp_path / "state")
    config.faces = cfg_faces
    config.vision.cross_camera_context_seconds = 90
    config.cameras = {}
    config.resolve_defaults()
    recognizer = _FakeRecognizer(gallery, cfg_faces)
    vision = _Vision()
    embedder = _Embedder()
    notifier = _Notifier()
    worker = WorkerService(
        config, _Store(), vision, embedder, _Vocab(), notifier,  # type: ignore[arg-type]
        client_ssl_context=None, media_fingerprint="", faces=recognizer,  # type: ignore[arg-type]
    )
    posted: list[dict] = []

    async def fake_fetch(url):
        return b"mp4"

    async def fake_extract(mp4, offset):
        buf = io.BytesIO()
        Image.new("RGB", (64, 48)).save(buf, format="JPEG")
        return buf.getvalue()

    async def fake_post(url, payload, images=None):
        posted.append(payload)

    worker._fetch_bytes = fake_fetch  # type: ignore[method-assign]
    worker._extract_frame = fake_extract  # type: ignore[method-assign]
    worker._post_ram_callback = fake_post  # type: ignore[method-assign]
    return worker, recognizer, vision, embedder, notifier, posted


def _job(camera: str, event: str, start: int, persons: int = 1, vehicle: bool = False):
    from keystone.worker import _QueuedJob

    meta = [_roi(i + 1, start + 500, [300 + 100 * i, 200, 120, 500], "person") for i in range(persons)]
    if vehicle:
        meta.append(_roi(9, start + 500, [0, 500, 400, 400], "vehicle"))
    body = {
        "camera": camera,
        "event": event,
        "start": start,
        "end": start + 3000,
        "keyMoments": [start + 500],
        "reqUrl": "/internal/aiprocessors/video/export?camera=x&start=1&end=2&format=ubv",
        "thumbnailMeta": meta,
    }
    return _QueuedJob(2, 0, "recognizeKeyFrames", body, "https://h/res", 0.0, 1e12)


async def test_doorbell_face_propagates_to_kitchen_back_view(worker_env):
    worker, recognizer, vision, embedder, notifier, posted = worker_env
    worker.config.cameras = {}
    recognizer.script = [_faces_result("Alice"), _faces_result()]  # kitchen: no face visible
    embedder.by_camera = {"doorbell": _clip_vec(1.0), "kitchen": _clip_vec(0.9)}

    embedder.current = "doorbell"
    await worker._run_recognize_keyframes(_job("doorbell", "ev1", 1_000_000))
    assert vision.calls[-1]["people"] == ["Alice (identified by face recognition)"]
    assert posted[-1]["description"] == "Alice walks to the door."
    assert notifier.calls[-1]["identities"][0]["name"] == "Alice"
    assert worker._recent_sightings[-1].identities == ("Alice",)
    # Shared context text never carries the name.
    assert "Alice" not in worker._recent_sightings[-1].description

    embedder.current = "kitchen"
    await worker._run_recognize_keyframes(_job("kitchen", "ev2", 1_020_000))
    kitchen_people = vision.calls[-1]["people"]
    assert len(kitchen_people) == 1 and kitchen_people[0].startswith("Alice (identified by face on doorbell")
    assert "Alice" not in vision.calls[-1]["hint"]
    ident = notifier.calls[-1]["identities"][0]
    assert ident["source"] == "propagated" and ident["fromCamera"] == "doorbell"
    assert worker.recent_events[0]["identities"][0]["source"] == "propagated"
    # The tag list never carries a person's name.
    assert "alice" not in notifier.calls[-1]["tags"]


async def test_weak_clip_match_does_not_propagate(worker_env):
    worker, recognizer, vision, embedder, notifier, _ = worker_env
    worker.config.vision.cross_camera_min_similarity = 0.5
    recognizer.script = [_faces_result("Alice"), _faces_result()]
    embedder.by_camera = {"doorbell": _clip_vec(1.0), "kitchen": _clip_vec(0.7)}
    embedder.current = "doorbell"
    await worker._run_recognize_keyframes(_job("doorbell", "ev1", 1_000_000))
    embedder.current = "kitchen"
    await worker._run_recognize_keyframes(_job("kitchen", "ev2", 1_020_000))
    assert vision.calls[-1]["people"] == []
    assert notifier.calls[-1]["identities"] == []
    assert vision.calls[-1]["hint"]  # generic cross-camera context still shared


async def test_multi_person_events_neither_seed_nor_inherit(worker_env):
    worker, recognizer, vision, embedder, notifier, _ = worker_env
    embedder.by_camera = {"doorbell": _clip_vec(1.0), "kitchen": _clip_vec(0.95)}

    # Two people at the doorbell: Alice is captioned there but not propagated.
    recognizer.script = [_faces_result("Alice"), _faces_result()]
    embedder.current = "doorbell"
    await worker._run_recognize_keyframes(_job("doorbell", "ev1", 1_000_000, persons=2))
    assert vision.calls[-1]["people"] == ["Alice (identified by face recognition)"]
    assert all(s.identities == () for s in worker._recent_sightings)
    embedder.current = "kitchen"
    await worker._run_recognize_keyframes(_job("kitchen", "ev2", 1_020_000))
    assert vision.calls[-1]["people"] == []

    # Single-person seed, but the receiving event has two people -> no inheritance.
    worker._recent_sightings.clear()
    recognizer.script = [_faces_result("Alice"), _faces_result()]
    embedder.current = "doorbell"
    await worker._run_recognize_keyframes(_job("doorbell", "ev3", 2_000_000))
    embedder.current = "kitchen"
    await worker._run_recognize_keyframes(_job("kitchen", "ev4", 2_020_000, persons=2))
    assert vision.calls[-1]["people"] == []


async def test_vehicle_only_event_skips_faces_and_never_inherits(worker_env):
    worker, recognizer, vision, embedder, _n, _ = worker_env
    recognizer.script = [_faces_result("Alice")]
    embedder.by_camera = {"doorbell": _clip_vec(1.0), "gate": _clip_vec(1.0)}
    embedder.current = "doorbell"
    await worker._run_recognize_keyframes(_job("doorbell", "ev1", 1_000_000))
    calls_before = len(recognizer.calls)
    embedder.current = "gate"
    await worker._run_recognize_keyframes(_job("gate", "ev2", 1_010_000, persons=0, vehicle=True))
    assert len(recognizer.calls) == calls_before  # no face scan on vehicle-only events
    assert vision.calls[-1]["people"] == []


async def test_local_unknown_face_blocks_propagation(worker_env):
    worker, recognizer, vision, embedder, _n, _ = worker_env
    recognizer.script = [_faces_result("Alice"), _faces_result(unknown=1)]
    embedder.by_camera = {"doorbell": _clip_vec(1.0), "kitchen": _clip_vec(0.95)}
    embedder.current = "doorbell"
    await worker._run_recognize_keyframes(_job("doorbell", "ev1", 1_000_000))
    embedder.current = "kitchen"
    await worker._run_recognize_keyframes(_job("kitchen", "ev2", 1_020_000))
    assert vision.calls[-1]["people"] == []


async def test_stranger_event_gets_no_names_and_vlm_name_leak_is_redacted(worker_env):
    worker, recognizer, vision, embedder, notifier, posted = worker_env
    recognizer.script = [_faces_result(unknown=1)]
    vision.reply = "Bob delivers a package."  # model hallucinated a household name
    embedder.current = "doorbell"
    await worker._run_recognize_keyframes(_job("doorbell", "ev1", 1_000_000))
    assert vision.calls[-1]["people"] == []
    assert posted[-1]["description"] == "a person delivers a package."
    assert notifier.calls[-1]["identities"] == []


def test_propagation_requires_margin_over_other_people(worker_env):
    worker, _r, _v, _e, _n, _ = worker_env
    now_ms = 1_000_000
    base = _RecentSighting(0.0, now_ms, now_ms + 3000, "doorbell", "Doorbell", "person", "a person", _clip_vec(1.0), ("Alice",))
    other = _RecentSighting(0.0, now_ms, now_ms + 3000, "yard", "Yard", "person", "a person", _clip_vec(0.99, axis=2), ())
    import time as _t

    base.recorded_at = other.recorded_at = _t.monotonic()
    worker._recent_sightings.extend([base, other])
    ident = worker._find_identity_propagation(
        camera_id="kitchen", start_ms=now_ms + 20_000, end_ms=now_ms + 23_000,
        queries=[("person", _clip_vec(0.95))], person_trackers=1, face_result=None,
    )
    assert ident is None  # an unidentified person looks just as similar
    worker._recent_sightings.pop()
    ident = worker._find_identity_propagation(
        camera_id="kitchen", start_ms=now_ms + 20_000, end_ms=now_ms + 23_000,
        queries=[("person", _clip_vec(0.95))], person_trackers=1, face_result=None,
    )
    assert ident is not None and ident.name == "Alice" and ident.seconds_ago == 20
    # Outside the propagation window.
    assert worker._find_identity_propagation(
        camera_id="kitchen", start_ms=now_ms + 200_000, end_ms=now_ms + 203_000,
        queries=[("person", _clip_vec(0.95))], person_trackers=1, face_result=None,
    ) is None
    # Full-frame (class-less) queries never carry identity.
    assert worker._find_identity_propagation(
        camera_id="kitchen", start_ms=now_ms + 20_000, end_ms=now_ms + 23_000,
        queries=[(None, _clip_vec(1.0))], person_trackers=1, face_result=None,
    ) is None


async def test_on_demand_summary_reuses_event_identities(worker_env):
    from keystone.worker import _QueuedJob

    worker, recognizer, vision, embedder, _n, _ = worker_env
    recognizer.script = [_faces_result("Alice"), _faces_result()]
    embedder.current = "doorbell"
    await worker._run_recognize_keyframes(_job("doorbell", "ev1", 1_000_000))

    sent: list[dict] = []

    async def fake_json(url, payload):
        sent.append(payload)

    worker._post_json_callback = fake_json  # type: ignore[method-assign]
    job = _QueuedJob(
        0, 1, "on_demand",
        {"eventId": "ev1", "cameraId": "doorbell",
         "videoUrl": "/internal/aiprocessors/video/export?camera=doorbell&start=1000000&end=1003000&format=ubv"},
        "https://h/res", 0.0, 1e12,
    )
    await worker._run_on_demand(job)
    assert vision.calls[-1]["summary"] is True
    assert vision.calls[-1]["people"] == ["Alice (identified by face recognition)"]
    assert sent[-1]["description"] == "Alice walks to the door."


async def test_native_vehicle_name_is_captioned_but_never_seeds_person_propagation(worker_env):
    worker, recognizer, vision, embedder, notifier, _ = worker_env
    recognizer.script = [_faces_result(), _faces_result()]
    embedder.by_camera = {"gate": _clip_vec(1.0), "kitchen": _clip_vec(0.95)}
    job = _job("gate", "ev1", 1_000_000)
    job.payload["vehicleMeta"] = [{"ts": 1_000_500, "roi": {"trackerId": 9, "objectType": "vehicle",
                                                            "matchedName": "Alice's Car"}}]
    embedder.current = "gate"
    await worker._run_recognize_keyframes(job)
    assert vision.calls[-1]["people"] == ["Alice's Car (vehicle identified by UniFi Protect license plate)"]
    assert notifier.calls[-1]["identities"][0]["kind"] == "vehicle"
    assert worker.recent_events[0]["description"] == "Alice's Car walks to the door."
    assert all(s.identities == () for s in worker._recent_sightings)
    embedder.current = "kitchen"
    await worker._run_recognize_keyframes(_job("kitchen", "ev2", 1_020_000))
    assert vision.calls[-1]["people"] == []
