"""API tests for the backend."""

from contextlib import contextmanager
import inspect
import io
from pathlib import Path
import tempfile
from typing import Any, Dict, Iterator, List

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

import database
import main


class _FakeTensorItem:
    def __init__(self, value: Any) -> None:
        self._value = value

    def item(self) -> Any:
        return self._value

    def tolist(self) -> List[float]:
        return list(self._value)


class _FakeBoxes:
    def __init__(self, detections: List[Dict[str, Any]]) -> None:
        self.cls = [_FakeTensorItem(d["cls_id"]) for d in detections]
        self.conf = [_FakeTensorItem(d["conf"]) for d in detections]
        self.xyxy = [_FakeTensorItem(d["xyxy"]) for d in detections]

    def __len__(self) -> int:
        return len(self.cls)


class _FakeResult:
    def __init__(self, detections: List[Dict[str, Any]], width: int, height: int) -> None:
        self.boxes = _FakeBoxes(detections)
        self._width = width
        self._height = height

    def plot(self) -> np.ndarray:
        return np.zeros((self._height, self._width, 3), dtype=np.uint8)


class _FakeYOLO:
    def __init__(self, detections: List[Dict[str, Any]]) -> None:
        self.names = {
            0: "Bird Droppings",
            1: "Clean",
            2: "Dust Accumulation",
            3: "Leaf Debris",
            4: "Mud Stains",
        }
        self._detections = detections
        self.last_predict_kwargs: Dict[str, Any] = {}
        self.last_image_size: tuple[int, int] | None = None

    def predict(self, **kwargs: Any) -> List[_FakeResult]:
        self.last_predict_kwargs = kwargs
        img = kwargs["source"]
        self.last_image_size = img.size
        return [_FakeResult(self._detections, img.width, img.height)]


def _make_jpeg_bytes(
    width: int = 100, height: int = 80, exif_orientation: int | None = None
) -> bytes:
    buf = io.BytesIO()
    img = Image.new("RGB", (width, height), color=(30, 80, 140))
    if exif_orientation is not None:
        exif = img.getexif()
        exif[0x0112] = exif_orientation  # Orientation
        img.save(buf, format="JPEG", exif=exif.tobytes())
    else:
        img.save(buf, format="JPEG")
    return buf.getvalue()


@contextmanager
def _isolated_sqlite(isolate_annotated_dir: bool = False) -> Iterator[Path]:
    """Use a temporary database (and image folder) during tests."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        tmp_db = tmp_path / "test_api_solarguard.db"

        orig_connect = database._connect
        orig_annotated_dir = main.ANNOTATED_DIR

        # Send every connection to the temp database
        database._connect = lambda db_path=tmp_db: orig_connect(tmp_db)
        database.init_db(tmp_db)

        if isolate_annotated_dir:
            tmp_annotated = tmp_path / "annotated"
            tmp_annotated.mkdir(parents=True, exist_ok=True)
            main.ANNOTATED_DIR = tmp_annotated

        try:
            yield tmp_path
        finally:
            database._connect = orig_connect
            main.ANNOTATED_DIR = orig_annotated_dir


def test_root_status_and_sync_endpoint() -> None:
    assert not inspect.iscoroutinefunction(main.inspect_panel), (
        "inspect_panel must be a sync def so FastAPI runs inference in the threadpool."
    )
    client = TestClient(main.app)
    res = client.get("/")
    assert res.status_code == 200
    body = res.json()
    assert body["system"] == "SolarGuard API"
    assert body["model_loaded"] is True
    print("✓ test_root_status_and_sync_endpoint passed.")


def test_inspect_saves_annotated_image_and_serves_static() -> None:
    original_model = main.model
    fake_model = _FakeYOLO([{"cls_id": 0, "conf": 0.91, "xyxy": [0.0, 0.0, 50.0, 80.0]}])
    main.model = fake_model
    created_image: Path | None = None

    with _isolated_sqlite(isolate_annotated_dir=False):
        try:
            client = TestClient(main.app)
            img_bytes = _make_jpeg_bytes(100, 80)
            res = client.post(
                "/api/inspect",
                files={"file": ("panel.jpg", img_bytes, "image/jpeg")},
            )
            assert res.status_code == 200, res.text
            data = res.json()
            created_image = main.ANNOTATED_DIR / f"{data['inspection_id']}.jpg"

            # YOLO settings
            assert fake_model.last_predict_kwargs["conf"] == 0.25
            assert fake_model.last_predict_kwargs["iou"] == 0.50
            assert fake_model.last_predict_kwargs["agnostic_nms"] is True

            # Annotated image is served
            assert data["annotated_image_url"].startswith("/static/annotated/SG-")
            static_res = client.get(data["annotated_image_url"])
            assert static_res.status_code == 200
            assert static_res.headers["content-type"] == "image/jpeg"

            # 0.5 * 1.8 = 0.90 (High)
            assert abs(data["raw_severity_score"] - 0.90) < 1e-4
            assert data["priority_level"] == "High"
        finally:
            if created_image is not None:
                created_image.unlink(missing_ok=True)
            main.model = original_model
    print("✓ test_inspect_saves_annotated_image_and_serves_static passed.")


def test_inspect_applies_exif_orientation() -> None:
    original_model = main.model
    # Orientation 6 turns 100x80 into 80x100
    fake_model = _FakeYOLO([])
    main.model = fake_model

    with _isolated_sqlite(isolate_annotated_dir=True):
        try:
            client = TestClient(main.app)
            img_bytes = _make_jpeg_bytes(100, 80, exif_orientation=6)
            res = client.post(
                "/api/inspect",
                files={"file": ("rotated.jpg", img_bytes, "image/jpeg")},
            )
            assert res.status_code == 200, res.text
            assert fake_model.last_image_size == (80, 100), (
                f"Expected EXIF-transposed size (80, 100), got {fake_model.last_image_size}"
            )
        finally:
            main.model = original_model
    print("✓ test_inspect_applies_exif_orientation passed.")


def test_inspect_rejects_oversized_and_invalid_uploads() -> None:
    client = TestClient(main.app)

    bad_type = client.post(
        "/api/inspect",
        files={"file": ("notes.txt", b"not an image", "text/plain")},
    )
    assert bad_type.status_code == 400

    corrupt_img = client.post(
        "/api/inspect",
        files={"file": ("broken.jpg", b"corrupt-bytes", "image/jpeg")},
    )
    assert corrupt_img.status_code == 400

    oversized = b"\xff\xd8\xff" + (b"\x00" * (15 * 1024 * 1024 + 10))
    too_big = client.post(
        "/api/inspect",
        files={"file": ("huge.jpg", oversized, "image/jpeg")},
    )
    assert too_big.status_code == 413, (
        f"Expected 413 Payload Too Large, got {too_big.status_code}"
    )
    print("✓ test_inspect_rejects_oversized_and_invalid_uploads passed.")


def test_priorities_sorting_filtering_and_disk_cleanup() -> None:
    original_model = main.model

    with _isolated_sqlite(isolate_annotated_dir=True):
        client = TestClient(main.app)
        try:
            # Low: 0.10
            main.model = _FakeYOLO(
                [{"cls_id": 2, "conf": 0.8, "xyxy": [0.0, 0.0, 10.0, 80.0]}]
            )
            r1 = client.post(
                "/api/inspect",
                files={"file": ("low.jpg", _make_jpeg_bytes(), "image/jpeg")},
            )
            assert r1.status_code == 200

            # High: 0.90
            main.model = _FakeYOLO(
                [{"cls_id": 0, "conf": 0.9, "xyxy": [0.0, 0.0, 50.0, 80.0]}]
            )
            r2 = client.post(
                "/api/inspect",
                files={"file": ("high.jpg", _make_jpeg_bytes(), "image/jpeg")},
            )
            assert r2.status_code == 200

            # Order and filter
            all_res = client.get("/api/priorities")
            assert all_res.status_code == 200
            body = all_res.json()
            queue = body["priority_queue"]
            assert len(queue) == 2, (
                f"Expected 2 records in isolated SQLite DB, got {len(queue)} "
                f"(total_records={body.get('total_records')})"
            )
            assert queue[0]["priority_level"] == "High"
            assert queue[1]["priority_level"] == "Low"

            high_only = client.get("/api/priorities?priority_filter=High")
            assert high_only.status_code == 200
            assert high_only.json()["total_records"] == 1

            assert len(list(main.ANNOTATED_DIR.glob("*.jpg"))) == 2

            # Clear removes records and images
            clear_res = client.delete("/api/priorities/clear")
            assert clear_res.status_code == 200
            assert client.get("/api/priorities").json()["total_records"] == 0
            assert list(main.ANNOTATED_DIR.glob("*.jpg")) == [], (
                "Expected /api/priorities/clear to delete annotated .jpg files from disk."
            )
        finally:
            main.model = original_model
    print("✓ test_priorities_sorting_filtering_and_disk_cleanup passed.")


def test_strict_cors_headers() -> None:
    client = TestClient(main.app)
    res = client.options(
        "/api/inspect",
        headers={
            "Origin": "https://evil.example.com",
            "Access-Control-Request-Method": "POST",
        },
    )
    assert res.headers.get("access-control-allow-origin") != "https://evil.example.com"
    assert res.headers.get("access-control-allow-credentials") != "true"
    print("✓ test_strict_cors_headers passed.")


if __name__ == "__main__":
    print("Running SolarGuard API Integration & Hardening Tests (SQLite)...")
    test_root_status_and_sync_endpoint()
    test_inspect_saves_annotated_image_and_serves_static()
    test_inspect_applies_exif_orientation()
    test_inspect_rejects_oversized_and_invalid_uploads()
    test_priorities_sorting_filtering_and_disk_cleanup()
    test_strict_cors_headers()
    print("\nSuccess: All API integration & hardening tests passed!")
