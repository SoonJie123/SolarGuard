"""SolarGuard FastAPI backend."""

import io
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import BaseModel
from ultralytics import YOLO

from severity import compute_severity
from database import clear_inspections, fetch_priorities, init_db, insert_inspection

# Folders and limits
BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
ANNOTATED_DIR = STATIC_DIR / "annotated"
ANNOTATED_DIR.mkdir(parents=True, exist_ok=True)
DB_PATH = BASE_DIR / "solarguard.db"
init_db(DB_PATH)

MAX_UPLOAD_BYTES = 15 * 1024 * 1024  # 15 MB

MODEL_PATH = BASE_DIR / "best.pt"
if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model file not found at {MODEL_PATH}")

model = YOLO(str(MODEL_PATH))

app = FastAPI(
    title="SolarGuard Decision-Support API",
    description="Web-based computer vision system for solar panel dirt detection and maintenance prioritization.",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$",
    allow_credentials=False,
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["Content-Type", "Accept"],
)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

# Response models
class DetectionDetail(BaseModel):
    class_name: str
    confidence: float
    bbox: List[float]
    coverage_ratio: float
    weight: float


class ClassSeveritySummary(BaseModel):
    class_name: str
    instances: int
    coverage_ratio: float
    score: float
    severity: str


class InspectionResponse(BaseModel):
    inspection_id: str
    filename: str
    timestamp: str
    annotated_image_url: str
    raw_severity_score: float
    normalized_severity_score: float
    priority_level: str
    recommendation: str
    class_breakdown: List[ClassSeveritySummary]
    detections: List[DetectionDetail]


def _decode_uploaded_image(file: UploadFile) -> Image.Image:
    """Check the uploaded file and return an RGB image."""
    content_type = file.content_type or ""
    if not content_type.startswith("image/"):
        raise HTTPException(
            status_code=400, detail="Invalid file type. Please upload an image."
        )

    contents = file.file.read(MAX_UPLOAD_BYTES + 1)
    if not contents:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(contents) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413, detail="File size exceeds the 15 MB limit."
        )

    try:
        with Image.open(io.BytesIO(contents)) as opened:
            transposed = ImageOps.exif_transpose(opened)
            return transposed.convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise HTTPException(
            status_code=400, detail=f"Failed to decode image: {exc}"
        ) from exc


def _extract_detections(results: Any, class_names: Dict[int, str]) -> List[Dict[str, Any]]:
    """Get class, confidence and box from the YOLO result."""
    raw_detections: List[Dict[str, Any]] = []
    boxes = results.boxes
    for i in range(len(boxes)):
        cls_id = int(boxes.cls[i].item())
        if cls_id not in class_names:
            raise HTTPException(
                status_code=500, detail=f"Model returned unknown class ID: {cls_id}"
            )
        raw_detections.append({
            "class_name": class_names[cls_id],
            "confidence": float(boxes.conf[i].item()),
            "bbox": boxes.xyxy[i].tolist(),
        })
    return raw_detections


# Endpoints
@app.get("/", tags=["System"])
def root_status() -> Dict[str, Any]:
    return {
        "system": "SolarGuard API",
        "status": "operational",
        "model_loaded": True,
        "classes": list(model.names.values()),
    }


@app.post("/api/inspect", response_model=InspectionResponse, tags=["Inspection"])
def inspect_panel(file: UploadFile = File(...)) -> Dict[str, Any]:
    """Inspect a panel image and save the result."""
    image = _decode_uploaded_image(file)

    # Run detection
    results = model.predict(
        source=image,
        imgsz=640,
        conf=0.25,
        iou=0.50,
        agnostic_nms=True,
        verbose=False,
    )[0]

    inspection_id = f"SG-{uuid.uuid4().hex[:8].upper()}"
    annotated_filename = f"{inspection_id}.jpg"
    annotated_filepath = ANNOTATED_DIR / annotated_filename
    annotated_bgr = results.plot()
    Image.fromarray(annotated_bgr[..., ::-1]).save(
        annotated_filepath, format="JPEG", quality=85
    )

    raw_detections = _extract_detections(results, model.names)
    severity_output = compute_severity(raw_detections, image.width, image.height)

    record = {
        "inspection_id": inspection_id,
        "filename": file.filename or "unknown.jpg",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "annotated_image_url": f"/static/annotated/{annotated_filename}",
        **severity_output,
    }

    insert_inspection(record, DB_PATH)
    return record


@app.get("/api/priorities", tags=["Maintenance"])
def get_priorities(
    priority_filter: Optional[Literal["High", "Medium", "Low"]] = Query(None),
    offset: int = Query(0, ge=0),
    limit: Optional[int] = Query(None, ge=1, le=500),
) -> Dict[str, Any]:
    total_records, records = fetch_priorities(
        priority_filter=priority_filter,
        offset=offset,
        limit=limit,
        db_path=DB_PATH,
    )
    return {
        "total_records": total_records,
        "priority_queue": records,
    }


@app.delete("/api/priorities/clear", tags=["Maintenance"])
def clear_priorities() -> Dict[str, str]:
    deleted_rows = clear_inspections(db_path=DB_PATH)
    for jpg_file in ANNOTATED_DIR.glob("*.jpg"):
        try:
            jpg_file.unlink()
        except OSError:
            pass
    return {
        "status": "success",
        "message": f"Cleared {deleted_rows} inspection record(s) and annotated images.",
    }