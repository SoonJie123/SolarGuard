import argparse
import csv
import statistics
import time
from collections import Counter
from pathlib import Path

import httpx
from PIL import Image, ImageOps
from ultralytics import YOLO

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def find_weights(explicit_path: str | None) -> Path | None:
    if explicit_path:
        p = Path(explicit_path)
        return p if p.exists() else None
    for candidate in [Path("models/best.pt"), Path("best.pt"), Path("../best.pt")]:
        if candidate.exists():
            return candidate
    return None


def collect_images(test_dir: Path, limit: int = 0) -> list[Path]:
    imgs = sorted(
        p for p in test_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    if limit > 0:
        return imgs[:limit]
    return imgs


def verify_api_online(api_base: str) -> None:
    """Stop early if the API is not running."""
    try:
        with httpx.Client(timeout=5.0) as client:
            resp = client.get(f"{api_base}/")
            resp.raise_for_status()
    except Exception as exc:
        raise SystemExit(
            f"\n[ERROR] Cannot reach FastAPI backend at {api_base} ({exc}).\n"
            "Start Uvicorn in Terminal 1 first:\n"
            "  python -m uvicorn main:app --host 127.0.0.1 --port 8000\n"
            "Then re-run this script in Terminal 2."
        )


def percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, int(round((pct / 100.0) * (len(sorted_vals) - 1))))
    return sorted_vals[idx]


def benchmark_yolo_cpu(weights_path: Path, images: list[Path]) -> list[float]:
    print(f"\n[1/2] Benchmarking pure YOLOv8n CPU inference using: {weights_path}")
    model = YOLO(str(weights_path))

    # Warm-up run, not timed
    with Image.open(images[0]) as warmup_img:
        warmup_rgb = ImageOps.exif_transpose(warmup_img).convert("RGB")
        model.predict(warmup_rgb, conf=0.25, agnostic_nms=True, verbose=False)

    latencies_ms: list[float] = []
    for idx, img_path in enumerate(images, start=1):
        with Image.open(img_path) as img:
            rgb_img = ImageOps.exif_transpose(img).convert("RGB")
        t0 = time.perf_counter()
        model.predict(rgb_img, conf=0.25, agnostic_nms=True, verbose=False)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(elapsed_ms)
        if idx % 15 == 0 or idx == len(images):
            print(f"  CPU inference progress: {idx}/{len(images)} images...")
    return latencies_ms


def evaluate_live_api(api_base: str, images: list[Path], clear_before: bool) -> list[dict]:
    print(f"\n[2/2] Evaluating end-to-end FastAPI pipeline at: {api_base}")
    rows: list[dict] = []

    with httpx.Client(timeout=60.0) as client:
        if clear_before:
            print("  Clearing existing queue before benchmark...")
            client.delete(f"{api_base}/api/priorities/clear").raise_for_status()

        for idx, img_path in enumerate(images, start=1):
            with Image.open(img_path) as img:
                w, h = ImageOps.exif_transpose(img).size

            mime = "image/png" if img_path.suffix.lower() == ".png" else "image/jpeg"
            with open(img_path, "rb") as f:
                file_bytes = f.read()

            t0 = time.perf_counter()
            resp = client.post(
                f"{api_base}/api/inspect",
                files={"file": (img_path.name, file_bytes, mime)},
            )
            e2e_ms = (time.perf_counter() - t0) * 1000.0
            resp.raise_for_status()
            data = resp.json()

            breakdown = data.get("class_breakdown") or []
            dominant_class = breakdown[0]["class_name"] if breakdown else "Clean"

            rows.append({
                "filename": img_path.name,
                "inspection_id": data["inspection_id"],
                "width": w,
                "height": h,
                "e2e_api_ms": round(e2e_ms, 2),
                "num_detections": len(data.get("detections", [])),
                "dominant_class": dominant_class,
                "raw_severity_score": round(float(data["raw_severity_score"]), 4),
                "normalized_severity_score": round(float(data["normalized_severity_score"]), 4),
                "predicted_priority": data["priority_level"],
                "human_expected_priority": "",
            })

            if idx % 15 == 0 or idx == len(images):
                print(f"  API pipeline progress: {idx}/{len(images)} images...")

    return rows


def write_reports(out_dir: Path, rows: list[dict], cpu_ms: list[float] | None) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    for idx, row in enumerate(rows):
        row["yolo_cpu_ms"] = round(cpu_ms[idx], 2) if cpu_ms else ""

    csv_path = out_dir / "test_split_evaluation.csv"
    fieldnames = [
        "filename",
        "inspection_id",
        "width",
        "height",
        "yolo_cpu_ms",
        "e2e_api_ms",
        "num_detections",
        "dominant_class",
        "raw_severity_score",
        "normalized_severity_score",
        "predicted_priority",
        "human_expected_priority",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    e2e_sorted = sorted(r["e2e_api_ms"] for r in rows)
    e2e_mean = statistics.mean(e2e_sorted)
    e2e_median = statistics.median(e2e_sorted)
    e2e_p95 = percentile(e2e_sorted, 95)

    priority_counts = Counter(r["predicted_priority"] for r in rows)
    dominant_counts = Counter(r["dominant_class"] for r in rows)
    total = len(rows)

    md_lines = [
        "# SolarGuard Test-Split Benchmark Summary",
        "",
        f"**Total Images Evaluated:** {total}",
        "",
        "## 1. Latency & Throughput Comparison (Local CPU vs. Colab GPU Baseline)",
        "",
        "| Benchmark Stage | Mean Latency (ms) | Median p50 (ms) | p95 Latency (ms) | Throughput (FPS) |",
        "| :--- | :---: | :---: | :---: | :---: |",
        "| Colab Tesla T4 GPU (Reference Baseline) | 12.60 | — | — | ~79.4 |",
    ]

    if cpu_ms:
        cpu_sorted = sorted(cpu_ms)
        cpu_mean = statistics.mean(cpu_sorted)
        cpu_median = statistics.median(cpu_sorted)
        cpu_p95 = percentile(cpu_sorted, 95)
        cpu_fps = 1000.0 / cpu_mean if cpu_mean > 0 else 0.0
        md_lines.append(
            f"| Local CPU – Pure YOLOv8n Inference | {cpu_mean:.2f} | {cpu_median:.2f} | {cpu_p95:.2f} | {cpu_fps:.2f} |"
        )

    e2e_fps = 1000.0 / e2e_mean if e2e_mean > 0 else 0.0
    md_lines.extend([
        f"| Local CPU – End-to-End FastAPI + Sweep-Line + SQLite | {e2e_mean:.2f} | {e2e_median:.2f} | {e2e_p95:.2f} | {e2e_fps:.2f} |",
        "",
        "## 2. Predicted Maintenance Priority Distribution",
        "",
        "| Priority Level | Image Count | Share (%) |",
        "| :--- | :---: | :---: |",
    ])
    for level in ["High", "Medium", "Low"]:
        cnt = priority_counts.get(level, 0)
        pct = (cnt / total * 100.0) if total else 0.0
        md_lines.append(f"| **{level}** | {cnt} | {pct:.1f}% |")

    md_lines.extend([
        "",
        "## 3. Dominant Defect Class Distribution",
        "",
        "| Dominant Class | Image Count | Share (%) |",
        "| :--- | :---: | :---: |",
    ])
    for cls_name, cnt in dominant_counts.most_common():
        pct = (cnt / total * 100.0) if total else 0.0
        md_lines.append(f"| {cls_name} | {cnt} | {pct:.1f}% |")

    md_path = out_dir / "benchmark_summary.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    print("\n" + "=" * 60)
    print("\n".join(md_lines))
    print("=" * 60)
    print(f"\nSaved CSV:     {csv_path.resolve()}")
    print(f"Saved Summary: {md_path.resolve()}")


def main() -> None:
    parser = argparse.ArgumentParser(description="SolarGuard benchmark and evaluation")
    parser.add_argument("--test-dir", required=True, help="Folder containing test images")
    parser.add_argument("--api-base", default="http://127.0.0.1:8000", help="Running FastAPI base URL")
    parser.add_argument("--weights", default=None, help="Optional path to best.pt for pure CPU benchmark")
    parser.add_argument("--clear-before", action="store_true", help="Clear existing SQLite queue before running")
    parser.add_argument("--limit", type=int, default=0, help="Optional max images to evaluate (0 = all)")
    parser.add_argument("--out-dir", default="evaluation_results", help="Output folder for CSV and summary")
    args = parser.parse_args()

    test_dir = Path(args.test_dir)
    if not test_dir.exists():
        raise SystemExit(f"Error: test directory not found: {test_dir}")

    verify_api_online(args.api_base)

    images = collect_images(test_dir, limit=args.limit)
    if not images:
        raise SystemExit(f"Error: no images found in {test_dir}")
    print(f"API Online at {args.api_base}. Found {len(images)} test images in {test_dir}")

    weights_path = find_weights(args.weights)
    cpu_ms = benchmark_yolo_cpu(weights_path, images) if weights_path else None
    if not weights_path:
        print("Note: best.pt not auto-detected locally; skipping pure CPU stage (pass --weights to include it).")

    rows = evaluate_live_api(args.api_base, images, args.clear_before)
    write_reports(Path(args.out_dir), rows, cpu_ms)


if __name__ == "__main__":
    main()
