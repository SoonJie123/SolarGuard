"""Severity and priority scoring."""

from typing import Any, Dict, List, Tuple

# Weight of each class
WEIGHTS: Dict[str, float] = {
    "Clean": 0.0,
    "Dust Accumulation": 1.0,
    "Leaf Debris": 1.3,
    "Mud Stains": 1.7,
    "Bird Droppings": 1.8,
}

# Priority thresholds
T_MEDIUM: float = 0.15
T_HIGH: float = 0.40

RECOMMENDATIONS: Dict[str, str] = {
    "High": "Immediate cleaning recommended (high power-loss or hot-spot risk).",
    "Medium": "Schedule cleaning in the next routine maintenance cycle.",
    "Low": "No immediate cleaning needed; panel operating normally.",
}


def get_class_weight(class_name: str) -> float:
    """Return the class weight."""
    if class_name not in WEIGHTS:
        raise ValueError(f"Unknown defect class: {class_name!r}")
    return WEIGHTS[class_name]


def get_priority_band(score: float) -> str:
    """Return Low, Medium or High."""
    if score >= T_HIGH:
        return "High"
    if score >= T_MEDIUM:
        return "Medium"
    return "Low"


def calculate_exact_union_coverage(
    boxes: List[List[float]], img_width: int, img_height: int
) -> float:
    """Fraction of the image covered by the boxes (sweep-line)."""
    if not boxes or img_width <= 0 or img_height <= 0:
        return 0.0

    # Clip boxes to the image and skip empty ones
    clipped_boxes: List[Tuple[float, float, float, float]] = []
    for box in boxes:
        if len(box) < 4:
            continue
        x1, y1, x2, y2 = box[:4]
        cx1 = max(0.0, min(float(x1), float(img_width)))
        cy1 = max(0.0, min(float(y1), float(img_height)))
        cx2 = max(0.0, min(float(x2), float(img_width)))
        cy2 = max(0.0, min(float(y2), float(img_height)))

        if cx2 > cx1 and cy2 > cy1:
            clipped_boxes.append((cx1, cy1, cx2, cy2))

    if not clipped_boxes:
        return 0.0

    # Sorted x edges
    x_coords: List[float] = sorted(
        list(set([b[0] for b in clipped_boxes] + [b[2] for b in clipped_boxes]))
    )

    total_union_area: float = 0.0

    # Check each vertical strip
    for i in range(len(x_coords) - 1):
        x_left = x_coords[i]
        x_right = x_coords[i + 1]
        width = x_right - x_left

        # Boxes covering this strip
        y_intervals: List[Tuple[float, float]] = []
        for x1, y1, x2, y2 in clipped_boxes:
            if x1 <= x_left and x2 >= x_right:
                y_intervals.append((y1, y2))

        if not y_intervals:
            continue

        # Merge overlaps
        y_intervals.sort(key=lambda item: item[0])
        merged_y_intervals: List[Tuple[float, float]] = []
        current_start, current_end = y_intervals[0]

        for next_start, next_end in y_intervals[1:]:
            if next_start <= current_end:
                current_end = max(current_end, next_end)
            else:
                merged_y_intervals.append((current_start, current_end))
                current_start, current_end = next_start, next_end
        merged_y_intervals.append((current_start, current_end))

        # Add strip area
        strip_height = sum(end - start for start, end in merged_y_intervals)
        total_union_area += width * strip_height

    # Divide by image area
    total_image_area = float(img_width * img_height)
    return min(1.0, max(0.0, total_union_area / total_image_area))


def compute_severity(
    detections: List[Dict[str, Any]], img_width: int, img_height: int
) -> Dict[str, Any]:
    """Score each class. The worst class sets the priority."""
    per_detection_details: List[Dict[str, Any]] = []
    boxes_by_class: Dict[str, List[List[float]]] = {}

    for det in detections:
        class_name = det["class_name"]
        weight = get_class_weight(class_name)
        raw_bbox = det["bbox"]
        clipped_coverage = calculate_exact_union_coverage(
            [raw_bbox], img_width, img_height
        )

        per_detection_details.append({
            "class_name": class_name,
            "confidence": round(float(det["confidence"]), 3),
            "bbox": [round(float(coord), 1) for coord in raw_bbox],
            "coverage_ratio": round(clipped_coverage, 4),
            "weight": weight,
        })

        boxes_by_class.setdefault(class_name, []).append(raw_bbox)

    class_breakdowns: List[Dict[str, Any]] = []
    worst_score: float = 0.0

    for class_name, boxes in boxes_by_class.items():
        weight = get_class_weight(class_name)
        if weight == 0.0:  # Skip Clean
            continue

        union_cov = calculate_exact_union_coverage(boxes, img_width, img_height)
        score = weight * union_cov
        worst_score = max(worst_score, score)

        class_breakdowns.append({
            "class_name": class_name,
            "instances": len(boxes),
            "coverage_ratio": round(union_cov, 4),
            "score": round(score, 4),
            "severity": get_priority_band(score),
        })

    # Use the unrounded score
    overall_priority = get_priority_band(worst_score)

    return {
        "raw_severity_score": round(worst_score, 4),
        "normalized_severity_score": round(min(1.0, worst_score), 4),
        "priority_level": overall_priority,
        "recommendation": RECOMMENDATIONS[overall_priority],
        "class_breakdown": class_breakdowns,
        "detections": per_detection_details,
    }
