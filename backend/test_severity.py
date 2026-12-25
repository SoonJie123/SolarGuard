"""Unit tests for severity scoring."""

from severity import calculate_exact_union_coverage, compute_severity


def test_clean_panel() -> None:
    dets = [{"class_name": "Clean", "confidence": 0.95, "bbox": [0, 0, 640, 640]}]
    res = compute_severity(dets, 640, 640)
    assert res["raw_severity_score"] == 0.0
    assert res["normalized_severity_score"] == 0.0
    assert res["priority_level"] == "Low"
    assert res["class_breakdown"] == []
    print("✓ test_clean_panel passed.")


def test_exact_single_box_coverage() -> None:
    # Half width = 50%
    box = [0, 0, 320, 640]
    cov = calculate_exact_union_coverage([box], 640, 640)
    assert abs(cov - 0.5) < 1e-7, f"Expected exactly 0.5 coverage, got {cov}"
    print("✓ test_exact_single_box_coverage passed.")


def test_box_clipping_and_out_of_bounds() -> None:
    # Oversized box is clipped to 100%
    box = [-50, -50, 700, 700]
    cov = calculate_exact_union_coverage([box], 640, 640)
    assert abs(cov - 1.0) < 1e-7, f"Expected clipped 1.0 coverage, got {cov}"

    # Per-detection coverage is clipped too
    dets = [{"class_name": "Dust Accumulation", "confidence": 0.90, "bbox": box}]
    res = compute_severity(dets, 640, 640)
    assert res["detections"][0]["coverage_ratio"] == 1.0
    print("✓ test_box_clipping_and_out_of_bounds passed.")


def test_identical_overlapping_boxes_union() -> None:
    # Identical boxes count once
    box = [0, 0, 320, 640]
    dets = [
        {"class_name": "Dust Accumulation", "confidence": 0.88, "bbox": box},
        {"class_name": "Dust Accumulation", "confidence": 0.92, "bbox": box},
    ]
    res = compute_severity(dets, 640, 640)
    # 0.5 * 1.0 = 0.50
    assert abs(res["raw_severity_score"] - 0.50) < 1e-7, (
        f"Expected exactly 0.50, got {res['raw_severity_score']}"
    )
    assert res["priority_level"] == "High"
    print("✓ test_identical_overlapping_boxes_union passed.")


def test_partial_overlap_and_l_shape_union() -> None:
    # Partial overlap: 20000 + 20000 - 5000 = 35000
    partial_boxes = [[0, 0, 200, 100], [100, 50, 300, 150]]
    partial_cov = calculate_exact_union_coverage(partial_boxes, 1000, 1000)
    assert abs(partial_cov - 0.035) < 1e-7, f"Expected 0.035, got {partial_cov}"

    # L-shape: 30000 + 30000 - 10000 = 50000
    l_shape_boxes = [[0, 0, 100, 300], [0, 0, 300, 100]]
    l_cov = calculate_exact_union_coverage(l_shape_boxes, 1000, 1000)
    assert abs(l_cov - 0.05) < 1e-7, f"Expected 0.05, got {l_cov}"

    # 0.05 * 1.7 = 0.085
    dets = [
        {"class_name": "Mud Stains", "confidence": 0.90, "bbox": [0, 0, 100, 300]},
        {"class_name": "Mud Stains", "confidence": 0.87, "bbox": [0, 0, 300, 100]},
    ]
    res = compute_severity(dets, 1000, 1000)
    assert abs(res["raw_severity_score"] - 0.085) < 1e-7
    assert res["class_breakdown"][0]["instances"] == 2
    print("✓ test_partial_overlap_and_l_shape_union passed.")


def test_off_canvas_and_degenerate_boxes_zero_score() -> None:
    # Outside, empty or inverted boxes score 0
    off_canvas_dets = [
        {"class_name": "Bird Droppings", "confidence": 0.90, "bbox": [700, 700, 900, 900]},
        {"class_name": "Bird Droppings", "confidence": 0.88, "bbox": [-200, -200, -10, -10]},
        {"class_name": "Leaf Debris", "confidence": 0.85, "bbox": [100, 100, 100, 200]},
        {"class_name": "Mud Stains", "confidence": 0.80, "bbox": [300, 200, 100, 100]},
    ]
    res = compute_severity(off_canvas_dets, 640, 640)
    assert res["raw_severity_score"] == 0.0
    assert res["priority_level"] == "Low"
    for item in res["class_breakdown"]:
        assert item["coverage_ratio"] == 0.0
        assert item["score"] == 0.0

    print("✓ test_off_canvas_and_degenerate_boxes_zero_score passed.")


def test_worst_class_priority() -> None:
    # Different classes are scored separately
    dets = [
        # 0.10 * 1.3 = 0.13 (Low)
        {"class_name": "Leaf Debris", "confidence": 0.85, "bbox": [0, 0, 500, 200]},
        # 0.25 * 1.8 = 0.45 (High)
        {"class_name": "Bird Droppings", "confidence": 0.80, "bbox": [0, 0, 500, 500]},
    ]
    res = compute_severity(dets, 1000, 1000)
    assert res["priority_level"] == "High"
    assert abs(res["raw_severity_score"] - 0.45) < 1e-7, (
        f"Expected worst-class score 0.45, got {res['raw_severity_score']}"
    )
    assert len(res["class_breakdown"]) == 2
    print("✓ test_worst_class_priority passed.")


def test_priority_threshold_boundaries() -> None:
    # Values just below and at each threshold
    cases = [
        (1499, "Low"),    # 0.1499 < 0.15
        (1500, "Medium"), # 0.1500 >= 0.15
        (3999, "Medium"), # 0.3999 < 0.40
        (4000, "High"),   # 0.4000 >= 0.40
    ]
    for width, expected_band in cases:
        res = compute_severity(
            [{"class_name": "Dust Accumulation", "confidence": 0.90, "bbox": [0, 0, width, 10000]}],
            10000,
            10000,
        )
        assert res["priority_level"] == expected_band, (
            f"Width {width}: expected {expected_band}, got {res['priority_level']}"
        )
    print("✓ test_priority_threshold_boundaries passed.")


def test_boundary_rounding_consistency() -> None:
    # 0.39996 rounds to 0.4000 but is still Medium
    res_high_edge = compute_severity(
        [{"class_name": "Dust Accumulation", "confidence": 0.90, "bbox": [0, 0, 3999.6, 10000]}],
        10000,
        10000,
    )
    assert res_high_edge["class_breakdown"][0]["severity"] == "Medium"
    assert res_high_edge["priority_level"] == "Medium"

    # 0.14996 rounds to 0.1500 but is still Low
    res_med_edge = compute_severity(
        [{"class_name": "Dust Accumulation", "confidence": 0.90, "bbox": [0, 0, 1499.6, 10000]}],
        10000,
        10000,
    )
    assert res_med_edge["class_breakdown"][0]["severity"] == "Low"
    assert res_med_edge["priority_level"] == "Low"
    print("✓ test_boundary_rounding_consistency passed.")


def test_unknown_defect_class_raises_loudly() -> None:
    dets = [{"class_name": "Unknown Defect", "confidence": 0.75, "bbox": [0, 0, 100, 100]}]
    try:
        compute_severity(dets, 640, 640)
    except (KeyError, ValueError):
        print("✓ test_unknown_defect_class_raises_loudly passed.")
        return
    raise AssertionError("Expected KeyError or ValueError for unknown defect class, but none was raised.")


if __name__ == "__main__":
    print("Running SolarGuard Exact Severity Logic Unit Tests...")
    test_clean_panel()
    test_exact_single_box_coverage()
    test_box_clipping_and_out_of_bounds()
    test_identical_overlapping_boxes_union()
    test_partial_overlap_and_l_shape_union()
    test_off_canvas_and_degenerate_boxes_zero_score()
    test_worst_class_priority()
    test_priority_threshold_boundaries()
    test_boundary_rounding_consistency()
    test_unknown_defect_class_raises_loudly()
    print("\nSuccess: All 10 mathematically exact severity unit tests passed!")
