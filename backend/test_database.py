"""Unit tests for the SQLite storage."""

import tempfile
from pathlib import Path

from database import clear_inspections, fetch_priorities, init_db, insert_inspection


def _sample_record(inspection_id: str, filename: str, score: float, level: str) -> dict:
    return {
        "inspection_id": inspection_id,
        "filename": filename,
        "timestamp": "2026-12-06T08:00:00+00:00",
        "annotated_image_url": f"/static/annotated/{inspection_id}.jpg",
        "raw_severity_score": score,
        "normalized_severity_score": min(1.0, score),
        "priority_level": level,
        "recommendation": "Test recommendation.",
        "class_breakdown": [
            {
                "class_name": "Bird Droppings",
                "instances": 2,
                "coverage_ratio": 0.5,
                "score": score,
                "severity": level,
            }
        ],
        "detections": [
            {
                "class_name": "Bird Droppings",
                "confidence": 0.85,
                "bbox": [10.0, 20.0, 200.0, 300.0],
                "coverage_ratio": 0.25,
                "weight": 1.8,
            }
        ],
    }


def test_sqlite_persistence_and_ranking() -> None:
    with tempfile.TemporaryDirectory() as tmp_dir:
        db_path = Path(tmp_dir) / "test_solarguard.db"
        init_db(db_path)

        insert_inspection(_sample_record("SG-LOW001", "leaf.jpg", 0.0475, "Low"), db_path)
        insert_inspection(_sample_record("SG-HIGH01", "bird.jpg", 1.7750, "High"), db_path)
        insert_inspection(_sample_record("SG-HIGH02", "dust.jpg", 0.9608, "High"), db_path)

        # Highest score first
        total, records = fetch_priorities(db_path=db_path)
        assert total == 3
        assert [r["inspection_id"] for r in records] == ["SG-HIGH01", "SG-HIGH02", "SG-LOW001"]
        assert records[0]["class_breakdown"][0]["class_name"] == "Bird Droppings"
        assert records[0]["detections"][0]["bbox"] == [10.0, 20.0, 200.0, 300.0]
        print("✓ test_sqlite_persistence_and_ranking passed.")


def test_filtering_pagination_and_clear() -> None:
    with tempfile.TemporaryDirectory() as tmp_dir:
        db_path = Path(tmp_dir) / "test_solarguard.db"
        init_db(db_path)

        insert_inspection(_sample_record("SG-LOW001", "leaf.jpg", 0.0475, "Low"), db_path)
        insert_inspection(_sample_record("SG-HIGH01", "bird.jpg", 1.7750, "High"), db_path)
        insert_inspection(_sample_record("SG-HIGH02", "dust.jpg", 0.9608, "High"), db_path)

        # High only
        high_total, high_rows = fetch_priorities(priority_filter="High", db_path=db_path)
        assert high_total == 2
        assert len(high_rows) == 2

        # Medium is empty
        med_total, med_rows = fetch_priorities(priority_filter="Medium", db_path=db_path)
        assert med_total == 0
        assert med_rows == []

        # Second High record
        paged_total, paged_rows = fetch_priorities(
            priority_filter="High", offset=1, limit=1, db_path=db_path
        )
        assert paged_total == 2
        assert len(paged_rows) == 1
        assert paged_rows[0]["inspection_id"] == "SG-HIGH02"

        # Clear
        deleted = clear_inspections(db_path=db_path)
        assert deleted == 3
        after_total, after_rows = fetch_priorities(db_path=db_path)
        assert after_total == 0
        assert after_rows == []
        print("✓ test_filtering_pagination_and_clear passed.")


if __name__ == "__main__":
    print("Running SolarGuard SQLite Database Unit Tests...")
    test_sqlite_persistence_and_ranking()
    test_filtering_pagination_and_clear()
    print("\nSuccess: All SQLite persistence unit tests passed!")
