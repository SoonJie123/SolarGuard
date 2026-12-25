# SolarGuard — Edge AI Solar Panel Maintenance System

An Edge AI decision-support system for automated solar panel surface contamination (dirt) detection, severity scoring, and maintenance prioritization, aligned with **UN SDG 7 (Affordable and Clean Energy)**.

## Overview

Dust, bird droppings, and surface debris reduce solar panel energy yield, yet manual inspection across large arrays is slow and costly. **SolarGuard** combines a lightweight computer vision model (**YOLOv8n**), a **FastAPI** backend, an **SQLite** priority queue, and a web dashboard to automatically detect panel contamination, calculate maintenance severity, log inspection results, and serve prioritized alerts.

## Key Features

- **Automated Dirt Detection:** Custom-trained **YOLOv8n** object detection model (`best.pt`) optimized for lightweight Edge AI inference.
- **Severity Scoring & Prioritization:** Dedicated severity engine (`severity.py`) paired with an **SQLite** priority queue (`database.py`) to rank panels by contamination urgency.
- **Full-Stack REST API & Web Interface:** **FastAPI** backend (`main.py`) serving real-time inspection and alert endpoints to a lightweight web frontend (`frontend/index.html`).
- **Evaluation Pipeline & Benchmarks:** Automated test-split evaluation script (`evaluate_pipeline.py`) with reproducible CSV metrics and benchmark summaries.
- **Automated Test Suite:** Unit and API tests covering the FastAPI routes, SQLite database layer, and severity scoring logic.

## Tech Stack

- **AI / Computer Vision:** Python, YOLOv8n (Ultralytics), Google Colab
- **Backend & API:** FastAPI, REST APIs, SQLite
- **Frontend:** HTML, CSS, JavaScript
- **Testing & Evaluation:** pytest / unittest, CSV benchmarking

## Project Structure

```text
SolarGuard/
├── backend/
│   ├── evaluation_results/
│   │   ├── benchmark_summary.md       # Model & pipeline benchmark summary
│   │   └── test_split_evaluation.csv  # Per-sample test split metrics
│   ├── best.pt                        # Custom-trained YOLOv8n weights
│   ├── database.py                    # SQLite schema & maintenance priority queue
│   ├── evaluate_pipeline.py           # End-to-end evaluation script
│   ├── main.py                        # FastAPI application & REST endpoints
│   ├── requirements.txt               # Python dependencies
│   ├── severity.py                    # Contamination severity scoring logic
│   ├── test_api.py                    # API endpoint tests
│   ├── test_database.py               # Database & priority queue tests
│   └── test_severity.py               # Severity calculation unit tests
├── frontend/
│   └── index.html                     # Web dashboard interface
├── run.py                             # Application entry point
└── README.md
```

## Model Evaluation

Detailed test-split evaluation metrics and benchmark results are documented in:

- `backend/evaluation_results/benchmark_summary.md`
- `backend/evaluation_results/test_split_evaluation.csv`

## Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/SoonJie123/SolarGuard.git
cd SolarGuard
```

### 2. Install Dependencies

```bash
pip install -r backend/requirements.txt
```

### 3. Run the Application

```bash
python run.py
```

*(Alternatively, run the API directly with `uvicorn backend.main:app --reload` and open `http://127.0.0.1:8000/docs` for the interactive API docs.)*

## Running Tests

```bash
pytest backend/
```

## Author

**Lim Soon Jie**  
BSc (Hons) Computer Science — Sunway University
