# SolarGuard Test-Split Benchmark Summary

**Total Images Evaluated:** 590

## 1. Latency & Throughput Comparison (Local CPU vs. Colab GPU Baseline)

| Benchmark Stage | Mean Latency (ms) | Median p50 (ms) | p95 Latency (ms) | Throughput (FPS) |
| :--- | :---: | :---: | :---: | :---: |
| Colab Tesla T4 GPU (Reference Baseline) | 12.60 | — | — | ~79.4 |
| Local CPU – Pure YOLOv8n Inference | 55.59 | 51.44 | 82.35 | 17.99 |
| Local CPU – End-to-End FastAPI + Sweep-Line + SQLite | 126.53 | 93.94 | 259.31 | 7.90 |

## 2. Predicted Maintenance Priority Distribution

| Priority Level | Image Count | Share (%) |
| :--- | :---: | :---: |
| **High** | 359 | 60.8% |
| **Medium** | 46 | 7.8% |
| **Low** | 185 | 31.4% |

## 3. Dominant Defect Class Distribution

| Dominant Class | Image Count | Share (%) |
| :--- | :---: | :---: |
| Dust Accumulation | 280 | 47.5% |
| Clean | 141 | 23.9% |
| Bird Droppings | 139 | 23.6% |
| Mud Stains | 17 | 2.9% |
| Leaf Debris | 13 | 2.2% |
