# Explainable AI Diabetic Retinopathy Screening System (Rural PHC Support)

A modular, edge-ready clinical decision support system built for rural Primary Health Centres (PHCs), featuring pre-flight optical safety gating, EfficientNet-B4 ordinal grading, Grad-CAM++ pixel-level attribution, MathWorks discrete-event capacity modeling, and ABDM-compliant clinical PDF generation.

## Repository Structure
- `backend/` — FastAPI server, PyTorch inference, Grad-CAM++ engine, mathematical proof inspector, simulation twin, and PDF generator.
- `frontend/` — React + Vite + TailwindCSS clinical screening dashboard and simulation visualizer.
- `pipelines/` — Dataset preprocessing (CLAHE + circular FOV crop) and model evaluation scripts.
- `data/` — Sample demo images (`sample_demo_images/`) and local dataset storage (`raw/`, `processed/`).
- `docs/` — Mathematical formulations, simulation proof, and ABDM compliance documentation.

## Quick Start

### 1. Backend Setup
```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m uvicorn main:app --host 0.0.0.0 --port 8000 --reload