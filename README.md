# Explainable DR screening support — research/demo prototype

A modular local prototype for exploring retinal-image capture quality, explainability architecture, FHIR-shaped referral data, and rural PHC workflow simulation.

> **Clinical limitation:** This is not a medical device or clinical decision system. It has not been validated, certified, or approved for diagnosis or treatment. The repository has no trained classifier/segmentation weights and contains no clinical image dataset. A passed capture-quality check is not a disease-screening result. Do not use patient data or make care decisions from this prototype.

## Repository layout

- `backend/` — FastAPI API, optical quality gate, weight-gated PyTorch model architecture, referral PDF, and discrete-event simulation.
- `frontend/` — React + Vite + Tailwind dashboard, local preview, overlay controls, FHIR JSON viewer, and audio guidance.
- `pipelines/` — Local dataset preprocessing; input data must be sourced and used under appropriate authorization.
- `data/` — Dataset placement instructions and ignored local dataset/output folders.
- `docs/` — Mathematical assumptions and independent calculation notes.

## One-click launch (Windows PowerShell)

From the repository root:

```powershell
.\run_all.ps1
```

The script creates a local backend virtual environment if needed, installs missing Python dependencies and frontend packages, then launches FastAPI and Vite in separate windows. Open `http://127.0.0.1:5173`. Press Ctrl+C in each server window to stop its server.

Manual startup:

```powershell
# Terminal 1
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m uvicorn main:app --host 127.0.0.1 --port 8000 --reload

# Terminal 2
cd frontend
npm ci
npm run dev -- --host 127.0.0.1
```

`GET http://127.0.0.1:8000/health` reports whether model checkpoints are configured. The optical capture gate and simulation are runnable without them. A quality-passing `/api/v1/screen` request returns HTTP 503 with an explicit explanation until a trained classifier checkpoint is installed; no random model predictions are presented as medical results.

## Model checkpoint integration

The expected local paths are:

- `backend/models/icdr_efficientnet_b4.pt` — trained `ICDRConceptModel.state_dict()` with compatible architecture, label mapping, and preprocessing.
- `backend/models/lesion_unet.pt` — optional trained `LesionUNet.state_dict()` for four pixel-mask channels: microaneurysms, hard exudates, hemorrhages, and optic disc.

Override paths with `DR_CLASSIFIER_WEIGHTS` and `DR_SEGMENTATION_WEIGHTS`. Model files are excluded from Git. Checkpoint loading is strict; incompatible files fail loudly. The repository provides model architecture only, not a training dataset, training recipe, calibration, regulatory evidence, or validation. Train and externally validate checkpoints with properly licensed, representative data before any research evaluation. The segmentation overlays remain unavailable without the independent segmentation checkpoint.

## API endpoints

- `GET /health` — API and checkpoint status.
- `POST /api/v1/screen` — image quality audit followed by model inference only when a trained classifier is present.
- `POST /api/v1/debug-calculations` — raw quality-gate values and, only when possible, class probabilities, entropy, and attribution activation statistics.
- `GET /api/v1/simulation-metrics` — deterministic Python PHC queue simulation.
- `GET /api/v1/simulation-script` — download matching-parameter MATLAB `.m` script.
- `POST /api/v1/fhir-bundle` — produce a draft FHIR R4 collection bundle.
- `POST /api/v1/download-report` — locally render a one-page PDF referral summary.

The FHIR JSON is a demonstration payload with LOINC `89083-0` and a general SNOMED CT code; it is not ABDM profile-validated or connected to ABHA services. Provide an ABHA ID only with appropriate consent and safeguards. Audio uses browser Web Speech API voices and depends on the selected browser's installed language support.

## Dataset preprocessing

Place authorized source images below `data/raw/train_images/`, then run:

```powershell
python pipelines/preprocess_dataset.py
```

Alternative paths and image size can be passed via `--input-dir`, `--output-dir`, and `--target-size`. Images failing focus, illumination, or RMS contrast checks are reported and not written.

## Validation

```powershell
python -m unittest discover -s backend/tests -v
python -m py_compile backend/main.py backend/safety_engine.py backend/simulink_capacity_model.py backend/report_generator.py pipelines/preprocess_dataset.py
cd frontend
npm run build
```

## Solo Git workflow

Review the staged diff and push only after validating the repository and confirming the remote:

```powershell
git status
git diff --check
git diff
git add .gitignore README.md backend frontend/src pipelines data docs run_all.ps1
git diff --cached --check
git commit -m "Build explainable DR screening support prototype"
git push origin main
```

The command sequence assumes the local branch is `main` and `origin` is the intended repository. No model weights, raw/processed datasets, secrets, or virtual environments should be committed.
