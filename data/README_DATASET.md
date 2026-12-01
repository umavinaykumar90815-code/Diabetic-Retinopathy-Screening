# Dataset Directory Guide

1. **`sample_demo_images/`**: Contains 5–10 lightweight retinal images committed to Git so all team members can immediately test the screening dashboard and `/api/v1/debug-calculations` endpoint.
2. **`raw/`**: Place full downloaded datasets (such as APTOS 2019 Blindness Detection or IDRiD) inside `data/raw/train_images/` and `data/raw/train.csv`. This folder is excluded via `.gitignore`.
3. **`processed/`**: Generated automatically when running `python pipelines/preprocess_dataset.py` (380x380 CLAHE-enhanced circular FOV images).