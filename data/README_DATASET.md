# Local dataset directories

This repository does not include a training corpus, clinical labels, or a set of individual demo fundus images. `sample_demo_images/dataset.png` is a reference montage, not a validated test set.

Place only legally obtained, appropriately consented images and labels in local ignored paths such as:

- `raw/train_images/` — source images
- `raw/train.csv` — labels and local image identifiers (keep ignored / private)
- `processed/` — generated 380 × 380 quality-passed images

The preprocessing script does not train a model and cannot establish diagnostic performance. Follow each dataset's license, privacy requirements, and permitted use. Do not commit raw or processed patient data, labels, model weights, ABHA identifiers, or other sensitive information.
