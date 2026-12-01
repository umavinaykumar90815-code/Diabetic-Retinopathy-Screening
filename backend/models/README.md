# Local model checkpoints

Model weights are not included in this repository. Do not treat initialized model layers as trained predictions.

- `icdr_efficientnet_b4.pt`: strict PyTorch `state_dict` compatible with `ICDRConceptModel`.
- `lesion_unet.pt`: optional strict PyTorch `state_dict` compatible with `LesionUNet`; output channel order is microaneurysms, hard exudates, hemorrhages, optic disc.

Use `DR_CLASSIFIER_WEIGHTS` and `DR_SEGMENTATION_WEIGHTS` to point to other local files. The ICDR model must be trained with the same class and concept ordering and the documented preprocessing. The segmentation model requires independently labeled pixel masks. Validate calibration, performance, generalization, and intended clinical use before generating results. Model files are excluded from Git.
