from __future__ import annotations

import base64
import io
import json
import os
import re
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as functional
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from PIL import Image, UnidentifiedImageError
from starlette.concurrency import run_in_threadpool
from torchvision import models

from report_generator import generate_clinical_pdf
from safety_engine import FundusPreprocessor, FundusQualityGate
from simulink_capacity_model import RuralCapacityTwin

APP_VERSION = "3.0.0"
MAX_UPLOAD_BYTES = 12 * 1024 * 1024
MAX_IMAGE_PIXELS = 40_000_000
TARGET_SIZE = 380

BASE_DIR = Path(__file__).resolve().parent
CLASSIFIER_WEIGHTS = Path(
    os.getenv("DR_CLASSIFIER_WEIGHTS", str(BASE_DIR / "models" / "icdr_efficientnet_b4.pt"))
)
SEGMENTATION_WEIGHTS = Path(
    os.getenv("DR_SEGMENTATION_WEIGHTS", str(BASE_DIR / "models" / "lesion_unet.pt"))
)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

QUALITY_GATE = FundusQualityGate(
    blur_threshold=100.0,
    illumination_range=(35.0, 220.0),
    min_contrast=25.0,
)
PREPROCESSOR = FundusPreprocessor()

ICDR_MAPPING: dict[int, dict[str, str]] = {
    0: {
        "grade_name": "Grade 0: No apparent DR",
        "clinical_definition": "No diabetic-retinopathy lesions identified by the model.",
        "urgency": "Routine review",
        "action": "Follow local screening guidance; clinician confirmation is required.",
        "color_code": "#10B981",
    },
    1: {
        "grade_name": "Grade 1: Mild NPDR",
        "clinical_definition": "Findings are compatible with mild non-proliferative DR.",
        "urgency": "Routine specialist review",
        "action": "Arrange clinician review and follow local diabetic eye screening guidance.",
        "color_code": "#3B82F6",
    },
    2: {
        "grade_name": "Grade 2: Moderate NPDR",
        "clinical_definition": "Findings are compatible with moderate non-proliferative DR.",
        "urgency": "Specialist referral",
        "action": "Refer for ophthalmologist assessment according to local protocol.",
        "color_code": "#F59E0B",
    },
    3: {
        "grade_name": "Grade 3: Severe NPDR",
        "clinical_definition": "Findings are compatible with severe non-proliferative DR.",
        "urgency": "Urgent specialist referral",
        "action": "Arrange prompt ophthalmologist assessment according to local protocol.",
        "color_code": "#F97316",
    },
    4: {
        "grade_name": "Grade 4: Proliferative DR",
        "clinical_definition": "Findings are compatible with proliferative DR.",
        "urgency": "Urgent specialist referral",
        "action": "Arrange urgent ophthalmologist assessment according to local protocol.",
        "color_code": "#EF4444",
    },
}

CONCEPT_NAMES = (
    "Microaneurysms",
    "Hard exudates",
    "Hemorrhages",
    "Neovascularization",
)
QUADRANT_NAMES = (
    "Superior-temporal",
    "Superior-nasal",
    "Inferior-temporal",
    "Inferior-nasal",
)
MASK_NAMES = ("microaneurysms", "hard_exudates", "hemorrhages", "optic_disc")
MASK_COLORS = {
    "microaneurysms": (255, 40, 40),
    "hard_exudates": (255, 220, 0),
    "hemorrhages": (255, 0, 180),
    "optic_disc": (0, 220, 255),
}


class ICDRConceptModel(nn.Module):
    """EfficientNet-B4 feature encoder with concept and cumulative-ordinal heads."""

    def __init__(self) -> None:
        super().__init__()
        backbone = models.efficientnet_b4(weights=None)
        self.features = backbone.features
        self.pool = backbone.avgpool
        feature_count = backbone.classifier[1].in_features
        self.concept_head = nn.Linear(feature_count, len(CONCEPT_NAMES))
        self.quadrant_head = nn.Linear(feature_count, len(QUADRANT_NAMES))
        self.severity_head = nn.Linear(len(CONCEPT_NAMES), 1)
        self.threshold_base = nn.Parameter(torch.tensor(-1.5))
        initial_increment = 0.54132485
        self.threshold_increments = nn.Parameter(torch.full((3,), initial_increment))

    @property
    def target_layer(self) -> nn.Module:
        return self.features[-1]

    def forward(self, image: torch.Tensor) -> dict[str, torch.Tensor]:
        features = self.pool(self.features(image)).flatten(1)
        concept_probabilities = torch.sigmoid(self.concept_head(features))
        severity = self.severity_head(concept_probabilities)
        increments = functional.softplus(self.threshold_increments)
        thresholds = torch.cat(
            (self.threshold_base.reshape(1), self.threshold_base + torch.cumsum(increments, 0))
        )
        ordinal_logits = severity - thresholds.unsqueeze(0)
        cumulative = torch.sigmoid(ordinal_logits)
        probabilities = torch.cat(
            (
                1.0 - cumulative[:, :1],
                cumulative[:, :-1] - cumulative[:, 1:],
                cumulative[:, -1:],
            ),
            dim=1,
        ).clamp_min(0.0)
        probabilities = probabilities / probabilities.sum(dim=1, keepdim=True).clamp_min(1e-8)
        return {
            "probabilities": probabilities,
            "concept_probabilities": concept_probabilities,
            "quadrant_probabilities": torch.softmax(self.quadrant_head(features), dim=1),
            "ordinal_logits": ordinal_logits,
            "severity_score": severity,
        }


class DoubleConv(nn.Module):
    def __init__(self, input_channels: int, output_channels: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(input_channels, output_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(output_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(output_channels, output_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(output_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, tensor: torch.Tensor) -> torch.Tensor:
        return self.layers(tensor)


class LesionUNet(nn.Module):
    """Four-channel U-Net head; usable only with separately trained segmentation weights."""

    def __init__(self) -> None:
        super().__init__()
        self.enc1 = DoubleConv(3, 32)
        self.enc2 = DoubleConv(32, 64)
        self.enc3 = DoubleConv(64, 128)
        self.bottleneck = DoubleConv(128, 256)
        self.dec3 = DoubleConv(256 + 128, 128)
        self.dec2 = DoubleConv(128 + 64, 64)
        self.dec1 = DoubleConv(64 + 32, 32)
        self.pool = nn.MaxPool2d(2)
        self.output = nn.Conv2d(32, len(MASK_NAMES), kernel_size=1)

    def forward(self, tensor: torch.Tensor) -> torch.Tensor:
        level1 = self.enc1(tensor)
        level2 = self.enc2(self.pool(level1))
        level3 = self.enc3(self.pool(level2))
        bottom = self.bottleneck(self.pool(level3))
        decoded = functional.interpolate(
            bottom, size=level3.shape[-2:], mode="bilinear", align_corners=False
        )
        decoded = self.dec3(torch.cat((decoded, level3), dim=1))
        decoded = functional.interpolate(
            decoded, size=level2.shape[-2:], mode="bilinear", align_corners=False
        )
        decoded = self.dec2(torch.cat((decoded, level2), dim=1))
        decoded = functional.interpolate(
            decoded, size=level1.shape[-2:], mode="bilinear", align_corners=False
        )
        decoded = self.dec1(torch.cat((decoded, level1), dim=1))
        return self.output(decoded)


def _read_state_dict(path: Path) -> dict[str, torch.Tensor]:
    checkpoint = torch.load(path, map_location=DEVICE, weights_only=True)
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        checkpoint = checkpoint["state_dict"]
    if not isinstance(checkpoint, dict) or not all(
        isinstance(key, str) and isinstance(value, torch.Tensor)
        for key, value in checkpoint.items()
    ):
        raise ValueError(
            f"{path} must contain a PyTorch state_dict or a mapping with a 'state_dict' key."
        )
    if checkpoint and all(key.startswith("module.") for key in checkpoint):
        checkpoint = {key.removeprefix("module."): value for key, value in checkpoint.items()}
    return checkpoint


def _load_weights(model: nn.Module, path: Path) -> nn.Module | None:
    if not path.is_file():
        return None
    model.load_state_dict(_read_state_dict(path), strict=True)
    return model.to(DEVICE).eval()


CLASSIFIER_MODEL = _load_weights(ICDRConceptModel(), CLASSIFIER_WEIGHTS)
SEGMENTATION_MODEL = _load_weights(LesionUNet(), SEGMENTATION_WEIGHTS)


class GradCAMPlusPlus:
    """Grad-CAM++ with exact score derivatives through the pooled concept head."""

    def __init__(self, model: ICDRConceptModel) -> None:
        self.model = model
        self.activations: torch.Tensor | None = None
        self.model.target_layer.register_forward_hook(self._save_activation)

    def _save_activation(
        self, _module: nn.Module, _inputs: tuple[torch.Tensor, ...], output: torch.Tensor
    ) -> None:
        self.activations = output

    def generate(
        self, input_tensor: torch.Tensor, target_class: int | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        with torch.enable_grad():
            outputs = self.model(input_tensor)
            activations = self.activations
            if activations is None:
                raise RuntimeError("Grad-CAM++ target activations were not captured.")
            probabilities = outputs["probabilities"]
            if target_class is None:
                target_class = int(probabilities.argmax(dim=1).item())
            score = torch.log(probabilities[0, target_class].clamp_min(1e-8))
            severity = outputs["severity_score"]

            first_score_derivative = torch.autograd.grad(
                score, severity, create_graph=True, retain_graph=True
            )[0][0, 0]
            second_score_derivative = torch.autograd.grad(
                first_score_derivative, severity, create_graph=True, retain_graph=True
            )[0][0, 0]
            third_score_derivative = torch.autograd.grad(
                second_score_derivative, severity, retain_graph=True
            )[0][0, 0]

            concepts = outputs["concept_probabilities"][0]
            concept_weights = self.model.concept_head.weight
            severity_weights = self.model.severity_head.weight[0]

            first_concept_derivative = concepts * (1.0 - concepts)
            second_concept_derivative = first_concept_derivative * (1.0 - 2.0 * concepts)
            third_concept_derivative = first_concept_derivative * (
                1.0 - 6.0 * concepts + 6.0 * concepts.square()
            )

            severity_first = (
                severity_weights[:, None] * first_concept_derivative[:, None] * concept_weights
            ).sum(dim=0)
            severity_second = (
                severity_weights[:, None]
                * second_concept_derivative[:, None]
                * concept_weights.square()
            ).sum(dim=0)
            severity_third = (
                severity_weights[:, None]
                * third_concept_derivative[:, None]
                * concept_weights.pow(3)
            ).sum(dim=0)

            score_first = first_score_derivative * severity_first
            score_second = (
                second_score_derivative * severity_first.square()
                + first_score_derivative * severity_second
            )
            score_third = (
                third_score_derivative * severity_first.pow(3)
                + 3.0 * second_score_derivative * severity_first * severity_second
                + first_score_derivative * severity_third
            )

            activation_map = activations[0].detach()
            height, width = activation_map.shape[-2:]
            pooled_pixel_count = height * width
            first_derivative = (score_first / pooled_pixel_count)[:, None, None].expand_as(
                activation_map
            )
            second_derivative = (score_second / pooled_pixel_count**2)[:, None, None].expand_as(
                activation_map
            )
            third_derivative = (score_third / pooled_pixel_count**3)[:, None, None].expand_as(
                activation_map
            )

            activation_sum = activation_map.sum(dim=(1, 2), keepdim=True)
            denominator = 2.0 * second_derivative + activation_sum * third_derivative + 1e-7
            alpha = torch.where(
                first_derivative != 0,
                second_derivative / denominator,
                torch.zeros_like(first_derivative),
            )
            channel_weights = (alpha * torch.relu(first_derivative)).sum(dim=(1, 2))
            cam = torch.relu((channel_weights[:, None, None] * activation_map).sum(dim=0))

        cam_array = cam.detach().cpu().numpy()
        cam_array = cv2.resize(cam_array, (TARGET_SIZE, TARGET_SIZE))
        minimum, maximum = float(cam_array.min()), float(cam_array.max())
        if maximum > minimum:
            cam_array = (cam_array - minimum) / (maximum - minimum)
        else:
            cam_array = np.zeros_like(cam_array)

        stats = {
            "activation_tensor_shape": list(activations.shape),
            "saliency_peak_intensity": float(cam_array.max()),
            "saliency_mean_activation": float(cam_array.mean()),
            "channel_weight_mean": float(channel_weights.detach().mean().cpu()),
            "channel_weight_min": float(channel_weights.detach().min().cpu()),
            "channel_weight_max": float(channel_weights.detach().max().cpu()),
            "first_derivative_abs_max": float(first_derivative.detach().abs().max().cpu()),
            "second_derivative_abs_max": float(second_derivative.detach().abs().max().cpu()),
            "third_derivative_abs_max": float(third_derivative.detach().abs().max().cpu()),
            "method_note": (
                "Exact second/third score derivatives for the global-average-pooled "
                "concept bottleneck, propagated to each feature-map pixel by chain rule."
            ),
        }
        return cam_array.astype(np.float32), stats


CAM_ENGINE = GradCAMPlusPlus(CLASSIFIER_MODEL) if CLASSIFIER_MODEL else None
INFERENCE_LOCK = threading.Lock()

app = FastAPI(
    title="Explainable AI Diabetic Retinopathy Screening Support API",
    version=APP_VERSION,
    description=(
        "Research/demo decision-support prototype. It is not a validated diagnostic device "
        "and requires locally supplied trained weights."
    ),
)

default_origins = (
    "http://localhost:5173,"
    "http://127.0.0.1:5173,"
    "https://diabetic-retinopathy-screening-silk.vercel.app"
)
cors_origins = [
    origin.strip().rstrip("/")
    for origin in os.getenv("DR_CORS_ORIGINS", default_origins).split(",")
    if origin.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_origin_regex=r"https://.*\.vercel\.app",
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


class ReportRequest(BaseModel):
    patient_id: str = Field(default="Not provided", max_length=80)
    abha_id: str | None = Field(default=None, max_length=80)
    screening_date: str | None = Field(default=None, max_length=40)
    icdr_grade: int = Field(ge=0, le=4)
    details: dict[str, Any] = Field(default_factory=dict)
    confidence: float = Field(ge=0, le=1)
    biomarker_attribution: list[dict[str, Any]] = Field(default_factory=list)
    quality_metrics: dict[str, Any] = Field(default_factory=dict)


def image_to_data_uri(image: np.ndarray, extension: str = ".jpg") -> str:
    success, buffer = cv2.imencode(extension, image)
    if not success:
        raise RuntimeError(f"OpenCV could not encode an image as {extension}.")
    media_type = "image/png" if extension == ".png" else "image/jpeg"
    encoded = base64.b64encode(buffer).decode("ascii")
    return f"data:{media_type};base64,{encoded}"


def _decode_fundus(contents: bytes) -> np.ndarray:
    if not contents:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(contents) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image exceeds the 12 MiB upload limit.")
    try:
        with Image.open(io.BytesIO(contents)) as opened:
            width, height = opened.size
            if width <= 0 or height <= 0 or width * height > MAX_IMAGE_PIXELS:
                raise HTTPException(
                    status_code=413,
                    detail=f"Image dimensions exceed the {MAX_IMAGE_PIXELS:,}-pixel limit.",
                )
            opened.verify()
    except UnidentifiedImageError as exc:
        raise HTTPException(status_code=400, detail="Upload is not a supported image.") from exc
    except Image.DecompressionBombError as exc:
        raise HTTPException(status_code=413, detail="Image dimensions exceed the pixel limit.") from exc
    except OSError as exc:
        raise HTTPException(status_code=400, detail="Image data is corrupt or unreadable.") from exc

    image = cv2.imdecode(np.frombuffer(contents, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(status_code=400, detail="OpenCV could not decode the uploaded image.")
    return image


def _inference_tensor(image: np.ndarray) -> torch.Tensor:
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    tensor = torch.from_numpy(rgb.copy()).permute(2, 0, 1).float().div_(255.0)
    mean = torch.tensor((0.485, 0.456, 0.406), dtype=tensor.dtype)[:, None, None]
    standard_deviation = torch.tensor((0.229, 0.224, 0.225), dtype=tensor.dtype)[:, None, None]
    return ((tensor - mean) / standard_deviation).unsqueeze(0).to(DEVICE)


def _concept_outputs(outputs: dict[str, torch.Tensor]) -> list[dict[str, Any]]:
    scores = outputs["concept_probabilities"][0].detach().cpu().tolist()
    quadrant_scores = outputs["quadrant_probabilities"][0].detach().cpu().tolist()
    dominant_quadrant = QUADRANT_NAMES[int(np.argmax(quadrant_scores))]
    concepts = []
    for name, score in zip(CONCEPT_NAMES, scores, strict=True):
        concepts.append(
            {
                "biomarker": name,
                "detected": bool(score >= 0.5),
                "confidence": round(float(score), 4),
                "quadrant": dominant_quadrant if score >= 0.5 else "Not attributed",
                "interpretation_note": (
                    "Model score; thresholds and calibration require external clinical validation."
                ),
            }
        )
    return concepts


def _segmentation_overlays(tensor: torch.Tensor) -> dict[str, str]:
    if SEGMENTATION_MODEL is None:
        return {}
    with torch.inference_mode():
        probabilities = torch.sigmoid(SEGMENTATION_MODEL(tensor))[0].cpu().numpy()
    overlays: dict[str, str] = {}
    for channel, name in enumerate(MASK_NAMES):
        alpha = (probabilities[channel] >= 0.5).astype(np.uint8) * 170
        rgba = np.zeros((TARGET_SIZE, TARGET_SIZE, 4), dtype=np.uint8)
        rgba[:, :, :3] = MASK_COLORS[name]
        rgba[:, :, 3] = alpha
        overlays[name] = image_to_data_uri(rgba, ".png")
    return overlays


def _make_fhir_bundle(
    patient_id: str,
    abha_id: str | None,
    grade: int,
    confidence: float,
    concepts: list[dict[str, Any]],
) -> dict[str, Any]:
    patient_uuid, report_uuid, observation_uuid = (
        str(uuid.uuid4()),
        str(uuid.uuid4()),
        str(uuid.uuid4()),
    )
    patient: dict[str, Any] = {
        "resourceType": "Patient",
        "id": patient_uuid,
        "identifier": [{"system": "urn:phc-screening:patient-id", "value": patient_id}],
    }
    if abha_id:
        patient["identifier"].append(
            {"system": "https://healthid.ndhm.gov.in", "value": abha_id}
        )

    recorded_at = datetime.now(timezone.utc).isoformat()
    grade_name = ICDR_MAPPING[grade]["grade_name"]
    observation = {
        "resourceType": "Observation",
        "id": observation_uuid,
        "status": "preliminary",
        "code": {
            "coding": [
                {
                    "system": "http://loinc.org",
                    "code": "89083-0",
                    "display": "Diabetic retinopathy assessment",
                }
            ]
        },
        "subject": {"reference": f"urn:uuid:{patient_uuid}"},
        "effectiveDateTime": recorded_at,
        "valueString": grade_name,
        "interpretation": [
            {
                "text": (
                    f"Model score for this class: {confidence:.4f}. "
                    "Not an independently verified clinical finding."
                )
            }
        ],
        "note": [
            {
                "text": (
                    "Biomarker outputs: "
                    + json.dumps(concepts, ensure_ascii=False, separators=(",", ":"))
                )
            }
        ],
    }

    diagnostic_report: dict[str, Any] = {
        "resourceType": "DiagnosticReport",
        "id": report_uuid,
        "status": "preliminary",
        "category": [
            {
                "coding": [
                    {
                        "system": "http://terminology.hl7.org/CodeSystem/v2-0074",
                        "code": "OP",
                        "display": "Ophthalmology",
                    }
                ]
            }
        ],
        "code": {
            "coding": [
                {
                    "system": "http://loinc.org",
                    "code": "89083-0",
                    "display": "Diabetic retinopathy assessment",
                }
            ]
        },
        "subject": {"reference": f"urn:uuid:{patient_uuid}"},
        "effectiveDateTime": recorded_at,
        "issued": recorded_at,
        "result": [{"reference": f"urn:uuid:{observation_uuid}"}],
        "conclusion": (
            f"Automated screening output: {grade_name}. "
            "Requires clinician review; not a diagnosis."
        ),
    }
    if grade > 0:
        diagnostic_report["conclusionCode"] = [
            {
                "coding": [
                    {
                        "system": "http://snomed.info/sct",
                        "code": "4855003",
                        "display": "Diabetic retinopathy",
                    }
                ]
            }
        ]

    return {
        "resourceType": "Bundle",
        "type": "collection",
        "timestamp": recorded_at,
        "entry": [
            {"fullUrl": f"urn:uuid:{patient_uuid}", "resource": patient},
            {"fullUrl": f"urn:uuid:{observation_uuid}", "resource": observation},
            {"fullUrl": f"urn:uuid:{report_uuid}", "resource": diagnostic_report},
        ],
    }


def _run_model(image: np.ndarray) -> dict[str, Any]:
    if CLASSIFIER_MODEL is None or CAM_ENGINE is None:
        raise RuntimeError("The classifier is unavailable.")

    enhanced = PREPROCESSOR.enhance_clahe(image)
    processed = PREPROCESSOR.crop_circular_fov(enhanced, TARGET_SIZE)
    tensor = _inference_tensor(processed)

    with INFERENCE_LOCK:
        with torch.inference_mode():
            outputs = CLASSIFIER_MODEL(tensor)
        probabilities = outputs["probabilities"][0].detach().cpu().numpy()
        grade = int(np.argmax(probabilities))
        cam, cam_stats = CAM_ENGINE.generate(tensor, grade)

    heatmap = cv2.applyColorMap(np.uint8(np.clip(cam, 0, 1) * 255), cv2.COLORMAP_JET)
    concepts = _concept_outputs(outputs)
    entropy = float(-np.sum(probabilities * np.log(np.clip(probabilities, 1e-12, 1.0))))
    confidence = float(probabilities[grade])
    masks = _segmentation_overlays(tensor)
    safe_patient_id = "PHC-UNSPECIFIED"

    return {
        "success": True,
        "status": "PASS",
        "patient_id": safe_patient_id,
        "icdr_grade": grade,
        "details": ICDR_MAPPING[grade],
        "confidence": round(confidence, 4),
        "uncertainty_flag": entropy > 1.10 or confidence < 0.80,
        "probabilities": [round(float(probability), 6) for probability in probabilities],
        "predictive_entropy": round(entropy, 6),
        "quality_metrics": {},
        "biomarker_attribution": concepts,
        "model_disclaimer": (
            "Unvalidated research output. Not a diagnosis or substitute for ophthalmologist review."
        ),
        "images": {
            "enhanced_fundus": image_to_data_uri(processed),
            "gradcam_heatmap": image_to_data_uri(heatmap),
            "lesion_masks": masks,
        },
        "explainability": {
            "gradcam_plusplus": cam_stats,
            "lesion_masks_available": bool(masks),
            "segmentation_note": (
                "Mask maps are model output, not ground-truth annotations."
                if masks
                else "No trained lesion segmentation weights are configured."
            ),
        },
    }


def _make_debug_result(image: np.ndarray) -> dict[str, Any]:
    quality = QUALITY_GATE.evaluate(image)
    stage_one: dict[str, Any] = {
        "formula_sharpness": "Var(Laplacian(I_gray)) >= 100.0",
        "formula_illumination": "35.0 <= mean(I_gray) <= 220.0",
        "formula_rms_contrast": "std(I_gray) >= 25.0",
        "computed_laplacian_variance": quality["metrics"]["sharpness"],
        "computed_mean_illumination": quality["metrics"]["mean_intensity"],
        "computed_rms_contrast": quality["metrics"]["contrast"],
        "gate_decision": quality["status"],
        "failed_checks": quality["failed_checks"],
    }
    result: dict[str, Any] = {
        "stage_1_safety_gate_math": stage_one,
        "stage_2_neural_inference_math": {
            "inference_status": "skipped_quality_rejected",
            "class_probabilities_icdr_0_to_4": None,
            "shannon_predictive_entropy": None,
            "note": "The quality gate must pass before model inference.",
        },
        "stage_3_gradcam_plusplus_math": {
            "inference_status": "skipped_quality_rejected",
            "tensor_activation_stats": None,
        },
    }
    if quality["status"] == "REJECT":
        return result

    if CLASSIFIER_MODEL is None or CAM_ENGINE is None:
        result["stage_2_neural_inference_math"] = {
            "inference_status": "unavailable",
            "class_probabilities_icdr_0_to_4": None,
            "shannon_predictive_entropy": None,
            "note": f"Trained classifier weights are missing: {CLASSIFIER_WEIGHTS.name}",
        }
        result["stage_3_gradcam_plusplus_math"] = {
            "inference_status": "unavailable",
            "tensor_activation_stats": None,
            "note": "Grad-CAM++ requires a loaded, trained classifier.",
        }
        return result

    enhanced = PREPROCESSOR.enhance_clahe(image)
    processed = PREPROCESSOR.crop_circular_fov(enhanced, TARGET_SIZE)
    tensor = _inference_tensor(processed)

    with INFERENCE_LOCK:
        with torch.inference_mode():
            outputs = CLASSIFIER_MODEL(tensor)
        probabilities = outputs["probabilities"][0].detach().cpu().numpy()
        grade = int(np.argmax(probabilities))
        entropy = float(-np.sum(probabilities * np.log(np.clip(probabilities, 1e-12, 1.0))))
        _, cam_stats = CAM_ENGINE.generate(tensor, grade)

    result["stage_2_neural_inference_math"] = {
        "backbone": "EfficientNet-B4; locally trained checkpoint required",
        "class_probabilities_icdr_0_to_4": {
            f"Grade_{index}": round(float(probability), 8)
            for index, probability in enumerate(probabilities)
        },
        "predicted_icdr_stage": grade,
        "shannon_predictive_entropy": round(entropy, 8),
        "uncertainty_status": (
            "High predictive uncertainty" if entropy > 1.10 else "Lower predictive entropy"
        ),
    }
    result["stage_3_gradcam_plusplus_math"] = {
        "inference_status": "available",
        "tensor_activation_stats": cam_stats,
    }
    return result


@app.get("/health")
def health_status() -> dict[str, Any]:
    return {
        "status": "online",
        "version": APP_VERSION,
        "compute_device": str(DEVICE),
        "classifier": {
            "available": CLASSIFIER_MODEL is not None,
            "weights_path": CLASSIFIER_WEIGHTS.name,
        },
        "lesion_segmentation": {
            "available": SEGMENTATION_MODEL is not None,
            "weights_path": SEGMENTATION_WEIGHTS.name,
            "layers": list(MASK_NAMES),
        },
        "clinical_validation": "not established",
    }


@app.get("/api/v1/simulation-metrics")
def get_simulation_metrics() -> dict[str, Any]:
    return RuralCapacityTwin().run_simulation()


@app.get("/api/v1/simulation-script")
def download_matlab_simulation() -> StreamingResponse:
    script = RuralCapacityTwin().matlab_script()
    return StreamingResponse(
        io.BytesIO(script.encode("utf-8")),
        media_type="text/plain; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="phc_capacity_twin.m"'},
    )


@app.post("/api/v1/screen")
async def screen_fundus_image(
    file: UploadFile = File(...),
    patient_id: str = Form(default="PHC-PATIENT-01"),
    abha_id: str | None = Form(default=None),
) -> dict[str, Any]:
    contents = await file.read(MAX_UPLOAD_BYTES + 1)
    image = await run_in_threadpool(_decode_fundus, contents)
    quality_result = await run_in_threadpool(QUALITY_GATE.evaluate, image)

    if quality_result["status"] == "REJECT":
        return {
            "success": False,
            "status": "REJECT",
            "message": "Image quality rejected by the pre-flight capture gate.",
            "metrics": quality_result["metrics"],
            "feedback": quality_result["feedback"],
            "failed_checks": quality_result["failed_checks"],
        }

    if CLASSIFIER_MODEL is None:
        raise HTTPException(
            status_code=503,
            detail={
                "code": "CLASSIFIER_WEIGHTS_NOT_CONFIGURED",
                "message": (
                    "Capture passed the optical quality gate, but no trained ICDR model "
                    "is installed. No grade or biomarker result was generated."
                ),
                "quality_metrics": quality_result["metrics"],
                "weights_path": CLASSIFIER_WEIGHTS.name,
            },
        )

    result = await run_in_threadpool(_run_model, image)
    safe_patient_id = re.sub(r"[^A-Za-z0-9._-]", "", patient_id)[:80] or "PHC-UNSPECIFIED"
    result["patient_id"] = safe_patient_id
    result["abha_id"] = abha_id or None
    result["quality_metrics"] = quality_result["metrics"]
    result["screening_date"] = datetime.now(timezone.utc).isoformat()
    result["fhir_bundle"] = _make_fhir_bundle(
        safe_patient_id,
        abha_id or None,
        result["icdr_grade"],
        result["confidence"],
        result["biomarker_attribution"],
    )
    return result


@app.post("/api/v1/debug-calculations")
async def inspect_mathematical_proof(file: UploadFile = File(...)) -> dict[str, Any]:
    contents = await file.read(MAX_UPLOAD_BYTES + 1)
    image = await run_in_threadpool(_decode_fundus, contents)
    return await run_in_threadpool(_make_debug_result, image)


@app.post("/api/v1/fhir-bundle")
def build_fhir_bundle(report: ReportRequest) -> dict[str, Any]:
    return _make_fhir_bundle(
        report.patient_id,
        report.abha_id,
        report.icdr_grade,
        report.confidence,
        report.biomarker_attribution,
    )


@app.post("/api/v1/download-report")
def download_referral_pdf(report: ReportRequest) -> StreamingResponse:
    data = report.model_dump()
    data["details"] = data["details"] or ICDR_MAPPING[report.icdr_grade]
    if not data["screening_date"]:
        data["screening_date"] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    pdf_buffer = generate_clinical_pdf(data)
    safe_patient_id = re.sub(r"[^A-Za-z0-9._-]", "", report.patient_id)[:80] or "patient"
    return StreamingResponse(
        pdf_buffer,
        media_type="application/pdf",
        headers={
            "Content-Disposition": f'attachment; filename="Clinical_Referral_{safe_patient_id}.pdf"'
        },
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
