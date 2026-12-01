from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2

BACKEND_DIR = Path(__file__).resolve().parents[1] / "backend"
sys.path.insert(0, str(BACKEND_DIR))

from safety_engine import FundusPreprocessor, FundusQualityGate  # noqa: E402


ROOT_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT_DIR / "data" / "raw" / "train_images"
OUT_DIR = ROOT_DIR / "data" / "processed"


def batch_preprocess(
    input_dir: Path = RAW_DIR,
    output_dir: Path = OUT_DIR,
    target_size: int = 380,
) -> dict[str, int]:
    if target_size <= 0:
        raise ValueError("target_size must be greater than zero.")
    if not input_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory does not exist: {input_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)
    gate = FundusQualityGate(
        blur_threshold=100.0,
        illumination_range=(35.0, 220.0),
        min_contrast=25.0,
    )
    preprocessor = FundusPreprocessor()
    counts = {"passed": 0, "rejected": 0, "unreadable": 0}
    paths = sorted(path for path in input_dir.rglob("*") if path.is_file())

    for image_path in paths:
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            print(f"Skipping unreadable image: {image_path}", file=sys.stderr)
            counts["unreadable"] += 1
            continue

        quality = gate.evaluate(image)
        if quality["status"] == "REJECT":
            counts["rejected"] += 1
            print(
                f"Rejected {image_path.name}: {', '.join(quality['failed_checks'])}",
                file=sys.stderr,
            )
            continue

        enhanced = preprocessor.enhance_clahe(image)
        cropped = preprocessor.crop_circular_fov(enhanced, target_size)
        relative_path = image_path.relative_to(input_dir)
        destination = output_dir / relative_path
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(destination), cropped):
            raise OSError(f"Could not write processed image: {destination}")
        counts["passed"] += 1

    print(
        "Batch preprocessing complete | "
        f"Passed: {counts['passed']} | "
        f"Quality rejected: {counts['rejected']} | "
        f"Unreadable: {counts['unreadable']}"
    )
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Quality-gate, CLAHE-enhance, and circularly crop local fundus images."
    )
    parser.add_argument("--input-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--target-size", type=int, default=380)
    arguments = parser.parse_args()
    batch_preprocess(arguments.input_dir, arguments.output_dir, arguments.target_size)


if __name__ == "__main__":
    main()
