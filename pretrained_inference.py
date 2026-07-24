"""Run the COCO-pretrained YOLO26m checkpoint on a sample image.

Useful as a smoke test before fine-tuning: it shows what the model detects
out of the box and saves an annotated copy of the image.

Usage:
    python pretrained_inference.py path/to/image.jpg
"""

import argparse

import supervision as sv
from PIL import Image
from ultralytics import YOLO

from annotate import annotate
from config import PREDICTIONS_DIR, PRETRAINED_WEIGHTS


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", help="Path to an image to run detection on")
    parser.add_argument(
        "--weights", default=PRETRAINED_WEIGHTS,
        help=f"Checkpoint to load (default: {PRETRAINED_WEIGHTS})",
    )
    args = parser.parse_args()

    model = YOLO(args.weights)
    image = Image.open(args.image)

    result = model.predict(image, verbose=False)[0]

    # Raw outputs: one row per detection
    print("Bounding boxes (x_min, y_min, x_max, y_max):")
    print(result.boxes.xyxy)
    print("Confidence scores:")
    print(result.boxes.conf)
    print("Class IDs (COCO indices):")
    print(result.boxes.cls)
    names = [result.names[int(c)] for c in result.boxes.cls]
    print(f"Detected: {names}")

    # Save an annotated copy
    detections = sv.Detections.from_ultralytics(result)
    annotated = annotate(image, detections)
    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = PREDICTIONS_DIR / "pretrained.jpg"
    annotated.convert("RGB").save(out_path)
    print(f"Annotated image saved to {out_path}")


if __name__ == "__main__":
    main()
