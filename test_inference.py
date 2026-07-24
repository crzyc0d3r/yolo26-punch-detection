"""Run the fine-tuned model on held-out test images and save an annotated grid.

Samples N random test images, predicts with the best checkpoint, draws the
detections, and writes a 3x3 grid to predictions/test_grid.png.

Usage:
    python test_inference.py [--n 9] [--weights ...] [--seed 0]
"""

import argparse
import math
import random

import matplotlib

matplotlib.use("Agg")  # headless-safe
import matplotlib.pyplot as plt
import supervision as sv
from PIL import Image
from ultralytics import YOLO

from annotate import annotate
from config import PREDICTIONS_DIR, best_weights, data_yaml, dataset_location


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=9, help="Number of images to sample")
    parser.add_argument("--weights", default=None)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    if args.seed is not None:
        random.seed(args.seed)

    weights = args.weights or best_weights()
    location = dataset_location()

    model = YOLO(str(weights))

    # Load the test split for easy path/annotation iteration
    ds_test = sv.DetectionDataset.from_yolo(
        images_directory_path=str(location / "test" / "images"),
        annotations_directory_path=str(location / "test" / "labels"),
        data_yaml_path=str(data_yaml()),
    )

    n = min(args.n, len(ds_test))
    annotated_images = []
    for i in random.sample(range(len(ds_test)), n):
        path, _, _ = ds_test[i]
        image = Image.open(path)
        result = model.predict(image, verbose=False)[0]
        detections = sv.Detections.from_ultralytics(result)
        annotated_images.append(annotate(image, detections))

    # Arrange in a square-ish grid
    cols = math.ceil(math.sqrt(n))
    rows = math.ceil(n / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4 * rows))
    for ax, img in zip(fig.axes, annotated_images):
        ax.imshow(img)
    for ax in fig.axes:
        ax.axis("off")
    plt.subplots_adjust(
        wspace=0.02, hspace=0.02, left=0.01, right=0.99, top=0.99, bottom=0.01
    )

    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = PREDICTIONS_DIR / "test_grid.png"
    fig.savefig(out_path, dpi=150)
    print(f"Annotated prediction grid saved to {out_path}")


if __name__ == "__main__":
    main()
