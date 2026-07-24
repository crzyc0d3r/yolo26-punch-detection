"""Fine-tune YOLO26m on the punch-detection dataset.

Starts from the COCO-pretrained checkpoint and trains for a configurable
number of epochs. If Comet ML credentials are available (COMET_API_KEY or a
`.comet.config` file), every run is logged there automatically by
Ultralytics; otherwise training proceeds without remote tracking.

Usage:
    python train.py [--epochs 20] [--imgsz 640] [--model yolo26m.pt]
"""

import argparse
import os

from config import (
    COMET_PROJECT,
    EPOCHS,
    IMAGE_SIZE,
    PRETRAINED_WEIGHTS,
    RUN_NAME,
    RUNS_DIR,
    data_yaml,
)


def maybe_enable_comet() -> None:
    """Log in to Comet ML if credentials are present; skip quietly otherwise."""
    has_config = os.path.exists(".comet.config") or os.environ.get("COMET_API_KEY")
    if not has_config:
        print("Comet ML credentials not found - training without experiment tracking.")
        return
    try:
        import comet_ml

        comet_ml.login(project_name=COMET_PROJECT)
        print(f"Comet ML tracking enabled (project: {COMET_PROJECT}).")
    except Exception as exc:  # noqa: BLE001 - tracking must never block training
        print(f"Comet ML setup failed ({exc}); continuing without tracking.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--imgsz", type=int, default=IMAGE_SIZE)
    parser.add_argument("--model", default=PRETRAINED_WEIGHTS)
    args = parser.parse_args()

    data = data_yaml()  # exits with a hint if the dataset is missing
    maybe_enable_comet()

    from ultralytics import YOLO

    model = YOLO(args.model)
    model.train(
        data=str(data),
        project=str(RUNS_DIR),
        name=RUN_NAME,
        epochs=args.epochs,
        imgsz=args.imgsz,
        plots=True,  # saves confusion matrix, PR curves, sample predictions
    )

    print(f"Training artifacts saved under {RUNS_DIR / RUN_NAME}")
    print(f"Best checkpoint: {RUNS_DIR / RUN_NAME / 'weights' / 'best.pt'}")


if __name__ == "__main__":
    main()
