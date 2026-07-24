"""Evaluate the best fine-tuned checkpoint on the validation split.

Reports precision, recall, mAP@50, and mAP@50-95 - overall and per class -
so you can see exactly where the model is strong and where it struggles.

Usage:
    python validate.py [--weights runs/punch-detection/weights/best.pt]
"""

import argparse

from config import RUNS_DIR, best_weights, data_yaml


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--weights", default=None,
        help="Checkpoint to evaluate (default: best.pt from train.py)",
    )
    args = parser.parse_args()

    weights = args.weights or best_weights()
    data = data_yaml()

    from ultralytics import YOLO

    model = YOLO(str(weights))
    metrics = model.val(
        data=str(data),
        project=str(RUNS_DIR),
        name="val",
    )

    print("\n=== Validation summary ===")
    print(f"Precision:  {metrics.box.mp:.4f}")
    print(f"Recall:     {metrics.box.mr:.4f}")
    print(f"mAP@50:     {metrics.box.map50:.4f}")
    print(f"mAP@50-95:  {metrics.box.map:.4f}")

    names = model.names
    print("\nPer-class mAP@50-95:")
    for idx, ap in zip(metrics.box.ap_class_index, metrics.box.maps[metrics.box.ap_class_index]):
        print(f"  {names[int(idx)]:<20} {ap:.4f}")


if __name__ == "__main__":
    main()
