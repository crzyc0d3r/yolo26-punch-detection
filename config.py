"""Central paths and constants shared by every stage of the pipeline."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent

# Dataset
DATASETS_DIR = ROOT / "datasets"
DATASET_LOCATION_FILE = DATASETS_DIR / ".location"  # written by download_dataset.py
ROBOFLOW_WORKSPACE = "markmcquade"
ROBOFLOW_PROJECT = "boxpunch-detector"
ROBOFLOW_VERSION = 19
EXPORT_FORMAT = "yolo26"  # gives the directory layout + data.yaml Ultralytics expects

# Model / training
PRETRAINED_WEIGHTS = "yolo26m.pt"  # auto-downloaded by Ultralytics on first use
EPOCHS = 20
IMAGE_SIZE = 640

# Outputs
RUNS_DIR = ROOT / "runs"
RUN_NAME = "punch-detection"
PREDICTIONS_DIR = ROOT / "predictions"
COMET_PROJECT = "yolo26-punch-detection"


def dataset_location() -> Path:
    """Return the folder of the downloaded dataset, or exit with a hint."""
    if not DATASET_LOCATION_FILE.exists():
        raise SystemExit(
            "Dataset not found. Run `python download_dataset.py` first "
            "(requires ROBOFLOW_API_KEY in .env)."
        )
    return Path(DATASET_LOCATION_FILE.read_text(encoding="utf-8").strip())


def data_yaml() -> Path:
    return dataset_location() / "data.yaml"


def best_weights() -> Path:
    """Best checkpoint produced by train.py."""
    return RUNS_DIR / RUN_NAME / "weights" / "best.pt"
