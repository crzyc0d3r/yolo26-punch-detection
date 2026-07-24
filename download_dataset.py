"""Download the boxing punch-detection dataset from Roboflow Universe.

Exports in `yolo26` format, which produces the directory structure and
`data.yaml` file Ultralytics expects — no manual reformatting needed.
The download location is recorded in `datasets/.location` so the other
stages can find it.

Requires ROBOFLOW_API_KEY in a `.env` file (see .env.example).

Usage:
    python download_dataset.py
"""

import os

from dotenv import load_dotenv
from roboflow import Roboflow

from config import (
    DATASET_LOCATION_FILE,
    DATASETS_DIR,
    EXPORT_FORMAT,
    ROBOFLOW_PROJECT,
    ROBOFLOW_VERSION,
    ROBOFLOW_WORKSPACE,
)


def main() -> None:
    load_dotenv()
    api_key = os.environ.get("ROBOFLOW_API_KEY")
    if not api_key:
        raise SystemExit(
            "ROBOFLOW_API_KEY is not set. Copy .env.example to .env and add "
            "your key from https://roboflow.com/."
        )

    DATASETS_DIR.mkdir(parents=True, exist_ok=True)

    rf = Roboflow(api_key=api_key)
    project = rf.workspace(ROBOFLOW_WORKSPACE).project(ROBOFLOW_PROJECT)
    version = project.version(ROBOFLOW_VERSION)
    dataset = version.download(
        EXPORT_FORMAT, location=str(DATASETS_DIR / ROBOFLOW_PROJECT)
    )

    DATASET_LOCATION_FILE.write_text(dataset.location, encoding="utf-8")
    print(f"Dataset downloaded to {dataset.location}")
    print(f"Location recorded in {DATASET_LOCATION_FILE}")


if __name__ == "__main__":
    main()
