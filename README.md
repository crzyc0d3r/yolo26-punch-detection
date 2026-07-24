# YOLO26 Punch Detection

Fine-tune a [YOLO26](https://github.com/ultralytics/ultralytics) object-detection model on a boxing punch-detection dataset, evaluate it, and visualize predictions — as a set of small, composable scripts rather than one monolithic notebook.

YOLO26 produces clean, one-box-per-object predictions in a single pass (no Non-Maximum Suppression step), and ships in five sizes (`yolo26n/s/m/l/x`). This project starts from the COCO-pretrained `yolo26m` checkpoint and adapts it to detect punches ("hook", "cross", etc.) using a public dataset from [Roboflow Universe](https://universe.roboflow.com/markmcquade/boxpunch-detector).

Built with:

| Tool | Role |
|---|---|
| [Ultralytics](https://github.com/ultralytics/ultralytics) | YOLO26 training, validation, inference |
| [Roboflow](https://github.com/roboflow/roboflow-python) | Dataset hosting + download in `yolo26` format |
| [Supervision](https://github.com/roboflow/supervision) | Detection post-processing and visualization |
| [Comet ML](https://www.comet.com/) | Optional experiment tracking |

## Pipeline

```mermaid
flowchart LR
    subgraph data["Data"]
        RF[("Roboflow Universe<br/>boxpunch-detector v19")] -->|download_dataset.py<br/>yolo26 export| DS["datasets/<br/>images + labels + data.yaml"]
    end
    subgraph training["Training"]
        W0["yolo26m.pt<br/>COCO-pretrained"] --> TR["train.py<br/>20 epochs @ 640px"]
        DS --> TR
        TR --> BEST["runs/punch-detection/<br/>weights/best.pt"]
        TR -.->|metrics, curves,<br/>confusion matrix| COMET["Comet ML<br/>(optional)"]
    end
    subgraph evaluation["Evaluation"]
        BEST --> VAL["validate.py<br/>precision / recall / mAP"]
        BEST --> TEST["test_inference.py<br/>annotated 3x3 grid"]
        DS --> VAL
        DS --> TEST
    end
```

## Code map

| File | Responsibility |
|---|---|
| `config.py` | Single source of truth for paths, dataset coordinates, and training constants. Every script imports from here, so changing the dataset or epoch count happens in one place. |
| `annotate.py` | Shared drawing helper: converts detections into an annotated PIL image (boxes + labels, stable per-class colors). Used by both inference scripts. |
| `pretrained_inference.py` | Smoke test: runs the stock COCO checkpoint on any image, prints raw boxes/confidences/class IDs, saves an annotated copy. |
| `download_dataset.py` | Pulls the punch dataset from Roboflow Universe in `yolo26` export format and records its location in `datasets/.location` for the other stages. |
| `train.py` | Fine-tunes the pretrained checkpoint on the dataset. Auto-enables Comet ML logging when credentials exist; otherwise trains without tracking. |
| `validate.py` | Evaluates `best.pt` on the validation split; prints overall and per-class precision/recall/mAP. |
| `test_inference.py` | Runs `best.pt` on random held-out test images and saves an annotated prediction grid to `predictions/test_grid.png`. |

The stages hand off through the filesystem: `download_dataset.py` writes `datasets/.location`, `train.py` writes `runs/punch-detection/weights/best.pt`, and the evaluation scripts read both.

## Setup

Python 3.10+ recommended (3.12 ideal). A CUDA GPU makes training practical; CPU works for inference.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

API keys (placeholders only — never commit real keys):

- **Roboflow** (required for the dataset): copy `.env.example` to `.env` and set `ROBOFLOW_API_KEY` (free key from [roboflow.com](https://roboflow.com/)).
- **Comet ML** (optional tracking): copy `.comet.config.example` to `.comet.config` and set `api_key`, or export `COMET_API_KEY`. Skip this and training simply runs untracked.

## Run

```bash
# 1. (optional) see what the pretrained model detects on any image
python pretrained_inference.py path/to/some_image.jpg

# 2. download the dataset (writes datasets/.location)
python download_dataset.py

# 3. fine-tune (20 epochs @ 640px by default)
python train.py
python train.py --epochs 40 --model yolo26s.pt   # variants: yolo26n/s/m/l/x

# 4. evaluate the best checkpoint
python validate.py

# 5. visualize predictions on the test split
python test_inference.py --n 9 --seed 0
```

Training artifacts (confusion matrix, PR curves, sample batches) land in `runs/punch-detection/`; annotated outputs land in `predictions/`.

## Adapting to your own dataset

Point `config.py` at any Roboflow Universe project (workspace / project / version) and re-run steps 2–5 — the `yolo26` export format guarantees a compatible `data.yaml`. To deploy, export the best checkpoint with Ultralytics: `YOLO("runs/punch-detection/weights/best.pt").export(format="onnx")` (TensorRT and CoreML also supported).
