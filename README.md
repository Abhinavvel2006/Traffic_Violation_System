# Hybrid AI Traffic Violation Detection

## Architecture
- General pretrained YOLO model: detects people and vehicles.
- Custom YOLO model: detects helmet/no-helmet and seatbelt/no-seatbelt.
- Python rules: associates people with motorcycles and classifies possible violations.

## Setup
Use a virtual environment and install the packages in requirements.txt.

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

The first run downloads the general `yolo11n.pt` weights if they are not cached.

## Input
Place images in `input/`, or pass an image path directly.

```bash
python traffic.py input/Traffic.webp
python traffic.py input --confidence 0.30
```

## Custom model
Train a custom Ultralytics YOLO detection model and save its weights as:

`models/best.pt`

The model class names must include:
- helmet
- no_helmet
- seatbelt
- no_seatbelt

The current code accepts `no-helmet`, `seat_belt`, and `no-seatbelt` spelling variants too.

Until `models/best.pt` exists, helmet and seatbelt results are marked UNCERTAIN.

## Dataset labels
Create accurate bounding-box labels for each class. A dataset must include both positive and negative examples where appropriate. Keep train/validation/test splits separated by scene or source to reduce data leakage.

## Important limitations
- The person-to-motorcycle association is a heuristic and must be validated on the target camera angle.
- Helmet and seatbelt detection quality depends on close, clear, labelled examples.
- A single image cannot establish every traffic offence.
- Results are candidate detections, not legal proof. A human should review them.
