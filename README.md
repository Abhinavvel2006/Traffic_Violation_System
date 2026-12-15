# AI-Based Traffic Violation Detection System

A standalone Python application that uses YOLO and OpenCV to detect possible
traffic violations in images. The system combines a general object-detection
model with a custom violation-detection model and applies rule-based analysis
to identify helmet, triple-riding, and seatbelt violations.

> Detection results are candidate findings for human review. They are not
> official enforcement decisions or legal proof.

## Project Scope

The project documentation describes three input modes:

| Input mode | Status | Output |
| --- | --- | --- |
| Image | Implemented | Annotated image and JSON report |
| Recorded video | Planned | Annotated video and frame-level results |
| Live CCTV/IP camera | Planned | Live annotated display and optional evidence |

The current application processes JPG, JPEG, PNG, and WEBP images. Video and
CCTV processing are planned extensions and are not yet available in the
command-line interface.

## Features

- Detects people, motorcycles, cars, buses, and trucks with a pretrained YOLO
  model.
- Uses a custom YOLO model for helmet, no-helmet, seatbelt, and no-seatbelt
  detections.
- Processes a single image or all supported images in a folder.
- Uses overlapping tiles for large images and removes duplicate cross-tile
  detections with NMS.
- Associates detected people with nearby motorcycles.
- Classifies findings as `VIOLATION`, `NO_VIOLATION`, or `UNCERTAIN`.
- Saves an annotated image and a structured JSON report for every processed
  image.
- Reports missing or unusable custom model weights as `UNCERTAIN` instead of
  guessing.

## Architecture

```text
Input image
    |
    v
Image loading and preprocessing
    |
    v
General YOLO detection
    |
    v
Custom YOLO detection on overlapping tiles
    |
    v
Object association and violation rules
    |
    v
Annotated image + JSON report
```

The general model identifies vehicles and people. The custom model identifies
helmet and seatbelt evidence. Python rules then associate riders with
motorcycles and classify each possible violation.

## Technology

- Python
- Ultralytics YOLO
- OpenCV
- NumPy
- Pillow

## Requirements

- Python 3.10 or newer
- 8 GB RAM minimum; 16 GB or more is recommended
- CPU inference is supported
- An NVIDIA GPU with a compatible CUDA environment can improve inference speed

The exact package versions should be tested with the selected Python version
and operating system.

## Installation

Create and activate a virtual environment:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

Install the dependencies:

```powershell
python -m pip install -r requirements.txt
```

The general `yolo11n.pt` model is downloaded by Ultralytics when it is not
already available locally.

## Project Structure

```text
traffic_violation_system/
|-- data.py                  # Image loading and input discovery
|-- traffic.py               # YOLO inference and violation analysis
|-- test_traffic.py          # Focused unit tests
|-- requirements.txt         # Python dependencies
|-- model_train.ipynb        # Model training notebook
|-- models/
|   `-- helmet_best.pt       # Custom violation-detection weights
|-- input/
|   `-- helmet.jpg           # Example input image
|-- output/
|   |-- *_annotated.jpg      # Annotated results
|   `-- *_report.json        # Detection and violation reports
`-- Documentation/
    `-- Project Documentation.pdf
```

## Custom Model

The application expects custom weights at:

```text
models/helmet_best.pt
```

The custom model's class names must include:

- `helmet`
- `no_helmet`
- `seatbelt`
- `no_seatbelt`

The code also accepts common naming variants such as `no-helmet`,
`seat_belt`, and `no-seatbelt`.

If the custom model is missing or cannot be loaded, helmet and seatbelt
findings are marked `UNCERTAIN`. Triple-riding analysis can still use the
general model.

## Usage

Process one image:

```powershell
python traffic.py input\helmet.jpg
```

Process every supported image in a folder:

```powershell
python traffic.py input
```

Change the custom detection confidence threshold:

```powershell
python traffic.py input\helmet.jpg --confidence 0.30
```

Use different model weights or output folders:

```powershell
python traffic.py input\helmet.jpg `
  --general-model yolo11n.pt `
  --custom-model models\helmet_best.pt `
  --output output `
  --confidence 0.25
```

Run the command-line help:

```powershell
python traffic.py --help
```

## Output

For each image, the application writes:

- `<image_name>_annotated.jpg`: detections and violation boxes
- `<image_name>_report.json`: source image details, detections, findings,
  overall status, and output path

The report contains:

- General YOLO detections
- Custom helmet/seatbelt detections
- Bounding boxes and confidence values
- Helmet, triple-riding, and seatbelt findings
- `VIOLATION`, `NO_VIOLATION`, or `UNCERTAIN` status

## Violation Rules

| Category | Violation | No violation | Uncertain |
| --- | --- | --- | --- |
| Helmet | A `no_helmet` detection is associated with a rider | A `helmet` detection is associated with a rider | No clear helmet evidence is associated with the rider |
| Triple riding | More than two people are associated with one motorcycle | One or two people are associated with one motorcycle | No rider can be reliably associated |
| Seatbelt | A `no_seatbelt` detection is inside a detected car | A `seatbelt` detection is inside a detected car | Seatbelt evidence is absent or unclear |

The person-to-motorcycle and helmet-to-rider associations are heuristic. They
must be validated against the target camera angle and image quality.

## Dataset and Training

Train the custom model with accurately labelled traffic images. Include
positive and negative examples for each violation category where applicable.

Recommended dataset classes:

- Motorcycle
- Person or rider
- Helmet
- No helmet
- Car
- Seatbelt
- No seatbelt

Split data into training, validation, and test sets. Prefer separating images
by source, camera, or scene to reduce data leakage. Check dataset licences,
class definitions, image quality, and annotation consistency before use.

The training notebook is available at `model_train.ipynb`.

## Testing

Run the unit tests:

```powershell
python -m unittest test_traffic.py
```

The tests cover tiled coordinate mapping, cross-tile NMS, and helmet evidence
association.

## Limitations

- Detection accuracy depends on dataset quality and model training.
- Poor lighting, occlusion, low resolution, and unsuitable camera angles can
  reduce accuracy.
- Helmet and seatbelt detection requires suitable labelled classes and clear
  visual evidence.
- Triple-riding detection depends on correct rider-to-motorcycle association.
- A single image cannot reliably prove movement-based violations such as
  red-light crossing or wrong-way driving.
- AI results can contain false positives and false negatives.
- Human review is required before any official enforcement decision.

## Future Enhancements

- Recorded-video processing and annotated video output
- Live RTSP/IP camera capture with reconnection handling
- Object tracking across video and CCTV frames
- Red-light and wrong-way violation analysis
- Automatic Number Plate Recognition (ANPR)
- Multi-camera monitoring
- Desktop or web user interface
- MySQL storage and searchable violation history
- Report generation and human review workflows
- Performance optimization for edge devices and GPU deployment

## Documentation

Detailed project requirements, architecture, workflow, testing, and future
scope are available in
[Project Documentation.pdf](Documentation/Project%20Documentation.pdf).
