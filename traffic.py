"""
Model 1: pretrained Ultralytics YOLO model for people and vehicles.
Model 2: custom-trained YOLO model for helmet/no-helmet and
         seatbelt/no-seatbelt classes.

1. Phase 1.1 General object detection
   
   Improve car, motorcycle, truck, bus and person detection.
2. Phase 1.2  Helmet detection
   
   Build and train the specialized helmet model.
3. Phase 1.3  Seatbelt detection
   
   Build and train the specialized seatbelt model.
4. Phase 1.4  Triple-riding detection
   
   Improve rider association and counting.
5. Phase 1.5  Output and testing
   
   Improve annotations, violation classification and JSON reports.
6. Phase 1.6  Final validation
   
   Test road overview images and close-up images.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from ultralytics import YOLO

import data


ROOT = Path(__file__).resolve().parent
DEFAULT_INPUT = ROOT / "input"
DEFAULT_OUTPUT = ROOT / "output"
DEFAULT_GENERAL_MODEL = "yolo11n.pt"
DEFAULT_CUSTOM_MODEL = ROOT / "models" / "helmet_best_v2.pt"

# COCO class names used by the general pretrained model.
TARGET_GENERAL_CLASSES = {
    "person", "motorcycle", "car", "bus", "truck"
}

# configuration constants
CLASS_THRESHOLDS = {
    "person": 0.35,
    "motorcycle": 0.25,
    "car": 0.35,
    "bus": 0.35,
    "truck": 0.35
}

INFERENCE_SIZE = 1280
TILE_SIZE = 768
TILE_OVERLAP = 0.25
CROSS_TILE_NMS_IOU = 0.55

# Accepted custom-model class names. Keep these names consistent
# with the class names in your dataset YAML file.
HELMET_POSITIVE = {"helmet"}
HELMET_NEGATIVE = {"no_helmet", "no-helmet", "without_helmet"}
SEATBELT_POSITIVE = {"seatbelt", "seat_belt"}
SEATBELT_NEGATIVE = {"no_seatbelt", "no-seatbelt", "no_seat_belt"}


def normalize_name(name: str) -> str:
    return str(name).strip().lower().replace(" ", "_")


def extract_detections(
    result: Any,
    model_label: str,
    min_confidence: float | None = None
) -> list[dict[str, Any]]:
    """Convert one Ultralytics result into ordinary Python dictionaries."""
    detections = []
    if result.boxes is None:
        return detections

    names = result.names
    for box in result.boxes:
        class_id = int(box.cls[0].item())
        class_name = names[class_id] if isinstance(names, (dict, list)) else str(class_id)
        confidence = float(box.conf[0].item())
        coordinates = box.xyxy[0].cpu().numpy().astype(float).tolist()

        normalized = normalize_name(class_name)

        threshold = (
        min_confidence
        if min_confidence is not None
        else CLASS_THRESHOLDS.get(normalized, 0.35)
        )
        if confidence < threshold:
            continue

        detections.append({
            "class": str(class_name),
            "class_normalized": normalized,
            "confidence": round(confidence, 4),
            "bbox": [round(value, 2) for value in coordinates],
            "source_model": model_label,
        })

    return detections

def center(box: list[float]) -> tuple[float, float]:
    x1, y1, x2, y2 = box
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)

def rider_head_region(person: dict[str, Any]) -> list[float]:
    """Return the region where a rider's helmet is expected."""
    x1, y1, x2, y2 = person["bbox"]
    width = max(x2 - x1, 1.0)
    height = max(y2 - y1, 1.0)
    return [
        x1 - 0.10 * width,
        y1 - 0.05 * height,
        x2 + 0.10 * width,
        y1 + 0.38 * height,
    ]


def associate_helmet_detections(
    riders: list[dict[str, Any]],
    specialized: list[dict[str, Any]],
) -> dict[int, list[dict[str, Any]]]:
    """Associate each helmet-class detection with one rider."""
    evidence_by_rider = {id(rider): [] for rider in riders}
    helmet_detections = [
        detection for detection in specialized
        if detection["class_normalized"] in HELMET_POSITIVE | HELMET_NEGATIVE
    ]

    for detection in sorted(
        helmet_detections,
        key=lambda item: item["confidence"],
        reverse=True,
    ):
        candidates = []
        detection_center = center(detection["bbox"])

        for rider in riders:
            region = rider_head_region(rider)
            overlap = box_intersection_over_area(detection["bbox"], region)
            cx, cy = detection_center
            x1, y1, x2, y2 = region
            center_in_region = x1 <= cx <= x2 and y1 <= cy <= y2

            if overlap < 0.15 and not center_in_region:
                continue

            rider_x1, rider_y1, rider_x2, rider_y2 = rider["bbox"]
            rider_width = max(rider_x2 - rider_x1, 1.0)
            rider_height = max(rider_y2 - rider_y1, 1.0)
            normalized_distance = (
                ((cx - (x1 + x2) / 2) / rider_width) ** 2
                + ((cy - (y1 + y2) / 2) / rider_height) ** 2
            )
            candidates.append(
                (-overlap, normalized_distance, id(rider), rider)
            )

        if candidates:
            _, _, rider_id, _ = min(candidates)
            evidence_by_rider[rider_id].append(detection)

    return evidence_by_rider


def associate_people_with_motorcycles(
    people: list[dict[str, Any]],
    motorcycles: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """
    Associate each detected person with at most one nearby motorcycle.

    The expanded motorcycle region is a heuristic for elevated/crowded
    views. It must be validated and tuned using the project's camera data.
    """
    rider_groups = [
        {"motorcycle": motorcycle, "riders": []}
        for motorcycle in motorcycles
    ]

    for person in people:
        px, py = center(person["bbox"])
        candidates = []

        for index, group in enumerate(rider_groups):
            x1, y1, x2, y2 = group["motorcycle"]["bbox"]
            width = max(x2 - x1, 1.0)
            height = max(y2 - y1, 1.0)

            # Expand upward because a rider's body is often above the bike.
            region = (
                x1 - 0.45 * width,
                y1 - 2.0 * height,
                x2 + 0.45 * width,
                y2 + 0.65 * height,
            )
            rx1, ry1, rx2, ry2 = region

            if rx1 <= px <= rx2 and ry1 <= py <= ry2:
                mx, my = center(group["motorcycle"]["bbox"])
                distance = ((px - mx) / width) ** 2 + ((py - my) / height) ** 2
                candidates.append((distance, index))

        if candidates:
            _, best_index = min(candidates, key=lambda item: item[0])
            rider_groups[best_index]["riders"].append(person)

    return rider_groups


def detections_in_region(
    detections: list[dict[str, Any]],
    region: list[float],
) -> list[dict[str, Any]]:
    """Return detections whose center falls inside a region."""
    x1, y1, x2, y2 = region
    found = []
    for detection in detections:
        cx, cy = center(detection["bbox"])
        if x1 <= cx <= x2 and y1 <= cy <= y2:
            found.append(detection)
    return found


def tile_positions(length, tile_size, overlap):
    """Calculate overlapping tile starting positions."""

    if length <= tile_size:
        return [0]

    step = max(1, int(tile_size * (1 - overlap)))

    positions = list(
        range(0, length - tile_size + 1, step)
    )

    final_start = length - tile_size

    if positions[-1] != final_start:
        positions.append(final_start)

    return list(dict.fromkeys(positions))


def generate_tiles(
    image,
    tile_size=TILE_SIZE,
    overlap=TILE_OVERLAP
):
    """Divide an image into overlapping regions."""

    height, width = image.shape[:2]

    xs = tile_positions(width, tile_size, overlap)
    ys = tile_positions(height, tile_size, overlap)

    for y in ys:
        for x in xs:

            x2 = min(x + tile_size, width)
            y2 = min(y + tile_size, height)

            tile = image[y:y2, x:x2]

            if tile.size:
                yield tile, x, y

# cross-tile removal 
def box_iou(box_a, box_b):

    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    intersection = (
        max(0, ix2 - ix1) *
        max(0, iy2 - iy1)
    )

    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)

    union = area_a + area_b - intersection

    return intersection / union if union > 0 else 0


def box_intersection_over_area(box_a, box_b):
    """Return the fraction of box_a covered by box_b."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    intersection = (
        max(0, min(ax2, bx2) - max(ax1, bx1))
        * max(0, min(ay2, by2) - max(ay1, by1))
    )
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)

    return intersection / area_a if area_a > 0 else 0


def class_aware_nms(
    detections,
    iou_threshold=CROSS_TILE_NMS_IOU
):
    """Remove duplicate detections of the same class."""

    kept = []

    classes = {
        d["class_normalized"] for d in detections
    }

    for class_name in classes:

        items = [
            d for d in detections
            if d["class_normalized"] == class_name
        ]

        items.sort(
            key=lambda d: d["confidence"],
            reverse=True
        )

        selected = []

        while items:

            best = items.pop(0)
            selected.append(best)

            items = [
                candidate for candidate in items
                if box_iou(
                    best["bbox"],
                    candidate["bbox"]
                ) < iou_threshold
            ]

        kept.extend(selected)

    return sorted(
        kept,
        key=lambda d: d["confidence"],
        reverse=True
    )

def classify_violations(
    general: list[dict[str, Any]],
    specialized: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Apply transparent rule-based logic to the model detections."""
    people = [d for d in general if d["class_normalized"] == "person"]
    motorcycles = [d for d in general if d["class_normalized"] == "motorcycle"]
    cars = [d for d in general if d["class_normalized"] == "car"]

    findings: list[dict[str, Any]] = []
    rider_groups = associate_people_with_motorcycles(people, motorcycles)

    # Triple riding: more than two associated person detections.
    for number, group in enumerate(rider_groups, start=1):
        count = len(group["riders"])
        if count > 2:
            findings.append({
                "type": "TRIPLE_RIDING",
                "status": "VIOLATION",
                "confidence": round(
                    min(person["confidence"] for person in group["riders"]), 4
                ),
                "motorcycle_number": number,
                "associated_rider_count": count,
                "bbox": group["motorcycle"]["bbox"],
                "note": "Heuristic person-to-motorcycle association; review visually.",
            })
        elif count > 0:
            findings.append({
                "type": "TRIPLE_RIDING",
                "status": "NO_VIOLATION",
                "confidence": round(
                    min(person["confidence"] for person in group["riders"]), 4
                ),
                "motorcycle_number": number,
                "associated_rider_count": count,
                "bbox": group["motorcycle"]["bbox"],
            })
        else:
            findings.append({
                "type": "TRIPLE_RIDING",
                "status": "UNCERTAIN",
                "confidence": group["motorcycle"]["confidence"],
                "motorcycle_number": number,
                "associated_rider_count": 0,
                "bbox": group["motorcycle"]["bbox"],
                "note": "No rider could be reliably associated.",
            })

    # Check helmets only for people associated with a motorcycle, not every
    # pedestrian visible in the traffic scene.
    rider_people = []
    seen_people = set()
    for group in rider_groups:
        for rider in group["riders"]:
            identity = id(rider)    
            if identity not in seen_people:
                seen_people.add(identity)
                rider_people.append(rider)

    helmet_evidence = associate_helmet_detections(rider_people, specialized)

    # Helmet evidence is evaluated separately for each associated rider.
    for person_number, person in enumerate(rider_people, start=1):
        nearby = helmet_evidence[id(person)]
        no_helmet = [d for d in nearby if d["class_normalized"] in HELMET_NEGATIVE]
        helmet = [d for d in nearby if d["class_normalized"] in HELMET_POSITIVE]

        if no_helmet:
            status = "VIOLATION"
            evidence = max(no_helmet, key=lambda d: d["confidence"])
            confidence = evidence["confidence"]
        elif helmet:
            status = "NO_VIOLATION"
            evidence = max(helmet, key=lambda d: d["confidence"])
            confidence = evidence["confidence"]
        else:
            status = "UNCERTAIN"
            evidence = None
            confidence = person["confidence"]

        findings.append({
            "type": "HELMET",
            "status": status,
            "confidence": confidence,
            "person_number": person_number,
            "bbox": person["bbox"],
            "evidence": evidence,
            "note": None if evidence else "No clear helmet/no-helmet evidence in the head region.",
        })

    # Seatbelt checks are only attempted for detected cars.
    for car_number, car in enumerate(cars, start=1):
        nearby = detections_in_region(specialized, car["bbox"])
        no_belt = [d for d in nearby if d["class_normalized"] in SEATBELT_NEGATIVE]
        belt = [d for d in nearby if d["class_normalized"] in SEATBELT_POSITIVE]

        if no_belt:
            status = "VIOLATION"
            evidence = max(no_belt, key=lambda d: d["confidence"])
            confidence = evidence["confidence"]
        elif belt:
            status = "NO_VIOLATION"
            evidence = max(belt, key=lambda d: d["confidence"])
            confidence = evidence["confidence"]
        else:
            status = "UNCERTAIN"
            evidence = None
            confidence = car["confidence"]

        findings.append({
            "type": "SEATBELT",
            "status": status,
            "confidence": confidence,
            "car_number": car_number,
            "bbox": car["bbox"],
            "evidence": evidence,
            "note": None if evidence else "Seatbelt is not clearly visible or detected.",
        })

    return findings


def overall_status(findings: list[dict[str, Any]]) -> str:
    if any(item["status"] == "VIOLATION" for item in findings):
        return "VIOLATION"
    if any(item["status"] == "UNCERTAIN" for item in findings) or not findings:
        return "UNCERTAIN"
    return "NO_VIOLATION"


def draw_annotations(
    image_rgb: np.ndarray,
    general: list[dict[str, Any]],
    specialized: list[dict[str, Any]],
    findings: list[dict[str, Any]],
) -> np.ndarray:
    """Draw general and specialized model detections on an RGB image."""
    output = cv2.cvtColor(image_rgb.copy(), cv2.COLOR_RGB2BGR)

    def draw_detection(detection: dict[str, Any], color: tuple[int, int, int]):
        x1, y1, x2, y2 = map(int, detection["bbox"])
        label = f'{detection["class"]} {detection["confidence"]:.2f}'
        cv2.rectangle(output, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            output, label, (x1, max(y1 - 7, 18)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.48, color, 2, cv2.LINE_AA
        )

    for detection in general:
        draw_detection(detection, (255, 180, 0))
    for detection in specialized:
        draw_detection(detection, (180, 0, 255))

    for finding in findings:
        if finding["status"] != "VIOLATION":
            continue
        x1, y1, x2, y2 = map(int, finding["bbox"])
        label = f'{finding["type"]} {finding["confidence"]:.2f}'
        cv2.rectangle(output, (x1, y1), (x2, y2), (0, 0, 255), 3)
        cv2.putText(
            output, label, (x1, min(y2 + 20, output.shape[0] - 5)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2, cv2.LINE_AA
        )

    return cv2.cvtColor(output, cv2.COLOR_BGR2RGB)

# detect the traffic violation
def check_traffic_violation(
    image_path: str | Path,
    general_model_path: str = DEFAULT_GENERAL_MODEL,
    custom_model_path: str | Path = DEFAULT_CUSTOM_MODEL,
    output_dir: str | Path = DEFAULT_OUTPUT,
    confidence: float = 0.25,
) -> dict[str, Any]:
    """Run hybrid detection on one image and save annotated image + JSON."""
    image_path = Path(image_path)
    image_rgb = data.load_image(image_path)

    general_model = YOLO(str(general_model_path))

    general = detect_general_tiled(
        model=general_model,
        image_rgb=image_rgb,
        confidence=0.08,
        imgsz=1280,
    )

    custom_path = Path(custom_model_path)
    custom_model_available = custom_path.is_file()
    specialized = []

    if custom_model_available:
        try:
            custom_model = YOLO(str(custom_path))
            specialized = detect_custom_tiled(
                model=custom_model,
                image_rgb=image_rgb,
                confidence=confidence,
                imgsz=640,
            )
        except Exception as exc:
            custom_model_available = False
            print(
                f"WARNING: Custom model could not be loaded or used: {custom_path}\n"
                f"Reason: {exc}\n"
                "Helmet and seatbelt checks will be UNCERTAIN until the custom "
                "model is available."
            )
    else:
        print(
            f"WARNING: Custom model not found: {custom_path}\n"
            "Helmet and seatbelt checks will be UNCERTAIN until the custom "
            "model has been trained."
        )

    findings = classify_violations(general, specialized)

    # Without the specialized model, helmet/seatbelt cannot be confirmed.
    if not custom_model_available:
        for finding in findings:
            if finding["type"] in {"HELMET", "SEATBELT"}:
                finding["status"] = "UNCERTAIN"
                finding["evidence"] = None
                finding["note"] = "Custom violation model is not available."

    status = overall_status(findings)
    annotated = draw_annotations(image_rgb, general, specialized, findings)

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    annotated_path = output_path / f"{image_path.stem}_annotated.jpg"
    report_path = output_path / f"{image_path.stem}_report.json"

    # OpenCV expects BGR when writing.
    cv2.imwrite(
        str(annotated_path),
        cv2.cvtColor(annotated, cv2.COLOR_RGB2BGR),
    )

    report = {
        "image": str(image_path),
        "image_width": int(image_rgb.shape[1]),
        "image_height": int(image_rgb.shape[0]),
        "overall_status": status,
        "custom_model_available": custom_model_available,
        "general_detections": general,
        "specialized_detections": specialized,
        "violations": findings,
        "annotated_image": str(annotated_path),
    }

    report_path.write_text(json.dumps(report, indent=4), encoding="utf-8")
    report["report_file"] = str(report_path)

    print(f"\nOverall status: {status}")
    print(f"General detections: {len(general)}")
    print(f"Specialized detections: {len(specialized)}")
    print(f"Annotated image: {annotated_path}")
    print(f"JSON report: {report_path}")

    for finding in findings:
        print(
            f'- {finding["type"]}: {finding["status"]} '
            f'(confidence={finding["confidence"]:.2f})'
        )

    return report

# main function
def detect_general_tiled(
    model,
    image_rgb,
    confidence=0.08,
    imgsz=INFERENCE_SIZE
):
    """Run YOLO on overlapping tiles and merge detections."""

    all_detections = []

    for tile_number, (tile, offset_x, offset_y) in enumerate(
        generate_tiles(image_rgb), start=1
    ):

        results = model.predict(
            source=tile,
            conf=confidence,
            imgsz=imgsz,
            iou=0.45,
            classes=[0, 2, 3, 5, 7],
            max_det=300,
            device="cpu",
            verbose=False
        )

        tile_detections = extract_detections(
            results[0],
            "general"
        )

        for detection in tile_detections:

            x1, y1, x2, y2 = detection["bbox"]

            # Convert tile coordinates into original image coordinates
            detection["bbox"] = [
                round(x1 + offset_x, 2),
                round(y1 + offset_y, 2),
                round(x2 + offset_x, 2),
                round(y2 + offset_y, 2)
            ]

            detection["tile_number"] = tile_number

            class_name = detection["class_normalized"]

            threshold = CLASS_THRESHOLDS.get(
                class_name, 0.30
            )

            if detection["confidence"] >= threshold:
                all_detections.append(detection)

    # Merge duplicates detected across overlapping tiles
    return class_aware_nms(all_detections)

def detect_custom_tiled(
    model,
    image_rgb,
    confidence=0.25,
    imgsz=640,
):
    """Run the custom model on overlapping tiles and merge detections."""
    all_detections = []

    for tile_number, (tile, offset_x, offset_y) in enumerate(
        generate_tiles(image_rgb),
        start=1,
    ):
        results = model.predict(
            source=tile,
            conf=confidence,
            imgsz=imgsz,
            iou=0.50,
            max_det=300,
            device="cpu",
            verbose=False,
        )

        tile_detections = extract_detections(
            results[0],
            "custom",
            min_confidence=confidence,
        )

        for detection in tile_detections:
            x1, y1, x2, y2 = detection["bbox"]
            detection["bbox"] = [
                round(x1 + offset_x, 2),
                round(y1 + offset_y, 2),
                round(x2 + offset_x, 2),
                round(y2 + offset_y, 2),
            ]
            detection["tile_number"] = tile_number
            all_detections.append(detection)

    return class_aware_nms(all_detections)

def main():
    parser = argparse.ArgumentParser(
        description="Hybrid AI-based traffic violation detection"
    )
    parser.add_argument(
        "input",
        nargs="?",
        default=str(DEFAULT_INPUT),
        help="Image file or folder containing images",
    )
    parser.add_argument(
        "--general-model",
        default=DEFAULT_GENERAL_MODEL,
        help="Pretrained general YOLO model (default: yolo11n.pt)",
    )
    parser.add_argument(
        "--custom-model",
        default=str(DEFAULT_CUSTOM_MODEL),
        help="Path to custom traffic violation model weights",
    )
    parser.add_argument(
        "--output",
        default=str(DEFAULT_OUTPUT),
        help="Folder for annotated images and JSON reports",
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=0.25,
        help="Detection confidence threshold (0 to 1)",
    )
    args = parser.parse_args()

    if not 0 < args.confidence < 1:
        parser.error("--confidence must be greater than 0 and less than 1")

    for image_path in data.list_images(args.input):
        print(f"\nProcessing: {image_path}")
        try:
            check_traffic_violation(
                image_path=image_path,
                general_model_path=args.general_model,
                custom_model_path=args.custom_model,
                output_dir=args.output,
                confidence=args.confidence,
            )
        except Exception as exc:
            print(f"ERROR processing {image_path}: {exc}")


if __name__ == "__main__":
    main()
