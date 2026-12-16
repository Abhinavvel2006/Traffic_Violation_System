from pathlib import Path
from ultralytics import YOLO
import cv2

BASE_DIR = Path(__file__).resolve().parent.parent

model = YOLO(str(BASE_DIR / "models" / "helmet_best_v2.pt"))

image_path = BASE_DIR / "input" / "unhelmet.jpg"

results = model.predict(
    source=str(image_path),
    imgsz=640,
    conf=0.05,
    iou=0.45,
    device="cpu",
    verbose=False
)

result = results[0]

print("Predictions:")

for box in result.boxes:
    class_id = int(box.cls[0])
    confidence = float(box.conf[0])

    print(f"{model.names[class_id]}: {confidence:.3f}")

output_path = BASE_DIR / "output" / "v2_test_result.jpg"
output_path.parent.mkdir(parents=True, exist_ok=True)

cv2.imwrite(str(output_path), result.plot())

print("Saved:", output_path)
