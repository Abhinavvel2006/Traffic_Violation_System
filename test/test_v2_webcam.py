from ultralytics import YOLO
import cv2
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "helmet_best_v2.pt"

model = YOLO(str(MODEL_PATH))

print("Model loaded successfully")
print("Classes:", model.names)

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not cap.isOpened():
    raise RuntimeError("Webcam not available")

while True:
    ret, frame = cap.read()

    if not ret:
        break

    results = model.predict(
        frame,
        imgsz=640,
        conf=0.05,
        device="cpu",
        verbose=False
    )

    result = results[0]
    output = result.plot()

    if len(result.boxes) > 0:
        for box in result.boxes:
            cls = int(box.cls[0])
            conf = float(box.conf[0])
            print(f"{model.names[cls]}: {conf:.3f}")

    cv2.imshow("YOLO11n V2 Webcam Test", output)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
