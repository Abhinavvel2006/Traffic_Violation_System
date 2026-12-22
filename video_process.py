import cv2
from ultralytics import YOLO

# Load your V5 model
model = YOLO("models/best.pt")

# Open webcam (0 = built-in laptop camera)
CAMERA_INDEX = 0
cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)

if not cap.isOpened():
    cap.release()
    raise RuntimeError(
        f"Cannot open camera index {CAMERA_INDEX}. "
        "Check camera permissions or try index 2."
    )

print("Camera opened successfully!")
print("Press Q to quit.")

# Custom colors in BGR format
colors = {
    "helmet": (0, 255, 0),       # Green
    "no helmet": (0, 0, 255)     # Red
}

try:
    while True:
        ret, frame = cap.read()

        if not ret:
            print("Failed to read camera frame.")
            break

        # YOLO prediction
        results = model.predict(
            source=frame,
            imgsz=640,
            max_det=1,
            conf=0.50,
            device="cpu",
            verbose=False
        )

        result = results[0]
        annotated_frame = frame.copy()

        # Draw custom bounding boxes
        for box in result.boxes:
            x1, y1, x2, y2 = map(
                int, box.xyxy[0].tolist()
            )

            class_id = int(box.cls[0])
            confidence = float(box.conf[0])

            class_name = str(model.names[class_id]).lower()
            color = colors.get(class_name, (255, 255, 255))

            # Bounding box
            cv2.rectangle(
                annotated_frame,
                (x1, y1),
                (x2, y2),
                color,
                3
            )

            # Label
            label = f"{class_name} {confidence:.2f}"

            (text_w, text_h), _ = cv2.getTextSize(
                label,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                2
            )

            label_y = max(y1 - 10, text_h + 10)

            cv2.rectangle(
                annotated_frame,
                (x1, label_y - text_h - 8),
                (x1 + text_w + 8, label_y + 4),
                color,
                -1
            )

            cv2.putText(
                annotated_frame,
                label,
                (x1 + 4, label_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2
            )

        # Display the manually annotated frame
        cv2.imshow(
            "Independent Helmet Detection",
            annotated_frame
        )

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:
    cap.release()
    cv2.destroyAllWindows()
    print("Camera closed.")
