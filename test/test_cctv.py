import cv2
import time

SOURCE = "https://kamera.vegvesen.no/public/1029002_1/manifest.m3u8"

cap = cv2.VideoCapture(SOURCE, cv2.CAP_FFMPEG)

if not cap.isOpened():
    print("CCTV connection failed")
    exit()

print("CCTV connected successfully!")

frame_count = 0

while True:
    ret, frame = cap.read()

    if not ret:
        print("Frame unavailable. Retrying...")
        time.sleep(1)
        continue

    frame_count += 1

    print("Frame received:", frame_count, frame.shape)

    cv2.imshow("Public CCTV Live Feed", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()

print("CCTV test completed.")
