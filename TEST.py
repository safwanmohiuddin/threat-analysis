import cv2
import numpy as np
import pandas as pd
import math
from ultralytics import YOLO
from tensorflow.keras.models import load_model
from collections import deque

# --- CONFIG ---
video_path = "/home/safwanmohiuddin/yolo11_suspicious_activity/noFight/normal_3.mp4"
lstm_model_path = "lstm_fight_model.h5"
sequence_length = 10
conf_threshold = 0.75

# --- Load Models ---
pose_model = YOLO("yolo11s-pose.pt")
lstm_model = load_model(lstm_model_path)

# --- Angle Triplets (same as training) ---
angle_triplets = [
    (5, 7, 9), (6, 8, 10),
    (11, 13, 15), (12, 14, 16),
    (0, 5, 7), (0, 6, 8)
]

def calculate_angles(keypoints):
    angles = []
    for a, b, c in angle_triplets:
        try:
            ptA, ptB, ptC = keypoints[a], keypoints[b], keypoints[c]
            ba = ptA - ptB
            bc = ptC - ptB
            cosine_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc))
            angle = np.arccos(np.clip(cosine_angle, -1.0, 1.0))
            angles.append(math.degrees(angle))
        except:
            angles.append(0.0)
    return angles

# --- Process Video ---
cap = cv2.VideoCapture(video_path)
frame_queue = deque(maxlen=sequence_length)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    results = pose_model(frame, verbose=False)

    for r in results:
        boxes = r.boxes.xyxy
        keypoints = r.keypoints.xyn
        confs = r.boxes.conf

        for i, (box, conf) in enumerate(zip(boxes, confs)):
            if conf < conf_threshold:
                continue

            keypoint_array = keypoints[i].cpu().numpy()
            angles = calculate_angles(keypoint_array)
            frame_queue.append(angles)

            # Only predict once we have a full sequence
            if len(frame_queue) == sequence_length:
                sequence = np.array(frame_queue).reshape(1, sequence_length, 6)
                prob = lstm_model.predict(sequence, verbose=0)[0][0]
                label = "FIGHTING" if prob >= 0.5 else "NORMAL"
                color = (0, 0, 255) if label == "FIGHTING" else (0, 255, 0)

                x1, y1, x2, y2 = map(int, box.tolist())
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, f"{label} ({prob:.2f})", (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

    cv2.imshow("LSTM Prediction", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
