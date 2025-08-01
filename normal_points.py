import os
import cv2
import numpy as np
import pandas as pd
from pathlib import Path
from glob import glob
from ultralytics import YOLO

# Load YOLOv8 pose model
model = YOLO("yolo11s-pose.pt")

# Settings
frame_interval_sec = 0.1  # seconds between frames
input_dir = Path("/home/safwanmohiuddin/yolo11_suspicious_activity/noFight")
output_root = Path("/home/safwanmohiuddin/yolo11_suspicious_activity")

# Output folders
images_dir = output_root / "normal_images"        # Full frames
cropped_dir = output_root / "normal_images1"      # Cropped people
keypoints_npy_dir = output_root / "keypoints_npy"  # Same keypoint folder to merge later
keypoints_csv_dir = output_root / "keypoints_csv"  # Same summary CSV folder

# Create directories
for d in [images_dir, cropped_dir, keypoints_npy_dir, keypoints_csv_dir]:
    d.mkdir(parents=True, exist_ok=True)

# Get all normal_*.mp4 files
video_files = sorted(glob(str(input_dir / "normal_*.mp4")))

# Process each video
for video_path in video_files:
    video_path = Path(video_path)
    video_name = video_path.stem
    print(f"Processing {video_name}...")

    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration_sec = total_frames / fps
    frame_interval_ms = int(frame_interval_sec * 1000)

    current_time_ms = 0
    frame_idx = 0
    keypoint_data = []

    while cap.isOpened():
        cap.set(cv2.CAP_PROP_POS_MSEC, current_time_ms)
        ret, frame = cap.read()
        if not ret:
            break

        # Save full frame
        full_frame_filename = f"{video_name}_frame{frame_idx}.jpg"
        full_frame_path = images_dir / full_frame_filename
        cv2.imwrite(str(full_frame_path), frame)

        # Run YOLO pose estimation
        results = model(frame, verbose=False)

        for r in results:
            boxes = r.boxes.xyxy
            keypoints = r.keypoints.xyn
            confs = r.boxes.conf

            for i, (box, conf) in enumerate(zip(boxes, confs)):
                if conf < 0.75:
                    continue

                x1, y1, x2, y2 = map(int, box.tolist())
                cropped_person = frame[y1:y2, x1:x2]
                person_filename = f"{video_name}_frame{frame_idx}_person{i}.jpg"
                person_path = cropped_dir / person_filename
                cv2.imwrite(str(person_path), cropped_person)

                keypoint_array = keypoints[i].cpu().numpy()
                npy_filename = f"{video_name}_frame{frame_idx}_person{i}.npy"
                np.save(str(keypoints_npy_dir / npy_filename), keypoint_array)

                row = {"image_name": person_filename}
                for j, (x, y) in enumerate(keypoint_array):
                    row[f"x{j}"] = x
                    row[f"y{j}"] = y
                keypoint_data.append(row)

        frame_idx += 1
        current_time_ms += frame_interval_ms

    cap.release()

    # Save CSV
    df = pd.DataFrame(keypoint_data)
    df.to_csv(keypoints_csv_dir / f"{video_name}.csv", index=False)

    print(f"Finished {video_name}: Frames={frame_idx}, People={len(keypoint_data)}")

cv2.destroyAllWindows()
print("✅ All normal videos processed.")
