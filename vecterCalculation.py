import os
import numpy as np
import pandas as pd
from pathlib import Path
from glob import glob
import math

# Define keypoint triplets to compute angles (YOLOv8 uses COCO format, 17 keypoints)
# Format: (pointA, vertex, pointB)
angle_triplets = [
    (5, 7, 9),    # Left shoulder - elbow - wrist
    (6, 8, 10),   # Right shoulder - elbow - wrist
    (11, 13, 15), # Left hip - knee - ankle
    (12, 14, 16), # Right hip - knee - ankle
    (0, 5, 7),    # Nose - left shoulder - elbow
    (0, 6, 8),    # Nose - right shoulder - elbow
]

# Directories
keypoint_dir = Path("/home/safwanmohiuddin/yolo11_suspicious_activity/keypoints_npy")
output_dir = Path("/home/safwanmohiuddin/yolo11_suspicious_activity/angle_vectors_csv")
output_dir.mkdir(parents=True, exist_ok=True)

# Function to calculate angle between three points
def calculate_angle(a, b, c):
    try:
        ba = a - b
        bc = c - b
        cosine_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc))
        angle = np.arccos(np.clip(cosine_angle, -1.0, 1.0))
        return math.degrees(angle)
    except:
        return 0.0

# Gather all .npy files
npy_files = sorted(glob(str(keypoint_dir / "*.npy")))

# Process each .npy file
angle_data = []

for file_path in npy_files:
    file_name = Path(file_path).stem  # e.g., fight_1_frame0_person0
    keypoints = np.load(file_path)    # Shape: (17, 2)

    # Skip if any keypoints are missing (0,0)
    if keypoints.shape != (17, 2):
        continue

    angles = {"file": file_name}
    for i, (a, b, c) in enumerate(angle_triplets):
        ptA, ptB, ptC = keypoints[a], keypoints[b], keypoints[c]
        angle_deg = calculate_angle(ptA, ptB, ptC)
        angles[f"angle_{i}"] = angle_deg

    angle_data.append(angles)

# Save all to CSV
df = pd.DataFrame(angle_data)
output_csv = output_dir / "angle_vectors.csv"
df.to_csv(output_csv, index=False)

print(f"✅ Angle vector file saved to: {output_csv}")
