import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from pathlib import Path

# Paths
input_path = Path("/home/safwanmohiuddin/yolo11_suspicious_activity/angle_vectors_csv/angle_vectors.csv")
output_path = Path("/home/safwanmohiuddin/yolo11_suspicious_activity/angle_vectors_csv/angle_vectors_normalized.csv")

# Load the CSV
df = pd.read_csv(input_path)

# Extract angle columns only (exclude 'file')
angle_cols = [col for col in df.columns if col.startswith("angle_")]

# Normalize using MinMaxScaler (0–1 scale)
scaler = MinMaxScaler()
normalized_values = scaler.fit_transform(df[angle_cols])

# Build new DataFrame
df_normalized = pd.DataFrame(normalized_values, columns=angle_cols)
df_normalized.insert(0, 'file', df['file'])  # Preserve filenames

# Save
df_normalized.to_csv(output_path, index=False)

print(f"✅ Normalized angle vector CSV saved at: {output_path}")
