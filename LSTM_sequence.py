import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

# Config
csv_path = "/home/safwanmohiuddin/yolo11_suspicious_activity/angle_vectors_csv/angle_vectors_normalized.csv"
sequence_length = 10  # how many consecutive frames per sequence

# Load and label data
df = pd.read_csv(csv_path)
df['label'] = df['file'].apply(lambda x: 1 if 'fight' in x else 0)

# Sort for temporal consistency
df = df.sort_values(by='file')

# Extract features
features = df[[f'angle_{i}' for i in range(6)]].values
labels = df['label'].values

# Generate sequences
X_seq, y_seq = [], []
for i in range(len(features) - sequence_length + 1):
    seq = features[i:i + sequence_length]
    label_window = labels[i:i + sequence_length]
    if np.all(label_window == label_window[0]):  # All same label
        X_seq.append(seq)
        y_seq.append(label_window[0])

X_seq = np.array(X_seq)  # shape: (samples, 10, 6)
y_seq = np.array(y_seq)

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X_seq, y_seq, test_size=0.2, random_state=42)

# Save for training
np.save("X_train.npy", X_train)
np.save("X_test.npy", X_test)
np.save("y_train.npy", y_train)
np.save("y_test.npy", y_test)

print(f"✅ Done. Sequences shape: {X_seq.shape}")
