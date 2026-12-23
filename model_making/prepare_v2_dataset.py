import numpy as np
import pandas as pd
from pathlib import Path

# Project root
ROOT = Path(__file__).resolve().parent.parent

# Load CSV
df = pd.read_csv(
    ROOT / "/Users/amber/PycharmProjects/Grade9CYSF+TKS_Replicate_CNN-LSTM+MODEL/Data/Processed/clean_bridge_dataset_V2.csv"
)

# Extract target labels
y = df["structural_condition"].to_numpy(dtype=np.int64)

# Remove unnecessary columns
df = df.drop(columns=[
    "Unnamed: 0",
    "damage_class",
    "structural_condition",
    "date",
    "time",
    "forecast_score_next_30d",
    "degradation_score"
])

# Extract features
X = df.to_numpy(dtype=np.float32)

print("X shape:", X.shape)
print("y shape:", y.shape)
print("Unique labels:", np.unique(y))

print("First 10 labels:", y[:10])
print("Last 10 labels:", y[-10:])


# Reload original dataset to inspect timestamps
original_df = pd.read_csv(ROOT / "/Users/amber/PycharmProjects/Grade9CYSF+TKS_Replicate_CNN-LSTM+MODEL/Data/Processed/clean_bridge_dataset_V2.csv")

print("First 10 timestamps:")
print(original_df[["date", "time"]].head(10))

print("\nLast 10 timestamps:")
print(original_df[["date", "time"]].tail(10))

timestamps = pd.to_datetime(
    original_df["date"] + " " + original_df["time"]
)

print("Time intervals:")
print(timestamps.diff().value_counts())

print("Duplicate timestamps:", timestamps.duplicated().sum())
print("Chronological order:", timestamps.is_monotonic_increasing)

# Sequence length
SEQ_LENGTH = 8

X_sequences = []
y_sequences = []

for i in range(len(X) - SEQ_LENGTH + 1):
    X_sequences.append(X[i:i + SEQ_LENGTH])

    # Predict the condition at the final timestep
    y_sequences.append(y[i + SEQ_LENGTH - 1])

X_sequences = np.array(X_sequences, dtype=np.float32)
y_sequences = np.array(y_sequences, dtype=np.int64)

print("Sequence X shape:", X_sequences.shape)
print("Sequence y shape:", y_sequences.shape)

# Save prepared dataset
np.savez_compressed(
    ROOT / "/Users/amber/PycharmProjects/Grade9CYSF+TKS_Replicate_CNN-LSTM+MODEL/Data/Processed/V2_dataset.npz",
    x=X_sequences,
    y=y_sequences
)

print("V2 dataset successfully saved!")