import serial
import pandas as pd
import numpy as np
import joblib
from collections import deque

# ──── Load everything you trained with ────
model  = joblib.load("svm_gesture_model.pkl")
scaler = joblib.load("scaler.pkl")
pca    = joblib.load("pca_transformer.pkl")         # ← important!

# Serial port – change if needed
PORT = "COM3"          # or "/dev/ttyUSB0", "/dev/ttyACM0", etc.
BAUD = 115200

# Must match training
WINDOW_SIZE = 100
STRIDE      = 25       # not used in real-time, but good to know
SENSORS     = ["ay", "az", "gx", "gz"]   # exactly as in training

# Movement detection threshold (tune after testing)
MOVEMENT_THRESHOLD = 0.035   # example – depends on your sensor scale & noise

# ──── Feature extraction – MUST match training exactly ────
def extract_features(window):
    """
    Same function used during training!
    11 stats × 4 signals = 44 features
    """
    feats = []
    for col in range(window.shape[1]):
        signal = window[:, col]
        feats.extend([
            np.min(signal),
            np.max(signal),
            np.max(signal) - np.min(signal),  # ptp
            np.median(signal),
            np.median(np.abs(signal - np.median(signal))),  # MAD
            np.percentile(signal, 75) - np.percentile(signal, 25),  # IQR
            np.sqrt(np.mean(signal ** 2)),     # RMS
            pd.Series(signal).skew(),          # safer skew
            pd.Series(signal).kurtosis(),      # safer kurtosis
            np.sum(signal ** 2) / len(signal), # normalized energy
            np.sum(np.diff(np.sign(signal)) != 0) / len(signal),  # zcr
        ])
    return np.array(feats)

# ──── Initialize ────
ser = serial.Serial(PORT, BAUD, timeout=0.1)
buffer = deque(maxlen=WINDOW_SIZE)

print("Starting real-time gesture recognition...")
print(f"Window size = {WINDOW_SIZE}, expecting sensors: {SENSORS}")
print("Press Ctrl+C to stop\n")

try:
    while True:
        line = ser.readline().decode('utf-8', errors='ignore').strip()

        if not line:
            continue

        try:
            # Expecting exactly 4 values: ay,az,gx,gz
            values = list(map(float, line.split(',')))
            if len(values) != len(SENSORS):
                print(f"→ Invalid sample (got {len(values)} values, expected {len(SENSORS)})")
                continue

            buffer.append(values)

            if len(buffer) == WINDOW_SIZE:
                # Convert to numpy array [WINDOW_SIZE, n_sensors]
                window = np.array(buffer)

                # Quick movement detection (optional but recommended)
                movement_energy = np.mean(np.std(window, axis=0))
                if movement_energy < MOVEMENT_THRESHOLD:
                    print("→ idle (low movement)")
                else:
                    # Extract features → scale → PCA → predict
                    feat_raw = extract_features(window)           # shape (44,)
                    feat_scaled = scaler.transform([feat_raw])    # (1, 44)
                    feat_pca = pca.transform(feat_scaled)         # (1, n_components)

                    pred = model.predict(feat_pca)[0]
                    print(f"→ Gesture: {pred:8}   (energy: {movement_energy:.4f})")

        except ValueError:
            print(f"→ Parse error: {line}")
        except Exception as e:
            print(f"→ Error: {e}")

except KeyboardInterrupt:
    print("\nStopped by user.")
finally:
    ser.close()
    print("Serial port closed.")