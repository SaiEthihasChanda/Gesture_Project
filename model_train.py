import numpy as np
import pandas as pd
import glob
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.decomposition import PCA
import joblib
from scipy.stats import skew, kurtosis

# ---------------- CONFIG ----------------
WINDOW_SIZE = 100
STRIDE = 25
FEATURES = ["ay", "az", "gx", "gz"]
GESTURES = ["idle", "forward", "left", "right", "stop"]

OUTPUT_FEATURES_CSV = "gesture_window_features.csv"
MODEL_FILE = "svm_gesture_model.pkl"
SCALER_FILE = "scaler.pkl"
PCA_FILE = "pca_transformer.pkl"
# ----------------------------------------

def extract_features(window):
    """
    Extract statistical features from a window of sensor data.
    11 features per signal → 4 signals = 44 features total.
    """
    feats = []
    for col in range(window.shape[1]):
        signal = window[:, col]
        feats.extend([
            np.min(signal),                             # 1
            np.max(signal),                             # 2
            np.max(signal) - np.min(signal),            # 3 peak-to-peak
            np.median(signal),                          # 4
            np.median(np.abs(signal - np.median(signal))),  # 5 MAD
            np.percentile(signal, 75) - np.percentile(signal, 25),  # 6 IQR
            np.sqrt(np.mean(signal ** 2)),              # 7 RMS
            skew(signal, nan_policy='omit'),            # 8
            kurtosis(signal, nan_policy='omit'),        # 9
            np.sum(signal ** 2) / len(signal),          # 10 normalized energy
            np.sum(np.diff(np.sign(signal)) != 0) / len(signal),  # 11 zcr
        ])
    return feats

# ────────────────────────────────────────────────
#     1. Collect windows & extract features
# ────────────────────────────────────────────────

X = []
y = []

files = glob.glob("data/*.csv")
print(f"Found {len(files)} CSV files in 'data/' folder...")

for file in files:
    df = pd.read_csv(file)
    df = df[df["label"].isin(GESTURES)]

    for gesture in GESTURES:
        gdf = df[df["label"] == gesture][FEATURES].values

        for i in range(0, len(gdf) - WINDOW_SIZE + 1, STRIDE):
            window = gdf[i:i + WINDOW_SIZE]
            if len(window) == WINDOW_SIZE:
                feats = extract_features(window)
                X.append(feats)
                y.append(gesture)

X = np.array(X)
y = np.array(y)

print(f"Total windows extracted: {len(X):,}")
print(f"Features per window: {X.shape[1]}")

# ────────────────────────────────────────────────
#     2. Save features + labels to CSV
# ────────────────────────────────────────────────

stat_names = ["min", "max", "ptp", "median", "mad", "iqr", "rms", "skew", "kurt", "energy", "zcr"]
feature_columns = [f"{sig}_{stat}" for sig in FEATURES for stat in stat_names]

df_features = pd.DataFrame(X, columns=feature_columns)
df_features["label"] = y

df_features.to_csv(OUTPUT_FEATURES_CSV, index=False)
print(f"Saved features → {OUTPUT_FEATURES_CSV}  ({len(df_features):,} rows × {X.shape[1]+1} cols)\n")

# ────────────────────────────────────────────────
#     3. Train/test split
# ────────────────────────────────────────────────

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    stratify=y,
    random_state=42
)

# ────────────────────────────────────────────────
#     4. Scaling
# ────────────────────────────────────────────────

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

# ────────────────────────────────────────────────
#     5. PCA – Dimensionality Reduction
# ────────────────────────────────────────────────

print("=== PCA Dimensionality Reduction ===")
print(f"Before PCA → {X_train_scaled.shape[1]} features")

pca = PCA(n_components=0.95, svd_solver='full')
X_train_pca = pca.fit_transform(X_train_scaled)
X_test_pca  = pca.transform(X_test_scaled)

n_components = X_train_pca.shape[1]
explained_var = pca.explained_variance_ratio_.sum() * 100

print(f"After PCA  → {n_components} components")
print(f"→ Kept {explained_var:.2f}% of variance")
print(f"→ Reduction: {X_train_scaled.shape[1] - n_components} features "
      f"({(X_train_scaled.shape[1] - n_components)/X_train_scaled.shape[1]*100:.1f}%)")

# Use PCA data for training
X_train = X_train_pca
X_test  = X_test_pca

# ────────────────────────────────────────────────
#     6. Train SVM
# ────────────────────────────────────────────────

model = SVC(
    kernel="rbf",
    C=10,
    gamma="scale",
    random_state=42,
    probability=True   # optional – useful if you want predict_proba later
)

print("\nTraining SVM...")
model.fit(X_train, y_train)
print("Training complete.")

# ────────────────────────────────────────────────
#     7. Evaluation
# ────────────────────────────────────────────────

y_pred = model.predict(X_test)

print("\nClassification Report:")
print(classification_report(y_test, y_pred, digits=3, zero_division=0))

print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# ────────────────────────────────────────────────
#     8. Save everything
# ────────────────────────────────────────────────

joblib.dump(model, MODEL_FILE)
joblib.dump(scaler, SCALER_FILE)
joblib.dump(pca, PCA_FILE)

print(f"\nSaved:")
print(f"  • Model        → {MODEL_FILE}")
print(f"  • Scaler       → {SCALER_FILE}")
print(f"  • PCA          → {PCA_FILE}")
print("Done!")