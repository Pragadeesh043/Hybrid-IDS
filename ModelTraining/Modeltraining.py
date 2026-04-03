import cudf
import cuml
import numpy as np
import pandas as pd
import joblib
import time

from cuml.model_selection import train_test_split
from cuml.ensemble import RandomForestClassifier
from cuml.metrics import accuracy_score

from sklearn.ensemble import IsolationForest
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

print("Using cuML version:", cuml.__version__)
print("=== Starting IDS Model Training ===")

# --------------------------------------------------
# 1. Dataset paths
# --------------------------------------------------

print("\n[1/8] Defining file paths...")

benign_files = [
"Monday-WorkingHours.pcap_ISCX.csv",
"Friday-WorkingHours-Morning.pcap_ISCX.csv"
]

attack_files = [
"Tuesday-WorkingHours.pcap_ISCX.csv",
"Wednesday-workingHours.pcap_ISCX.csv",
"Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv",
"Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv",
"Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
"Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv"
]

# --------------------------------------------------
# 2. Load dataset (GPU)
# --------------------------------------------------

print("\n[2/8] Loading datasets...")

start = time.time()

benign_df = cudf.concat([cudf.read_csv(f) for f in benign_files], ignore_index=True)
attack_df = cudf.concat([cudf.read_csv(f) for f in attack_files], ignore_index=True)

benign_df.columns = benign_df.columns.str.strip()
attack_df.columns = attack_df.columns.str.strip()

df = cudf.concat([benign_df, attack_df], ignore_index=True)

print("Dataset shape:", df.shape)
print("Load time:", time.time() - start)

# --------------------------------------------------
# 3. Selected Features (precomputed)
# --------------------------------------------------

print("\n[3/8] Using pre-selected features...")

selected_features = [
'Destination Port',
'Total Length of Fwd Packets',
'Total Length of Bwd Packets',
'Fwd Packet Length Max',
'Fwd Packet Length Mean',
'Bwd Packet Length Max',
'Bwd Packet Length Mean',
'Flow Bytes/s',
'Flow IAT Max',
'Max Packet Length',
'Packet Length Mean',
'Packet Length Std',
'Packet Length Variance',
'Average Packet Size',
'Avg Fwd Segment Size',
'Avg Bwd Segment Size',
'Subflow Fwd Bytes',
'Subflow Bwd Bytes',
'Init_Win_bytes_forward',
'Init_Win_bytes_backward'
]

# --------------------------------------------------
# 4. Prepare features
# --------------------------------------------------

print("\n[4/8] Preparing data...")

X = df[selected_features]
y = (df["Label"] != "BENIGN").astype("int32")

X = X.astype("float32")
X = X.replace([np.inf, -np.inf], np.nan)
X = X.fillna(0)

# --------------------------------------------------
# 5. Train / Test Split
# --------------------------------------------------

print("\n[5/8] Splitting dataset...")

X_train, X_temp, y_train, y_temp = train_test_split(
X,
y,
test_size=0.4,
random_state=42,
stratify=y
)

X_val, X_test, y_val, y_test = train_test_split(
X_temp,
y_temp,
test_size=0.5,
random_state=42,
stratify=y_temp
)

print("Train:", X_train.shape)
print("Validation:", X_val.shape)
print("Test:", X_test.shape)

# --------------------------------------------------
# 6. Train Random Forest (GPU)
# --------------------------------------------------

print("\n[6/8] Training GPU Random Forest...")

start = time.time()

rf = RandomForestClassifier(
n_estimators=400,
max_depth=14,
max_features="sqrt",
min_samples_leaf=2,
bootstrap=True,
n_streams=1,
random_state=42
)

rf.fit(X_train, y_train)

print("RF training time:", time.time() - start)

# --------------------------------------------------
# 7. Random Forest Evaluation
# --------------------------------------------------

print("\n=== Random Forest Evaluation ===")

y_pred = rf.predict(X_test)

proba = rf.predict_proba(X_test)
y_prob = proba.iloc[:,1]

threshold = 0.35
y_pred_adjusted = (y_prob.to_pandas() > threshold).astype(int)

print("Accuracy:", accuracy_score(y_test, y_pred))

print("ROC AUC:", roc_auc_score(
y_test.to_pandas(),
y_prob.to_pandas()
))

print("\nClassification Report")
print(classification_report(
y_test.to_pandas(),
y_pred_adjusted
))

print("\nConfusion Matrix")
print(confusion_matrix(
y_test.to_pandas(),
y_pred_adjusted
))

# --------------------------------------------------
# 8. Isolation Forest
# --------------------------------------------------

print("\n=== Training Isolation Forest ===")

X_train_normal = X_train[y_train == 0].to_pandas()

iso = IsolationForest(
n_estimators=200,
contamination=0.05,
n_jobs=-1,
random_state=42
)

iso.fit(X_train_normal)

print("\n=== Isolation Forest Evaluation ===")

y_iso = iso.predict(X_test.to_pandas())
y_iso = np.where(y_iso == -1, 1, 0)

print(classification_report(
y_test.to_pandas(),
y_iso
))

# --------------------------------------------------
# Hybrid IDS
# --------------------------------------------------

print("\n=== Hybrid IDS Evaluation ===")

rf_pred = y_pred_adjusted
hybrid_pred = np.logical_or(rf_pred, y_iso).astype(int)

print(classification_report(
y_test.to_pandas(),
hybrid_pred
))

print(confusion_matrix(
y_test.to_pandas(),
hybrid_pred
))

# --------------------------------------------------
# Save Models
# --------------------------------------------------

print("\nSaving model...")

joblib.dump({
"random_forest": rf,
"isolation_forest": iso,
"features": selected_features,
"threshold": threshold
}, "hybrid_ids_model_V4.pkl")

print("Model saved successfully.")