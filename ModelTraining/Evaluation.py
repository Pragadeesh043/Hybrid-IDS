import pandas as pd
import cudf
import numpy as np
import joblib
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from cuml.model_selection import train_test_split

# -----------------------------
# 1. Load dataset
# -----------------------------
files = [
    "/mnt/d/Code/ModelTraining/Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
    "/mnt/d/Code/ModelTraining/Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv",
    "/mnt/d/Code/ModelTraining/Friday-WorkingHours-Morning.pcap_ISCX.csv",
    "/mnt/d/Code/ModelTraining/Monday-WorkingHours.pcap_ISCX.csv",
    "/mnt/d/Code/ModelTraining/Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv",
    "/mnt/d/Code/ModelTraining/Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv",
    "/mnt/d/Code/ModelTraining/Tuesday-WorkingHours.pcap_ISCX.csv",
    "/mnt/d/Code/ModelTraining/Wednesday-workingHours.pcap_ISCX.csv"
]

# Read and concatenate
data_list = [pd.read_csv(f) for f in files]
data = pd.concat(data_list, ignore_index=True)
data.columns = data.columns.str.strip()
print("Final dataset shape:", data.shape)

# -----------------------------
# 2. Load hybrid model
# -----------------------------
model_dict = joblib.load("hybrid_ids_model_V4.pkl")
rf = model_dict["random_forest"]
iso = model_dict["isolation_forest"]
features = model_dict["features"]
threshold = model_dict["threshold"]

# -
# Keep only features that exist in dataset
# -----------------------------
# 3. Prepare features and labels
# -----------------------------
existing_features = [f for f in features if f in data.columns]
missing_features = [f for f in features if f not in data.columns]
print("Using these features:", existing_features)
print("Missing features (skipped):", missing_features)

# Convert pandas -> cuDF for GPU, handle NaNs
X = cudf.DataFrame.from_pandas(
    data[existing_features].astype("float32").replace([np.inf, -np.inf], np.nan)
)
X = X.fillna(0)  # fill any NaNs
y = cudf.Series((data["Label"] != "BENIGN").astype("int32"))

# Convert pandas -> cuDF for cuML GPU compatibility
X = cudf.DataFrame.from_pandas(
    data[existing_features].astype("float32").replace([np.inf, -np.inf], 0)
)
y = cudf.Series((data["Label"] != "BENIGN").astype("int32"))

# -----------------------------
# 4. Split dataset
# -----------------------------
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.4, random_state=42, stratify=y
)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
)

# -----------------------------
# 5. Random Forest Evaluation
# -----------------------------
print("\n=== Random Forest Evaluation ===")
y_pred_rf = rf.predict(X_test)
proba = rf.predict_proba(X_test)
y_prob = proba.iloc[:, 1]  # probability of attack

# Apply probability threshold
y_pred_adjusted = (y_prob.to_pandas() > threshold).astype(int)

# Metrics
accuracy_rf = (y_test.to_pandas() == y_pred_adjusted).mean()
roc_auc_rf = roc_auc_score(y_test.to_pandas(), y_prob.to_pandas())
print("Accuracy:", accuracy_rf)
print("ROC-AUC:", roc_auc_rf)
print("\nClassification Report:\n", classification_report(y_test.to_pandas(), y_pred_adjusted))
print("Confusion Matrix:\n", confusion_matrix(y_test.to_pandas(), y_pred_adjusted))

# -----------------------------
# 6. Isolation Forest Evaluation
# -----------------------------
print("\n=== Isolation Forest Evaluation ===")
X_train_normal = X_train[y_train == 0].to_pandas()
y_iso = iso.predict(X_test.to_pandas())
y_iso = np.where(y_iso == -1, 1, 0)  # anomalies = attack

print(classification_report(y_test.to_pandas(), y_iso))
print("Confusion Matrix:\n", confusion_matrix(y_test.to_pandas(), y_iso))

# -----------------------------
# 7. Hybrid Prediction (RF + IF)
# -----------------------------
print("\n=== Hybrid IDS Evaluation ===")
hybrid_pred = np.logical_or(y_pred_adjusted, y_iso).astype(int)

print(classification_report(y_test.to_pandas(), hybrid_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test.to_pandas(), hybrid_pred))