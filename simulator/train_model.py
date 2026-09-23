"""
train_model.py - Train and Evaluate GPON Optical Anomaly Classifier
Uses Random Forest on optical loss budget and transceiver DDM telemetry to classify faults.
"""

import json
import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

FEATURES = [
    "fiber_length_km",
    "splitters_ratio",
    "total_loss_db",
    "rx_power_dbm",
    "optical_margin_db",
    "temperature_c",
    "voltage_v",
    "laser_bias_current_ma",
    "loss_per_km"
]

TARGET = "fault_label"
DATASET_PATH = "dataset_gpon_faults.csv"
MODEL_PATH = "gpon_fault_classifier.joblib"
METADATA_PATH = "model_metadata.json"


def train_and_evaluate(dataset_path: str = DATASET_PATH):
    print("=" * 65)
    print("  GPON FAULT DIAGNOSIS MODEL TRAINING (RANDOM FOREST)")
    print("=" * 65)

    print(f"Loading training data from '{dataset_path}'...")
    df = pd.read_csv(dataset_path)
    print(f"Loaded {len(df)} samples across {df[TARGET].nunique()} classes.")

    X = df[FEATURES]
    y = df[TARGET]

    # Stratified Train/Test split (80% train, 20% test)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    print(f"Training set: {len(X_train)} samples | Test set: {len(X_test)} samples")
    print("Training Random Forest Classifier (150 trees, balanced weights)...")

    clf = RandomForestClassifier(
        n_estimators=150,
        max_depth=16,
        min_samples_split=4,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )
    clf.fit(X_train, y_train)

    # Predictions & Evaluation
    y_pred = clf.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    print("\n" + "=" * 65)
    print(f"  MODEL EVALUATION RESULTS (TEST ACCURACY: {accuracy * 100:.2f}%)")
    print("=" * 65)

    report_dict = classification_report(y_test, y_pred, output_dict=True)
    print(classification_report(y_test, y_pred, digits=4))

    print("\nConfusion Matrix:")
    labels = sorted(list(y.unique()))
    cm = confusion_matrix(y_test, y_pred, labels=labels)
    cm_df = pd.DataFrame(cm, index=[f"True:{l}" for l in labels], columns=[f"Pred:{l}" for l in labels])
    print(cm_df)

    # Feature Importance Analysis
    importances = clf.feature_importances_
    feat_imp = sorted(zip(FEATURES, importances), key=lambda x: x[1], reverse=True)
    print("\nFeature Importances:")
    for feat, imp in feat_imp:
        bar = "█" * int(imp * 40)
        print(f"  {feat:<25} : {imp:6.4f}  {bar}")

    # Persist Trained Model & Metadata
    joblib.dump(clf, MODEL_PATH)
    print(f"\nTrained model persisted to: '{MODEL_PATH}'")

    metadata = {
        "model_type": "RandomForestClassifier",
        "n_estimators": 150,
        "features": FEATURES,
        "classes": labels,
        "accuracy": round(float(accuracy), 4),
        "test_samples": len(X_test),
        "feature_importances": {feat: round(float(imp), 4) for feat, imp in feat_imp}
    }
    with open(METADATA_PATH, "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"Model metadata persisted to: '{METADATA_PATH}'\n")

    return clf, metadata


if __name__ == "__main__":
    train_and_evaluate()
