"""
train_model.py - Multi-Model AI Training, Benchmarking & Anomaly Detection Pipeline
Trains and benchmarks:
  1. Random Forest Classifier
  2. HistGradientBoosting Classifier
  3. Neural Network (MLPClassifier)
  4. Soft-Voting AI Ensemble (RF + HistGB + MLP)
  5. Unsupervised IsolationForest (Zero-Day Anomaly Detector trained on Healthy baseline)
"""

import json
import time
import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import (
    RandomForestClassifier,
    HistGradientBoostingClassifier,
    VotingClassifier,
    IsolationForest,
)
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score

RAW_FEATURES = [
    "fiber_length_km",
    "splitters_ratio",
    "total_loss_db",
    "rx_power_dbm",
    "optical_margin_db",
    "temperature_c",
    "voltage_v",
    "laser_bias_current_ma",
    "loss_per_km",
]

ENGINEERED_FEATURES = [
    "excess_loss_db",
    "rx_tx_discrepancy_db",
    "bias_temp_ratio",
]

FEATURES = RAW_FEATURES + ENGINEERED_FEATURES

SPLITTER_LOSS = {2: 3.5, 4: 7.2, 8: 10.5, 16: 13.8, 32: 17.2, 64: 20.5, 128: 24.0}

TARGET = "fault_label"
DATASET_PATH = "dataset_gpon_faults.csv"
MODEL_PATH = "gpon_fault_classifier.joblib"
ANOMALY_MODEL_PATH = "gpon_anomaly_detector.joblib"
METADATA_PATH = "model_metadata.json"


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Adds physics-informed optical domain features."""
    out = df.copy()
    split_loss = out["splitters_ratio"].map(lambda r: SPLITTER_LOSS.get(int(r), 17.2))
    expected_loss = out["fiber_length_km"] * 0.25 + split_loss + 1.0
    out["excess_loss_db"] = out["total_loss_db"] - expected_loss
    out["rx_tx_discrepancy_db"] = (3.0 - out["total_loss_db"]) - out["rx_power_dbm"]
    out["bias_temp_ratio"] = out["laser_bias_current_ma"] / np.maximum(1.0, out["temperature_c"])
    return out


def train_and_evaluate(dataset_path: str = DATASET_PATH):
    print("=" * 70)
    print("  GPON MULTI-MODEL AI TRAINING & BENCHMARK PIPELINE")
    print("=" * 70)

    df = pd.read_csv(dataset_path)
    df = engineer_features(df)
    print(f"Loaded {len(df)} samples across {df[TARGET].nunique()} classes.")
    print(f"Features ({len(FEATURES)}): {', '.join(FEATURES)}\n")

    X = df[FEATURES]
    y = df[TARGET]
    labels = sorted(list(y.unique()))

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    # ── 1. Define & Benchmark Individual AI Models ────────────────────────────
    rf_clf = RandomForestClassifier(
        n_estimators=200,
        max_depth=18,
        min_samples_split=3,
        class_weight="balanced",
        random_state=42,
        n_jobs=1,
    )
    hgb_clf = HistGradientBoostingClassifier(
        max_iter=200,
        learning_rate=0.08,
        max_depth=8,
        random_state=42,
    )
    mlp_clf = Pipeline([
        ("scaler", StandardScaler()),
        ("mlp", MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=300, random_state=42)),
    ])

    benchmark = []
    for name, clf in [
        ("Random Forest", rf_clf),
        ("HistGradientBoosting", hgb_clf),
        ("Neural Network (MLP)", mlp_clf),
    ]:
        t0 = time.time()
        clf.fit(X_train, y_train)
        train_s = time.time() - t0
        preds = clf.predict(X_test)
        acc = accuracy_score(y_test, preds)
        f1 = f1_score(y_test, preds, average="macro")
        benchmark.append({
            "model": name,
            "accuracy": round(float(acc), 4),
            "macro_f1": round(float(f1), 4),
            "train_time_s": round(float(train_s), 2),
        })
        print(f"  [{name:<22}] Accuracy: {acc*100:6.2f}% | Macro-F1: {f1*100:6.2f}% | {train_s:.2f}s")

    # ── 2. Train Soft-Voting AI Ensemble ──────────────────────────────────────
    ensemble = VotingClassifier(
        estimators=[
            ("rf", RandomForestClassifier(
                n_estimators=200, max_depth=18, min_samples_split=3,
                class_weight="balanced", random_state=42, n_jobs=1
            )),
            ("hgb", HistGradientBoostingClassifier(
                max_iter=200, learning_rate=0.08, max_depth=8, random_state=42
            )),
            ("mlp", Pipeline([
                ("scaler", StandardScaler()),
                ("mlp", MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=300, random_state=42)),
            ])),
        ],
        voting="soft",
        weights=[2, 2, 1],
    )
    t0 = time.time()
    ensemble.fit(X_train, y_train)
    ens_time = time.time() - t0
    y_pred = ensemble.predict(X_test)
    ens_acc = accuracy_score(y_test, y_pred)
    ens_f1 = f1_score(y_test, y_pred, average="macro")
    benchmark.append({
        "model": "Soft-Voting AI Ensemble",
        "accuracy": round(float(ens_acc), 4),
        "macro_f1": round(float(ens_f1), 4),
        "train_time_s": round(float(ens_time), 2),
    })
    print(f"  [{'Soft-Voting Ensemble':<22}] Accuracy: {ens_acc*100:6.2f}% | Macro-F1: {ens_f1*100:6.2f}% | {ens_time:.2f}s\n")

    print(classification_report(y_test, y_pred, digits=4))
    cm = confusion_matrix(y_test, y_pred, labels=labels)

    # Feature importances from the fitted RF estimator inside the ensemble
    fitted_rf = ensemble.named_estimators_["rf"]
    feat_imp = sorted(
        zip(FEATURES, fitted_rf.feature_importances_),
        key=lambda x: x[1],
        reverse=True,
    )

    # ── 3. Train Unsupervised IsolationForest (Zero-Day Anomaly Detector) ─────
    X_healthy = X_train[y_train == "Healthy"]
    iso_forest = IsolationForest(contamination=0.02, random_state=42, n_jobs=1)
    iso_forest.fit(X_healthy)
    iso_preds = iso_forest.predict(X_test)
    iso_acc = accuracy_score((y_test != "Healthy").astype(int), (iso_preds == -1).astype(int))
    print(f"IsolationForest (Unsupervised Zero-Day Detector) Healthy-vs-Fault Acc: {iso_acc*100:.2f}%")

    # ── 4. Persist Models & Metadata ──────────────────────────────────────────
    joblib.dump(ensemble, MODEL_PATH)
    joblib.dump(iso_forest, ANOMALY_MODEL_PATH)

    metadata = {
        "model_type": "Soft-Voting AI Ensemble (RF + HistGB + Neural Net MLP)",
        "estimators": ["RandomForest(200)", "HistGradientBoosting(200)", "MLP(64,32)"],
        "anomaly_detector": "IsolationForest (Unsupervised, Healthy-Baseline)",
        "anomaly_accuracy": round(float(iso_acc), 4),
        "features": FEATURES,
        "classes": labels,
        "accuracy": round(float(ens_acc), 4),
        "macro_f1": round(float(ens_f1), 4),
        "test_samples": len(X_test),
        "dataset_samples": len(df),
        "model_comparison": benchmark,
        "confusion_matrix": {"labels": labels, "matrix": cm.tolist()},
        "feature_importances": {feat: round(float(imp), 4) for feat, imp in feat_imp},
    }
    with open(METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(f"\nSaved Ensemble  -> {MODEL_PATH}")
    print(f"Saved Detector  -> {ANOMALY_MODEL_PATH}")
    print(f"Saved Metadata  -> {METADATA_PATH}")
    return ensemble, iso_forest, metadata


if __name__ == "__main__":
    train_and_evaluate()
