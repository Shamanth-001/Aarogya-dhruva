"""
AAROGYA-DHRUVA — Real Maternal Health Risk Classifier
======================================================
Trains a real ML model on the UCI Maternal Health Risk dataset (1,014 records).
Source: https://archive.ics.uci.edu/dataset/863/maternal+health+risk

This replaces ALL hardcoded/mock triage logic with a real trained model.

Models trained:
  1. Random Forest (primary)
  2. Gradient Boosting (comparison)

Outputs:
  - models/risk_classifier.joblib           (trained model)
  - models/risk_scaler.joblib               (feature scaler)
  - models/risk_label_encoder.joblib        (label encoder)
  - training/metrics/classification_report.txt
  - training/metrics/confusion_matrix.png
  - training/metrics/feature_importance.png
  - training/metrics/training_summary.json

Usage:
  python training/train_risk_classifier.py
"""

from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path

import numpy as np

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# ──────────────────────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────────────────────
DATA_PATH = PROJECT_ROOT / "data" / "maternal_health_risk" / "maternal_health_risk.csv"
MODEL_DIR = PROJECT_ROOT / "models"
METRICS_DIR = PROJECT_ROOT / "training" / "metrics"

FEATURE_COLS = ["Age", "SystolicBP", "DiastolicBP", "BS", "BodyTemp", "HeartRate"]
TARGET_COL = "RiskLevel"

# Risk level mapping to our triage system
RISK_MAP = {
    "low risk": "GREEN",
    "mid risk": "YELLOW",
    "high risk": "RED",
}

RANDOM_STATE = 42
TEST_SIZE = 0.2


def load_dataset():
    """Load the real UCI Maternal Health Risk dataset."""
    print(f"\n[1/6] Loading dataset from: {DATA_PATH}")
    
    if not DATA_PATH.exists():
        print(f"  ERROR: Dataset not found at {DATA_PATH}")
        print(f"  Run: python scripts/download_datasets.py")
        sys.exit(1)
    
    # Read CSV (handle BOM encoding)
    with open(DATA_PATH, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    
    print(f"  Loaded {len(rows)} records")
    print(f"  Features: {FEATURE_COLS}")
    print(f"  Target: {TARGET_COL}")
    
    # Convert to numpy arrays
    X = np.array([[float(row[col]) for col in FEATURE_COLS] for row in rows])
    y = np.array([row[TARGET_COL].strip() for row in rows])
    
    # Print class distribution
    unique, counts = np.unique(y, return_counts=True)
    print(f"  Class distribution:")
    for label, count in zip(unique, counts):
        print(f"    {label}: {count} ({count/len(y)*100:.1f}%)")
    
    return X, y


def preprocess_and_split(X, y):
    """Scale features and split into train/test."""
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler, LabelEncoder
    
    print(f"\n[2/6] Preprocessing and splitting data (test_size={TEST_SIZE})")
    
    # Encode labels
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    print(f"  Label encoding: {dict(zip(le.classes_, le.transform(le.classes_)))}")
    
    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y_encoded, 
        test_size=TEST_SIZE, 
        random_state=RANDOM_STATE,
        stratify=y_encoded
    )
    
    print(f"  Train set: {len(X_train)} samples")
    print(f"  Test set:  {len(X_test)} samples")
    
    return X_train, X_test, y_train, y_test, scaler, le


def train_models(X_train, y_train):
    """Train Random Forest and Gradient Boosting classifiers."""
    from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
    from sklearn.model_selection import cross_val_score
    
    print(f"\n[3/6] Training models...")
    
    models = {}
    
    # 1. Random Forest
    print(f"\n  --- Random Forest ---")
    rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        class_weight="balanced"
    )
    rf.fit(X_train, y_train)
    cv_scores = cross_val_score(rf, X_train, y_train, cv=5, scoring="accuracy")
    print(f"  5-Fold CV Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
    models["random_forest"] = {"model": rf, "cv_mean": cv_scores.mean(), "cv_std": cv_scores.std()}
    
    # 2. Gradient Boosting
    print(f"\n  --- Gradient Boosting ---")
    gb = GradientBoostingClassifier(
        n_estimators=200,
        max_depth=5,
        learning_rate=0.1,
        min_samples_split=5,
        random_state=RANDOM_STATE
    )
    gb.fit(X_train, y_train)
    cv_scores = cross_val_score(gb, X_train, y_train, cv=5, scoring="accuracy")
    print(f"  5-Fold CV Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
    models["gradient_boosting"] = {"model": gb, "cv_mean": cv_scores.mean(), "cv_std": cv_scores.std()}
    
    # Select best model
    best_name = max(models, key=lambda k: models[k]["cv_mean"])
    print(f"\n  Best model: {best_name} (CV acc: {models[best_name]['cv_mean']:.4f})")
    
    return models, best_name


def evaluate_model(model, X_test, y_test, le, model_name):
    """Evaluate the model and generate metrics."""
    from sklearn.metrics import (
        classification_report, confusion_matrix, accuracy_score,
        precision_score, recall_score, f1_score
    )
    
    print(f"\n[4/6] Evaluating {model_name} on test set...")
    
    y_pred = model.predict(X_test)
    
    # Metrics
    acc = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average="weighted")
    recall = recall_score(y_test, y_pred, average="weighted")
    f1 = f1_score(y_test, y_pred, average="weighted")
    
    print(f"  Test Accuracy:  {acc:.4f}")
    print(f"  Precision:      {precision:.4f}")
    print(f"  Recall:         {recall:.4f}")
    print(f"  F1-Score:       {f1:.4f}")
    
    # Classification report
    report = classification_report(y_test, y_pred, target_names=le.classes_)
    print(f"\n  Classification Report:")
    print(f"  {'-'*60}")
    for line in report.split("\n"):
        print(f"  {line}")
    
    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    
    return {
        "accuracy": float(acc),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "classification_report": report,
        "confusion_matrix": cm.tolist(),
    }


def save_visualizations(model, X_test, y_test, le, metrics):
    """Save confusion matrix and feature importance plots."""
    print(f"\n[5/6] Saving visualizations...")
    
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from sklearn.metrics import ConfusionMatrixDisplay
        
        # 1. Confusion Matrix
        fig, ax = plt.subplots(figsize=(8, 6))
        cm_display = ConfusionMatrixDisplay.from_predictions(
            y_test, model.predict(X_test),
            display_labels=le.classes_,
            cmap="Blues",
            ax=ax
        )
        ax.set_title("Maternal Health Risk - Confusion Matrix\n(UCI Dataset, n=1014)", fontsize=14)
        plt.tight_layout()
        cm_path = METRICS_DIR / "confusion_matrix.png"
        plt.savefig(cm_path, dpi=150)
        plt.close()
        print(f"  Saved: {cm_path}")
        
        # 2. Feature Importance
        fig, ax = plt.subplots(figsize=(8, 5))
        importances = model.feature_importances_
        indices = np.argsort(importances)[::-1]
        
        colors = ["#e74c3c", "#e67e22", "#2ecc71", "#3498db", "#9b59b6", "#1abc9c"]
        bars = ax.bar(range(len(FEATURE_COLS)), importances[indices], color=[colors[i] for i in range(len(FEATURE_COLS))])
        ax.set_xticks(range(len(FEATURE_COLS)))
        ax.set_xticklabels([FEATURE_COLS[i] for i in indices], fontsize=11)
        ax.set_ylabel("Importance Score", fontsize=12)
        ax.set_title("Feature Importance for Maternal Risk Classification\n(Real UCI Dataset)", fontsize=14)
        
        # Add value labels on bars
        for bar, imp in zip(bars, importances[indices]):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                    f"{imp:.3f}", ha="center", va="bottom", fontsize=10)
        
        plt.tight_layout()
        fi_path = METRICS_DIR / "feature_importance.png"
        plt.savefig(fi_path, dpi=150)
        plt.close()
        print(f"  Saved: {fi_path}")
        
    except ImportError:
        print("  WARNING: matplotlib not installed — skipping visualizations")
    
    # 3. Classification report text
    report_path = METRICS_DIR / "classification_report.txt"
    with open(report_path, "w") as f:
        f.write("AAROGYA-DHRUVA — Maternal Health Risk Classifier\n")
        f.write("=" * 60 + "\n")
        f.write(f"Dataset: UCI Maternal Health Risk (n=1014)\n")
        f.write(f"Source: https://archive.ics.uci.edu/dataset/863/maternal+health+risk\n")
        f.write(f"Features: {FEATURE_COLS}\n")
        f.write(f"Test split: {TEST_SIZE*100:.0f}%\n\n")
        f.write(f"Test Accuracy:  {metrics['accuracy']:.4f}\n")
        f.write(f"Precision:      {metrics['precision']:.4f}\n")
        f.write(f"Recall:         {metrics['recall']:.4f}\n")
        f.write(f"F1-Score:       {metrics['f1_score']:.4f}\n\n")
        f.write(metrics["classification_report"])
    print(f"  Saved: {report_path}")


def save_model(model, scaler, le, metrics, model_name):
    """Save trained model, scaler, and label encoder."""
    import joblib
    
    print(f"\n[6/6] Saving trained model artifacts...")
    
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    
    # Save model
    model_path = MODEL_DIR / "risk_classifier.joblib"
    joblib.dump(model, model_path)
    print(f"  Model:          {model_path} ({model_path.stat().st_size / 1024:.1f} KB)")
    
    # Save scaler
    scaler_path = MODEL_DIR / "risk_scaler.joblib"
    joblib.dump(scaler, scaler_path)
    print(f"  Scaler:         {scaler_path}")
    
    # Save label encoder
    le_path = MODEL_DIR / "risk_label_encoder.joblib"
    joblib.dump(le, le_path)
    print(f"  Label encoder:  {le_path}")
    
    # Save training summary JSON
    summary = {
        "model_type": model_name,
        "dataset": "UCI Maternal Health Risk",
        "dataset_url": "https://archive.ics.uci.edu/dataset/863/maternal+health+risk",
        "n_samples": 1014,
        "n_features": len(FEATURE_COLS),
        "features": FEATURE_COLS,
        "target_classes": list(le.classes_),
        "triage_mapping": RISK_MAP,
        "test_size": TEST_SIZE,
        "metrics": {
            "accuracy": metrics["accuracy"],
            "precision": metrics["precision"],
            "recall": metrics["recall"],
            "f1_score": metrics["f1_score"],
        }
    }
    
    summary_path = METRICS_DIR / "training_summary.json"
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"  Summary:        {summary_path}")


def main():
    print("=" * 60)
    print("  AAROGYA-DHRUVA — Real Maternal Risk Classifier Training")
    print("  Dataset: UCI Maternal Health Risk (n=1014)")
    print("  Source: archive.ics.uci.edu/dataset/863")
    print("=" * 60)
    
    # Load
    X, y = load_dataset()
    
    # Preprocess
    X_train, X_test, y_train, y_test, scaler, le = preprocess_and_split(X, y)
    
    # Train
    models, best_name = train_models(X_train, y_train)
    best_model = models[best_name]["model"]
    
    # Evaluate
    metrics = evaluate_model(best_model, X_test, y_test, le, best_name)
    
    # Visualize
    save_visualizations(best_model, X_test, y_test, le, metrics)
    
    # Save
    save_model(best_model, scaler, le, metrics, best_name)
    
    print("\n" + "=" * 60)
    print(f"  TRAINING COMPLETE")
    print(f"  Best model: {best_name}")
    print(f"  Test accuracy: {metrics['accuracy']:.4f}")
    print(f"  Triage mapping: {RISK_MAP}")
    print("=" * 60)


if __name__ == "__main__":
    main()
