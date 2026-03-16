"""Evaluation helpers for saved model artifacts."""

from __future__ import annotations

import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from src.data_processing.load_data import load_data
from src.data_processing.preprocess import preprocess_dataset
from src.utils.config import DATASET_PATH, METRICS_PATH, MODEL_PATH


def evaluate_saved_model(
    data_path: str | Path = DATASET_PATH,
    model_path: str | Path = MODEL_PATH,
    metrics_path: str | Path = METRICS_PATH,
) -> dict:
    """Evaluate a saved artifact bundle against a fresh test split."""
    artifact_bundle = joblib.load(model_path)
    model = artifact_bundle["model"]

    df = load_data(data_path)
    processed = preprocess_dataset(df)
    predictions = model.predict(processed.X_test)

    metrics = {
        "accuracy": accuracy_score(processed.y_test, predictions),
        "classification_report": classification_report(
            processed.y_test, predictions, output_dict=True
        ),
        "confusion_matrix": confusion_matrix(
            processed.y_test, predictions
        ).tolist(),
    }
    Path(metrics_path).write_text(json.dumps(metrics, indent=2))
    return metrics


if __name__ == "__main__":
    results = evaluate_saved_model()
    print(json.dumps(results, indent=2))
