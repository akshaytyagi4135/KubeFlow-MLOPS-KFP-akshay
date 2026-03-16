"""Model training entrypoints."""

from __future__ import annotations

import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

from src.data_processing.load_data import load_data
from src.data_processing.preprocess import preprocess_dataset
from src.utils.config import ARTIFACTS_DIR, DATASET_PATH, METRICS_PATH, MODEL_PATH, RANDOM_STATE


def _build_model(model_name: str):
    if model_name == "logistic_regression":
        return LogisticRegression(max_iter=300, random_state=RANDOM_STATE)
    if model_name == "random_forest":
        return RandomForestClassifier(
            n_estimators=150,
            random_state=RANDOM_STATE,
        )
    raise ValueError(f"Unsupported model '{model_name}'")


def train_and_save_model(
    data_path: str | Path = DATASET_PATH,
    model_name: str = "random_forest",
    model_path: str | Path = MODEL_PATH,
    metrics_path: str | Path = METRICS_PATH,
) -> dict:
    """Train a model, evaluate it, and persist the artifact bundle."""
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    df = load_data(data_path)
    processed = preprocess_dataset(df)
    model = _build_model(model_name)
    model.fit(processed.X_train, processed.y_train)

    predictions = model.predict(processed.X_test)
    accuracy = accuracy_score(processed.y_test, predictions)
    report = classification_report(processed.y_test, predictions, output_dict=True)

    artifact_bundle = {
        "model": model,
        "model_name": model_name,
        "feature_columns": processed.feature_columns,
        "target_name": "species",
    }
    joblib.dump(artifact_bundle, model_path)

    metrics = {
        "accuracy": accuracy,
        "classification_report": report,
    }
    Path(metrics_path).write_text(json.dumps(metrics, indent=2))

    return {
        "model_path": str(model_path),
        "metrics_path": str(metrics_path),
        "accuracy": accuracy,
    }


if __name__ == "__main__":
    result = train_and_save_model()
    print(json.dumps(result, indent=2))
