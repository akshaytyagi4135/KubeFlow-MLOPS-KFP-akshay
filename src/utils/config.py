"""Central project configuration."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
PIPELINES_DIR = PROJECT_ROOT / "pipelines"

DATASET_PATH = DATA_DIR / "dataset.csv"
MODEL_PATH = ARTIFACTS_DIR / "model.joblib"
METRICS_PATH = ARTIFACTS_DIR / "metrics.json"
PIPELINE_PATH = PIPELINES_DIR / "pipeline.yaml"

TARGET_COLUMN = "species"
TEST_SIZE = 0.2
RANDOM_STATE = 42
MODEL_OPTIONS = {
    "logistic_regression": "logistic_regression",
    "random_forest": "random_forest",
}
