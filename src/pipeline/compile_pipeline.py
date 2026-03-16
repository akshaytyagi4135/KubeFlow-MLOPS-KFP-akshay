"""Compile the Kubeflow pipeline to YAML."""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from kfp import compiler

from src.pipeline.kubeflow_pipeline import ml_training_pipeline
from src.utils.config import PIPELINE_PATH


def compile_pipeline(output_path: str | Path = PIPELINE_PATH) -> Path:
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    compiler.Compiler().compile(
        pipeline_func=ml_training_pipeline,
        package_path=str(destination),
    )
    return destination


if __name__ == "__main__":
    compiled_path = compile_pipeline()
    print(f"Pipeline compiled to {compiled_path}")
