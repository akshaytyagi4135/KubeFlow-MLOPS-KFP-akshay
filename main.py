"""Project entrypoint for local training and lightweight model serving."""

from __future__ import annotations

import argparse
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import joblib
import pandas as pd

from src.model_training.evaluate_model import evaluate_saved_model
from src.model_training.train_model import train_and_save_model
from src.utils.config import DATASET_PATH, MODEL_PATH


def run_training() -> dict:
    artifact_info = train_and_save_model()
    metrics = evaluate_saved_model()
    return {"artifact_info": artifact_info, "metrics": metrics}


class PredictionHandler(BaseHTTPRequestHandler):
    model_bundle = None

    def _send_json(self, payload: dict, status: int = 200) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path == "/healthz":
            self._send_json({"status": "ok"})
            return
        self._send_json({"message": "Use POST /predict with JSON payload."}, status=200)

    def do_POST(self) -> None:
        if self.path != "/predict":
            self._send_json({"error": "Unknown endpoint"}, status=404)
            return

        content_length = int(self.headers.get("Content-Length", 0))
        payload = json.loads(self.rfile.read(content_length) or b"{}")
        features = payload.get("features", {})
        model_bundle = self.model_bundle

        dataframe = pd.DataFrame([features])
        dataframe = dataframe.reindex(columns=model_bundle["feature_columns"], fill_value=0)
        prediction = model_bundle["model"].predict(dataframe)[0]
        self._send_json({"prediction": prediction})


def serve_model(model_path: str | Path, host: str, port: int) -> None:
    model_path = Path(model_path)
    if not model_path.exists():
        train_and_save_model(data_path=DATASET_PATH, model_path=model_path)

    PredictionHandler.model_bundle = joblib.load(model_path)
    server = HTTPServer((host, port), PredictionHandler)
    print(f"Serving model on http://{host}:{port}")
    server.serve_forever()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Kubeflow MLOps project entrypoint.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train", help="Train and evaluate the model locally.")
    train_parser.add_argument("--data-path", default=str(DATASET_PATH))

    serve_parser = subparsers.add_parser("serve", help="Serve the saved model over HTTP.")
    serve_parser.add_argument("--model-path", default=str(MODEL_PATH))
    serve_parser.add_argument("--host", default="127.0.0.1")
    serve_parser.add_argument("--port", default=8080, type=int)

    return parser


if __name__ == "__main__":
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "train":
        print(json.dumps(run_training(), indent=2))
    elif args.command == "serve":
        serve_model(model_path=args.model_path, host=args.host, port=args.port)
