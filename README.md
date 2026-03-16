# KubeFlow-MLOPS-KFP

This project recreates the spirit of the upstream `mangalam-123/KubeFlow-MLOPS-KFP` repository and expands it into a fuller production-style MLOps scaffold. The workflow covers data loading, preprocessing, model training, evaluation, Kubeflow Pipeline compilation, Docker containerization, and Kubernetes deployment using an Iris classification example.

## Project Overview

The repository demonstrates an end-to-end ML lifecycle:

1. Data processing with `pandas`
2. Model training and evaluation with `scikit-learn`
3. Pipeline orchestration with Kubeflow Pipelines (KFP v2 DSL)
4. Containerization with Docker
5. Kubernetes execution with `kubectl`

The original upstream repository focused on a simple Iris pipeline compiled to YAML. This version preserves that architecture and extends it into a complete MLOps project layout with reusable Python modules and deployment assets.

For local verification on this machine, the dependency set uses `kfp==2.16.0` because the workspace runs Python 3.13 and older KFP releases from the upstream example are not compatible with that interpreter.

## Architecture

```text
data/dataset.csv
    -> src/data_processing/load_data.py
    -> src/data_processing/preprocess.py
    -> src/model_training/train_model.py
    -> src/model_training/evaluate_model.py
    -> src/pipeline/kubeflow_pipeline.py
    -> pipelines/pipeline.yaml
    -> docker/Dockerfile
    -> kubernetes/*.yaml
```

## Project Structure

```text
KubeFlow-MLOPS-KFP/
├── data/
│   └── dataset.csv
├── notebooks/
│   └── experimentation.ipynb
├── src/
│   ├── data_processing/
│   │   ├── load_data.py
│   │   └── preprocess.py
│   ├── model_training/
│   │   ├── train_model.py
│   │   └── evaluate_model.py
│   ├── pipeline/
│   │   ├── kubeflow_pipeline.py
│   │   └── compile_pipeline.py
│   └── utils/
│       └── config.py
├── docker/
│   └── Dockerfile
├── kubernetes/
│   ├── deployment.yaml
│   ├── service.yaml
│   └── pipeline-run.yaml
├── pipelines/
│   └── pipeline.yaml
├── requirements.txt
├── setup.py
├── main.py
└── README.md
```

## Setup

Install the dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Local Training Flow

Train and evaluate the model locally:

```bash
python main.py train
```

This creates:

- `artifacts/model.joblib`
- `artifacts/metrics.json`

You can also start a lightweight prediction server:

```bash
python main.py serve --host 0.0.0.0 --port 8080
```

Example inference request:

```bash
curl -X POST http://127.0.0.1:8080/predict \
  -H "Content-Type: application/json" \
  -d '{"features":{"sepal_length":5.1,"sepal_width":3.5,"petal_length":1.4,"petal_width":0.2}}'
```

## Kubeflow Pipeline

Compile the pipeline:

```bash
python src/pipeline/compile_pipeline.py
```

The output file is:

```text
pipelines/pipeline.yaml
```

Pipeline stages:

1. `preprocess_data_component`
2. `train_model_component`
3. `evaluate_model_component`

Upload and run on Kubeflow Pipelines:

```bash
kfp pipeline upload -p iris-ml-pipeline pipelines/pipeline.yaml
```

If you are using the Kubeflow UI, upload `pipelines/pipeline.yaml` manually and start a run with:

- `dataset_path=data/dataset.csv`
- `model_name=random_forest`

## Docker

Build the image:

```bash
docker build -f docker/Dockerfile -t ml-pipeline:latest .
```

Run it locally:

```bash
docker run --rm -p 8080:8080 ml-pipeline:latest
```

## Kubernetes Deployment

Deploy the API service:

```bash
kubectl apply -f kubernetes/deployment.yaml
kubectl apply -f kubernetes/service.yaml
```

Run the standalone training job:

```bash
kubectl apply -f kubernetes/pipeline-run.yaml
```

Inspect resources:

```bash
kubectl get deployments
kubectl get pods
kubectl get svc
kubectl logs job/ml-pipeline-run
```

## Running With Minikube

Use these steps to run the project locally on Minikube.

### 1. Start Minikube

```bash
minikube start --cpus=4 --memory=8192
minikube addons enable ingress
```

### 2. Point Docker to Minikube

```bash
eval "$(minikube docker-env)"
docker build -f docker/Dockerfile -t ml-pipeline:latest .
```

### 3. Deploy the application manifests

```bash
kubectl apply -f kubernetes/deployment.yaml
kubectl apply -f kubernetes/service.yaml
kubectl apply -f kubernetes/pipeline-run.yaml
```

### 4. Access the service

```bash
minikube service ml-model-service --url
```

Use the returned URL with `/healthz` or `/predict`.

### 5. Run Kubeflow Pipelines on Minikube

If Kubeflow is installed on the same Minikube cluster, compile the pipeline and upload it to the KFP endpoint:

```bash
python src/pipeline/compile_pipeline.py
kfp pipeline upload -p iris-ml-pipeline pipelines/pipeline.yaml
```

Alternatively, open the Kubeflow Pipelines UI exposed from your Minikube ingress and upload `pipelines/pipeline.yaml` directly.

## MLflow

`mlflow` is included in `requirements.txt` as an optional extension point for experiment tracking. You can add MLflow logging inside `train_model.py` if you want to persist metrics to a tracking server.

## Notes

- The pipeline compiles without requiring a live Kubeflow cluster.
- The Kubeflow components are lightweight Python components that install runtime dependencies automatically.
- The Kubernetes `pipeline-run.yaml` job is useful for cluster-side training validation when you want a simple batch run alongside the full Kubeflow pipeline flow.
