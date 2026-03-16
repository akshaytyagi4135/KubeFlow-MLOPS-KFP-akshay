"""Kubeflow pipeline definition."""

from kfp import dsl
from kfp.dsl import Dataset, Input, Metrics, Model, Output


@dsl.component(
    base_image="python:3.10-slim",
    packages_to_install=["pandas==2.2.3", "scikit-learn==1.5.2"],
)
def preprocess_data_component(
    dataset_path: str,
    train_dataset: Output[Dataset],
    test_dataset: Output[Dataset],
) -> None:
    """Load, clean, encode, and split the dataset."""
    from pathlib import Path

    import pandas as pd
    from sklearn.datasets import load_iris
    from sklearn.model_selection import train_test_split

    source_path = Path(dataset_path)
    if source_path.exists():
        df = pd.read_csv(source_path)
    else:
        iris = load_iris(as_frame=True)
        df = iris.frame.rename(columns={"target": "species"})
        df["species"] = df["species"].map(dict(enumerate(iris.target_names)))

    numeric_columns = df.select_dtypes(include=["number"]).columns
    categorical_columns = df.select_dtypes(exclude=["number"]).columns

    for column in numeric_columns:
        df[column] = df[column].fillna(df[column].median())

    for column in categorical_columns:
        mode = df[column].mode(dropna=True)
        df[column] = df[column].fillna(mode.iloc[0] if not mode.empty else "unknown")

    X = pd.get_dummies(df.drop(columns=["species"]), drop_first=False)
    y = df["species"]
    train_df = X.copy()
    test_df = X.copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    train_df = X_train.copy()
    train_df["species"] = y_train.values
    test_df = X_test.copy()
    test_df["species"] = y_test.values

    train_df.to_csv(train_dataset.path, index=False)
    test_df.to_csv(test_dataset.path, index=False)


@dsl.component(
    base_image="python:3.10-slim",
    packages_to_install=["joblib==1.4.2", "pandas==2.2.3", "scikit-learn==1.5.2"],
)
def train_model_component(
    train_dataset: Input[Dataset],
    model_name: str,
    model_artifact: Output[Model],
    training_metrics: Output[Metrics],
) -> None:
    """Train a classifier and persist the model bundle."""
    import joblib
    import pandas as pd
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score

    train_df = pd.read_csv(train_dataset.path)
    X_train = train_df.drop(columns=["species"])
    y_train = train_df["species"]

    if model_name == "logistic_regression":
        model = LogisticRegression(max_iter=300, random_state=42)
    else:
        model = RandomForestClassifier(n_estimators=150, random_state=42)

    model.fit(X_train, y_train)
    training_accuracy = accuracy_score(y_train, model.predict(X_train))
    training_metrics.log_metric("training_accuracy", float(training_accuracy))

    joblib.dump(
        {"model": model, "feature_columns": list(X_train.columns), "target_name": "species"},
        model_artifact.path,
    )


@dsl.component(
    base_image="python:3.10-slim",
    packages_to_install=["joblib==1.4.2", "pandas==2.2.3", "scikit-learn==1.5.2"],
)
def evaluate_model_component(
    test_dataset: Input[Dataset],
    model_artifact: Input[Model],
    evaluation_metrics: Output[Metrics],
) -> None:
    """Evaluate the trained model on held-out data."""
    import joblib
    import pandas as pd
    from sklearn.metrics import accuracy_score, f1_score

    test_df = pd.read_csv(test_dataset.path)
    X_test = test_df.drop(columns=["species"])
    y_test = test_df["species"]

    artifact_bundle = joblib.load(model_artifact.path)
    model = artifact_bundle["model"]
    predictions = model.predict(X_test)

    evaluation_metrics.log_metric("test_accuracy", float(accuracy_score(y_test, predictions)))
    evaluation_metrics.log_metric(
        "macro_f1", float(f1_score(y_test, predictions, average="macro"))
    )


@dsl.pipeline(
    name="ml-training-pipeline",
    description="End-to-end Kubeflow training pipeline for the Iris dataset.",
)
def ml_training_pipeline(
    dataset_path: str = "data/dataset.csv",
    model_name: str = "random_forest",
) -> None:
    preprocessing_task = preprocess_data_component(dataset_path=dataset_path)
    training_task = train_model_component(
        train_dataset=preprocessing_task.outputs["train_dataset"],
        model_name=model_name,
    )
    evaluate_model_component(
        test_dataset=preprocessing_task.outputs["test_dataset"],
        model_artifact=training_task.outputs["model_artifact"],
    )
