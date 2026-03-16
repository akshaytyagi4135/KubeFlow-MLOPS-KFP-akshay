from setuptools import setup


setup(
    name="kubeflow-mlops-kfp",
    version="0.1.0",
    description="End-to-end Kubeflow MLOps project based on the Iris dataset.",
    packages=[],
    include_package_data=True,
    install_requires=[
        "kfp==2.16.0",
        "kubernetes==30.1.0",
        "mlflow==3.10.1",
        "pandas==2.2.3",
        "numpy==2.1.2",
        "scikit-learn==1.5.2",
        "joblib==1.4.2",
        "matplotlib==3.9.2",
        "seaborn==0.13.2",
    ],
)
