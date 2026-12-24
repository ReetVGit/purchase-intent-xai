
import json
import joblib
import mlflow
import mlflow.sklearn
import pandas as pd

from mlflow.models import infer_signature


# 1. Connect to the local MLflow database
mlflow.set_tracking_uri("http://127.0.0.1:5000")

experiment_name = "Ecommerce_Purchase_Intent_XAI"

mlflow.set_experiment(experiment_name)


# 2. Load the saved model pipeline and configuration
model = joblib.load("models/catboost_final_pipeline.pkl")

with open("models/catboost_model_config.json", "r") as file:
    config = json.load(file)


# 3. Load one real dataset row for the model signature
data = pd.read_csv("dataset/ecommerce_sessions.csv")

# Create the three engineered features
data["TotalPagesViewed"] = (
    data["Administrative"]
    + data["Informational"]
    + data["ProductRelated"]
)

data["TotalDuration"] = (
    data["Administrative_Duration"]
    + data["Informational_Duration"]
    + data["ProductRelated_Duration"]
)

data["AverageTimePerPage"] = (
    data["TotalDuration"]
    / data["TotalPagesViewed"].replace(0, 1)
)

# Remove the target column
X = data.drop(columns=["Converted"])

# Keep the exact feature order expected by the pipeline
X = X[model.feature_names_in_]

input_example = X.head(5)

# Generate predictions for the sample
predictions = model.predict(input_example)

signature = infer_signature(input_example, predictions)


# 4. Start an MLflow experiment run
with mlflow.start_run(run_name="Final_CatBoost_Model"):

    # Log model parameters
    classifier = model.named_steps["classifier"]

    mlflow.log_params({
    "model": "CatBoost",
    "learning_rate": classifier.get_param("learning_rate"),
    "iterations": classifier.get_param("iterations"),
    "depth": classifier.get_param("depth"),
    "threshold": config["threshold"],
    "random_seed": classifier.get_param("random_seed"),
})

    # Log evaluation metrics
    mlflow.log_metrics({
        "test_accuracy": config["test_accuracy"],
        "test_precision": config["test_precision"],
        "test_recall": config["test_recall"],
        "test_f1": config["test_f1"],
        "test_pr_auc": config["test_pr_auc"],
        "validation_f1": config["validation_f1"],
    })

    # Log and register the complete preprocessing + model pipeline
    mlflow.sklearn.log_model(
        sk_model=model,
        name="catboost_pipeline",
        signature=signature,
        input_example=input_example,
        registered_model_name="Ecommerce_Purchase_Intent_CatBoost",
        skops_trusted_types=[
            "catboost.core.CatBoostClassifier",
            "numpy.dtype"
    ]
)

    print("MLflow logging completed successfully!")
    print("Model parameters and metrics logged.")
    print("CatBoost pipeline registered.")
