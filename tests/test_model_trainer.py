import pandas as pd
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from src.model_trainer import ModelTrainer


def test_model_trainer_evaluates_model():
    X, y = make_classification(
        n_samples=100,
        n_features=4,
        random_state=42
    )

    X = pd.DataFrame(X)

    trainer = ModelTrainer(
        preprocessor=StandardScaler(),
        cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=42),
        scoring={
            "accuracy": "accuracy",
            "precision": "precision",
            "recall": "recall",
            "f1": "f1",
            "roc_auc": "roc_auc",
            "pr_auc": "average_precision"
        }
    )

    results = trainer.evaluate(
        models={"Logistic Regression": LogisticRegression()},
        X=X,
        y=y
    )

    assert len(results) == 1
    assert results.iloc[0]["Model"] == "Logistic Regression"
    assert "PR-AUC" in results.columns
    assert results["PR-AUC"].notna().all()
