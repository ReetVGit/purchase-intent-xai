"""Reusable model training and cross-validation utilities."""

from typing import Dict

import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.model_selection import cross_validate
from sklearn.pipeline import Pipeline


class ModelTrainer:
    """Compare machine learning models using cross-validation."""

    def __init__(self, preprocessor, cv, scoring: dict):
        self.preprocessor = preprocessor
        self.cv = cv
        self.scoring = scoring

    def evaluate(self, models: Dict[str, BaseEstimator], X, y) -> pd.DataFrame:
        """Evaluate models and return their average cross-validation scores."""

        results = []

        for name, model in models.items():
            pipeline = Pipeline([
                ("preprocessor", clone(self.preprocessor)),
                ("classifier", model)
            ])

            scores = cross_validate(
                pipeline,
                X,
                y,
                cv=self.cv,
                scoring=self.scoring,
                n_jobs=1
            )

            results.append({
                "Model": name,
                "Accuracy": scores["test_accuracy"].mean(),
                "Precision": scores["test_precision"].mean(),
                "Recall": scores["test_recall"].mean(),
                "F1 Score": scores["test_f1"].mean(),
                "ROC-AUC": scores["test_roc_auc"].mean(),
                "PR-AUC": scores["test_pr_auc"].mean()
            })

        return pd.DataFrame(results).sort_values(
            by="PR-AUC", ascending=False
        ).round(4)
