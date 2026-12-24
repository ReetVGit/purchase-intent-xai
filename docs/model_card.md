# Model Card: E-Commerce Purchase-Intent Prediction

## 1. Model Overview
- Project: E-Commerce Purchase-Intent Prediction with Explainable AI
- Selected model: CatBoost Classifier
- Objective: Predict whether an e-commerce website visitor is likely to make a purchase.
- Target variable: Converted
- Dataset size: 12,000 sessions

## 2. Intended Use
The model is intended for:
- Predicting purchase intent from website session behavior.
- Supporting e-commerce conversion analysis.
- Helping analysts identify visitor behavior associated with purchases.
- Demonstrating explainable machine learning in an analytics project.

The model is a decision-support tool, not a guarantee that a visitor will purchase.

## 3. Model Performance
Reported test-set results at the selected classification threshold:

| Metric | Score |
|---|---:|
| Accuracy | 93.17% |
| Precision | 77.38% |
| Recall | 79.84% |
| F1 Score | 78.59% |
| PR-AUC | 86.87% |

The selected CatBoost model achieved a cross-validation PR-AUC of approximately 85.00% during tuning.

## 4. Explainability
The project uses:
- SHAP for global and individual prediction explanations.
- LIME for local prediction explanations.
- Feature importance and permutation importance for feature analysis.

These methods help explain which session characteristics influence predictions.

## 5. Limitations
- Predictions are based on the available dataset and may not represent every e-commerce business.
- Website behavior and customer preferences can change over time.
- Class imbalance may affect prediction performance.
- Model explanations indicate feature influence, not causation.
- Prediction quality may decrease when real-world data differs from training data.
- The model should not be used as the sole basis for important customer decisions.

## 6. Data and Responsible Use
- The target variable is `Converted`.
- The dataset contains website-session behavioral information.
- Predictions should be used to support analysis and improve customer experience.
- Users should avoid discriminatory or intrusive targeting based solely on model predictions.
- Data quality, privacy, and applicable data protection requirements should be considered before real-world deployment.

## 7. Threshold Selection
The project selected a classification threshold using validation performance and F1 score.

This is a project-level threshold, not a proven business-optimal threshold. Further evaluation using intervention costs and conversion value is required before production decisions.

## 8. Monitoring and Maintenance
Before production use:
- Monitor prediction and conversion performance.
- Check for changes in input data and feature distributions.
- Re-evaluate model performance periodically.
- Retrain and validate the model when significant data changes occur.

## 9. Model Artifacts
The final model and related configuration are stored in the project's `models/` directory.
