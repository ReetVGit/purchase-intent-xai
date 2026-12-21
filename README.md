# E-Commerce Purchase Intent Prediction with Explainable AI

## Project Overview
An end-to-end machine learning project that predicts whether an e-commerce website visitor is likely to make a purchase based on browsing behaviour.

The project combines machine learning, explainable AI, REST API development, and interactive business analytics.

## Business Objective
Help e-commerce businesses understand customer purchase intent, identify high-potential visitors, and make more informed marketing and customer-engagement decisions.

## Key Features
- Exploratory Data Analysis (EDA)
- Data preprocessing and feature engineering
- Six machine learning algorithms compared
- Stratified cross-validation and hyperparameter tuning
- CatBoost final model selection
- SHAP global and individual explanations
- LIME individual customer explanations
- FastAPI prediction service
- Interactive Streamlit dashboard
- Customer behaviour and conversion analysis

## Technology Stack
- Python
- Pandas, NumPy
- Scikit-learn
- XGBoost, LightGBM, CatBoost
- SHAP, LIME
- FastAPI, Uvicorn
- Streamlit, Plotly
- Jupyter Notebook
- Git and GitHub

## Model Performance
Selected model: CatBoost

| Metric | Test Score |
|---|---:|
| Accuracy | 93.17% |
| Precision | 77.38% |
| Recall | 79.84% |
| F1 Score | 78.59% |
| PR-AUC | 86.87% |

Decision threshold: 80.74%

## Project Structure
- `app/` — FastAPI application
- `dashboard/` — Streamlit dashboard
- `dataset/` — Local dataset files (not included in GitHub)
- `docs/` — Project documentation
- `models/` — Saved model artifacts (not included in GitHub)
- `notebooks/` — Analysis and model development
- `reports/` — Project reports
- `src/` — Source code
- `tests/` — Testing

## Explainable AI
SHAP is used to understand global feature importance and individual predictions. LIME provides additional local explanations for individual customer sessions.

## Running the Project
Install dependencies:

```bash
pip install -r requirements.txt
```

Run the API:

```bash
uvicorn app.main:app --reload
```

Run the dashboard in a separate terminal:

```bash
streamlit run dashboard/app.py
```

The API documentation is available at:

`http://127.0.0.1:8000/docs`

The dashboard is available at:

`http://localhost:8501`

**Note:** The dataset and trained model artifacts are excluded from the public repository. Local setup requires the appropriate dataset and model files.

## Disclaimer
This project is for educational and analytical purposes. Predictions are decision-support estimates and should not be treated as guarantees of customer behaviour.