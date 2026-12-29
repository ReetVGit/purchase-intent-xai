# E-Commerce Purchase Intent Prediction with Explainable AI

An end-to-end machine learning project that predicts whether an e-commerce website visitor is likely to make a purchase based on browsing behaviour.

The project combines data analysis, machine learning, explainable AI, REST API development, interactive dashboards, experiment tracking, and Docker containerization.

## 1. Business Problem

E-commerce businesses receive thousands of website visits, but not every visitor makes a purchase.

The objective of this project is to identify visitors with a higher likelihood of purchasing so businesses can better understand customer behaviour and make informed marketing and engagement decisions.

## 2. Project Objectives

- Analyse website visitor behaviour and conversion patterns.
- Identify important factors influencing purchase decisions.
- Build and compare multiple machine learning models.
- Predict purchase intent for new website sessions.
- Explain predictions using SHAP and LIME.
- Present insights through an interactive dashboard.
- Expose predictions through a REST API.

## 3. Dataset

The project uses an e-commerce website sessions dataset.

- Total records: 12,000
- Target variable: `Converted`
- Features include browsing activity, page duration, bounce rates, exit rates, visitor type, traffic source, and other session characteristics.

The dataset and data dictionary are included in the GitHub repository under `dataset/`.

## 4. Technology Stack

| Area | Technologies |
|---|---|
| Programming | Python |
| Data Analysis | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn, Plotly |
| Machine Learning | Scikit-learn, XGBoost, LightGBM, CatBoost |
| Explainable AI | SHAP, LIME |
| API | FastAPI, Uvicorn |
| Dashboard | Streamlit |
| Experiment Tracking | MLflow |
| Deployment | Docker, Docker Compose |
| Testing | Pytest |
| Version Control | Git, GitHub |

## 5. Machine Learning Workflow

1. Exploratory Data Analysis
2. Data cleaning and preprocessing
3. Feature engineering
4. Feature selection and importance analysis
5. Model training and comparison
6. Stratified cross-validation
7. Hyperparameter tuning
8. Decision threshold selection
9. Model evaluation
10. Model explainability

### Models Compared

- Logistic Regression
- Decision Tree
- Random Forest
- XGBoost
- LightGBM
- CatBoost

CatBoost was selected as the final model based on its validation and test performance.

## 6. Final Model Performance

Selected model: **CatBoost**

| Metric | Test Score |
|---|---:|
| Accuracy | 93.17% |
| Precision | 77.38% |
| Recall | 79.84% |
| F1 Score | 78.59% |
| PR-AUC | 86.87% |

Selected decision threshold: **0.8074 (80.74%)**

The threshold was selected using validation-set F1-score optimization. It is the probability cutoff used to classify a session as a potential buyer, not the model's accuracy. A business-value-based threshold would require actual business cost and benefit assumptions and remains a future improvement.

## 7. Explainable AI

Two explainability techniques are implemented:

**SHAP**
- Global feature importance
- Individual prediction explanations
- Identification of behaviours influencing purchase predictions

**LIME**
- Local explanations for individual customer sessions
- Understanding why a particular prediction was generated

## 8. Interactive Streamlit Dashboard

The dashboard contains six sections:

1. Project Overview
2. Live Session Prediction
3. Funnel and Cohort Analytics
4. Model Performance
5. Performance Metrics
6. Explainability

It provides interactive visualizations and allows users to explore purchase predictions and model explanations.

## 9. FastAPI Prediction Service

The FastAPI application provides:

| Endpoint | Purpose |
|---|---|
| GET `/health` | Check API health |
| POST `/predict` | Predict purchase intent |
| GET `/docs` | Interactive API documentation |

The API uses the saved preprocessing and CatBoost pipeline.

## 10. MLflow Experiment Tracking

MLflow is used to:
- Track the final model run.
- Log model parameters and evaluation metrics.
- Log the fitted preprocessing and prediction pipeline.
- Register the CatBoost model.

Registered model: `Ecommerce_Purchase_Intent_CatBoost`

## 11. Docker Deployment

The project includes separate Dockerfiles for the API and dashboard, along with Docker Compose.

### Run the application

Install and start Docker Desktop, then run:

```bash
docker compose up -d --build
```

Check running containers:

```bash
docker compose ps
```

Access the applications:

- Dashboard: http://localhost:8501
- API: http://localhost:8000
- API documentation: http://localhost:8000/docs

Stop the containers:

```bash
docker compose down
```

## 12. Run Locally Without Docker

Create and activate a virtual environment, then install dependencies:

```bash
pip install -r requirements.txt
```

Start the API:

```bash
uvicorn app.main:app --reload
```

Start the dashboard in a separate terminal:

```bash
streamlit run dashboard/app.py
```

The dashboard uses the local API URL by default.

## 13. Testing

API tests are available in the `tests/` directory.

Run:

```bash
python3 -m pytest -v
```

The automated test suite currently contains eight passing tests covering:

- API health check
- Valid purchase prediction
- Rejection of invalid input
- Successful dataset loading
- Dataset schema validation
- Missing-column detection
- Missing-value detection
- Missing dataset file handling

## 14. Project Structure

```text
purchase-intent-xai/
│
├── app/                       # FastAPI application
├── dashboard/                 # Streamlit dashboard
├── dataset/                   # Dataset and data dictionary
├── docs/                      # Documentation
├── models/                    # Saved model artifacts
├── notebooks/                 # Data analysis and ML notebooks
├── reports/                   # Project reports
├── scripts/                   # MLflow logging scripts
├── src/                       # Supporting source code
├── tests/                     # API tests
│
├── Dockerfile.api
├── Dockerfile.dashboard
├── docker-compose.yml
├── requirements.txt
├── requirements-api.txt
├── requirements-dashboard.txt
├── .dockerignore
├── .gitignore
└── README.md
```

## 15. Project Documentation

- [Architecture](docs/architecture.md)
- [Installation Guide](docs/installation_guide.md)
- [User Guide](docs/user_guide.md)
- [Model Card](docs/model_card.md)
- [AWS Deployment Guide](docs/aws_deployment.md)

## 16. Business Recommendations

Potential business applications include:

- Identify high-intent website sessions.
- Understand browsing behaviours associated with conversion.
- Analyse customer journeys and conversion patterns.
- Support targeted marketing and customer engagement.
- Use model explanations to understand factors influencing predictions.

These predictions are decision-support estimates and should be evaluated alongside actual business outcomes.

## 17. Continuous Integration

GitHub Actions automatically runs the following checks when code is pushed to the repository:

- Automated pytest test suite
- Black formatting verification
- Ruff code-quality checks
- API Docker image build
- Dashboard Docker image build

Workflow configuration: `.github/workflows/tests.yml`.

## 18. Future Improvements

- Automated model monitoring
- Cloud deployment on AWS
- Continuous integration and deployment
- Model performance monitoring over time

## 19. Disclaimer

This project is developed for educational and analytical purposes. Predictions are estimates and do not guarantee customer purchasing behaviour.

## 20. Project Demonstration

Watch the complete walkthrough of the E-Commerce Purchase Intent Prediction project.

[![Watch Project Demo](https://img.youtube.com/vi/iv6oOf86VMU/hqdefault.jpg)](https://youtu.be/iv6oOf86VMU)

▶ [Watch the Project Demonstration on YouTube](https://youtu.be/iv6oOf86VMU)
