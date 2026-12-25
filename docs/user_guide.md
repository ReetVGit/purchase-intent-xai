# User Guide: E-Commerce Purchase-Intent Prediction

## 1. Introduction
This application predicts whether an e-commerce website visitor is likely to make a purchase based on session information.

The application includes a Streamlit dashboard and a FastAPI prediction service.

## 2. Starting the Application

From the project root directory, run:

    docker compose up -d --build

## 3. Opening the Dashboard

Open this URL in your browser:

http://localhost:8501

## 4. Dashboard Sections

### Overview
View the project summary, dataset information, and conversion insights.

### Live Session Prediction
Enter visitor session information and submit it to receive a purchase-intent prediction.

### Funnel & Cohort Analytics
Explore visitor behavior and conversion patterns.

### Model Performance
Compare the machine learning models evaluated in the project.

### Performance Metrics
Review accuracy, precision, recall, F1 score, and PR-AUC.

### Explainability
Explore SHAP and other feature explanations.

## 5. API Documentation

Open:

http://localhost:8000/docs

### Health Endpoint
GET /health

Checks whether the prediction service is running.

### Prediction Endpoint
POST /predict

Accepts visitor session information and returns a purchase prediction.

## 6. Stopping the Application

Run:

    docker compose down

## 7. Important Notes
- Start the application from the project root directory.
- Keep both Docker services running while using the dashboard.
- Provide valid session values when requesting predictions.
- Predictions are estimates, not guarantees of customer purchases.
- Refer to model_card.md for model performance, limitations, and responsible-use information.
