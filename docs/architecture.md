# Project Architecture

## E-Commerce Purchase Intent Prediction

### 1. Overview

This project predicts whether an e-commerce website visitor is likely to make a purchase using browsing-session data.

### 2. Machine Learning Workflow

1. Dataset is loaded from the dataset folder.
2. Data cleaning and exploratory analysis are performed.
3. Feature engineering creates additional session behaviour features.
4. Data preprocessing handles numerical and categorical variables.
5. Six machine learning models are trained and compared.
6. CatBoost is selected as the final model.
7. SHAP and LIME explain model predictions.

### 3. Application Architecture

The project has three main components:

- Machine Learning: Saved CatBoost pipeline and preprocessing artifacts.
- FastAPI: Receives customer session data and returns purchase predictions.
- Streamlit: Provides an interactive dashboard for predictions, analytics, and explanations.

### 4. Request Flow

1. User enters website session information in Streamlit.
2. Streamlit sends the information to the FastAPI prediction endpoint.
3. FastAPI validates the input.
4. The saved preprocessing and CatBoost pipeline generate a prediction.
5. The API returns the prediction, probability, confidence, and top contributing behaviours.
6. Streamlit displays the result.

### 5. Deployment

Docker Compose manages two services:

- API service: Port 8000
- Dashboard service: Port 8501

The dashboard communicates with the API using the Docker service name.

### 6. Experiment Tracking

MLflow records the final CatBoost model parameters, metrics, and registered model version.
