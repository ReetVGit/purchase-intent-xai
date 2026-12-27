from lime.lime_tabular import LimeTabularExplainer
import os
import requests
import streamlit as st
import pandas as pd
import numpy as np
import joblib
from catboost import Pool
import plotly.express as px
from pathlib import Path
from src.data_loader import load_data

# Page settings
st.set_page_config(
    page_title="E-Commerce Purchase Intent",
    page_icon="🛒",
    layout="wide"
)

# Load dataset
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "dataset" / "ecommerce_sessions.csv"

df = load_data(DATA_PATH)

# Dashboard heading
st.title("🛒 E-Commerce Purchase Intent Analytics")
st.write("Understand customer behaviour and purchase patterns.")

st.divider()

# Navigation
st.sidebar.title("Navigation")


page = st.sidebar.radio(
    "Choose a section:",
    [
        "Overview",
        "Live Session Prediction",
        "Funnel & Cohort Analytics",
        "Model Performance",
        "Performance Metrics",
        "Explainability"
    ]
)

if page == "Overview":

    st.header("📊 Business Overview")

    # Calculate business metrics
    total_sessions = len(df)
    buyers = int(df["Converted"].sum())
    non_buyers = total_sessions - buyers
    conversion_rate = (buyers / total_sessions) * 100

    # Display metric cards
    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Sessions", f"{total_sessions:,}")
    col2.metric("Buyers", f"{buyers:,}")
    col3.metric("Non-Buyers", f"{non_buyers:,}")
    col4.metric("Conversion Rate", f"{conversion_rate:.2f}%")

    st.divider()

    # Buyer vs Non-Buyer chart
    st.subheader("Customer Conversion")

    conversion_data = pd.DataFrame({
        "Customer Type": ["Buyers", "Non-Buyers"],
        "Sessions": [buyers, non_buyers]
    })

    fig1 = px.pie(
        conversion_data,
        names="Customer Type",
        values="Sessions",
        title="Buyers vs Non-Buyers",
        hole=0.4
    )

    st.plotly_chart(fig1, use_container_width=True)

    st.divider()

    # Monthly sessions
    st.subheader("Monthly Website Sessions")

    monthly_data = (
        df.groupby("Month")
        .size()
        .reset_index(name="Sessions")
    )

    month_order = [
        "Jan", "Feb", "Mar", "Apr", "May", "June",
        "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"
    ]

    monthly_data["Month"] = pd.Categorical(
        monthly_data["Month"],
        categories=month_order,
        ordered=True
    )

    monthly_data = monthly_data.sort_values("Month")

    fig2 = px.bar(
        monthly_data,
        x="Month",
        y="Sessions",
        title="Website Sessions by Month"
    )

    st.plotly_chart(fig2, use_container_width=True)

    st.divider()

    # Visitor type analysis
    st.subheader("Visitor Type Analysis")

    visitor_data = (
        df.groupby("VisitorType")["Converted"]
        .mean()
        .mul(100)
        .reset_index(name="Conversion Rate")
    )

    fig3 = px.bar(
        visitor_data,
        x="VisitorType",
        y="Conversion Rate",
        title="Conversion Rate by Visitor Type",
        text_auto=".2f"
    )

    st.plotly_chart(fig3, use_container_width=True)
    st.divider()


elif page == "Funnel & Cohort Analytics":
    st.header("Funnel & Cohort Analytics")
    st.write("Explore customer browsing behaviour and conversion patterns.")

    # 4. Browsing engagement analysis
    st.header("4. Customer Browsing Funnel")

    st.write(
        "Explore how deeper product browsing relates "
        "to purchase conversion."
    )

    funnel_data = pd.DataFrame({
        "Browsing Stage": [
            "All Sessions",
            "1+ Product Pages",
            "5+ Product Pages",
            "10+ Product Pages",
            "20+ Product Pages"
        ],
        "Sessions": [
            len(df),
            (df["ProductRelated"] >= 1).sum(),
            (df["ProductRelated"] >= 5).sum(),
            (df["ProductRelated"] >= 10).sum(),
            (df["ProductRelated"] >= 20).sum()
        ]
    })

    fig4 = px.funnel(
        funnel_data,
        x="Sessions",
        y="Browsing Stage",
        title="Sessions by Product Browsing Depth"
    )

    st.plotly_chart(fig4, use_container_width=True)

    # 5. Monthly session cohort analysis
    st.divider()

    st.header("5. Monthly Session Cohort Analysis")

    monthly_cohort = (
        df.groupby("Month", observed=True)
        .agg(
            Total_Sessions=("Converted", "count"),
            Buyers=("Converted", "sum")
        )
        .reset_index()
    )

    monthly_cohort["Conversion_Rate"] = (
        monthly_cohort["Buyers"]
        / monthly_cohort["Total_Sessions"]
        * 100
    )

    month_order = [
        "Jan", "Feb", "Mar", "Apr", "May", "June",
        "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"
    ]

    monthly_cohort["Month"] = pd.Categorical(
        monthly_cohort["Month"],
        categories=month_order,
        ordered=True
    )

    monthly_cohort = monthly_cohort.sort_values("Month")

    fig5 = px.line(
        monthly_cohort,
        x="Month",
        y="Conversion_Rate",
        markers=True,
        title="Monthly Purchase Conversion Rate"
    )

    fig5.update_layout(
        yaxis_title="Conversion Rate (%)",
        xaxis_title="Month"
    )

    st.plotly_chart(fig5, use_container_width=True)

    st.dataframe(
        monthly_cohort,
        use_container_width=True,
        hide_index=True
    )

    # 6. Browsing behaviour and conversion
    st.divider()

    st.header("6. Product Browsing vs Conversion")

    browsing_analysis = (
        df.groupby("ProductRelated")
        .agg(
            Sessions=("Converted", "count"),
            Buyers=("Converted", "sum")
        )
        .reset_index()
    )

    browsing_analysis["Conversion_Rate"] = (
        browsing_analysis["Buyers"]
        / browsing_analysis["Sessions"]
        * 100
    )

    fig6 = px.scatter(
        browsing_analysis,
        x="ProductRelated",
        y="Conversion_Rate",
        size="Sessions",
        title="Product Pages Viewed vs Conversion Rate",
        labels={
            "ProductRelated": "Product Pages Viewed",
            "Conversion_Rate": "Conversion Rate (%)"
        }
    )

    st.plotly_chart(fig6, use_container_width=True)

elif page == "Live Session Prediction":

    st.header("🔮 Live Customer Purchase Prediction")

    st.write(
        "Enter website browsing behaviour to predict "
        "whether a visitor is likely to purchase."
    )

    with st.form("prediction_form"):

        st.subheader("1. Page Browsing Behaviour")

        col1, col2 = st.columns(2)

        with col1:
            administrative = st.number_input(
                "Administrative Pages", min_value=0, value=2
            )
            informational = st.number_input(
                "Informational Pages", min_value=0, value=1
            )
            product_related = st.number_input(
                "Product Related Pages", min_value=0, value=20
            )

        with col2:
            administrative_duration = st.number_input(
                "Administrative Duration", min_value=0.0, value=50.0
            )
            informational_duration = st.number_input(
                "Informational Duration", min_value=0.0, value=20.0
            )
            product_duration = st.number_input(
                "Product Related Duration", min_value=0.0, value=600.0
            )

        st.subheader("2. Customer Behaviour")

        col3, col4 = st.columns(2)

        with col3:
            bounce_rate = st.number_input(
                "Bounce Rate", min_value=0.0, max_value=1.0, value=0.01
            )
            exit_rate = st.number_input(
                "Exit Rate", min_value=0.0, max_value=1.0, value=0.03
            )
            page_values = st.number_input(
                "Page Values", min_value=0.0, value=15.0
            )
            special_day = st.number_input(
                "Special Day", min_value=0.0, max_value=1.0, value=0.0
            )

        with col4:
            month = st.selectbox(
                "Month",
                ["Jan", "Feb", "Mar", "Apr", "May", "June",
                 "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"],
                index=10
            )

            visitor_type = st.selectbox(
                "Visitor Type",
                ["Returning_Visitor", "New_Visitor", "Other"]
            )

            weekend = st.checkbox("Weekend Visit", value=False)

        st.subheader("3. Technical Information")

        col5, col6 = st.columns(2)

        with col5:
            operating_system = st.number_input(
                "Operating System", min_value=1, value=2
            )
            browser = st.number_input(
                "Browser", min_value=1, value=2
            )

        with col6:
            region = st.number_input(
                "Region", min_value=1, value=1
            )
            traffic_type = st.number_input(
                "Traffic Type", min_value=1, value=2
            )

        submitted = st.form_submit_button(
            "🔍 Predict Purchase Intention",
            use_container_width=True
        )

    if submitted:

        input_data = {
            "Administrative": administrative,
            "Administrative_Duration": administrative_duration,
            "Informational": informational,
            "Informational_Duration": informational_duration,
            "ProductRelated": product_related,
            "ProductRelated_Duration": product_duration,
            "BounceRates": bounce_rate,
            "ExitRates": exit_rate,
            "PageValues": page_values,
            "SpecialDay": special_day,
            "Month": month,
            "OperatingSystems": operating_system,
            "Browser": browser,
            "Region": region,
            "TrafficType": traffic_type,
            "VisitorType": visitor_type,
            "Weekend": weekend
        }

        try:
            response = requests.post(
                f"{os.getenv('API_URL', 'http://127.0.0.1:8000')}/predict",
                json=input_data,
                timeout=30
            )

            if response.status_code == 200:

                result = response.json()

                st.divider()
                st.subheader("📊 Prediction Result")

                col1, col2, col3 = st.columns(3)

                col1.metric(
                    "Prediction",
                    result["prediction"]
                )

                col2.metric(
                    "Purchase Probability",
                    f"{result['purchase_probability'] * 100:.2f}%"
                )

                col3.metric(
                    "Decision Threshold",
                    f"{result['decision_threshold'] * 100:.2f}%"
                )

                st.subheader("🧠 Top Behavioural Influences")

                for item in result["top_behaviours"]:

                    st.write(
                        f"**{item['feature']}** — "
                        f"{item['direction']}"
                    )

                    st.caption(
                        f"SHAP contribution: {item['contribution']}"
                    )

            else:
                st.error(
                    f"API Error: {response.status_code} - "
                    f"{response.text}"
                )

        except requests.exceptions.RequestException:
            st.error(
                "Could not connect to FastAPI. "
                "Please make sure the API server is running."
            )

elif page == "Model Performance":

    st.header("📈 Machine Learning Model Performance")

    st.write(
        "Comparison of six machine learning models "
        "trained to predict e-commerce purchase intention."
    )

    # Model evaluation results from the test set
    results = pd.DataFrame({
        "Model": [
            "Logistic Regression",
            "Decision Tree",
            "Random Forest",
            "XGBoost",
            "LightGBM",
            "CatBoost"
        ],
        "Accuracy": [91.04, 89.00, 93.375, 93.38, 90.75, 89.58],
        "Precision": [65.52, 60.04, 79.945, 79.95, 64.12, 60.97],
        "Recall": [90.72, 89.66, 77.188, 77.19, 93.37, 93.63],
        "F1 Score": [76.08, 71.91, 78.543, 78.54, 76.03, 73.85],
        "ROC-AUC": [96.51, 93.32, 97.152, 97.15, 97.12, 97.26],
        "PR-AUC": [80.11, 78.07, 85.635, 85.63, 85.80, 86.72]
    })

    st.subheader("1. Test Set Performance")

    st.caption(
        "Baseline model comparison using the original test-set evaluation."
    )

    st.dataframe(
        results.style.format({
            "Accuracy": "{:.2f}%",
            "Precision": "{:.2f}%",
            "Recall": "{:.2f}%",
            "F1 Score": "{:.2f}%",
            "ROC-AUC": "{:.2f}%",
            "PR-AUC": "{:.2f}%"
        }),
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    # Compare model metrics
    st.subheader("2. Compare Model Metrics")

    selected_metric = st.selectbox(
        "Choose a performance metric:",
        ["Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC", "PR-AUC"]
    )

    fig = px.bar(
        results,
        x="Model",
        y=selected_metric,
        color="Model",
        text=selected_metric,
        title=f"Model Comparison — {selected_metric}"
    )

    fig.update_layout(
        yaxis_title="Score (%)",
        xaxis_title="Machine Learning Model",
        showlegend=False
    )

    st.plotly_chart(fig, use_container_width=True)

    st.divider()

    # Cross-validation comparison
    st.subheader("3. Five-Fold Cross-Validation")

    cv_results = pd.DataFrame({
        "Model": [
            "CatBoost",
            "LightGBM",
            "XGBoost",
            "Random Forest",
            "Logistic Regression",
            "Decision Tree"
        ],
        "CV PR-AUC": [84.85, 84.29, 84.01, 81.72, 80.33, 75.45],
        "CV Recall": [92.71, 89.79, 74.42, 88.80, 87.61, 89.86]
    })

    fig_cv = px.bar(
        cv_results,
        x="Model",
        y="CV PR-AUC",
        color="Model",
        text="CV PR-AUC",
        title="Five-Fold Cross-Validation — PR-AUC"
    )

    fig_cv.update_layout(
        yaxis_title="PR-AUC (%)",
        showlegend=False
    )

    st.plotly_chart(fig_cv, use_container_width=True)

    st.dataframe(
        cv_results,
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    # Final tuned CatBoost results
    st.subheader("4. Selected Model — Tuned CatBoost")

    col1, col2, col3 = st.columns(3)

    col1.metric("Test Accuracy", "93.17%")
    col2.metric("Test F1 Score", "78.59%")
    col3.metric("Test PR-AUC", "86.87%")

    st.write("Selected decision threshold: **80.74%**")

    st.caption(
        "These results are from the final threshold-evaluation model. "
        "They are separate from the baseline comparison above."
    )

    st.divider()

    # Confusion matrix
    st.subheader("5. CatBoost Confusion Matrix")

    confusion_matrix = pd.DataFrame(
        [[1935, 88], [76, 301]],
        index=["Actual Non-Buyer", "Actual Buyer"],
        columns=["Predicted Non-Buyer", "Predicted Buyer"]
    )

    fig_cm = px.imshow(
        confusion_matrix,
        text_auto=True,
        aspect="auto",
        color_continuous_scale="Blues",
        title="CatBoost — Confusion Matrix"
    )

    st.plotly_chart(fig_cm, use_container_width=True)

    st.info(
        "CatBoost was selected because it achieved the strongest "
        "cross-validation PR-AUC among the six models and performed "
        "strongly on the final test evaluation."
    )
elif page == "Performance Metrics":

    st.header("📊 Final Model Performance Metrics")

    st.write(
        "Detailed evaluation of the selected CatBoost model "
        "on the test dataset."
    )

    # Final test-set metrics
    col1, col2, col3 = st.columns(3)

    col1.metric("Accuracy", "93.17%")
    col2.metric("Precision", "77.38%")
    col3.metric("Recall", "79.84%")

    col4, col5, col6 = st.columns(3)

    col4.metric("F1 Score", "78.59%")
    col5.metric("ROC-AUC", "97.26%")
    col6.metric("PR-AUC", "86.87%")

    st.divider()

    st.subheader("Confusion Matrix")

    confusion_matrix = pd.DataFrame(
        [[1935, 88], [76, 301]],
        index=["Actual Non-Buyer", "Actual Buyer"],
        columns=["Predicted Non-Buyer", "Predicted Buyer"]
    )

    fig_cm = px.imshow(
        confusion_matrix,
        text_auto=True,
        aspect="auto",
        color_continuous_scale="Blues",
        title="CatBoost Confusion Matrix"
    )

    st.plotly_chart(fig_cm, use_container_width=True)

    st.write(
        "**Selected decision threshold:** 80.74%"
    )

    st.caption(
        "The threshold was selected using validation data. "
        "The confusion matrix and metrics shown here are from "
        "the final test-set evaluation."
    )

elif page == "Explainability":

    st.header("🧠 Model Explainability Dashboard")

st.write(
        "Understand how customer browsing behaviour "
        "influences purchase predictions using SHAP."
    )

    # Load the saved CatBoost pipeline
MODEL_PATH = BASE_DIR / "models" / "catboost_final_pipeline.pkl"

model = joblib.load(MODEL_PATH)

preprocessor = model.named_steps["preprocessor"]
classifier = model.named_steps["classifier"]

st.subheader("1. Prepare Customer Data")

    # Separate input features and target
X = df.drop("Converted", axis=1).copy()

    # Apply the same feature engineering used during training
X["TotalPagesViewed"] = (
        X["Administrative"]
        + X["Informational"]
        + X["ProductRelated"]
    )

X["TotalDuration"] = (
        X["Administrative_Duration"]
        + X["Informational_Duration"]
        + X["ProductRelated_Duration"]
    )

X["AverageTimePerPage"] = (
        X["TotalDuration"]
        / X["TotalPagesViewed"].replace(0, 1)
    )

    # Select a sample of 300 sessions
sample_size = min(300, len(X))
X_sample = X.sample(n=sample_size, random_state=42)

    # Apply the saved preprocessing pipeline
processed_data = preprocessor.transform(X_sample)

if hasattr(processed_data, "toarray"):
        processed_data = processed_data.toarray()

    # Get transformed feature names
feature_names = preprocessor.get_feature_names_out()

    # Calculate SHAP values using CatBoost
visitor_pool = Pool(
        data=processed_data,
        feature_names=list(feature_names)
    )

shap_values = classifier.get_feature_importance(
        visitor_pool,
        type="ShapValues"
    )

    # Remove the final expected-value column
shap_features = shap_values[:, :-1]

st.success("SHAP explanations calculated successfully!")

st.divider()

    # Global SHAP importance
st.subheader("2. Global Feature Importance")

importance = np.abs(shap_features).mean(axis=0)

importance_df = pd.DataFrame({
        "Feature": feature_names,
        "Mean Absolute SHAP": importance
    })

importance_df = importance_df.sort_values(
        "Mean Absolute SHAP",
        ascending=False
    ).head(15)

fig_global = px.bar(
        importance_df.sort_values("Mean Absolute SHAP"),
        x="Mean Absolute SHAP",
        y="Feature",
        orientation="h",
        title="Top 15 Features Influencing Purchase Predictions"
    )

st.plotly_chart(
        fig_global,
        use_container_width=True
    )

st.caption(
        "Higher mean absolute SHAP values indicate greater "
        "average influence on the model's predictions."
    )

st.divider()

    # Individual SHAP explanation
st.subheader("3. Individual Customer Explanation")

session_number = st.slider(
        "Select a customer session:",
        min_value=0,
        max_value=sample_size - 1,
        value=0
    )

individual_values = shap_features[session_number]

local_df = pd.DataFrame({
        "Feature": feature_names,
        "SHAP Contribution": individual_values
    })

local_df["Direction"] = np.where(
        local_df["SHAP Contribution"] > 0,
        "Supports purchase",
        "Reduces purchase likelihood"
    )

local_df["Absolute Value"] = np.abs(
        local_df["SHAP Contribution"]
    )

local_df = local_df.nlargest(
        10,
        "Absolute Value"
    ).sort_values("SHAP Contribution")

fig_local = px.bar(
        local_df,
        x="SHAP Contribution",
        y="Feature",
        color="Direction",
        orientation="h",
        title="Top 10 Influences for Selected Customer"
    )

st.plotly_chart(
        fig_local,
        use_container_width=True
    )

st.dataframe(
        local_df[
            ["Feature", "SHAP Contribution", "Direction"]
        ],
        use_container_width=True,
        hide_index=True
    )
st.divider()

st.subheader("4. Individual Customer Explanation — LIME")

st.write(
        "LIME explains why the model made a prediction "
        "for one selected customer session."
    )

    # Create LIME explainer using the processed sample
lime_explainer = LimeTabularExplainer(
        training_data=processed_data,
        feature_names=list(feature_names),
        class_names=["Non-Buyer", "Buyer"],
        mode="classification",
        discretize_continuous=True
    )

    # Explain the selected customer
lime_explanation = lime_explainer.explain_instance(
        processed_data[session_number],
        classifier.predict_proba,
        num_features=10
    )

    # Convert LIME explanation into a table
lime_results = lime_explanation.as_list()

lime_df = pd.DataFrame(
        lime_results,
        columns=["Feature Condition", "LIME Contribution"]
    )

st.dataframe(
        lime_df,
        use_container_width=True,
        hide_index=True
    )

    # Display LIME chart
lime_fig = px.bar(
        lime_df,
        x="LIME Contribution",
        y="Feature Condition",
        orientation="h",
        title="LIME — Individual Customer Explanation"
    )

st.plotly_chart(
        lime_fig,
        use_container_width=True
    )
    