
import streamlit as st
import pandas as pd
import numpy as np
import hashlib
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="UCHEDAV RetainIQ",
    page_icon="📊",
    layout="wide"
)

# --------------------------------------------------
# UCHEDAV RETAINIQ - PROFESSIONAL DESIGN
# --------------------------------------------------


# --------------------------------------------------
# PROFESSIONAL DASHBOARD HEADER
# --------------------------------------------------

with st.container(border=True):

    st.caption("CUSTOMER INTELLIGENCE PLATFORM")

    st.title("UCHEDAV RetainIQ")

    st.subheader(
        "Customer Intelligence & Predictive Analytics"
    )

    st.write(
        "Understand customer behaviour, identify churn patterns "
        "and generate predictive insights to support better "
        "customer retention decisions."
    )

    st.divider()

    col1, col2 = st.columns([3, 1])

    with col1:
        st.caption("ANALYTICS • MACHINE LEARNING • CUSTOMER RETENTION")

    with col2:
        st.caption("PLATFORM VERSION 1.0")

# --------------------------------------------------
# PROFESSIONAL SIDEBAR NAVIGATION
# --------------------------------------------------

with st.sidebar:

    st.title("UCHEDAV")
    st.caption("RETAINIQ ANALYTICS")

    st.divider()

    st.markdown("### Navigation")

    st.markdown(
        "[Dashboard Overview](#2-customer-overview)"
    )

    st.markdown(
        "[Customer Analytics](#3-customer-analytics)"
    )

    st.markdown(
        "[Churn Prediction](#5-individual-customer-churn-prediction)"
    )

    st.markdown(
        "[Model Performance](#4-churn-prediction-model)"
    )

    st.divider()

    st.markdown("### About")

    st.caption(
        "UCHEDAV RetainIQ is a customer intelligence "
        "and predictive analytics platform designed "
        "to explore customer behaviour and predict churn."
    )

    st.divider()

    st.caption("Customer Intelligence • Machine Learning")
    st.caption("Version 1.0")

# --------------------------------------------------
# DATA UPLOAD
# --------------------------------------------------

st.header("1. Upload Customer Dataset")

uploaded_file = st.file_uploader(
    "Upload your Telco Customer Churn CSV file",
    type=["csv"]
)

if uploaded_file is None:
    st.info("Upload your customer CSV file to open the dashboard.")
    st.stop()

try:
    raw_df = pd.read_csv(uploaded_file)
except Exception as error:
    st.error(f"Unable to read the CSV file: {error}")
    st.stop()

df = raw_df.copy()
df.columns = df.columns.str.strip()

required_columns = [
    "customerID", "gender", "SeniorCitizen", "Partner",
    "Dependents", "tenure", "PhoneService", "MultipleLines",
    "InternetService", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV",
    "StreamingMovies", "Contract", "PaperlessBilling",
    "PaymentMethod", "MonthlyCharges", "TotalCharges", "Churn"
]

missing_columns = [
    column for column in required_columns
    if column not in df.columns
]

if missing_columns:
    st.error(f"Missing required columns: {missing_columns}")
    st.stop()

# --------------------------------------------------
# DATA CLEANING
# --------------------------------------------------

df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"],
    errors="coerce"
)

df["tenure"] = pd.to_numeric(df["tenure"], errors="coerce")
df["MonthlyCharges"] = pd.to_numeric(
    df["MonthlyCharges"],
    errors="coerce"
)

df["SeniorCitizen"] = pd.to_numeric(
    df["SeniorCitizen"],
    errors="coerce"
)

df = df.drop_duplicates()
df = df.dropna(subset=["TotalCharges", "Churn"])
df["Churn"] = df["Churn"].astype(str).str.strip()

df = df[df["Churn"].isin(["Yes", "No"])]

if len(df) < 10 or df["Churn"].nunique() < 2:
    st.error("The dataset needs at least 10 valid records and both churn classes.")
    st.stop()

st.success("Customer dataset uploaded and cleaned successfully.")

# --------------------------------------------------
# CUSTOMER OVERVIEW
# --------------------------------------------------

st.header("2. Customer Overview")

total_customers = len(df)
churned = int((df["Churn"] == "Yes").sum())
retained = int((df["Churn"] == "No").sum())
churn_rate = (churned / total_customers) * 100


col1, col2, col3, col4 = st.columns(4)

with col1:
    with st.container(border=True):
        st.metric("Total Customers", f"{total_customers:,}")

with col2:
    with st.container(border=True):
        st.metric("Churned Customers", f"{churned:,}")

with col3:
    with st.container(border=True):
        st.metric("Retained Customers", f"{retained:,}")

with col4:
    with st.container(border=True):
        st.metric("Churn Rate", f"{churn_rate:.2f}%")


# --------------------------------------------------
# CUSTOMER ANALYTICS
# --------------------------------------------------

st.header("3. Customer Analytics")


chart1, chart2 = st.columns(2)

with chart1:
    with st.container(border=True):
        st.subheader("Customer Churn Distribution")
        st.caption("Comparison of customers who stayed and left.")

        churn_counts = df["Churn"].value_counts()
        st.bar_chart(churn_counts)

with chart2:
    with st.container(border=True):
        st.subheader("Churn Rate by Contract")
        st.caption("Percentage of customers leaving by contract type.")

        contract_churn = (
            df.groupby("Contract")["Churn"]
            .apply(lambda x: (x == "Yes").mean() * 100)
            .sort_values(ascending=False)
        )

        st.bar_chart(contract_churn)

chart3, chart4 = st.columns(2)

with chart3:
    with st.container(border=True):
        st.subheader("Average Customer Tenure")
        st.caption("Average length of customer relationships.")

        st.metric(
            "Average Tenure",
            f"{df['tenure'].mean():.1f} months"
        )

with chart4:
    with st.container(border=True):
        st.subheader("Average Monthly Charges")
        st.caption("Average monthly customer billing.")

        st.metric(
            "Average Monthly Charges",
            f"${df['MonthlyCharges'].mean():.2f}"
        )


st.subheader("Customer Records")
st.dataframe(df.head(20), use_container_width=True)

# --------------------------------------------------
# MODEL TRAINING
# --------------------------------------------------

st.header("4. Churn Prediction Model")

X = df.drop(columns=["Churn", "customerID"])
y = df["Churn"].map({"No": 0, "Yes": 1})

categorical_columns = X.select_dtypes(
    include=["object"]
).columns.tolist()

numerical_columns = X.select_dtypes(
    include=["number"]
).columns.tolist()

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numerical_columns),
    ("categorical", categorical_pipeline, categorical_columns)
])

model_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(
        max_iter=1000,
        class_weight="balanced"
    ))
])

dataset_key = hashlib.md5(
    uploaded_file.getvalue()
).hexdigest()

retrain = st.button("Retrain Churn Prediction Model")

if (
    "retainiq_model" not in st.session_state
    or st.session_state.get("retainiq_dataset") != dataset_key
    or retrain
):
    with st.spinner("Training the churn prediction model..."):

        try:
            X_train, X_test, y_train, y_test = train_test_split(
                X,
                y,
                test_size=0.20,
                random_state=42,
                stratify=y
            )

            model_pipeline.fit(X_train, y_train)

            predictions = model_pipeline.predict(X_test)
            probabilities = model_pipeline.predict_proba(X_test)[:, 1]

            metrics = {
                "Accuracy": accuracy_score(y_test, predictions),
                "Precision": precision_score(
                    y_test, predictions, zero_division=0
                ),
                "Recall": recall_score(
                    y_test, predictions, zero_division=0
                ),
                "F1 Score": f1_score(
                    y_test, predictions, zero_division=0
                ),
                "ROC-AUC": roc_auc_score(y_test, probabilities)
            }

            matrix = confusion_matrix(
                y_test,
                predictions,
                labels=[0, 1]
            )

            st.session_state["retainiq_model"] = model_pipeline
            st.session_state["retainiq_metrics"] = metrics
            st.session_state["retainiq_matrix"] = matrix
            st.session_state["retainiq_dataset"] = dataset_key

            st.success("Churn prediction model trained successfully!")

        except Exception as error:
            st.error(f"Model training failed: {error}")
            st.stop()

model = st.session_state["retainiq_model"]
metrics = st.session_state["retainiq_metrics"]
matrix = st.session_state["retainiq_matrix"]


# --------------------------------------------------
# PROFESSIONAL MODEL PERFORMANCE REPORT
# --------------------------------------------------

st.divider()

st.header("Model Performance Report")

st.write(
    "Evaluation of the machine-learning model "
    "using an independent test dataset."
)

with st.container(border=True):

    st.subheader("Evaluation Metrics")

    metric_columns = st.columns(5)

    for column, (name, value) in zip(
        metric_columns,
        metrics.items()
    ):
        column.metric(
            name,
            f"{value * 100:.2f}%"
        )

with st.container(border=True):

    st.subheader("Confusion Matrix")

    matrix_df = pd.DataFrame(
        matrix,
        index=["Actual Retained", "Actual Churned"],
        columns=["Predicted Retained", "Predicted Churned"]
    )

    st.dataframe(
        matrix_df,
        use_container_width=True
    )

    fig, ax = plt.subplots(figsize=(7, 5))

    image = ax.imshow(matrix, cmap="Blues")

    ax.set_title("Customer Churn Confusion Matrix")
    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("Actual Class")

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])

    ax.set_xticklabels(["Retained", "Churned"])
    ax.set_yticklabels(["Retained", "Churned"])

    for i in range(2):
        for j in range(2):
            ax.text(
                j, i, str(matrix[i, j]),
                ha="center",
                va="center",
                color="black",
                fontsize=14,
                fontweight="bold"
            )

    fig.colorbar(image, ax=ax)
    st.pyplot(fig)
    plt.close(fig)

with st.container(border=True):

    st.subheader("Performance Interpretation")

    st.write(
        f"**Accuracy:** The model correctly classified "
        f"{metrics['Accuracy'] * 100:.2f}% of test customers."
    )

    st.write(
        f"**Precision:** {metrics['Precision'] * 100:.2f}% "
        "of customers predicted to churn actually churned."
    )

    st.write(
        f"**Recall:** The model identified "
        f"{metrics['Recall'] * 100:.2f}% of customers "
        "who actually churned."
    )

    st.write(
        f"**F1 Score:** The model achieved an F1 score of "
        f"{metrics['F1 Score'] * 100:.2f}%."
    )

    st.write(
        f"**ROC-AUC:** The model achieved "
        f"{metrics['ROC-AUC'] * 100:.2f}%, indicating "
        "its ability to distinguish between churn classes."
    )

    st.caption(
        "These results describe performance on the test dataset "
        "and do not guarantee performance on future customers."
    )


# --------------------------------------------------
# INDIVIDUAL CUSTOMER PREDICTION
# --------------------------------------------------

st.divider()
st.header("5. Individual Customer Churn Prediction")

st.write(
    "Enter a customer's account and service information "
    "to estimate their likelihood of leaving."
)

with st.form("customer_prediction_form"):

    left, right = st.columns(2)

    with left:
        gender = st.selectbox("Gender", ["Male", "Female"])
        senior = st.selectbox("Senior Citizen", ["No", "Yes"])
        partner = st.selectbox("Partner", ["Yes", "No"])
        dependents = st.selectbox("Dependents", ["Yes", "No"])
        tenure = st.number_input(
            "Tenure (months)", min_value=0, max_value=100, value=12
        )
        phone = st.selectbox("Phone Service", ["Yes", "No"])
        multiple_lines = st.selectbox(
            "Multiple Lines",
            ["No", "Yes", "No phone service"]
        )
        internet = st.selectbox(
            "Internet Service",
            ["DSL", "Fiber optic", "No"]
        )
        online_security = st.selectbox(
            "Online Security",
            ["No", "Yes", "No internet service"]
        )
        online_backup = st.selectbox(
            "Online Backup",
            ["No", "Yes", "No internet service"]
        )

    with right:
        device_protection = st.selectbox(
            "Device Protection",
            ["No", "Yes", "No internet service"]
        )
        tech_support = st.selectbox(
            "Tech Support",
            ["No", "Yes", "No internet service"]
        )
        streaming_tv = st.selectbox(
            "Streaming TV",
            ["No", "Yes", "No internet service"]
        )
        streaming_movies = st.selectbox(
            "Streaming Movies",
            ["No", "Yes", "No internet service"]
        )
        contract = st.selectbox(
            "Contract",
            ["Month-to-month", "One year", "Two year"]
        )
        paperless = st.selectbox(
            "Paperless Billing",
            ["Yes", "No"]
        )
        payment = st.selectbox(
            "Payment Method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)"
            ]
        )
        monthly_charges = st.number_input(
            "Monthly Charges ($)",
            min_value=0.0,
            max_value=1000.0,
            value=70.0
        )
        total_charges = st.number_input(
            "Total Charges ($)",
            min_value=0.0,
            max_value=100000.0,
            value=840.0
        )

    submitted = st.form_submit_button(
        "Predict Customer Churn"
    )


if submitted:

    customer = pd.DataFrame([{
        "gender": gender,
        "SeniorCitizen": 1 if senior == "Yes" else 0,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone,
        "MultipleLines": multiple_lines,
        "InternetService": internet,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "Contract": contract,
        "PaperlessBilling": paperless,
        "PaymentMethod": payment,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges
    }])

    try:
        customer = customer[X.columns]

        prediction = model.predict(customer)[0]
        probability = model.predict_proba(customer)[0][1]

        with st.container(border=True):

            st.subheader("Customer Prediction Report")
            st.caption("INDIVIDUAL CUSTOMER RISK ASSESSMENT")

            result_col, probability_col = st.columns(2)

            with result_col:
                if prediction == 1:
                    st.error("HIGHER CHURN RISK")
                    st.write(
                        "The model predicts that this customer "
                        "is likely to churn."
                    )
                else:
                    st.success("LOWER CHURN RISK")
                    st.write(
                        "The model predicts that this customer "
                        "is likely to stay."
                    )

            with probability_col:
                st.metric(
                    "Estimated Churn Probability",
                    f"{probability * 100:.2f}%"
                )

            st.write("**Churn Probability Indicator**")
            st.progress(float(probability))

            if probability >= 0.5:
                st.warning(
                    "The estimated churn probability is at or above "
                    "the model's 50% classification threshold."
                )
            else:
                st.info(
                    "The estimated churn probability is below "
                    "the model's 50% classification threshold."
                )

            st.caption(
                "This is a statistical estimate, not a guarantee "
                "of future customer behaviour."
            )

    except Exception as error:
        st.error(f"Unable to generate prediction: {error}")

# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "UCHEDAV RetainIQ | Customer Intelligence & Predictive Analytics Platform"
)
