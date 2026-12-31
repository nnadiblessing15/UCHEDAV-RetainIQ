
import streamlit as st
import pandas as pd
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
    ConfusionMatrixDisplay
)

# PAGE CONFIGURATION
st.set_page_config(
    page_title="UCHEDAV RetainIQ",
    page_icon="📊",
    layout="wide"
)

# HEADER
st.title("UCHEDAV RetainIQ")
st.subheader("Customer Intelligence & Predictive Analytics Platform")

st.markdown(
    "Understand customer behaviour, monitor churn "
    "and evaluate predictive insights."
)

st.divider()

# SIDEBAR
st.sidebar.title("Navigation")
st.sidebar.info(
    "Upload the Telco Customer Churn CSV dataset "
    "to activate the analytics dashboard."
)

uploaded_file = st.sidebar.file_uploader(
    "Upload customer dataset",
    type=["csv"]
)

if uploaded_file is None:
    st.info("Please upload the Telco Customer Churn CSV file to begin.")
    st.markdown(
        "Dataset source: [Kaggle - Telco Customer Churn]"
        "(https://www.kaggle.com/datasets/blastchar/telco-customer-churn)"
    )
    st.stop()

# LOAD DATA
try:
    data = pd.read_csv(uploaded_file)
except Exception as error:
    st.error(f"Unable to read the CSV file: {error}")
    st.stop()

data.columns = data.columns.str.strip()

required_columns = [
    "Churn", "TotalCharges", "tenure",
    "MonthlyCharges", "Contract"
]

missing_columns = [
    column for column in required_columns
    if column not in data.columns
]

if missing_columns:
    st.error(f"Missing required columns: {missing_columns}")
    st.stop()

data["TotalCharges"] = pd.to_numeric(
    data["TotalCharges"], errors="coerce"
)

data = data.dropna(subset=["TotalCharges", "Churn"]).copy()

# CUSTOMER STATISTICS
total_customers = len(data)
churned = (data["Churn"] == "Yes").sum()
retained = (data["Churn"] == "No").sum()
churn_rate = churned / total_customers * 100

st.header("Customer Overview")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Customers", f"{total_customers:,}")
col2.metric("Churned Customers", f"{churned:,}")
col3.metric("Retained Customers", f"{retained:,}")
col4.metric("Churn Rate", f"{churn_rate:.2f}%")

st.divider()

# DATA VISUALISATIONS
st.header("Customer Analytics")

left, right = st.columns(2)

with left:
    st.subheader("Customer Churn Distribution")
    churn_chart = data["Churn"].value_counts()
    st.bar_chart(churn_chart)

with right:
    st.subheader("Churn by Contract Type")

    contract_chart = pd.crosstab(
        data["Contract"],
        data["Churn"],
        normalize="index"
    ) * 100

    st.bar_chart(contract_chart[["Yes"]])

left, right = st.columns(2)

with left:
    st.subheader("Customer Tenure")
    st.bar_chart(
        data.groupby("Churn")["tenure"].mean()
    )

with right:
    st.subheader("Average Monthly Charges")
    st.bar_chart(
        data.groupby("Churn")["MonthlyCharges"].mean()
    )

st.divider()

# CUSTOMER DATA
st.header("Customer Records")
st.dataframe(data.head(20), use_container_width=True)

# MACHINE LEARNING
st.divider()
st.header("Predictive Model Performance")

if st.button("Train Churn Prediction Model"):

    with st.spinner("Training prediction model..."):

        features = data.drop(
            columns=["Churn", "customerID"],
            errors="ignore"
        )

        target = data["Churn"].map({
            "No": 0,
            "Yes": 1
        })

        numeric_columns = features.select_dtypes(
            include=["number"]
        ).columns.tolist()

        categorical_columns = features.select_dtypes(
            include=["object", "category", "bool"]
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
            ("numeric", numeric_pipeline, numeric_columns),
            ("categorical", categorical_pipeline, categorical_columns)
        ])

        model = Pipeline([
            ("preprocessor", preprocessor),
            ("classifier", LogisticRegression(
                max_iter=2000,
                class_weight="balanced"
            ))
        ])

        X_train, X_test, y_train, y_test = train_test_split(
            features,
            target,
            test_size=0.2,
            random_state=42,
            stratify=target
        )

        model.fit(X_train, y_train)

        predictions = model.predict(X_test)
        probabilities = model.predict_proba(X_test)[:, 1]

        accuracy = accuracy_score(y_test, predictions)
        precision = precision_score(
            y_test, predictions, zero_division=0
        )
        recall = recall_score(
            y_test, predictions, zero_division=0
        )
        f1 = f1_score(
            y_test, predictions, zero_division=0
        )
        auc = roc_auc_score(y_test, probabilities)

    st.success("Model training completed!")

    a, b, c, d, e = st.columns(5)

    a.metric("Accuracy", f"{accuracy:.2%}")
    b.metric("Precision", f"{precision:.2%}")
    c.metric("Recall", f"{recall:.2%}")
    d.metric("F1 Score", f"{f1:.2%}")
    e.metric("ROC-AUC", f"{auc:.2%}")

    st.subheader("Confusion Matrix")

    fig, ax = plt.subplots(figsize=(6, 4))

    ConfusionMatrixDisplay.from_predictions(
        y_test,
        predictions,
        display_labels=["Retained", "Churned"],
        ax=ax
    )

    st.pyplot(fig)
    plt.close(fig)

    st.caption(
        "Performance is measured on a held-out test set. "
        "Results are not a guarantee of future customer behaviour."
    )

st.divider()

st.caption(
    "UCHEDAV RetainIQ | Customer Intelligence & Predictive Analytics"
)
