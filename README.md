
# UCHEDAV RetainIQ

### Customer Intelligence & Predictive Analytics Platform

UCHEDAV RetainIQ is a machine learning project designed to analyse customer behaviour, predict customer churn, and provide useful insights that can support customer retention decisions.

## Business Problem

Customer churn is a major challenge for subscription-based businesses. When customers discontinue their services, businesses lose recurring revenue and may struggle to identify the reasons behind customer departures.

Without proper data analysis, it can be difficult to recognise customers who are likely to leave before they do so.

## Our Solution

UCHEDAV RetainIQ uses data analytics and machine learning to analyse customer behaviour and estimate the likelihood of customer churn.

The platform helps users:
- Identify patterns associated with customer churn.
- Understand customer behaviour through interactive visualisations.
- Estimate individual customer churn probabilities.
- Interpret model performance using evaluation metrics.
- Support informed, data-driven customer retention decisions.

## Business Value

By turning customer data into predictive insights, UCHEDAV RetainIQ demonstrates how machine learning can help businesses understand customer behaviour and make better-informed decisions.

## Project Overview

Customer churn occurs when customers stop using a company's products or services.

UCHEDAV RetainIQ aims to help businesses understand customer behaviour and identify customers who may be at risk of leaving.

The project will use historical customer data and machine learning techniques to estimate churn probability and present the findings through an interactive dashboard.

## Project Objectives

- Analyse customer behaviour and historical data.
- Identify patterns associated with customer churn.
- Build a machine learning model to predict churn.
- Estimate individual customer churn probabilities.
- Visualise customer insights through an interactive dashboard.
- Explore data-driven customer retention strategies.

## Technologies

The planned technologies include:

- Python
- Pandas
- NumPy
- Scikit-learn
- Google Colab
- Streamlit
- GitHub

## Project Dataset

The project will initially use the Telco Customer Churn dataset.

Dataset source:
https://www.kaggle.com/datasets/blastchar/telco-customer-churn

## Project Development Status

**Status:** In Development

Planned development stages:

1. Dataset acquisition and inspection.
2. Data cleaning and preparation.
3. Exploratory data analysis.
4. Machine learning model development.
5. Model evaluation.
6. Interactive dashboard development.
7. Deployment and documentation.

## Project Author

**UCHEDAV**

GitHub: https://github.com/nnadiblessing15

---

*UCHEDAV RetainIQ — Turning Customer Data into Predictive Insights.*

## Live Demo

Explore UCHEDAV RetainIQ:

https://uchedav-retainiq.streamlit.app/
### Dashboard Preview

![UCHEDAV RetainIQ Dashboard](dashboard-preview.png)
## Project Status

The application is deployed using Streamlit Community Cloud.

Current features:
- Customer churn analytics
- Customer retention statistics
- Interactive data visualisations
- Logistic Regression prediction model
- Model performance evaluation
- 

## Model Performance

UCHEDAV RetainIQ uses Logistic Regression
to predict customer churn.

The initial model was evaluated using a
held-out test dataset.

| Evaluation Metric | Result |
|---|---:|
| Accuracy | 72.57% |
| Precision | 49.01% |
| Recall | 79.68% |
| F1 Score | 60.69% |
| ROC-AUC | 83.51% |

### Confusion Matrix Results

| Actual Outcome | Predicted Retained | Predicted Churned |
|---|---:|---:|
| Retained | 723 | 310 |
| Churned | 76 | 298 |

The model identifies a substantial proportion
of customers who actually churn, although
there is room to improve prediction precision.

These results represent an initial baseline
and are not a guarantee of future performance.
## Screenshots & Features

### 1. Customer Overview
Provides a summary of customer data, including key customer metrics and churn distribution.

### 2. Customer Analytics
Visualises customer behaviour and highlights patterns associated with customer churn.

### 3. Churn Prediction
Allows users to enter individual customer details and estimate their likelihood of churning.

### 4. Model Performance
Displays model evaluation metrics, a confusion matrix, and a visual performance summary.

### 5. Interactive Dashboard
Combines customer insights, analytics, and machine learning predictions in one interface.
