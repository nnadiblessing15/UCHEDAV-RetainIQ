
# UCHEDAV RetainIQ
## Model Evaluation Report

### 1. Model Overview

UCHEDAV RetainIQ uses Logistic Regression
to predict customer churn using customer
account and service information.

### 2. Evaluation Metrics

The initial model was evaluated using a
held-out test dataset.

| Metric | Result |
|---|---:|
| Accuracy | 72.57% |
| Precision | 49.01% |
| Recall | 79.68% |
| F1 Score | 60.69% |
| ROC-AUC | 83.51% |

### 3. Confusion Matrix

| Actual Class | Predicted Retained | Predicted Churned |
|---|---:|---:|
| Retained | 723 | 310 |
| Churned | 76 | 298 |

### 4. Interpretation

The model identifies approximately 79.68%
of customers who actually churn.

Its precision of 49.01% indicates that
some customers predicted to churn actually
remain customers.

The ROC-AUC score of 83.51% indicates
useful discriminatory ability.

### 5. Limitations

- The model is an initial baseline.
- Prediction errors remain.
- Results are based on a sample dataset.
- Performance on real-world customer data
  may differ.

### 6. Future Improvements

- Compare additional machine-learning models.
- Improve prediction precision.
- Add individual customer predictions.
- Improve the dashboard's analytical features.

### 7. Conclusion

UCHEDAV RetainIQ demonstrates how machine
learning can support customer churn analysis
and help businesses investigate customer
retention opportunities.
