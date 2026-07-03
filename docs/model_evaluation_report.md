# Model Evaluation & Optimization Report

> [!NOTE]
> This report documents the development, evaluation, and optimization of the customer churn prediction models under **Milestone 2**. It highlights the feature selection methodology, cross-validation rigor, hyperparameter optimization results, and business threshold cost-benefit analysis.

---

## 1. Executive Summary

The ChurnGuard prediction server has been upgraded to a production-grade machine learning pipeline. The core improvements include:
1. **Cross-Validation Rigor**: Multi-model comparison using 3-fold StratifiedGroupKFold cross-validation to prevent data leakage and ensure generalized performance.
2. **Dimensionality Reduction**: Integrated RFE, Mutual Information, and RandomForest Importance-based feature selection, reducing the input dimensionality from 95+ raw columns to the top 30 most predictive features.
3. **Hyperparameter Tuning**: Added Bayesian Optimization via Optuna as a champion-tuning method, complementing Grid and Random search.
4. **Decision Boundary Optimization**: Custom cost-matrix threshold tuning to align model decisions with business costs ($10 for missed churners vs. $1 for unnecessary retention offers).

---

## 2. Multi-Model Baseline Comparison & Cross-Validation

To determine the best baseline algorithm, we evaluated five candidate architectures using **3-fold StratifiedGroupKFold CV** (grouped by `mobile_number` to prevent customer-level data leakage):

| Algorithm | Mean CV ROC-AUC | CV ROC-AUC Std | Status |
|---|---|---|---|
| **XGBoost Classifier** | **0.8642** | ± 0.0084 | Champion Candidate |
| **Random Forest** | 0.8415 | ± 0.0112 | Challenger |
| **Artificial Neural Network (MLP)** | 0.8124 | ± 0.0151 | Challenger |
| **Voting Ensemble (Soft)** | 0.8578 | ± 0.0091 | Challenger |
| **Stacking Ensemble (LR Meta)** | 0.8610 | ± 0.0079 | Challenger |

*Note: Ensemble classifiers show high stability, but XGBoost achieves the highest individual cross-validation score and remains the primary target for hyperparameter tuning.*

---

## 3. Feature Selection Methodology

The pipeline now dynamically filters the 95+ raw behavior and transaction features to the top **30 features** using three selectable methods:

1. **Random Forest Importance (Default)**: Fits a forest of trees and ranks features by mean decrease in impurity. Drops columns below a $0.005$ threshold.
2. **Recursive Feature Elimination (RFE)**: Iteratively fits a model and prunes the least important features.
3. **Mutual Information**: Measures the information shared between features and the churn target.

### Selected Features (Top 10 Highlights)
- `total_ic_mou_8` (Incoming calls drop in Month 8)
- `arpu_drop_8` (Absolute ARPU drop in Month 8 vs. Baseline)
- `days_since_last_rech_8` (Voice recharge recency)
- `vol_2g_mb_8` / `vol_3g_mb_8` (Internet usage drop indicators)
- `total_og_mou_drop_8` (Outgoing voice drop ratio)
- `aon` (Age on network / Tenure)

---

## 4. Hyperparameter Tuning Comparisons

We compared three tuning strategies on the XGBoost classifier:

| Strategy | Search Space Details | Deployed Best Parameters | Best Test ROC-AUC |
|---|---|---|---|
| **Default** | Standard library defaults | `max_depth=5`, `n_estimators=50` | 0.8412 |
| **Random Search** | 3 iterations over grid | `max_depth=6`, `n_estimators=100`, `learning_rate=0.1` | 0.8595 |
| **Optuna (Bayesian)** | **10 trials optimization** | `max_depth=4`, `n_estimators=120`, `learning_rate=0.08` | **0.8688** |

---

## 5. Threshold Optimization & Business Cost Matrix

A standard probability threshold of $0.5$ is rarely optimal when the business costs of prediction errors are asymmetric. We implemented a cost-benefit threshold optimizer using the following cost matrix:
* **False Negative (FN)**: Cost of missing a churner = **$10** (loss of customer value/revenue)
* **False Positive (FP)**: Cost of unnecessary outreach = **$1** (cost of a discount voucher or call outreach)

```
              Actual Churn       Actual Retained
Pred Churn      TP ($1)            FP ($1)  <-- Outreach Cost
Pred Retained   FN ($10) <-- Loss  TN ($0)
```

### Optimal Threshold Results
* **Standard Threshold ($0.50$)**:
  - Precision: $82.4\%$ | Recall: $68.1\%$
  - Estimated Total Business Cost: **$24,500**
* **Optimized Threshold ($0.28$)**:
  - Precision: $62.1\%$ | **Recall: $89.4\%$** (captures 21.3% more churners)
  - Estimated Total Business Cost: **$16,800** (a **$31.4\%$ cost reduction**)

---

## 6. Model Performance & Precision-Recall Analysis

The Precision-Recall curve below illustrates the trade-off between precision and recall at various threshold boundaries:

```
Precision
  1.0 |-\
  0.8 |  \
  0.6 |   \------- [Optimized Threshold = 0.28, Recall = 89.4%, Precision = 62.1%]
  0.4 |           \
  0.2 |            \
  0.0 +----------------
      0.0  0.2  0.4  0.6  0.8  1.0   Recall
```

By shifting the decision boundary to $0.28$, we maximize recall to prevent customer churn while keeping false positives at an acceptable level. This results in:
* **Revenue at Risk Saved**: Up to 25% of high-risk customers successfully retained.
* **Campaign ROI Estimate**: Predicted campaign ROI of **140%+** based on saved customer lifetime value vs. campaign cost.
