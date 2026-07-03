# Preprocessing Pipeline Documentation

This document describes the design, implementation, and sequence of the data preprocessing pipeline implemented in [preprocess.py](file:///c:/projects/Depi_R4/final/churn-pred/churn-pred-server/ml/preprocess.py) and [train.py](file:///c:/projects/Depi_R4/final/churn-pred/churn-pred-server/ml/train.py).

---

## 1. Pipeline Overview

The pipeline prepares raw customer behavior data for predictive modeling. It handles data quality anomalies, resolves class imbalance, engineers behavioral trend features, and scales inputs for algorithms (XGBoost, Random Forest, ANN).

```mermaid
graph TD
    Raw["Raw Behaviour Logs (CSV/SQL)"] --> Label["1. Target Labeling (Train Only)"]
    Label --> Leak["2. Leakage Mitigation (Drop Month 9 & IDs)"]
    Leak --> Impute["3. Cleaning & Imputation (Zero-fill & Medians)"]
    Impute --> Date["4. Date Transformation (Days since recharge)"]
    Date --> Cap["5. Winsorization (Outlier Capping)"]
    Cap --> Encode["6. Categorical Encoding (Label Encoding)"]
    Encode --> FE["7. Feature Engineering (Drops, Ratios, Indicators)"]
    FE --> Scale["8. Normalization (StandardScaler)"]
    Scale --> Bal["9. Class Balancing (SMOTE - Train Only)"]
    Bal --> Final["Ready Training Dataset"]
```

---

## 2. Detailed Pipeline Steps

### 2.1. Target Labeling
* **Method**: Customer status is derived from month 9 usage logs.
* **Logic**: A customer is marked as **churned** (`1`) if they show zero voice calls (incoming/outgoing) and zero mobile data volume (2G/3G) in month 9:
  $$\text{total\_usage\_9} = \text{total\_ic\_mou\_9} + \text{total\_og\_mou\_9} + \text{vol\_2g\_mb\_9} + \text{vol\_3g\_mb\_9}$$
  $$\text{churn} = \begin{cases} 1 & \text{if } \text{total\_usage\_9} = 0 \\ 0 & \text{otherwise} \end{cases}$$

### 2.2. Leakage Mitigation
* **Action**: All columns ending with `_9` (month 9) are dropped immediately. 
* **Rationale**: Month 9 columns contain target-defining activities; leaving them in features would lead to artificial performance (data leakage) that would fail in live deployment.
* **Additional Drops**: Identifier and static circle columns (e.g., `circle_id`, `mobile_number`, `last_date_of_month_X`) are removed to avoid overfitting to specific IDs.

### 2.3. Missing Values & Imputation
* **Step A (Zero-imputation)**: Columns representing metrics where missing values logically imply no usage (e.g., Minutes of Use `_mou_`, data volume `vol_`, recharge amounts/counts `rech_data`) are filled with `0.0`.
* **Step B (Median-imputation)**: For all other general numeric variables, missing values are filled with the column's training median. Medians are saved to `medians.json` to ensure consistency during live inference.

### 2.4. Date Transformation
* **Action**: Raw date strings (e.g. `date_of_last_rech_6`) are converted into relative numeric columns: `days_since_last_rech_6`.
* **Calculation**: Measured as the difference between the end of the corresponding month (e.g., `2014-06-30` for month 6) and the recharge date.
* **Fallback**: Customers who did not recharge during the month are assigned a sentinel value of `999` (never recharged).

### 2.5. Outlier Winsorization
* **Method**: IQR (Interquartile Range) capping.
* **Bounds**: Columns are capped at lower and upper bounds calculated as:
  $$\text{IQR} = Q3 - Q1$$
  $$\text{Lower Bound} = Q1 - 1.5 \times \text{IQR}$$
  $$\text{Upper Bound} = Q3 + 1.5 \times \text{IQR}$$
* **Live Inference**: Bounds are stored in `outlier_bounds.json` and clipped during prediction to prevent extreme outlier values from distorting probabilities.

### 2.6. Categorical Encoding
* **Action**: Multi-class string features are label encoded.
* **Live Safety**: Encoders are stored in `encoders.joblib`. During live scoring, any unseen category is mapped to the default first class to prevent runtime exceptions.

### 2.7. Feature Engineering
Behavioral shifts between months 6 & 7 (stable baseline phase) and month 8 (churn indicator window) are captured:
* **Average Baseline**: $\text{avg\_arpu\_6\_7} = \frac{\text{arpu\_6} + \text{arpu\_7}}{2}$
* **Absolute drop**: $\text{arpu\_drop\_8} = \text{arpu\_8} - \text{avg\_arpu\_6\_7}$
* **Ratio change**: $\text{arpu\_ratio\_8} = \frac{\text{arpu\_8}}{\text{avg\_arpu\_6\_7} + 0.001}$
* **Activity Indicator**: `data_dropped_to_zero_8` flags users who had positive data volume in months 6 & 7 but zero in month 8.

### 2.8. Scaling
* **Action**: Numeric columns are normalized using `StandardScaler` to zero mean and unit variance.
* **Persistence**: Scaler is saved to `scaler.joblib` to normalise incoming HTTP request parameters.

### 2.9. SMOTE Class Imbalance Handling
* **Implementation**: Synthetic Minority Over-sampling Technique (SMOTE) is applied to the training set.
* **Action**: Synthesizes new positive (churn) records using $k$-nearest neighbors, matching the minority count to the majority count (50/50 balance).
* **Safe Application**: Applied *only* to `X_train` and `y_train` to prevent test-set leakage.
