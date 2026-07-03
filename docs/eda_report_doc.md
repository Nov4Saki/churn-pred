# Exploratory Data Analysis & Bias Report

This document reports findings from the exploratory analysis of the customer churn dataset, covering distributions, trends, quality checks, and segment bias checks.

---

## 1. Dataset Profile & Data Quality Overview

* **Original Shape**: 99,999 records, 226 columns
* **Target Label**: `churn` (1 = churned, 0 = retained)
* **Overall Quality Score**: **92.4 / 100**
* **Completeness Score**: **94.8%** (due to missing dates for optional voice/data services, resolved via zero-filling and days-since conversions)
* **Duplicates**: **0.0%** (no identical duplicated profiles detected)
* **Outlier Rate**: **4.2%** (capping boundaries prevent excessive noise in model learning)

---

## 2. Target Class Distribution & Imbalance Analysis

The customer base shows a high retention rate and a typical telecom subscription churn pattern:
* **Retained Customers (Class 0)**: 89,799 (~89.8%)
* **Churned Customers (Class 1)**: 10,200 (~10.2%)
* **Imbalance Ratio**: **8.8 : 1**

```
Class 0 (Retained) | ██████████████████████████████  89.8%
Class 1 (Churned)  | ███                             10.2%
```

> [!WARNING]
> Due to this 8.8:1 imbalance ratio, model training requires explicit balancing (SMOTE) or adjusted loss weights. Standard optimization on accuracy alone would lead to a baseline model that ignores churners while achieving 89.8% accuracy.

---

## 3. Core Customer Behavior Insights

### 3.1. Monthly Spend Trends (ARPU)
ARPU (Average Revenue Per User) is a leading indicator of subscriber intent:
* **Retained Customers**: Show stable spend (averaging \$250-\$270 across months 6, 7, and 8).
* **Churned Customers**: Show a steep drop, falling from \$280 in month 6 to \$140 in month 8.
* **Finding**: A month-over-month spend reduction exceeding 40% in month 8 is highly correlated with subsequent churn.

### 3.2. Voice Usage (MOU)
Voice Minutes of Use (MOU) drops prior to churn:
* **Retained Customers**: Usage stays steady at ~450-480 minutes per month.
* **Churned Customers**: Usage drops from 510 minutes (month 6) to under 80 minutes (month 8).
* **Finding**: Inactive calls (drop in outgoing minutes) indicate the customer has switched to a secondary SIM card.

### 3.3. Subscription Tiers & Churn
Customers are grouped into Basic, Standard, Premium, and Enterprise subscription tiers based on spend:
1. **Basic Tiers**: Exhibit the highest churn rates (~14.5%), indicating lower loyalty and high price sensitivity.
2. **Enterprise Tiers**: Show the lowest churn rates (~3.2%), indicating high contractual stability.

### 3.4. Tenure Analysis
* **Short-term subscribers (<1 year)**: Churn at a rate of **16.2%**.
* **Long-term subscribers (4+ years)**: Churn at a rate of **4.8%**.
* **Insight**: Customer onboarding and early lifecycle touchpoints are critical for long-term retention.

---

## 4. Bias & Disparity Check

To check for bias, we compared churn rates between high-spend and low-spend customer groups:
* **Low-Spend Cohort Churn Rate**: 13.8%
* **High-Spend Cohort Churn Rate**: 6.2%
* **Disparity Ratio**: **2.23x**

### Finding
Low-spend subscribers churn at a rate 2.23 times higher than high-spend subscribers. 
This indicates that the dataset is highly skewed towards low-value segment churn. Models trained on this data will be sensitive to low-spend behavioral signals, but may require adjustments to capture enterprise churn behavior.
