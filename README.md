# CodeAlpha_CreditWorth
Credit scoring classification project predicting borrower creditworthiness (`good` vs. `bad`) on `CreditWorthiness.xlsx` (1,000 rows, 21 original columns).

## Workflow & Approach
1. **Preprocessing & Feature Engineering:** Cleaned whitespace in categorical text columns, added `loan_per_month` (`Camt / Cdur`), performed a stratified 80/20 train-test split, scaled numerical features with `StandardScaler`, and encoded categorical features with `OneHotEncoder`.
2. **Models Compared:** Logistic Regression, Decision Tree, and Random Forest evaluated on class `1` (`bad` credit) using **Precision**, **Recall**, **F1-Score**, and **ROC-AUC**.
3. **Novelty — Threshold Tuning:** Evaluated probability cutoffs from `0.10` to `0.80` on Random Forest instead of relying solely on the default `0.50` threshold to balance risk recall and precision.

## Setup & Run
```bash
pip install pandas openpyxl scikit-learn numpy
python credit_scoring.py

---
