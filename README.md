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

### Final Checklist Before Moving to Your Next Internship Task
* Run `python credit_scoring.py` in VS Code to confirm the combined script runs end-to-end.
* Create the GitHub repository named `CodeAlpha_CreditWorth` and upload `credit_scoring.py`, `README.md`, and `CreditWorthiness.xlsx` (plus any helper files you want to keep).
* Remember your internship rule: complete **2 or 3 tasks** total from your list, post your project video/update on LinkedIn tagging `@CodeAlpha` with your GitHub repo link, and submit through the WhatsApp group submission form.

Test `credit_scoring.py` and let me know if everything runs smoothly—or if you want to tackle **Task 2**, **Task 3**, or **Task 4** next!
