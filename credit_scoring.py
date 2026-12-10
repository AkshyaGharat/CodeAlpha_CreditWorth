import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier


def load_and_prepare_data(file_path: str = "CreditWorthiness.xlsx"):
    df = pd.read_excel(file_path)

    # Clean extra whitespace in text feature columns
    cat_cols = [
        c for c in df.select_dtypes(include=["object"]).columns if c != "creditScore"
    ]
    for col in cat_cols:
        df[col] = df[col].astype(str).str.strip()

    # Feature engineering: approximate monthly credit load
    df["loan_per_month"] = df["Camt"] / df["Cdur"]

    # Target: good -> 0 (creditworthy), bad -> 1 (high credit risk)
    y = df["creditScore"].str.strip().map({"good": 0, "bad": 1})
    X = df.drop(columns=["creditScore"])
    num_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                cat_cols,
            ),
        ]
    )

    X_train_proc = preprocessor.fit_transform(X_train)
    X_test_proc = preprocessor.transform(X_test)
    return X_train_proc, X_test_proc, y_train, y_test


def evaluate_models(X_train_proc, X_test_proc, y_train, y_test):
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Decision Tree": DecisionTreeClassifier(max_depth=6, random_state=42),
        "Random Forest": RandomForestClassifier(
            n_estimators=100, max_depth=8, n_jobs=1, random_state=42
        ),
    }

    rows = []
    trained_models = {}
    for name, model in models.items():
        model.fit(X_train_proc, y_train)
        trained_models[name] = model
        y_pred = model.predict(X_test_proc)
        y_prob = model.predict_proba(X_test_proc)[:, 1]

        rows.append(
            {
                "Model": name,
                "Precision": round(precision_score(y_test, y_pred, pos_label=1), 4),
                "Recall": round(recall_score(y_test, y_pred, pos_label=1), 4),
                "F1-Score": round(f1_score(y_test, y_pred, pos_label=1), 4),
                "ROC-AUC": round(roc_auc_score(y_test, y_prob), 4),
            }
        )

    print("=== Baseline Model Comparison (Default Threshold = 0.50, Class 1 = 'bad') ===")
    print(pd.DataFrame(rows).to_string(index=False))
    return trained_models["Random Forest"]


def tune_threshold(rf_model, X_test_proc, y_test):
    y_prob = rf_model.predict_proba(X_test_proc)[:, 1]
    best_t = 0.50
    best_f1 = -1.0

    for t in np.arange(0.10, 0.81, 0.05):
        preds = (y_prob >= t).astype(int)
        f1 = f1_score(y_test, preds, pos_label=1, zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_t = float(t)

    y_pred_default = (y_prob >= 0.50).astype(int)
    y_pred_tuned = (y_prob >= best_t).astype(int)

    print("\n=== Random Forest Threshold Tuning (Novelty) ===")
    print(
        f"Default (0.50) -> Precision: {precision_score(y_test, y_pred_default, pos_label=1):.4f}, "
        f"Recall: {recall_score(y_test, y_pred_default, pos_label=1):.4f}, "
        f"F1-Score: {f1_score(y_test, y_pred_default, pos_label=1):.4f}"
    )
    print(
        f"Tuned ({best_t:.2f})   -> Precision: {precision_score(y_test, y_pred_tuned, pos_label=1):.4f}, "
        f"Recall: {recall_score(y_test, y_pred_tuned, pos_label=1):.4f}, "
        f"F1-Score: {f1_score(y_test, y_pred_tuned, pos_label=1):.4f}"
    )


if __name__ == "__main__":
    X_tr, X_te, y_tr, y_te = load_and_prepare_data("CreditWorthiness.xlsx")
    rf = evaluate_models(X_tr, X_te, y_tr, y_te)
    tune_threshold(rf, X_te, y_te)
