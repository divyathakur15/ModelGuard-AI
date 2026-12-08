import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
    confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def make_sample_data(n=800, random_state=17):
    rng = np.random.default_rng(random_state)
    income = rng.normal(62000, 22000, n).clip(15000, 180000)
    debt = rng.beta(2.2, 5.0, n).clip(0, 1)
    age = rng.integers(21, 71, n)
    employment = np.minimum(rng.gamma(2.0, 3.0, n), 40)
    late = rng.poisson(0.65, n)
    loan = rng.normal(18000, 9000, n).clip(1000, 60000)
    logit = -2.2 + 3.2*debt + .42*late + .000012*loan - .000006*income - .018*employment
    prob = 1/(1+np.exp(-logit))
    df = pd.DataFrame({
        "annual_income": income.round(0), "debt_to_income_ratio": debt.round(3),
        "age": age, "employment_years": employment.round(1),
        "prior_late_payments": late, "loan_amount": loan.round(0),
        "default_flag": rng.binomial(1, prob)
    })
    for col in ["annual_income", "employment_years"]:
        idx = rng.choice(n, size=max(1, int(n*.025)), replace=False)
        df.loc[idx, col] = np.nan
    return df


def assess_data_quality(df):
    cells = max(1, df.shape[0] * df.shape[1])
    checks = []
    for col in df.columns:
        s = df[col]
        checks.append({
            "column": str(col), "dtype": str(s.dtype),
            "missing_values": int(s.isna().sum()),
            "missing_rate_pct": round(100*s.isna().mean(), 2),
            "unique_values": int(s.nunique(dropna=True)),
            "constant_column": bool(s.nunique(dropna=True) <= 1)
        })
    missing = int(df.isna().sum().sum())
    duplicates = int(df.duplicated().sum())
    return {
        "completeness": round(100*(1-missing/cells), 2),
        "duplicate_rows": duplicates,
        "duplicate_rate": round(100*duplicates/max(1,len(df)), 2),
        "columns_with_missing": sum(x["missing_values"] > 0 for x in checks),
        "missing_cells": missing, "column_checks": checks
    }


def evaluate_classifier(
    df, target, features, test_size=.25, random_state=42,
    return_artifacts=False
):
    work = df[features + [target]].dropna(subset=[target]).copy()
    y = work[target]
    if len(work) < 30 or y.nunique() < 2:
        raise ValueError("Use at least 30 rows and a target with at least two classes.")
    if y.value_counts().min() < 2:
        raise ValueError("Each target class needs at least two rows.")
    X = work[features]
    numeric = X.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical = [c for c in features if c not in numeric]
    transformers = []
    if numeric:
        transformers.append(("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]), numeric))
    if categorical:
        transformers.append(("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore"))
        ]), categorical))
    pipe = Pipeline([
        ("prep", ColumnTransformer(transformers=transformers)),
        ("model", RandomForestClassifier(n_estimators=180, class_weight="balanced",
                                         min_samples_leaf=2, random_state=random_state))
    ])
    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    pipe.fit(Xtr, ytr)
    pred = pipe.predict(Xte)
    labels = list(pipe.named_steps["model"].classes_)
    cm = confusion_matrix(yte, pred, labels=labels)
    avg = "binary" if len(labels) == 2 else "weighted"
    kwargs = {"average": avg, "zero_division": 0}
    if len(labels) == 2:
        kwargs["pos_label"] = labels[-1]
    baseline_class = ytr.value_counts().idxmax()
    baseline = float((yte == baseline_class).mean())
    roc, pr, fnr = None, None, None
    if len(labels) == 2:
        positive = labels[-1]
        ybin = (yte == positive).astype(int)
        probs = pipe.predict_proba(Xte)[:, labels.index(positive)]
        roc = float(roc_auc_score(ybin, probs))
        pr = float(average_precision_score(ybin, probs))
        tn, fp, fn, tp = cm.ravel()
        fnr = float(fn/(fn+tp)) if fn+tp else 0.0

    try:
        pi = permutation_importance(
            pipe, Xte, yte, n_repeats=5,
            random_state=random_state,
            scoring="f1_weighted"
        )
        importance = [
            {"feature": str(f), "importance": float(v)}
            for f, v in zip(features, pi.importances_mean)
        ]
    except Exception:
        importance = []

    metrics = {
        "model_name": "RandomForestClassifier",
        "rows_used": len(work),
        "train_rows": len(Xtr),
        "test_rows": len(Xte),
        "classes": [str(x) for x in labels],
        "accuracy": float(accuracy_score(yte, pred)),
        "baseline_accuracy": baseline,
        "balanced_accuracy": float(balanced_accuracy_score(yte, pred)),
        "precision": float(precision_score(yte, pred, **kwargs)),
        "recall": float(recall_score(yte, pred, **kwargs)),
        "f1": float(f1_score(yte, pred, **kwargs)),
        "roc_auc": roc,
        "pr_auc": pr,
        "false_negative_rate": fnr,
        "confusion_matrix": cm.tolist(),
        "confusion_matrix_labels": [str(x) for x in labels],
        "feature_importance": importance,
        "class_distribution_pct": {
            str(k): round(float(v / len(y) * 100), 2)
            for k, v in y.value_counts().items()
        }
    }

    if return_artifacts:
        artifacts = {
            "pipeline": pipe,
            "X_test": Xte.copy(),
            "y_test": yte.copy(),
            "feature_names": features.copy(),
            "class_labels": labels.copy()
        }
        return metrics, artifacts

    return metrics


def generate_findings(quality, model):
    findings = []
    if quality["completeness"] < 95:
        findings.append({"severity":"High" if quality["completeness"] < 85 else "Medium",
            "title":"Missing data detected",
            "detail":f"Completeness is {quality['completeness']}%. Review missingness and imputation."})
    if quality["duplicate_rate"] > 2:
        findings.append({"severity":"Medium","title":"Duplicate records detected",
            "detail":f"{quality['duplicate_rate']}% of rows are duplicates. Confirm whether repeats are valid."})
    constants = [x["column"] for x in quality["column_checks"] if x["constant_column"]]
    if constants:
        findings.append({"severity":"Medium","title":"Constant columns detected",
            "detail":"Review columns with no variation: "+", ".join(constants)})
    if model["f1"] < .60:
        findings.append({"severity":"High","title":"Low F1-score",
            "detail":f"F1-score is {model['f1']:.3f}. Investigate class-specific errors and model suitability."})
    elif model["f1"] < .75:
        findings.append({"severity":"Medium","title":"Moderate F1-score",
            "detail":f"F1-score is {model['f1']:.3f}. Review false-positive and false-negative costs."})
    if max(model["class_distribution_pct"].values()) > 90:
        findings.append({"severity":"High","title":"Potential class imbalance",
            "detail":"The largest target class exceeds 90%; accuracy may be misleading."})
    fnr = model["false_negative_rate"]
    if fnr is not None and fnr > .30:
        findings.append({"severity":"High","title":"Elevated false-negative rate",
            "detail":f"The model missed {fnr:.1%} of actual positive cases in the test set."})
    if model["accuracy"] <= model["baseline_accuracy"]:
        findings.append({"severity":"High","title":"No improvement over majority-class baseline",
            "detail":f"Model accuracy {model['accuracy']:.3f}; baseline {model['baseline_accuracy']:.3f}."})
    if not findings:
        findings.append({"severity":"Low","title":"No configured threshold triggered",
            "detail":"No current rule triggered. This does not prove the model is risk-free."})
    return findings


def build_model_assessment(quality, model, findings=None):
    findings = findings if findings is not None else generate_findings(quality, model)
    weights = {"High":25, "Medium":12, "Low":0}
    score = max(0, 100-sum(weights.get(x["severity"],0) for x in findings))
    if any(x["severity"] == "High" for x in findings):
        level = "High attention"
    elif any(x["severity"] == "Medium" for x in findings):
        level = "Moderate attention"
    else:
        level = "Lower attention"
    return {"score":score, "level":level,
            "method":"Illustrative severity aggregation (High=25, Medium=12, Low=0 deductions); not validated."}
