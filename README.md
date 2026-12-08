# ModelGuard AI - Model Risk & Governance Assessment Platform

An independent educational prototype for assessing dataset quality, evaluating classification models, detecting feature-level data drift, generating SHAP-based explanations, and documenting model information through model cards.

## Project Overview

ModelGuard AI demonstrates how technical model assessment can support model-risk governance through measurable data-quality checks, model-performance metrics, statistical drift analysis, explainability, and documented governance findings.

## Features

### Version 2 - Model Assessment

- Dataset quality assessment and missing-value analysis
- Classification model evaluation
- Accuracy, precision, recall, and F1-score
- Balanced accuracy and majority-class baseline comparison
- ROC-AUC and PR-AUC
- False-negative rate and confusion matrix
- Target-class distribution visualization
- Feature importance analysis
- Severity-based governance findings
- JSON and CSV assessment exports

### Version 3 - Data Drift Detection

- Reference and current dataset comparison
- Feature-level Population Stability Index (PSI)
- Kolmogorov-Smirnov (KS) statistical test
- KS p-value and statistical significance assessment
- Missing-value percentage comparison
- Missingness change detection
- Feature-level drift severity classification
- Combined governance findings
- Interactive drift visualization
- JSON and CSV drift assessment exports

### Version 4 - Model Governance and Explainability

**Model Cards**
- Structured model documentation
- Model information and intended-use description
- Prohibited-use documentation
- Dataset information and performance metrics
- Data-quality metrics and governance findings
- Feature-importance documentation
- Model limitations and review status
- Model Card preview and JSON/Markdown exports
- Human review status indicated as pending

**SHAP Explainability**
- Global feature importance using SHAP values
- Local explanations for individual test records
- Feature contribution analysis
- Aggregation of transformed features into original feature names
- Predicted probability and base-value comparison
- Additivity verification against model output
- Interactive test-record selection

## Technology Stack

- **Language:** Python
- **Data processing:** Pandas, NumPy
- **Machine learning:** Scikit-learn
- **Statistical analysis:** SciPy
- **Explainability:** SHAP
- **Dashboard:** Streamlit
- **Visualization:** Plotly
- **Testing:** Pytest

## Project Structure

```text
modelguard_ai/
|
|-- app.py
|-- risk_engine.py
|-- drift_engine.py
|-- model_card.py
|-- explainability_engine.py
|-- requirements.txt
|-- README.md
|
|-- data/
|   |-- sample_credit_risk.csv
|
|-- tests/
    |-- test_risk_engine.py
    |-- test_drift_engine.py
    |-- test_model_card.py
    |-- test_explainability_engine.py
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/divyathakur15/ModelGuard-AI.git
cd ModelGuard-AI
```

### 2. Create and activate a virtual environment

**Windows PowerShell:**

```powershell
python -m venv venv
venv\Scripts\activate
```

### 3. Install dependencies

```powershell
python -m pip install -r requirements.txt
```

### 4. Launch the application

```powershell
streamlit run app.py
```

## Running Tests

Run the complete test suite:

```powershell
python -m pytest -v
```

The current test suite contains 27 tests covering model assessment, data quality, drift analysis, model card generation and validation, and SHAP explainability.

## Statistical Methods

| Method | Purpose |
|---|---|
| Population Stability Index (PSI) | Measures changes in feature distributions |
| Kolmogorov-Smirnov test | Compares reference and current continuous distributions |
| Missingness analysis | Identifies changes in missing-value rates |
| SHAP values | Explain feature contributions to model predictions |

PSI severity thresholds and missingness thresholds are illustrative screening criteria. KS statistical significance is assessed separately using a configurable significance level.

## Limitations

ModelGuard AI is an independent educational prototype. It is not a formal audit platform, validated model-risk framework, regulatory compliance tool, or production decision system.

- Statistical thresholds are illustrative and may require domain-specific calibration.
- Drift detection does not establish model performance degradation or causation.
- SHAP explanations describe model contributions and do not establish causal relationships.
- Model Cards are generated documentation and require human review.
- The current implementation does not provide comprehensive fairness, privacy, or cybersecurity assessments.
- The drift module focuses on feature-level distribution changes; it does not establish temporal model-performance drift.
- Sample credit-risk data is synthetic and should not be interpreted as real customer information.

## Project Objective

The objective is to demonstrate practical understanding of data quality, model evaluation, statistical monitoring, explainability, risk indicators, and technical documentation in the context of AI model governance.

---

**ModelGuard AI | Independent educational project**