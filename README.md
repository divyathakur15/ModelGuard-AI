# ModelGuard AI — Version 2

Independent educational prototype for dataset quality checks, classification evaluation, and transparent model-risk indicators.

## Version 2 additions
- Continuous numeric target warning
- Majority-class baseline accuracy
- Balanced accuracy, ROC-AUC, PR-AUC, and false-negative rate
- Target class distribution visualization
- Severity-based aggregation of risk findings
- Improved confusion-matrix labels

## Run on Windows
```powershell
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

## Limitations
This is an educational prototype, not a formal audit, validated model-risk framework, regulatory compliance tool, or decision system. Thresholds and scores are illustrative. It does not yet perform fairness, privacy, cybersecurity, explainability, or temporal drift assessment. Sample data is synthetic.
