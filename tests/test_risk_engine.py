from risk_engine import assess_data_quality, build_model_assessment, evaluate_classifier, generate_findings, make_sample_data


def test_quality():
    df = make_sample_data(200)
    q = assess_data_quality(df)
    assert 0 <= q["completeness"] <= 100


def test_model_metrics():
    df = make_sample_data(300)
    x = [c for c in df.columns if c != "default_flag"]
    m = evaluate_classifier(df, "default_flag", x)
    assert 0 <= m["accuracy"] <= 1
    assert 0 <= m["balanced_accuracy"] <= 1
    assert 0 <= m["baseline_accuracy"] <= 1
    assert m["roc_auc"] is not None
    assert m["false_negative_rate"] is not None


def test_assessment():
    df = make_sample_data(300)
    q = assess_data_quality(df)
    m = evaluate_classifier(df, "default_flag", [c for c in df.columns if c != "default_flag"])
    f = generate_findings(q, m)
    a = build_model_assessment(q, m, f)
    assert 0 <= a["score"] <= 100
    assert a["level"] in {"High attention", "Moderate attention", "Lower attention"}
