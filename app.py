import json
from datetime import datetime
import pandas as pd
import plotly.express as px
import streamlit as st
from risk_engine import assess_data_quality, build_model_assessment, evaluate_classifier, generate_findings, make_sample_data

st.set_page_config(page_title="ModelGuard AI", page_icon="🛡️", layout="wide")
st.title("🛡️ ModelGuard AI")
st.caption("AI Model Risk & Governance Assessment Platform | Educational prototype")

with st.sidebar:
    st.header("Assessment setup")
    source = st.radio("Data source", ["Use sample dataset", "Upload CSV"])
    st.caption("Illustrative indicators only; not a formal audit or regulatory opinion.")

if source == "Use sample dataset":
    df = make_sample_data()
    st.info("Synthetic demonstration dataset; not real customer data.")
else:
    upload = st.file_uploader("Upload CSV", type=["csv"])
    if upload is None:
        st.info("Upload a CSV to begin.")
        st.stop()
    try:
        df = pd.read_csv(upload)
    except Exception as e:
        st.error(f"Unable to read CSV: {e}")
        st.stop()

if df.empty or len(df.columns) < 2:
    st.error("Dataset needs at least two columns.")
    st.stop()

st.subheader("1. Dataset overview")
a,b,c,d = st.columns(4)
a.metric("Rows", f"{len(df):,}")
b.metric("Columns", len(df.columns))
c.metric("Missing cells", int(df.isna().sum().sum()))
d.metric("Duplicate rows", int(df.duplicated().sum()))
with st.expander("Preview dataset"):
    st.dataframe(df.head(20), use_container_width=True)

st.subheader("2. Data quality assessment")
quality = assess_data_quality(df)
a,b,c = st.columns(3)
a.metric("Completeness", f"{quality['completeness']:.1f}%")
b.metric("Duplicate rate", f"{quality['duplicate_rate']:.1f}%")
c.metric("Columns with missing values", quality["columns_with_missing"])
st.dataframe(pd.DataFrame(quality["column_checks"]), use_container_width=True, hide_index=True)

st.subheader("3. Model evaluation")
target = st.selectbox("Select target column", list(df.columns))
features = st.multiselect("Select input features", [x for x in df.columns if x != target],
                          default=[x for x in df.columns if x != target])
test_size = st.slider("Test dataset proportion", .15, .40, .25, .05)
seed = st.number_input("Random seed", 0, 9999, 42)

continuous_target = pd.api.types.is_numeric_dtype(df[target]) and df[target].nunique(dropna=True) > 20
if continuous_target:
    st.warning("This looks like a continuous numeric target. This version supports classification only.")
if not features:
    st.warning("Select at least one input feature.")

if st.button("Run model and risk assessment", type="primary", use_container_width=True):
    if continuous_target:
        st.error("Choose a categorical/binary target. Regression support is not included yet.")
    elif not features:
        st.error("Select at least one input feature.")
    else:
        try:
            model = evaluate_classifier(df, target, features, float(test_size), int(seed))
            findings = generate_findings(quality, model)
            assessment = build_model_assessment(quality, model, findings)
            st.session_state["mg_result"] = {
                "created_at": datetime.now().isoformat(timespec="seconds"),
                "target": target, "features": features, "quality": quality,
                "model": model, "findings": findings, "assessment": assessment,
                "dataset_rows": len(df), "dataset_columns": len(df.columns)
            }
        except Exception as e:
            st.error(f"Assessment failed: {e}")

result = st.session_state.get("mg_result")
if result:
    m, findings, assessment = result["model"], result["findings"], result["assessment"]
    st.divider()
    st.subheader("4. Assessment results")
    a,b,c = st.columns(3)
    a.metric("Rule-based score", f"{assessment['score']}/100")
    b.metric("Overall indicator", assessment["level"])
    c.metric("F1-score", f"{m['f1']:.3f}")
    st.caption(assessment["method"])

    cols = st.columns(4)
    for col, label, key in zip(cols, ["Accuracy","Precision","Recall","F1-score"],
                               ["accuracy","precision","recall","f1"]):
        col.metric(label, f"{m[key]:.3f}")
    cols = st.columns(4)
    cols[0].metric("Balanced accuracy", f"{m['balanced_accuracy']:.3f}")
    cols[1].metric("Majority baseline", f"{m['baseline_accuracy']:.3f}")
    cols[2].metric("ROC-AUC", "N/A" if m["roc_auc"] is None else f"{m['roc_auc']:.3f}")
    cols[3].metric("PR-AUC", "N/A" if m["pr_auc"] is None else f"{m['pr_auc']:.3f}")
    if m["false_negative_rate"] is not None:
        st.metric("False-negative rate", f"{m['false_negative_rate']:.1%}")

    st.subheader("5. Target class distribution")
    dist = pd.DataFrame([{"class":k,"share_pct":v} for k,v in m["class_distribution_pct"].items()])
    st.plotly_chart(px.bar(dist, x="class", y="share_pct", title="Target class distribution"), use_container_width=True)

    st.subheader("6. Risk findings")
    for item in findings:
        msg = f"**{item['severity']} – {item['title']}**: {item['detail']}"
        if item["severity"] == "High": st.error(msg)
        elif item["severity"] == "Medium": st.warning(msg)
        else: st.info(msg)

    left,right = st.columns(2)
    with left:
        cm = pd.DataFrame(m["confusion_matrix"], index=m["confusion_matrix_labels"],
                          columns=m["confusion_matrix_labels"])
        st.plotly_chart(px.imshow(cm, text_auto=True, title="Confusion matrix",
                                  labels={"x":"Predicted","y":"Actual","color":"Count"}),
                        use_container_width=True)
    with right:
        if m["feature_importance"]:
            fi = pd.DataFrame(m["feature_importance"]).sort_values("importance")
            st.plotly_chart(px.bar(fi, x="importance", y="feature", orientation="h",
                                   title="Permutation feature importance"), use_container_width=True)

    st.subheader("7. Governance assessment record")
    record = {
        "assessment_id": "MG-" + datetime.now().strftime("%Y%m%d-%H%M%S"),
        "created_at": result["created_at"], "target": result["target"],
        "features": result["features"], "model": m["model_name"],
        "assessment_level": assessment["level"], "assessment_score": assessment["score"],
        "limitations": ["Educational prototype only.", "No fairness, privacy, cybersecurity, explainability or regulatory certification.",
                        "Thresholds and score are illustrative and require validation."]
    }
    st.json(record)
    report = {**result, "governance_record": record}
    st.download_button("Download assessment report (JSON)", json.dumps(report, indent=2, default=str),
                       "modelguard_assessment.json", "application/json", use_container_width=True)
    st.download_button("Download findings (CSV)", pd.DataFrame(findings).to_csv(index=False),
                       "modelguard_findings.csv", "text/csv", use_container_width=True)

st.divider()
st.caption("ModelGuard AI | Independent educational project. Not for high-impact decisions.")
