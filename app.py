from drift_engine import detect_feature_drift
from model_card import (
    generate_model_card,
    validate_model_card,
    model_card_to_markdown,
)
from explainability_engine import generate_shap_explanations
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
            model, shap_artifacts = evaluate_classifier(
            df,
            target,
            features,
            float(test_size),
            int(seed),
            return_artifacts=True
        )
            findings = generate_findings(quality, model)
            assessment = build_model_assessment(quality, model, findings)
            st.session_state["mg_result"] = {
                "created_at": datetime.now().isoformat(timespec="seconds"),
                "target": target, "features": features, "quality": quality,
                "model": model, "findings": findings, "assessment": assessment,
                "dataset_rows": len(df), "dataset_columns": len(df.columns)
            }
            st.session_state.pop("mg_model_card", None)
            st.session_state["mg_shap_artifacts"] = shap_artifacts
            st.session_state["mg_shap_result"] = None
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


    # ============================================================
    # 8. MODEL DOCUMENTATION — MODEL CARD
    # ============================================================

    st.divider()
    st.subheader("8. Model Documentation — Model Card")

    st.markdown(
        """
        Generate structured documentation using the actual model
        assessment results. Review the intended and prohibited uses
        before generating the Model Card.
        """
    )

    with st.form("model_card_form"):
        model_purpose = st.text_area(
            "Model purpose",
            value="Educational credit-risk classification",
        )

        intended_users = st.text_input(
            "Intended users",
            value="Model developers, data scientists and risk reviewers",
        )

        intended_use = st.text_area(
            "Intended use",
            value="Educational evaluation of credit-risk classification "
                  "and model performance.",
        )

        prohibited_use = st.text_area(
            "Prohibited use",
            value="Automated real-world lending decisions or decisions "
                  "without appropriate human review.",
        )

        owner = st.text_input(
            "Model owner",
            value="Not specified",
        )

        generate_card = st.form_submit_button(
            "Generate Model Card",
            type="primary",
        )

    if generate_card:
        try:
            card = generate_model_card(
                result=result,
                model_purpose=model_purpose,
                intended_users=intended_users,
                intended_use=intended_use,
                prohibited_use=prohibited_use,
                owner=owner,
            )

            if validate_model_card(card):
                st.session_state["mg_model_card"] = card
                st.success("Model Card generated successfully.")
            else:
                st.error("Model Card validation failed.")

        except (ValueError, TypeError) as e:
            st.error(f"Model Card generation failed: {e}")

    card = st.session_state.get("mg_model_card")

    if card:
        st.markdown("### Model Card Preview")

        st.markdown("#### Model Information")
        st.json(card["model_information"])

        st.markdown("#### Intended Use")
        st.json(card["intended_use"])

        st.markdown("#### Dataset Information")
        st.json(card["dataset_information"])

        st.markdown("#### Performance Metrics")
        st.json(card["performance_metrics"])

        st.markdown("#### Data Quality")
        st.json(card["data_quality"])

        st.markdown("#### Governance Assessment")
        st.json(card["governance_assessment"])

        st.markdown("#### Limitations")
        for limitation in card["limitations"]:
            st.markdown(f"- {limitation}")

        st.info(f"Review status: {card['review_status']}")

        st.download_button(
            "Download Model Card (JSON)",
            data=json.dumps(card, indent=2, default=str),
            file_name="modelguard_model_card.json",
            mime="application/json",
            use_container_width=True,
        )

        st.download_button(
            "Download Model Card (Markdown)",
            data=model_card_to_markdown(card),
            file_name="modelguard_model_card.md",
            mime="text/markdown",
            use_container_width=True,
        )


    # ============================================================
    # 9. MODEL EXPLAINABILITY — SHAP
    # ============================================================

    st.divider()
    st.subheader("9. Model Explainability — SHAP")

    st.markdown(
        """
        Understand which features influence model predictions globally
        and how individual features contribute to a selected prediction.
        """
    )


    shap_artifacts = st.session_state.get("mg_shap_artifacts")

    if shap_artifacts is None:
        st.info("Run a new model assessment to generate SHAP explanations.")

    else:
        if st.button(
            "Generate SHAP explanations",
            type="primary",
            key="generate_shap"
        ):
            try:
                st.session_state["mg_shap_result"] = (
                    generate_shap_explanations(
                        shap_artifacts,
                        max_samples=100,
                        record_index=0
                    )
                )
                st.success("SHAP explanations generated successfully.")

            except Exception as e:
                st.session_state["mg_shap_result"] = None
                st.error(f"SHAP explanation failed: {e}")

        shap_result = st.session_state.get("mg_shap_result")

        if shap_result:

            st.markdown("### Global feature importance")

            st.caption(
                "Mean absolute SHAP values across the explained test records. "
                "Higher values indicate greater average influence on the "
                "selected class output."
            )

            global_df = pd.DataFrame(
                shap_result["global_importance"]
            ).sort_values("mean_absolute_shap")

            global_chart = px.bar(
                global_df,
                x="mean_absolute_shap",
                y="feature",
                orientation="h",
                title="Global SHAP Feature Importance",
                labels={
                    "mean_absolute_shap": "Mean absolute SHAP value",
                    "feature": "Input feature"
                }
            )

            st.plotly_chart(
                global_chart,
                use_container_width=True
            )

            st.markdown("### Individual prediction explanation")

            total_records = shap_result["samples_explained"]

            selected_record = st.selectbox(
                "Select a test record to explain",
                options=list(range(total_records)),
                index=shap_result["selected_record_index"],
                format_func=lambda index: f"Record {index + 1}",
                key="shap_record_selector"
            )

            # Recalculate the explanation only when the selected record changes.
            if selected_record != shap_result["selected_record_index"]:
                try:
                    updated_result = generate_shap_explanations(
                        shap_artifacts,
                        max_samples=total_records,
                        record_index=selected_record
                    )

                    st.session_state["mg_shap_result"] = updated_result
                    shap_result = updated_result

                except Exception as e:
                    st.error(f"Unable to explain selected record: {e}")

            st.caption(
                f"Explained class: {shap_result['explained_class']} | "
                f"Selected record: "
                f"{shap_result['selected_record_index'] + 1} | "
                f"Records analysed: {total_records}"
            )

            local_df = pd.DataFrame(
                shap_result["local_explanation"]
            )

            local_df["direction"] = local_df["shap_value"].apply(
                lambda value: (
                    "Pushes towards selected class"
                    if value > 0
                    else "Pushes away from selected class"
                    if value < 0
                    else "No contribution"
                )
            )

            local_chart = px.bar(
                local_df.sort_values("shap_value"),
                x="shap_value",
                y="feature",
                orientation="h",
                color="direction",
                title="Feature contributions for selected prediction",
                labels={
                    "shap_value": "SHAP contribution",
                    "feature": "Input feature",
                    "direction": "Contribution direction"
                }
            )

            st.plotly_chart(
                local_chart,
                use_container_width=True
            )

            st.markdown("### Prediction and additivity verification")

            a, b, c = st.columns(3)

            a.metric(
                "Predicted probability",
                f"{shap_result['predicted_probability']:.4f}"
            )

            b.metric(
                "SHAP base value",
                f"{shap_result['base_value']:.4f}"
            )

            c.metric(
                "Reconstructed output",
                f"{shap_result['reconstructed_output']:.4f}"
            )

            if shap_result["additivity_verified"]:
                st.success(
                    "SHAP additivity verified: the base value plus "
                    "feature contributions reconstructs the model output."
                )
            else:
                st.warning(
                    "SHAP additivity verification failed. "
                    "Review the explanation before relying on it."
                )

            st.caption(
                f"Absolute additivity error: "
                f"{shap_result['additivity_error']:.12g}"
            )

            st.markdown("### Individual feature contributions")

            st.dataframe(
                local_df.drop(columns=["direction"]),
                use_container_width=True,
                hide_index=True
            )

            st.info(
                "SHAP values explain the behaviour of the fitted model. "
                "They do not establish causation, fairness, or suitability "
                "for real-world lending decisions. "
                "The explanation represents the selected record "
                "from the sampled test dataset."
            )


# ============================================================
# 10. DATA DRIFT DETECTION
# ============================================================

st.divider()
st.subheader("10. Data Drift Detection")

st.markdown(
    """
    Compare a reference dataset against a current dataset to identify
    changes in numeric feature distributions.

    **Reference:** Baseline or training-period data.

    **Current:** New or production-period data.
    """
)

left, right = st.columns(2)

with left:
    reference_upload = st.file_uploader(
        "Upload reference dataset (CSV)",
        type=["csv"],
        key="drift_reference"
    )

with right:
    current_upload = st.file_uploader(
        "Upload current dataset (CSV)",
        type=["csv"],
        key="drift_current"
    )

if reference_upload is not None and current_upload is not None:

    try:
        reference_df = pd.read_csv(reference_upload)
        current_df = pd.read_csv(current_upload)

        if reference_df.empty or current_df.empty:
            st.error("Both datasets must contain data.")

        else:
            common_columns = [
                col for col in reference_df.columns
                if col in current_df.columns
                and pd.api.types.is_numeric_dtype(reference_df[col])
                and pd.api.types.is_numeric_dtype(current_df[col])
            ]

            st.write(
                f"Reference dataset: **{len(reference_df):,} rows**"
            )

            st.write(
                f"Current dataset: **{len(current_df):,} rows**"
            )

            if not common_columns:
                st.warning(
                    "No common numeric features found. "
                    "Check matching column names and numeric data types."
                )

            else:
                default_drift_features = [
                    col for col in common_columns
                    if col != "default_flag"
                ]

                selected_drift_features = st.multiselect(
                    "Select numeric features to compare",
                    options=common_columns,
                    default=default_drift_features,
                    key="drift_features"
                )

                if st.button(
                    "Run drift assessment",
                    type="primary",
                    use_container_width=True
                ):

                    if not selected_drift_features:
                        st.error("Select at least one feature.")

                    else:
                        drift_results = detect_feature_drift(
                            reference_df[selected_drift_features],
                            current_df[selected_drift_features]
                        )

                        if drift_results.empty:
                            st.warning(
                                "Unable to calculate drift. "
                                "Check that selected features contain "
                                "enough valid numeric observations."
                            )

                        else:
                            st.session_state["mg_drift_result"] = {
                                "created_at": datetime.now().isoformat(
                                    timespec="seconds"
                                ),
                                "reference_rows": len(reference_df),
                                "current_rows": len(current_df),
                                "features": selected_drift_features,
                                "results": drift_results
                            }

    except Exception as e:
        st.error(f"Drift assessment failed: {e}")


# ============================================================
# 10. DISPLAY DRIFT ASSESSMENT RESULTS
# ============================================================

drift_result = st.session_state.get("mg_drift_result")

if drift_result:

    drift_df = drift_result["results"]

    st.divider()
    st.subheader("10. Drift Assessment Results")

    high_count = int((drift_df["severity"] == "High").sum())
    medium_count = int((drift_df["severity"] == "Medium").sum())
    low_count = int((drift_df["severity"] == "Low").sum())
    detected_count = int(drift_df["drift_detected"].sum())

    a, b, c, d = st.columns(4)

    a.metric("Features assessed", len(drift_df))
    b.metric("Drift detected", detected_count)
    c.metric("High severity", high_count)
    d.metric("Medium severity", medium_count)

    st.caption(
        f"Reference rows: {drift_result['reference_rows']:,} | "
        f"Current rows: {drift_result['current_rows']:,}"
    )

    # Feature-level results
    st.markdown("### Feature-level drift results")

    display_df = drift_df.copy()

    numeric_columns = [
        "psi",
        "ks_statistic",
        "reference_missing_pct",
        "current_missing_pct",
        "missing_rate_change_pp"
    ]

    for column in numeric_columns:
        display_df[column] = display_df[column].round(4)

    display_df["p_value"] = display_df["p_value"].apply(
        lambda x: f"{x:.4g}"
    )

    st.dataframe(
        display_df,
        use_container_width=True,
        hide_index=True
    )

    # PSI chart
    st.markdown("### PSI comparison")

    psi_chart = px.bar(
        drift_df,
        x="feature",
        y="psi",
        color="severity",
        title="Population Stability Index by Feature",
        labels={
            "feature": "Feature",
            "psi": "PSI",
            "severity": "Severity"
        }
    )

    psi_chart.add_hline(
        y=0.10,
        line_dash="dash",
        annotation_text="Medium threshold (0.10)"
    )

    psi_chart.add_hline(
        y=0.25,
        line_dash="dash",
        annotation_text="High threshold (0.25)"
    )

    st.plotly_chart(
        psi_chart,
        use_container_width=True
    )

    # Governance findings
    st.markdown("### Governance findings")

    findings = []

    for _, row in drift_df.iterrows():

        feature = row["feature"]
        severity = row["severity"]

        messages = []

        if row["psi_severity"] in ["Medium", "High"]:
            messages.append(
                f"Distribution shift detected "
                f"(PSI: {row['psi']:.4f}, "
                f"severity: {row['psi_severity']})."
            )

        if row["missing_severity"] in ["Medium", "High"]:
            messages.append(
                f"Missing-value rate changed by "
                f"{row['missing_rate_change_pp']:.2f} percentage points. "
                f"Reference: {row['reference_missing_pct']:.2f}%, "
                f"current: {row['current_missing_pct']:.2f}%."
            )

        if row["ks_significant"]:
            messages.append(
                f"KS test is statistically significant "
                f"(p-value: {row['p_value']:.4g})."
            )

        if not messages:
            messages.append(
                "No material PSI or missingness shift was detected "
                "under the configured screening thresholds."
            )

        detail = " ".join(messages)

        if severity == "High":
            st.error(f"**High – {feature}:** {detail}")

        elif severity == "Medium":
            st.warning(f"**Medium – {feature}:** {detail}")

        else:
            st.info(f"**Low – {feature}:** {detail}")

        findings.append({
            "feature": feature,
            "severity": severity,
            "psi": float(row["psi"]),
            "psi_severity": row["psi_severity"],
            "ks_statistic": float(row["ks_statistic"]),
            "p_value": float(row["p_value"]),
            "ks_significant": bool(row["ks_significant"]),
            "reference_missing_pct": float(
                row["reference_missing_pct"]
            ),
            "current_missing_pct": float(
                row["current_missing_pct"]
            ),
            "missing_rate_change_pp": float(
                row["missing_rate_change_pp"]
            ),
            "missing_severity": row["missing_severity"],
            "drift_detected": bool(row["drift_detected"]),
            "finding": detail
        })

    # Governance record - outside the findings loop
    st.markdown("### Governance assessment record")

    drift_record = {
        "assessment_id": "MG-DRIFT-" + datetime.now().strftime(
            "%Y%m%d-%H%M%S"
        ),
        "created_at": drift_result["created_at"],
        "reference_rows": drift_result["reference_rows"],
        "current_rows": drift_result["current_rows"],
        "features_assessed": drift_result["features"],
        "features_with_drift": detected_count,
        "high_severity_features": high_count,
        "medium_severity_features": medium_count,
        "findings": findings,
        "limitations": [
            "Educational prototype only.",
            "Drift does not establish model performance degradation.",
            "PSI thresholds are illustrative and require validation.",
            "KS test results depend on sample size and assumptions.",
            "No causal analysis or automatic model retraining is performed."
        ]
    }

    st.json(drift_record)

    st.download_button(
        "Download drift assessment (JSON)",
        json.dumps(drift_record, indent=2, default=str),
        "modelguard_drift_assessment.json",
        "application/json",
        use_container_width=True
    )

    st.download_button(
        "Download drift findings (CSV)",
        pd.DataFrame(findings).to_csv(index=False),
        "modelguard_drift_findings.csv",
        "text/csv",
        use_container_width=True
    )

    st.caption(
        "Drift indicators are statistical screening signals, "
        "not proof of model failure or regulatory non-compliance."
    )


st.divider()
st.caption("ModelGuard AI | Independent educational project. Not for high-impact decisions.")
