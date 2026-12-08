
from datetime import datetime, timezone
from typing import Any


def generate_model_card(
    result: dict[str, Any],
    model_purpose: str,
    intended_users: str,
    intended_use: str,
    prohibited_use: str,
    owner: str = "Not specified",
) -> dict[str, Any]:
    """
    Generate a structured Model Card from ModelGuard assessment results.

    This is an educational documentation artifact, not a formal
    model validation or regulatory approval.
    """

    if not isinstance(result, dict):
        raise TypeError("Assessment result must be a dictionary.")

    required_sections = [
        "model",
        "quality",
        "findings",
        "assessment",
        "target",
        "features",
        "dataset_rows",
        "dataset_columns",
        "created_at",
    ]

    missing = [key for key in required_sections if key not in result]

    if missing:
        raise ValueError(
            f"Assessment result is missing required fields: {missing}"
        )

    model = result["model"]
    quality = result["quality"]
    assessment = result["assessment"]

    return {
        "card_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model_information": {
            "model_name": model.get("model_name", "Unknown"),
            "owner": owner,
            "assessment_date": result["created_at"],
            "model_purpose": model_purpose,
        },
        "intended_use": {
            "intended_users": intended_users,
            "intended_use": intended_use,
            "prohibited_use": prohibited_use,
        },
        "dataset_information": {
            "rows": result["dataset_rows"],
            "columns": result["dataset_columns"],
            "rows_used_for_model": model.get("rows_used"),
            "training_rows": model.get("train_rows"),
            "testing_rows": model.get("test_rows"),
            "target_variable": result["target"],
            "input_features": result["features"],
            "class_distribution_pct": model.get(
                "class_distribution_pct", {}
            ),
        },
        "performance_metrics": {
            "accuracy": model.get("accuracy"),
            "baseline_accuracy": model.get("baseline_accuracy"),
            "balanced_accuracy": model.get("balanced_accuracy"),
            "precision": model.get("precision"),
            "recall": model.get("recall"),
            "f1_score": model.get("f1"),
            "roc_auc": model.get("roc_auc"),
            "pr_auc": model.get("pr_auc"),
            "false_negative_rate": model.get("false_negative_rate"),
        },
        "data_quality": {
            "completeness_pct": quality.get("completeness"),
            "duplicate_rows": quality.get("duplicate_rows"),
            "duplicate_rate_pct": quality.get("duplicate_rate"),
            "columns_with_missing": quality.get("columns_with_missing"),
            "missing_cells": quality.get("missing_cells"),
        },
        "governance_assessment": {
            "risk_score": assessment.get("score"),
            "risk_level": assessment.get("level"),
            "assessment_method": assessment.get("method"),
            "findings": result["findings"],
        },
        "feature_importance": model.get("feature_importance", []),
        "limitations": [
            "This assessment uses a single train-test split.",
            "Performance metrics do not establish suitability for every use case.",
            "The assessment does not establish causal relationships.",
            "Fairness, privacy, and cybersecurity assessments are not included.",
            "Results depend on the quality and representativeness of the supplied dataset.",
            "Human review is required before any consequential use.",
            "This Model Card is an educational documentation artifact, not formal model validation or regulatory approval.",
        ],
        "review_status": "Pending human review",
    }


def validate_model_card(card: dict[str, Any]) -> bool:
    """Perform structural validation of a generated Model Card."""

    if not isinstance(card, dict):
        return False

    required_sections = [
        "card_version",
        "generated_at",
        "model_information",
        "intended_use",
        "dataset_information",
        "performance_metrics",
        "data_quality",
        "governance_assessment",
        "feature_importance",
        "limitations",
        "review_status",
    ]

    if not all(section in card for section in required_sections):
        return False

    dictionary_sections = [
        "model_information",
        "intended_use",
        "dataset_information",
        "performance_metrics",
        "data_quality",
        "governance_assessment",
    ]

    if not all(
        isinstance(card[section], dict)
        for section in dictionary_sections
    ):
        return False

    if not isinstance(card["feature_importance"], list):
        return False

    if not isinstance(card["limitations"], list):
        return False

    return True

def model_card_to_markdown(card: dict[str, Any]) -> str:
    """Convert a validated Model Card into readable Markdown."""

    if not validate_model_card(card):
        raise ValueError("Cannot export an invalid Model Card.")

    info = card["model_information"]
    use = card["intended_use"]
    dataset = card["dataset_information"]
    metrics = card["performance_metrics"]
    quality = card["data_quality"]
    governance = card["governance_assessment"]

    def format_metric(value):
        if value is None:
            return "Not available"
        if isinstance(value, float):
            return f"{value:.4f}"
        return str(value)

    lines = [
        "# Model Card",
        "",
        f"**Model:** {info['model_name']}",
        f"**Owner:** {info['owner']}",
        f"**Assessment date:** {info['assessment_date']}",
        f"**Generated at:** {card['generated_at']}",
        "",
        "## 1. Model Purpose",
        "",
        info["model_purpose"],
        "",
        "## 2. Intended Use",
        "",
        f"**Intended users:** {use['intended_users']}",
        "",
        f"**Intended use:** {use['intended_use']}",
        "",
        f"**Prohibited use:** {use['prohibited_use']}",
        "",
        "## 3. Dataset Information",
        "",
        f"- Dataset rows: {dataset['rows']}",
        f"- Dataset columns: {dataset['columns']}",
        f"- Rows used for modelling: {dataset['rows_used_for_model']}",
        f"- Training rows: {dataset['training_rows']}",
        f"- Testing rows: {dataset['testing_rows']}",
        f"- Target variable: `{dataset['target_variable']}`",
        f"- Input features: {', '.join(dataset['input_features'])}",
        "",
        "## 4. Model Performance",
        "",
        "| Metric | Value |",
        "|---|---:|",
    ]

    for name, value in metrics.items():
        lines.append(f"| {name.replace('_', ' ').title()} | {format_metric(value)} |")

    lines.extend([
        "",
        "## 5. Data Quality",
        "",
        "| Indicator | Value |",
        "|---|---:|",
        f"| Completeness (%) | {format_metric(quality['completeness_pct'])} |",
        f"| Duplicate rows | {quality['duplicate_rows']} |",
        f"| Duplicate rate (%) | {format_metric(quality['duplicate_rate_pct'])} |",
        f"| Columns with missing values | {quality['columns_with_missing']} |",
        f"| Missing cells | {quality['missing_cells']} |",
        "",
        "## 6. Governance Assessment",
        "",
        f"- Risk score: {governance['risk_score']}/100",
        f"- Risk level: **{governance['risk_level']}**",
        f"- Assessment method: {governance['assessment_method']}",
        "",
        "### Findings",
        "",
    ])

    for finding in governance["findings"]:
        lines.extend([
            f"#### {finding['severity']}: {finding['title']}",
            "",
            finding["detail"],
            "",
        ])

    lines.extend([
        "## 7. Feature Importance",
        "",
        "| Feature | Importance |",
        "|---|---:|",
    ])

    for item in card["feature_importance"]:
        lines.append(
            f"| {item['feature']} | {format_metric(item['importance'])} |"
        )

    lines.extend([
        "",
        "## 8. Limitations",
        "",
    ])

    for limitation in card["limitations"]:
        lines.append(f"- {limitation}")

    lines.extend([
        "",
        f"**Review status:** {card['review_status']}",
        "",
        "---",
        "",
        "*Generated by ModelGuard AI. Educational documentation only; "
        "not formal model validation or regulatory approval.*",
    ])

    return "\n".join(lines)
