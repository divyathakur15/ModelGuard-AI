
import pytest

from model_card import (
    generate_model_card,
    validate_model_card,
    model_card_to_markdown,
)


@pytest.fixture
def sample_assessment():
    return {
        "created_at": "2026-12-08T10:00:00",
        "target": "default_flag",
        "features": ["annual_income", "loan_amount"],
        "dataset_rows": 800,
        "dataset_columns": 7,
        "model": {
            "model_name": "RandomForestClassifier",
            "rows_used": 800,
            "train_rows": 600,
            "test_rows": 200,
            "accuracy": 0.71,
            "baseline_accuracy": 0.77,
            "balanced_accuracy": 0.598,
            "precision": 0.375,
            "recall": 0.391,
            "f1": 0.383,
            "roc_auc": 0.660,
            "pr_auc": 0.403,
            "false_negative_rate": 0.609,
            "class_distribution_pct": {"0": 77.0, "1": 23.0},
            "feature_importance": [],
        },
        "quality": {
            "completeness": 99.5,
            "duplicate_rows": 0,
            "duplicate_rate": 0.0,
            "columns_with_missing": 2,
            "missing_cells": 28,
        },
        "assessment": {
            "score": 25,
            "level": "High attention",
            "method": "Illustrative severity aggregation",
        },
        "findings": [
            {
                "severity": "High",
                "title": "Low F1-score",
                "detail": "F1-score is below the configured threshold.",
            }
        ],
    }


def test_generate_model_card(sample_assessment):
    card = generate_model_card(
        result=sample_assessment,
        model_purpose="Educational credit-risk classification",
        intended_users="Model developers and reviewers",
        intended_use="Educational model evaluation",
        prohibited_use="Automated real-world lending decisions",
    )

    assert card["model_information"]["model_name"] == "RandomForestClassifier"
    assert card["dataset_information"]["target_variable"] == "default_flag"
    assert card["performance_metrics"]["accuracy"] == 0.71
    assert card["governance_assessment"]["risk_level"] == "High attention"
    assert card["review_status"] == "Pending human review"


def test_model_card_validation(sample_assessment):
    card = generate_model_card(
        result=sample_assessment,
        model_purpose="Educational assessment",
        intended_users="Reviewers",
        intended_use="Model evaluation",
        prohibited_use="Automated lending",
    )

    assert validate_model_card(card) is True


def test_model_card_rejects_missing_sections():
    assert validate_model_card({"card_version": "1.0"}) is False


def test_model_card_rejects_incomplete_assessment():
    with pytest.raises(ValueError):
        generate_model_card(
            result={"model": {}},
            model_purpose="Test",
            intended_users="Test",
            intended_use="Test",
            prohibited_use="Test",
        )


def test_model_card_rejects_invalid_input():
    with pytest.raises(TypeError):
        generate_model_card(
            result=None,
            model_purpose="Test",
            intended_users="Test",
            intended_use="Test",
            prohibited_use="Test",
        )


def test_model_card_markdown_export(sample_assessment):
    card = generate_model_card(
        result=sample_assessment,
        model_purpose="Educational credit-risk classification",
        intended_users="Model reviewers",
        intended_use="Educational model evaluation",
        prohibited_use="Automated lending decisions",
    )

    markdown = model_card_to_markdown(card)

    assert "# Model Card" in markdown
    assert "RandomForestClassifier" in markdown
    assert "## 4. Model Performance" in markdown
    assert "0.7100" in markdown
    assert "High attention" in markdown
    assert "## 8. Limitations" in markdown


def test_markdown_export_handles_unavailable_metrics(sample_assessment):
    sample_assessment["model"]["roc_auc"] = None

    card = generate_model_card(
        result=sample_assessment,
        model_purpose="Educational assessment",
        intended_users="Reviewers",
        intended_use="Model evaluation",
        prohibited_use="Automated decisions",
    )

    markdown = model_card_to_markdown(card)

    assert "Roc Auc" in markdown
    assert "Not available" in markdown


def test_markdown_export_rejects_invalid_card():
    import pytest

    with pytest.raises(ValueError):
        model_card_to_markdown({"card_version": "1.0"})
