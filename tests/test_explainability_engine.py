
import pytest

from risk_engine import make_sample_data, evaluate_classifier
from explainability_engine import generate_shap_explanations


@pytest.fixture
def model_artifacts():
    df = make_sample_data()
    features = [c for c in df.columns if c != "default_flag"]

    _, artifacts = evaluate_classifier(
        df,
        "default_flag",
        features,
        return_artifacts=True
    )

    return artifacts


def test_shap_explanation_structure(model_artifacts):
    result = generate_shap_explanations(
        model_artifacts,
        max_samples=100
    )

    assert result["explained_class"] == "1"
    assert result["samples_explained"] == 100
    assert len(result["global_importance"]) == 6
    assert len(result["local_explanation"]) == 6


def test_shap_global_importance_is_sorted(model_artifacts):
    result = generate_shap_explanations(model_artifacts)

    importance = [
        item["mean_absolute_shap"]
        for item in result["global_importance"]
    ]

    assert importance == sorted(importance, reverse=True)
    assert all(value >= 0 for value in importance)


def test_shap_additivity(model_artifacts):
    result = generate_shap_explanations(
        model_artifacts,
        max_samples=100
    )

    assert result["additivity_verified"] is True
    assert result["additivity_error"] < 1e-5


def test_shap_rejects_invalid_artifacts():
    with pytest.raises(ValueError):
        generate_shap_explanations({})


def test_shap_rejects_invalid_sample_count(model_artifacts):
    with pytest.raises(ValueError):
        generate_shap_explanations(
            model_artifacts,
            max_samples=0
        )


def test_shap_rejects_invalid_class_index(model_artifacts):
    with pytest.raises(ValueError):
        generate_shap_explanations(
            model_artifacts,
            class_index=99
        )

def test_shap_selected_record_index(model_artifacts):
    result = generate_shap_explanations(
        model_artifacts,
        max_samples=20,
        record_index=10
    )

    assert result["selected_record_index"] == 10
    assert len(result["local_explanation"]) == 6


def test_shap_selected_record_additivity(model_artifacts):
    result = generate_shap_explanations(
        model_artifacts,
        max_samples=20,
        record_index=10
    )

    assert result["additivity_verified"] is True
    assert result["additivity_error"] < 1e-5

    assert result["predicted_probability"] == pytest.approx(
        result["reconstructed_output"],
        abs=1e-5
    )


def test_shap_rejects_out_of_range_record_index(model_artifacts):
    with pytest.raises(ValueError):
        generate_shap_explanations(
            model_artifacts,
            max_samples=10,
            record_index=10
        )


def test_shap_rejects_negative_record_index(model_artifacts):
    with pytest.raises(ValueError):
        generate_shap_explanations(
            model_artifacts,
            record_index=-1
        )
