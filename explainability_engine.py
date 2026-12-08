
import numpy as np
import pandas as pd
import shap


def _map_transformed_features(transformed_names, original_features):
    """Map encoded/transformed columns back to their original input feature."""
    mapping = []

    for name in transformed_names:
        clean_name = str(name)

        # Remove ColumnTransformer prefixes such as num__ and cat__.
        if "__" in clean_name:
            clean_name = clean_name.split("__", 1)[1]

        matches = [
            feature for feature in original_features
            if clean_name == feature or clean_name.startswith(feature + "_")
        ]

        if matches:
            mapping.append(max(matches, key=len))
        else:
            raise ValueError(
                f"Could not map transformed feature '{name}' "
                "to an original feature."
            )

    return mapping


def generate_shap_explanations(
    artifacts,
    max_samples=100,
    class_index=None,
    record_index=0
):
    """
    Generate global and local SHAP explanations for a fitted
    Random Forest classification pipeline.
    """

    required = {
        "pipeline", "X_test", "y_test",
        "feature_names", "class_labels"
    }

    if not isinstance(artifacts, dict) or not required.issubset(artifacts):
        raise ValueError("Incomplete model artifacts supplied.")

    if isinstance(max_samples, bool) or not isinstance(max_samples, int) or max_samples < 1:
        raise ValueError("max_samples must be a positive integer.")

    if isinstance(record_index, bool) or not isinstance(record_index, int) or record_index < 0:
        raise ValueError("record_index must be a non-negative integer.")

    pipeline = artifacts["pipeline"]
    X_test = artifacts["X_test"]
    features = artifacts["feature_names"]
    classes = artifacts["class_labels"]

    if X_test.empty:
        raise ValueError("Test dataset is empty.")

    if len(classes) < 2:
        raise ValueError("SHAP classification requires at least two classes.")

    if class_index is None:
        class_index = len(classes) - 1

    if not isinstance(class_index, int) or not 0 <= class_index < len(classes):
        raise ValueError("Invalid class_index.")

    # Limit computation while preserving the test-set sample.
    X_sample = X_test.head(max_samples).copy()

    if record_index >= len(X_sample):
        raise ValueError(
         "record_index is outside the available SHAP sample range."
    )

    # Apply the same preprocessing used during model training.
    preprocessor = pipeline.named_steps["prep"]
    model = pipeline.named_steps["model"]

    transformed = preprocessor.transform(X_sample)

    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()

    transformed_names = preprocessor.get_feature_names_out()
    feature_mapping = _map_transformed_features(
        transformed_names, features
    )

    # Explain the fitted Random Forest, not a separately trained model.
    explainer = shap.TreeExplainer(model)
    explanation = explainer(transformed)

    values = np.asarray(explanation.values)

    # SHAP may return either 2D or 3D arrays depending on version.
    if values.ndim == 3:
        values = values[:, :, class_index]
    elif values.ndim != 2:
        raise ValueError("Unexpected SHAP output dimensions.")

    # Aggregate encoded columns into their original input features.
    grouped_values = np.zeros((len(X_sample), len(features)))

    for index, feature in enumerate(features):
        positions = [
            i for i, original in enumerate(feature_mapping)
            if original == feature
        ]

        if positions:
            grouped_values[:, index] = values[:, positions].sum(axis=1)

    global_importance = [
        {
            "feature": feature,
            "mean_absolute_shap": float(
                np.mean(np.abs(grouped_values[:, index]))
            )
        }
        for index, feature in enumerate(features)
    ]

    global_importance.sort(
        key=lambda item: item["mean_absolute_shap"],
        reverse=True
    )

    # Verify SHAP additivity against the model probability.
    predicted_probabilities = model.predict_proba(transformed)
    selected_probabilities = predicted_probabilities[:, class_index]

    base_values = np.asarray(explanation.base_values)

    if base_values.ndim == 2:
        selected_base_values = base_values[:, class_index]
    elif base_values.ndim == 1:
        selected_base_values = base_values
    else:
        raise ValueError("Unexpected SHAP base value dimensions.")

    reconstructed_outputs = (
        selected_base_values + grouped_values.sum(axis=1)
    )

    additivity_errors = np.abs(
        reconstructed_outputs - selected_probabilities
    )

    # Explain the selected sampled record.
    local_values = grouped_values[record_index]

    local_explanation = [
        {
            "feature": feature,
            "value": (
                X_sample.iloc[record_index][feature]
                if pd.notna(X_sample.iloc[record_index][feature])
                else None
            ),
            "shap_value": float(local_values[index])
        }
        for index, feature in enumerate(features)
    ]

    local_explanation.sort(
        key=lambda item: abs(item["shap_value"]),
        reverse=True
    )

    return {
        "explained_class": str(classes[class_index]),
        "samples_explained": len(X_sample),
        "global_importance": global_importance,
        "local_explanation": local_explanation,
        "selected_record_index": record_index,
        "predicted_probability": float(
            selected_probabilities[record_index]
        ),
        "base_value": float(
            selected_base_values[record_index]
        ),
        "reconstructed_output": float(
            reconstructed_outputs[record_index]
        ),
        "additivity_error": float(
            additivity_errors[record_index]
        ),
        "additivity_verified": bool(
            np.isclose(
                reconstructed_outputs[record_index],
                selected_probabilities[record_index],
                atol=1e-5
            )
        ),

    }
