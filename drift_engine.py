
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp


PSI_MEDIUM_THRESHOLD = 0.10
PSI_HIGH_THRESHOLD = 0.25

MISSING_MEDIUM_THRESHOLD_PP = 10.0
MISSING_HIGH_THRESHOLD_PP = 20.0

KS_ALPHA = 0.05


def _clean_numeric(series):
    """Convert values to numeric and preserve missing observations."""
    return pd.to_numeric(
        pd.Series(series), errors="coerce"
    )


def calculate_psi(reference, current, bins=10):
    """
    Calculate Population Stability Index.

    Missing observations are included as a separate bucket.
    Quantile boundaries are derived from reference data.
    """

    reference = _clean_numeric(reference)
    current = _clean_numeric(current)

    ref_valid = reference.dropna().to_numpy()
    cur_valid = current.dropna().to_numpy()

    if len(ref_valid) == 0 or len(cur_valid) == 0:
        return np.nan

    # Create bins using reference distribution
    edges = np.unique(
        np.quantile(ref_valid, np.linspace(0, 1, bins + 1))
    )

    # Handle constant-valued reference features
    if len(edges) < 2:
        edges = np.array([-np.inf, np.inf])
    else:
        edges[0] = -np.inf
        edges[-1] = np.inf

    ref_counts = np.histogram(ref_valid, bins=edges)[0]
    cur_counts = np.histogram(cur_valid, bins=edges)[0]

    # Add missing values as an additional bucket
    ref_counts = np.append(
        ref_counts, reference.isna().sum()
    )
    cur_counts = np.append(
        cur_counts, current.isna().sum()
    )

    epsilon = 0.0001

    ref_pct = (
        ref_counts + epsilon
    ) / (
        len(reference) + epsilon * len(ref_counts)
    )

    cur_pct = (
        cur_counts + epsilon
    ) / (
        len(current) + epsilon * len(cur_counts)
    )

    psi = np.sum(
        (cur_pct - ref_pct) *
        np.log(cur_pct / ref_pct)
    )

    return float(psi)


def _get_psi_severity(psi):
    if pd.isna(psi):
        return "Unavailable"

    if psi >= PSI_HIGH_THRESHOLD:
        return "High"

    if psi >= PSI_MEDIUM_THRESHOLD:
        return "Medium"

    return "Low"


def _get_missing_severity(change_pp):
    if change_pp >= MISSING_HIGH_THRESHOLD_PP:
        return "High"

    if change_pp >= MISSING_MEDIUM_THRESHOLD_PP:
        return "Medium"

    return "Low"


def _get_overall_severity(psi_severity, missing_severity):
    severity_order = {
        "Unavailable": -1,
        "Low": 0,
        "Medium": 1,
        "High": 2
    }

    if severity_order[psi_severity] >= severity_order[missing_severity]:
        return psi_severity

    return missing_severity


def detect_feature_drift(
    reference_df,
    current_df,
    alpha=KS_ALPHA,
    bins=10
):
    """
    Compare numeric feature distributions between reference
    and current datasets.

    Returns PSI, KS test results, missing-value changes,
    and combined severity.
    """

    results = []

    common_columns = [
        col for col in reference_df.columns
        if col in current_df.columns
        and pd.api.types.is_numeric_dtype(reference_df[col])
        and pd.api.types.is_numeric_dtype(current_df[col])
    ]

    for feature in common_columns:

        reference = _clean_numeric(reference_df[feature])
        current = _clean_numeric(current_df[feature])

        ref_valid = reference.dropna()
        cur_valid = current.dropna()

        if len(ref_valid) < 2 or len(cur_valid) < 2:
            continue

        # Distribution shift
        psi = calculate_psi(
            reference,
            current,
            bins=bins
        )

        # KS test on valid observations
        ks_result = ks_2samp(
            ref_valid,
            cur_valid
        )

        ks_statistic = float(ks_result.statistic)
        p_value = float(ks_result.pvalue)
        ks_significant = bool(p_value < alpha)

        # Missingness comparison
        reference_missing_pct = (
            reference.isna().mean() * 100
        )

        current_missing_pct = (
            current.isna().mean() * 100
        )

        missing_rate_change_pp = abs(
            current_missing_pct - reference_missing_pct
        )

        # Independent severity assessments
        psi_severity = _get_psi_severity(psi)

        missing_severity = _get_missing_severity(
            missing_rate_change_pp
        )

        overall_severity = _get_overall_severity(
            psi_severity,
            missing_severity
        )

        # A statistically significant KS result is recorded
        # separately; it does not automatically determine severity.
        drift_detected = bool(
            (not pd.isna(psi) and psi >= PSI_MEDIUM_THRESHOLD)
            or missing_rate_change_pp >= 5.0
            or ks_significant
        )

        results.append({
            "feature": feature,
            "psi": psi,
            "psi_severity": psi_severity,
            "ks_statistic": ks_statistic,
            "p_value": p_value,
            "ks_significant": ks_significant,
            "reference_missing_pct": float(reference_missing_pct),
            "current_missing_pct": float(current_missing_pct),
            "missing_rate_change_pp": float(missing_rate_change_pp),
            "missing_severity": missing_severity,
            "severity": overall_severity,
            "drift_detected": drift_detected
        })

    return pd.DataFrame(results)
