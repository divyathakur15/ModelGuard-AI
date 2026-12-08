
import numpy as np
import pandas as pd

from drift_engine import (
    calculate_psi,
    detect_feature_drift
)


def test_psi_same_distribution_is_low():
    reference = pd.Series([10, 20, 30, 40, 50, 60])
    current = pd.Series([10, 20, 30, 40, 50, 60])

    psi = calculate_psi(reference, current)

    assert psi < 0.10


def test_psi_detects_distribution_change():
    reference = pd.Series([10, 20, 30, 40, 50, 60])
    current = pd.Series([100, 110, 120, 130, 140, 150])

    psi = calculate_psi(reference, current)

    assert psi >= 0.25


def test_feature_drift_output():
    reference = pd.DataFrame({
        "income": [10, 20, 30, 40, 50, 60]
    })

    current = pd.DataFrame({
        "income": [100, 110, 120, 130, 140, 150]
    })

    result = detect_feature_drift(reference, current)

    assert not result.empty
    assert "psi" in result.columns
    assert "ks_statistic" in result.columns
    assert "drift_detected" in result.columns


def test_missing_value_change_is_detected():
    reference = pd.DataFrame({
        "income": [10, 20, 30, 40, 50, 60]
    })

    current = pd.DataFrame({
        "income": [10, 20, np.nan, np.nan, np.nan, np.nan]
    })

    result = detect_feature_drift(reference, current)

    assert result.iloc[0]["current_missing_pct"] > 0
    assert result.iloc[0]["missing_rate_change_pp"] > 20
    assert result.iloc[0]["drift_detected"]


def test_missing_values_are_included_in_psi():
    reference = pd.Series([10, 20, 30, 40, 50, 60])

    current = pd.Series([
        10, 20, 30, np.nan, np.nan, np.nan
    ])

    psi = calculate_psi(reference, current)

    assert psi > 0


def test_constant_feature_does_not_crash():
    reference = pd.Series([10, 10, 10, 10, 10])
    current = pd.Series([10, 10, 10, 10, 10])

    psi = calculate_psi(reference, current)

    assert np.isfinite(psi)
    assert psi < 0.10
