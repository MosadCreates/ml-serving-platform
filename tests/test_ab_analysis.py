import pytest
import numpy as np

from src.evaluation.ab_analysis import chi_squared_test, proportion_z_test, ANAnalyzer


def test_chi_squared_no_difference():
    result = chi_squared_test([100, 100], [100, 100])
    assert result["p_value"] > 0.05


def test_chi_squared_significant():
    result = chi_squared_test([100, 400], [300, 200])
    assert result["p_value"] < 0.001
    assert result["chi2_statistic"] > 100


def test_chi_squared_expected_keys():
    result = chi_squared_test([100, 200], [150, 150])
    for key in ["chi2_statistic", "p_value", "degrees_of_freedom", "expected_frequencies"]:
        assert key in result


def test_proportion_z_test_no_difference():
    result = proportion_z_test([100], 200, [100], 200)
    for class_key in result:
        assert result[class_key]["p_value"] > 0.05
        assert abs(result[class_key]["z_statistic"]) < 2


def test_proportion_z_test_significant():
    result = proportion_z_test([80], 200, [30], 200)
    for class_key in result:
        assert result[class_key]["p_value"] < 0.05


def test_proportion_z_test_expected_keys():
    result = proportion_z_test([100], 200, [50], 200)
    for class_key in result:
        keys = ["z_statistic", "p_value", "control_proportion", "treatment_proportion", "absolute_difference", "significant"]
        for key in keys:
            assert key in result[class_key]


def test_analyzer_initializes():
    config = {
        "control_cohort": "v1",
        "treatment_cohort": "v2",
        "significance_level": 0.05,
    }
    analyzer = ANAnalyzer(config)
    assert analyzer.config["control_cohort"] == "v1"
    assert analyzer.config["significance_level"] == 0.05
