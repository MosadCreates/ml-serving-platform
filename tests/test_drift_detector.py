import pytest
import numpy as np
import tempfile, json, os

from src.drift.drift_detector import DriftDetector, compute_psi, compute_psi_categorical


@pytest.fixture
def config():
    return {
        "psi_threshold": 0.20,
        "aggregate_threshold": 0.15,
        "reference_statistics_path": None,
        "prediction_log_path": None,
        "report_output_path": None,
        "alert_webhook_url": None,
    }


@pytest.fixture
def detector(config):
    return DriftDetector(config)


def test_compute_psi_identical():
    rng = np.random.RandomState(42)
    a = rng.normal(0.5, 0.15, 1000)
    b = rng.normal(0.5, 0.15, 500)
    psi = compute_psi(a, b, n_bins=10, bin_strategy="quantile")
    assert psi < 0.05


def test_compute_psi_shifted():
    rng = np.random.RandomState(42)
    a = rng.normal(0.5, 0.15, 1000)
    b = rng.normal(3.5, 0.15, 500)
    psi = compute_psi(a, b, n_bins=10, bin_strategy="quantile")
    assert psi > 1.0


def test_compute_psi_equal_arrays():
    a = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
    b = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
    psi = compute_psi(a, b, n_bins=5, bin_strategy="uniform")
    assert psi < 0.001


def test_compute_psi_categorical_identical():
    a = np.array(["a", "b", "c", "a", "b", "c"])
    b = np.array(["a", "b", "c", "a", "b", "c"])
    psi = compute_psi_categorical(a, b)
    assert psi < 0.001


def test_compute_psi_categorical_different():
    a = np.array(["a", "a", "a", "a", "a"])
    b = np.array(["b", "b", "b", "b", "b"])
    psi = compute_psi_categorical(a, b)
    assert psi > 1.0


def test_load_reference_nonexistent_raises(detector):
    with pytest.raises(FileNotFoundError):
        detector.load_reference("nonexistent.json")


def test_load_reference_from_valid_file(detector):
    ref_data = {
        "metadata": {"n_samples": 1000, "n_features": 1, "class_distribution": {"<=50K": 750, ">50K": 250}},
        "numeric_features": {"age": {"mean": 38.5, "std": 13.0, "histogram": {"bins": [0, 50, 100], "counts": [500, 500]}}},
        "categorical_features": {},
    }
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False, mode="w") as f:
        json.dump(ref_data, f)
        path = f.name
    try:
        loaded = detector.load_reference(path)
        assert "numeric_features" in loaded
    finally:
        os.unlink(path)


def test_compute_feature_psi(detector):
    rng = np.random.RandomState(42)
    expected = rng.normal(0.5, 0.15, 1000)
    actual = rng.normal(0.5, 0.15, 500)
    psi = detector.compute_feature_psi("age", expected, actual)
    assert 0 <= psi < 0.05


def test_compute_aggregate_score(detector):
    scores = {"feat1": 0.1, "feat2": 0.2, "feat3": 0.3}
    agg = detector.compute_aggregate_score(scores)
    assert abs(agg - 0.2) < 0.001


def test_empty_aggregate_score(detector):
    assert detector.compute_aggregate_score({}) == 0.0


def test_check_drift_no_reference_raises(detector):
    with pytest.raises(ValueError, match="Reference statistics not loaded"):
        detector.check_drift()
