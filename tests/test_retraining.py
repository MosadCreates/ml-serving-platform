import pytest
import numpy as np
import pandas as pd

from src.retraining.retrain import DataDriftSimulator, ModelComparator


@pytest.fixture
def comparator_config():
    return {
        "validation": {
            "metric": "roc_auc",
            "promotion_threshold": 0.02,
            "min_improvement": 0.02,
        },
        "model_name": "adult_income_classifier",
    }


@pytest.fixture
def comparator(comparator_config):
    return ModelComparator(comparator_config)


def test_data_drift_simulator_apply_shift():
    sim = DataDriftSimulator(severity=0.3, random_seed=42)
    rng = np.random.RandomState(42)
    df = pd.DataFrame({
        "age": rng.normal(38, 13, 100),
        "fnlwgt": rng.normal(200000, 100000, 100),
        "education-num": rng.uniform(1, 16, 100),
        "income": rng.choice(["<=50K", ">50K"], 100, p=[0.75, 0.25]),
    })
    shifted = sim.apply_shift(df)
    assert len(shifted) == len(df)
    assert not shifted["age"].equals(df["age"])


def test_data_drift_simulator_reproducible():
    sim1 = DataDriftSimulator(severity=0.5, random_seed=42)
    sim2 = DataDriftSimulator(severity=0.5, random_seed=42)
    rng = np.random.RandomState(42)
    df = pd.DataFrame({
        "age": rng.normal(38, 13, 50),
        "income": ["<=50K"] * 50,
    })
    shifted1 = sim1.apply_shift(df.copy())
    shifted2 = sim2.apply_shift(df.copy())
    pd.testing.assert_series_equal(shifted1["age"], shifted2["age"])


def test_evaluate_promotion_when_better(comparator):
    result = comparator.evaluate_promotion(
        new_metrics={"roc_auc": 0.89},
        production_metrics={"roc_auc": 0.85},
    )
    assert result["promoted"] is True


def test_evaluate_promotion_when_worse(comparator):
    result = comparator.evaluate_promotion(
        new_metrics={"roc_auc": 0.83},
        production_metrics={"roc_auc": 0.85},
    )
    assert result["promoted"] is False


def test_evaluate_promotion_below_threshold(comparator):
    result = comparator.evaluate_promotion(
        new_metrics={"roc_auc": 0.855},
        production_metrics={"roc_auc": 0.85},
    )
    assert result["promoted"] is False


def test_evaluate_promotion_at_threshold(comparator):
    result = comparator.evaluate_promotion(
        new_metrics={"roc_auc": 0.87},
        production_metrics={"roc_auc": 0.85},
    )
    assert result["promoted"] is True


def test_evaluate_promotion_no_production(comparator):
    result = comparator.evaluate_promotion(
        new_metrics={"roc_auc": 0.85},
        production_metrics=None,
    )
    assert result["promoted"] is True
    assert "promoting" in result.get("reason", "").lower()


def test_evaluate_promotion_returns_all_fields(comparator):
    result = comparator.evaluate_promotion(
        new_metrics={"roc_auc": 0.85, "f1_score": 0.72},
        production_metrics={"roc_auc": 0.80},
    )
    for key in ["promoted", "comparison_metric", "reason", "production_metrics", "new_metrics"]:
        assert key in result


def test_model_comparator_initializes(comparator):
    assert comparator.promotion_threshold == 0.02
    assert comparator.metric == "roc_auc"
