import pytest
import numpy as np
import pandas as pd
import tempfile, os, json

from src.data.pipeline import AdultDataPipeline


@pytest.fixture
def config():
    return {
        "dataset": {
            "url": "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data",
            "url_test": "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.test",
            "local_path": "data/adult_train.csv",
            "local_path_test": "data/adult_test.csv",
            "target_column": "income",
        },
        "data": {
            "test_size": 0.15,
            "val_size": 0.15,
        },
    }


@pytest.fixture
def pipeline(config):
    return AdultDataPipeline(config, random_seed=42)


@pytest.fixture
def sample_df():
    rng = np.random.RandomState(42)
    n = 200
    return pd.DataFrame({
        "age": rng.randint(18, 90, n),
        "workclass": rng.choice(["Private", "State-gov", "Self-emp-not-inc"], n),
        "fnlwgt": rng.randint(10000, 900000, n),
        "education": rng.choice(["Bachelors", "Masters", "HS-grad", "Some-college"], n),
        "education-num": rng.randint(1, 16, n),
        "marital-status": rng.choice(["Never-married", "Married-civ-spouse", "Divorced"], n),
        "occupation": rng.choice(["Adm-clerical", "Prof-specialty", "Craft-repair"], n),
        "relationship": rng.choice(["Not-in-family", "Husband", "Wife"], n),
        "race": rng.choice(["White", "Black", "Asian-Pac-Islander"], n),
        "sex": rng.choice(["Male", "Female"], n),
        "capital-gain": rng.choice([0, 0, 0, 1000, 50000], n),
        "capital-loss": rng.choice([0, 0, 0, 500, 2000], n),
        "hours-per-week": rng.randint(20, 80, n),
        "native-country": rng.choice(["United-States", "Mexico", "Canada"], n),
        "income": rng.choice(["<=50K", ">50K"], n, p=[0.75, 0.25]),
    })


def test_clean_strips_whitespace(pipeline, sample_df):
    df_dirty = sample_df.copy()
    df_dirty["workclass"] = " " + df_dirty["workclass"].astype(str)
    df_dirty["occupation"] = " " + df_dirty["occupation"].astype(str)
    cleaned = pipeline.clean(df_dirty)
    assert not cleaned["workclass"].str.startswith(" ").any()
    assert not cleaned["occupation"].str.startswith(" ").any()


def test_clean_handles_null(pipeline, sample_df):
    df_na = sample_df.copy()
    df_na.loc[0, "workclass"] = None
    cleaned = pipeline.clean(df_na)
    assert cleaned["workclass"].iloc[0] == "Unknown"


def test_split_returns_six_parts(pipeline, sample_df):
    cleaned = pipeline.clean(sample_df)
    parts = pipeline.split(cleaned, test_size=0.15, val_size=0.15, random_seed=42)
    assert len(parts) == 6
    train, val, test, y_train, y_val, y_test = parts
    total = len(train) + len(val) + len(test)
    assert total == len(cleaned)


def test_fit_transform_produces_output(pipeline, sample_df):
    cleaned = pipeline.clean(sample_df)
    train, val, test, y_train, y_val, y_test = pipeline.split(
        cleaned, test_size=0.15, val_size=0.15, random_seed=42
    )
    pipeline.build_preprocessor(train)
    X_train, y_train_enc = pipeline.fit_transform(train, y_train)
    assert X_train.shape[1] > 6
    assert len(y_train_enc) == len(train)


def test_transform_applies_preprocessor(pipeline, sample_df):
    cleaned = pipeline.clean(sample_df)
    train, val, test, y_train, y_val, y_test = pipeline.split(
        cleaned, test_size=0.15, val_size=0.15, random_seed=42
    )
    pipeline.build_preprocessor(train)
    pipeline.fit_transform(train, y_train)
    X_val = pipeline.transform(val)
    assert X_val.shape[1] > 6


def test_save_and_load_pipeline(pipeline, sample_df):
    cleaned = pipeline.clean(sample_df)
    train, val, test, y_train, y_val, y_test = pipeline.split(
        cleaned, test_size=0.15, val_size=0.15, random_seed=42
    )
    pipeline.build_preprocessor(train)
    pipeline.fit_transform(train, y_train)
    with tempfile.NamedTemporaryFile(suffix=".pkl", delete=False) as f:
        pipeline.save_pipeline(f.name)
        fname = f.name
    try:
        preprocessor, label_enc = AdultDataPipeline.load_pipeline(fname)
        assert preprocessor is not None
        assert label_enc is not None
    finally:
        os.unlink(fname)


def test_save_and_load_reference_statistics(pipeline, sample_df):
    cleaned = pipeline.clean(sample_df)
    train, val, test, y_train, y_val, y_test = pipeline.split(
        cleaned, test_size=0.15, val_size=0.15, random_seed=42
    )
    pipeline.build_preprocessor(train)
    pipeline.fit_transform(train, y_train)
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False, mode="w") as f:
        pipeline.save_reference_statistics(f.name)
        fname = f.name
    try:
        stats = AdultDataPipeline.load_reference_statistics(fname)
        assert "numeric_features" in stats
        assert "categorical_features" in stats
    finally:
        os.unlink(fname)


def test_compute_data_hash_is_deterministic(pipeline, sample_df):
    h1 = AdultDataPipeline.compute_data_hash(sample_df)
    h2 = AdultDataPipeline.compute_data_hash(sample_df)
    assert h1 == h2


def test_get_feature_names(pipeline, sample_df):
    cleaned = pipeline.clean(sample_df)
    train, val, test, y_train, y_val, y_test = pipeline.split(
        cleaned, test_size=0.15, val_size=0.15, random_seed=42
    )
    pipeline.build_preprocessor(train)
    pipeline.fit_transform(train, y_train)
    names = pipeline.get_feature_names()
    assert len(names) > 0
