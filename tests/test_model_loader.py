import pytest
import numpy as np

from src.serving.model_loader import ModelLoader, ModelLoadError


@pytest.fixture
def loader():
    return ModelLoader(
        model_name="test_model",
        version_tag="production",
        fallback_tag="staging",
        cache_ttl_seconds=300,
        tracking_uri=None,
        lazy=True,
    )


def test_initial_state_not_loaded(loader):
    assert loader.is_loaded is False
    assert loader.model is None


def test_metadata_returns_dict_when_no_model(loader):
    assert isinstance(loader.metadata, dict)


def test_is_stale_initially_true(loader):
    assert loader.is_stale() is True


def test_cache_ttl_config(loader):
    assert loader.cache_ttl_seconds == 300


def test_model_name_set(loader):
    assert loader.model_name == "test_model"


def test_version_tag_set(loader):
    assert loader.version_tag == "production"


def test_fallback_tag_set(loader):
    assert loader.fallback_tag == "staging"


def test_predict_raises_error_when_no_model(loader):
    with pytest.raises(ModelLoadError, match="No model loaded"):
        loader.predict(np.array([[1, 2, 3]]))


def test_stale_after_ttl(loader):
    import time
    loader._loaded_at = 0.0
    assert loader.is_stale() is True
