import pytest

from src.serving.ab_router import ABRouter, Cohort, CanaryStep


@pytest.fixture
def cohorts():
    return [
        Cohort(name="v1", model_version="1", traffic_share=0.20),
        Cohort(name="v2", model_version="2", traffic_share=0.80),
    ]


@pytest.fixture
def canary_steps():
    return [
        {"traffic_share": 0.05, "duration_hours": 2},
        {"traffic_share": 0.25, "duration_hours": 4},
        {"traffic_share": 0.50, "duration_hours": 4},
        {"traffic_share": 1.00, "duration_hours": 4},
    ]


@pytest.fixture
def router(cohorts, canary_steps):
    return ABRouter(cohorts=cohorts, strategy="deterministic_hash", hash_key="x-request-id", seed=42, canary_steps=canary_steps)


def test_deterministic_routing(router):
    r1 = router.get_version_for_request("req-123")
    r2 = router.get_version_for_request("req-123")
    assert r1 == r2


def test_routing_different_users(router):
    r1 = router.get_version_for_request("user-001")
    r2 = router.get_version_for_request("user-002")
    assert r1[0] in ["v1", "v2"]
    assert r2[0] in ["v1", "v2"]


def test_traffic_split_respected(router):
    counts = {"v1": 0, "v2": 0}
    n = 10000
    for i in range(n):
        cohort_name, _ = router.get_version_for_request(f"user-{i}")
        counts[cohort_name] += 1
    v1_ratio = counts["v1"] / n
    assert 0.15 <= v1_ratio <= 0.25


def test_update_traffic_split(router):
    router.update_traffic_split("v1", 0.50)
    v1 = [c for c in router.cohorts if c.name == "v1"][0]
    assert v1.traffic_share == 0.50


def test_set_traffic_split(router):
    router.set_traffic_split(0.60)
    v1 = [c for c in router.cohorts if c.name == "v1"][0]
    assert v1.traffic_share == 0.60


def test_canary_start(router):
    result = router.start_canary()
    assert result["status"] == "started"
    assert router.canary_active is True


def test_canary_advance(router):
    router.start_canary()
    status = router.advance_canary()
    assert status["status"] == "advanced"
    assert router.canary_current_step >= 1


def test_canary_rollback(router):
    router.start_canary()
    status = router.rollback_canary(reason="test fail")
    assert router.canary_active is False
    assert router.rollback_reason == "test fail"


def test_check_canary(router):
    router.start_canary()
    status = router.check_canary()
    assert "current_step" in status
    assert status["status"] == "in_progress"


def test_get_version_for_request_canary(router):
    router.start_canary()
    cohort_name, version = router.get_version_for_request("some-req")
    assert cohort_name in ["v1", "v2"]
    assert version in ["1", "2"]


def test_resolve_cohort(router):
    cohort = router.resolve_cohort("test-request-id")
    assert isinstance(cohort, Cohort)
    assert cohort.name in ["v1", "v2"]


def test_get_cohort_summary(router):
    summary = router.get_cohort_summary()
    assert len(summary) >= 2
    assert summary[0]["name"] in ["v1", "v2"]


def test_get_routing_key(router):
    req = {"x-request-id": "abc-123"}
    key = router.get_routing_key(req)
    assert key == "abc-123"


def test_cohort_repr():
    c = Cohort(name="test", model_version="3", traffic_share=0.5, label="Test")
    assert "test" in repr(c)
    assert "3" in repr(c)


def test_canary_step_defaults():
    step = CanaryStep(traffic_share=0.1, duration_hours=24)
    assert step.validation_metrics == {}


def test_canary_step_start():
    step = CanaryStep(traffic_share=0.1, duration_hours=24)
    step.start()
    assert step.started_at is not None


def test_canary_step_to_dict():
    step = CanaryStep(traffic_share=0.1, duration_hours=24)
    step.start()
    d = step.to_dict()
    assert d["traffic_share"] == 0.1
    assert "started_at" in d
