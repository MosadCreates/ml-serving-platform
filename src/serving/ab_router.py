import hashlib
import logging
import time
from datetime import datetime, timezone
from typing import Optional, Tuple, List, Dict

logger = logging.getLogger(__name__)


class Cohort:
    def __init__(self, name: str, model_version: str, traffic_share: float, label: Optional[str] = None):
        self.name = name
        self.model_version = model_version
        self.traffic_share = traffic_share
        self.label = label or name

    def __repr__(self):
        return f"Cohort(name={self.name}, version={self.model_version}, share={self.traffic_share})"


class CanaryStep:
    """A single step in a canary rollout plan."""

    def __init__(self, traffic_share: float, duration_hours: int, validation_metrics: Optional[dict] = None):
        self.traffic_share = traffic_share
        self.duration_hours = duration_hours
        self.validation_metrics = validation_metrics or {}
        self.started_at: Optional[float] = None

    @property
    def is_complete(self) -> bool:
        if self.started_at is None:
            return False
        return (time.time() - self.started_at) >= (self.duration_hours * 3600)

    def start(self):
        self.started_at = time.time()

    def to_dict(self) -> dict:
        return {
            "traffic_share": self.traffic_share,
            "duration_hours": self.duration_hours,
            "started_at": datetime.fromtimestamp(self.started_at, tz=timezone.utc).isoformat()
            if self.started_at else None,
            "is_complete": self.is_complete,
        }


class ABRouter:
    def __init__(
        self,
        cohorts: List[Cohort],
        strategy: str = "deterministic_hash",
        hash_key: str = "x-request-id",
        seed: int = 42,
        canary_steps: Optional[List[Dict]] = None,
    ):
        self.cohorts = sorted(cohorts, key=lambda c: c.name)
        self.strategy = strategy
        self.hash_key = hash_key
        self.seed = seed

        # Identify treatment cohort (the one with < 100% traffic being rolled out)
        self._identify_control_treatment()

        total_share = sum(c.traffic_share for c in self.cohorts)
        if abs(total_share - 1.0) > 0.001 and total_share > 0:
            logger.warning(
                f"Traffic shares sum to {total_share:.3f}, expected 1.0. "
                f"Normalizing..."
            )
            for c in self.cohorts:
                c.traffic_share /= total_share

        # Canary rollout state
        self.canary_steps: List[CanaryStep] = []
        self.canary_active = False
        self.canary_current_step = -1
        self.canary_started_at: Optional[float] = None
        self.rollback_reason: Optional[str] = None

        if canary_steps:
            for step_cfg in canary_steps:
                self.canary_steps.append(CanaryStep(
                    traffic_share=step_cfg.get("traffic_share", 0.05),
                    duration_hours=step_cfg.get("duration_hours", 2),
                    validation_metrics=step_cfg.get("validation_metrics", {}),
                ))
            logger.info(f"Canary rollout configured with {len(self.canary_steps)} steps")

        logger.info(f"ABRouter initialized with {len(self.cohorts)} cohorts: {self.cohorts}")

    def _identify_control_treatment(self):
        """Identify which cohort is the control (higher share) vs treatment (lower)."""
        if len(self.cohorts) == 2:
            sorted_cohorts = sorted(self.cohorts, key=lambda c: c.traffic_share, reverse=True)
            self._control_cohort = sorted_cohorts[0].name
            self._treatment_cohort = sorted_cohorts[1].name

    # -----------------------------------------------------------------------
    # Cohort resolution
    # -----------------------------------------------------------------------
    def resolve_cohort(self, request_id: Optional[str] = None) -> Cohort:
        if not request_id:
            request_id = "default"

        if self.strategy == "deterministic_hash":
            bucket = self._hash_to_bucket(request_id)
        elif self.strategy == "random":
            import random
            random.seed(request_id + str(self.seed))
            bucket = random.random()
        else:
            bucket = self._hash_to_bucket(request_id)

        cumulative = 0.0
        for cohort in self.cohorts:
            cumulative += cohort.traffic_share
            if bucket < cumulative:
                logger.debug(f"Request {request_id} -> cohort {cohort.name} (bucket={bucket:.4f})")
                return cohort

        return self.cohorts[-1]

    def get_version_for_request(self, request_id: Optional[str] = None) -> Tuple[str, str]:
        cohort = self.resolve_cohort(request_id)
        return cohort.name, cohort.model_version

    def _hash_to_bucket(self, request_id: str) -> float:
        hash_input = f"{self.seed}:{request_id}"
        hash_bytes = hashlib.md5(hash_input.encode()).digest()
        hash_int = int.from_bytes(hash_bytes[:8], "big")
        return hash_int / (2**64)

    # -----------------------------------------------------------------------
    # Traffic split management
    # -----------------------------------------------------------------------
    def update_traffic_split(self, cohort_name: str, new_share: float):
        """Update traffic share for a cohort. Other cohorts are rebalanced proportionally."""
        target = None
        others = []
        for cohort in self.cohorts:
            if cohort.name == cohort_name:
                target = cohort
            else:
                others.append(cohort)

        if target is None:
            logger.warning(f"Cohort '{cohort_name}' not found for update")
            return

        old_share = target.traffic_share
        target.traffic_share = max(0.0, min(1.0, new_share))

        # Rebalance remaining traffic proportionally among others
        remaining = 1.0 - target.traffic_share
        other_total = sum(c.traffic_share for c in others)
        if other_total > 0:
            for c in others:
                c.traffic_share = (c.traffic_share / other_total) * remaining
        elif others:
            # Split equally
            equal_share = remaining / len(others)
            for c in others:
                c.traffic_share = equal_share

        self._identify_control_treatment()
        logger.info(f"Updated {cohort_name} traffic share: {old_share:.2f} -> {target.traffic_share:.2f}")

    def set_traffic_split(self, treatment_share: float):
        """Convenience: set treatment cohort traffic share directly."""
        if hasattr(self, "_treatment_cohort"):
            self.update_traffic_split(self._treatment_cohort, treatment_share)

    # -----------------------------------------------------------------------
    # Canary rollout
    # -----------------------------------------------------------------------
    def start_canary(self) -> dict:
        """Start a canary rollout through the configured steps."""
        if not self.canary_steps:
            return {"error": "No canary steps configured"}

        self.canary_active = True
        self.canary_current_step = 0
        self.canary_started_at = time.time()
        self.rollback_reason = None

        step = self.canary_steps[0]
        step.start()
        self.set_traffic_split(step.traffic_share)

        result = {
            "status": "started",
            "current_step": 0,
            "traffic_share": step.traffic_share,
            "duration_hours": step.duration_hours,
            "message": f"Canary started: {step.traffic_share:.0%} traffic to treatment",
        }
        logger.info(f"Canary rollout started: step 0 ({step.traffic_share:.0%})")
        return result

    def advance_canary(self) -> dict:
        """Advance to the next canary step."""
        next_step_idx = self.canary_current_step + 1

        if next_step_idx >= len(self.canary_steps):
            return {
                "status": "complete",
                "message": "Canary rollout complete — 100% traffic on treatment",
            }

        step = self.canary_steps[next_step_idx]
        step.start()
        self.canary_current_step = next_step_idx
        self.set_traffic_split(step.traffic_share)

        result = {
            "status": "advanced",
            "current_step": next_step_idx,
            "traffic_share": step.traffic_share,
            "duration_hours": step.duration_hours,
            "message": f"Canary advanced: step {next_step_idx} ({step.traffic_share:.0%})",
        }
        logger.info(f"Canary advanced to step {next_step_idx} ({step.traffic_share:.0%})")
        return result

    def check_canary(self) -> dict:
        """Check canary status and auto-advance if current step is complete."""
        if not self.canary_active or self.canary_current_step < 0:
            return {"status": "inactive"}

        current_step = self.canary_steps[self.canary_current_step]

        if current_step.is_complete:
            return self.advance_canary()

        return {
            "status": "in_progress",
            "current_step": self.canary_current_step,
            "traffic_share": current_step.traffic_share,
            "elapsed_hours": (time.time() - current_step.started_at) / 3600
            if current_step.started_at else 0,
            "duration_hours": current_step.duration_hours,
            "remaining_hours": max(0, current_step.duration_hours -
                                   (time.time() - current_step.started_at) / 3600)
            if current_step.started_at else current_step.duration_hours,
        }

    def rollback_canary(self, reason: str = "manual"):
        """Rollback canary — return all traffic to control."""
        if hasattr(self, "_control_cohort"):
            self.set_traffic_split(0.0)
        self.canary_active = False
        self.rollback_reason = reason
        logger.warning(f"Canary rolled back: {reason}")
        return {
            "status": "rolled_back",
            "reason": reason,
            "message": "All traffic returned to control cohort",
        }

    # -----------------------------------------------------------------------
    # Reporting
    # -----------------------------------------------------------------------
    def get_cohort_summary(self) -> list[dict]:
        summary = [
            {
                "name": c.name,
                "label": c.label,
                "model_version": c.model_version,
                "traffic_share": c.traffic_share,
            }
            for c in self.cohorts
        ]

        if self.canary_steps:
            summary.append({
                "canary": {
                    "active": self.canary_active,
                    "current_step": self.canary_current_step,
                    "total_steps": len(self.canary_steps),
                    "steps": [s.to_dict() for s in self.canary_steps],
                    "rollback_reason": self.rollback_reason,
                }
            })

        return summary

    def get_routing_key(self, request: dict) -> str:
        """Extract the hashing key from a request object."""
        if self.hash_key in request:
            return str(request[self.hash_key])
        if "request_id" in request:
            return str(request["request_id"])
        return "default"
