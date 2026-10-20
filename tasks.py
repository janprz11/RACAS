# -*- coding: ascii -*-
"""R9: Task abstractions for the closed-loop dynamics study.

A task defines: initial-condition sampling, goal set and success test,
termination and step budget, and a function computing task-relative
coordinates from ground truth (logged every step).

Implemented (P0):
    VisualApproach  -- approach a visible target to within planar distance d
    StationKeeping  -- hold a set-point; measure deviation

Planned (P1):
    MovingTargetFollowing
    PathFollowing
"""

from __future__ import annotations

import abc
import math
import random
from typing import Any


class Task(abc.ABC):
    """Abstract task: initial conditions, goal test, termination, coords."""

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        task_cfg = config.get("task", {}) or {}
        self.step_budget: int = int(
            task_cfg.get("task_step_budget", 100)
        )
        self._step: int = 0

    @abc.abstractmethod
    def sample_initial_conditions(
        self, rng: random.Random | None = None
    ) -> dict[str, Any]:
        """Return ``robot_pose`` and ``target_pose`` dicts for reset."""
        ...

    @abc.abstractmethod
    def is_success(self, ground_truth: dict[str, Any]) -> bool:
        ...

    @abc.abstractmethod
    def is_terminated(
        self, ground_truth: dict[str, Any]
    ) -> tuple[bool, str]:
        """Return ``(done, reason)``.  Reason is one of
        ``"goal"``, ``"budget"``, etc."""
        ...

    @abc.abstractmethod
    def task_coordinates(
        self, ground_truth: dict[str, Any]
    ) -> dict[str, float]:
        """Task-relative coordinates from ground truth."""
        ...

    def step(self, ground_truth: dict[str, Any]) -> dict[str, Any]:
        """Called after each action.  Returns task info dict."""
        self._step += 1
        coords = self.task_coordinates(ground_truth)
        success = self.is_success(ground_truth)
        terminated, reason = self.is_terminated(ground_truth)
        return {
            "task_step": self._step,
            "task_coordinates": coords,
            "is_success": success,
            "is_terminated": terminated,
            "termination_reason": reason,
        }

    def reset(self) -> None:
        """Reset per-episode state for a new episode."""
        self._step = 0


# -- helpers -----------------------------------------------------------------

def _yaw_from_quat(q: dict[str, float]) -> float:
    """Extract yaw (z-up convention) from a quaternion dict."""
    siny = 2.0 * (q["w"] * q["z"] + q["x"] * q["y"])
    cosy = 1.0 - 2.0 * (q["y"] * q["y"] + q["z"] * q["z"])
    return math.atan2(siny, cosy)


def _planar_range_bearing(
    robot_pose: dict[str, Any],
    target_pose: dict[str, Any],
) -> tuple[float, float]:
    """Compute planar range (m) and bearing (deg) from poses.

    Bearing is the angle from the robot's heading to the target,
    normalised to [-180, 180].  Positive = target is to the left.
    """
    rp = robot_pose["position"]
    tp = target_pose["position"]
    dx = tp["x"] - rp["x"]
    dy = tp["y"] - rp["y"]
    rho = math.sqrt(dx * dx + dy * dy)

    robot_yaw = _yaw_from_quat(robot_pose["orientation_quat"])
    target_angle = math.atan2(dy, dx)
    beta = target_angle - robot_yaw
    # normalise to [-pi, pi]
    beta = (beta + math.pi) % (2 * math.pi) - math.pi
    return rho, math.degrees(beta)


# -- concrete tasks ----------------------------------------------------------

class VisualApproach(Task):
    """R9: approach a visible target to within planar distance *d*.

    Coordinates: range rho (m), bearing beta (deg).
    """

    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__(config)
        task_cfg = config.get("task", {}) or {}
        self.goal_distance: float = float(
            task_cfg.get("goal_distance", 1.0)
        )
        self.require_bearing: bool = bool(
            task_cfg.get("require_bearing", False)
        )
        self.bearing_threshold: float = float(
            task_cfg.get("bearing_threshold_deg", 30.0)
        )
        self.ic: dict[str, Any] = (
            task_cfg.get("initial_conditions", {}) or {}
        )

    def sample_initial_conditions(
        self, rng: random.Random | None = None
    ) -> dict[str, Any]:
        if rng is None:
            rng = random.Random()
        x_min = float(self.ic.get("robot_x_min", -5.0))
        x_max = float(self.ic.get("robot_x_max", 5.0))
        y_min = float(self.ic.get("robot_y_min", -5.0))
        y_max = float(self.ic.get("robot_y_max", 5.0))
        z = float(self.ic.get("robot_z", 0.0))
        yaw = rng.uniform(0, 2 * math.pi)
        robot_pose = {
            "position": {
                "x": rng.uniform(x_min, x_max),
                "y": rng.uniform(y_min, y_max),
                "z": z,
            },
            "orientation_quat": {
                "w": math.cos(yaw / 2),
                "x": 0.0,
                "y": 0.0,
                "z": math.sin(yaw / 2),
            },
        }
        target_pose = self.ic.get("target_pose", None)
        if target_pose is None:
            target_pose = {
                "position": {"x": 0.0, "y": 0.0, "z": 0.0},
                "orientation_quat": {
                    "w": 1.0, "x": 0.0, "y": 0.0, "z": 0.0
                },
            }
        return {"robot_pose": robot_pose, "target_pose": target_pose}

    def is_success(self, gt: dict[str, Any]) -> bool:
        rp = gt.get("robot_pose")
        tp = gt.get("target_pose")
        if rp is None or tp is None:
            return False
        rho, beta = _planar_range_bearing(rp, tp)
        if rho > self.goal_distance:
            return False
        if self.require_bearing:
            if abs(beta) > self.bearing_threshold:
                return False
        return True

    def is_terminated(
        self, gt: dict[str, Any]
    ) -> tuple[bool, str]:
        if self.is_success(gt):
            return True, "goal"
        if self._step >= self.step_budget:
            return True, "budget"
        return False, ""

    def task_coordinates(
        self, gt: dict[str, Any]
    ) -> dict[str, float]:
        rp = gt.get("robot_pose")
        tp = gt.get("target_pose")
        if rp is None or tp is None:
            return {"range_m": float("nan"), "bearing_deg": float("nan")}
        rho, beta = _planar_range_bearing(rp, tp)
        return {"range_m": round(rho, 4), "bearing_deg": round(beta, 2)}


class StationKeeping(Task):
    """R9: hold a set-point; measure deviation."""

    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__(config)
        task_cfg = config.get("task", {}) or {}
        self.deviation_threshold: float = float(
            task_cfg.get("deviation_threshold", 0.5)
        )
        sp = task_cfg.get("setpoint", None)
        self.setpoint: dict[str, float] = (
            sp if sp is not None
            else {"x": 0.0, "y": 0.0, "z": 0.0}
        )

    def sample_initial_conditions(
        self, rng: random.Random | None = None
    ) -> dict[str, Any]:
        # robot starts at the set-point
        robot_pose = {
            "position": dict(self.setpoint),
            "orientation_quat": {
                "w": 1.0, "x": 0.0, "y": 0.0, "z": 0.0
            },
        }
        return {"robot_pose": robot_pose, "target_pose": None}

    def is_success(self, gt: dict[str, Any]) -> bool:
        # station-keeping is never "complete" like approach; it always
        # runs to budget.  Per-step deviation is the metric.
        return True

    def is_terminated(
        self, gt: dict[str, Any]
    ) -> tuple[bool, str]:
        if self._step >= self.step_budget:
            return True, "budget"
        return False, ""

    def task_coordinates(
        self, gt: dict[str, Any]
    ) -> dict[str, float]:
        rp = gt.get("robot_pose")
        if rp is None:
            return {"deviation_m": float("nan")}
        pos = rp["position"]
        dx = pos["x"] - self.setpoint["x"]
        dy = pos["y"] - self.setpoint["y"]
        deviation = math.sqrt(dx * dx + dy * dy)
        return {"deviation_m": round(deviation, 4)}


# -- factory -----------------------------------------------------------------

_TASK_REGISTRY: dict[str, type[Task]] = {
    "visual_approach": VisualApproach,
    "station_keeping": StationKeeping,
}


def make_task(config: dict[str, Any]) -> Task | None:
    """Create a Task from config, or ``None`` if no task is configured."""
    task_cfg = config.get("task", {}) or {}
    task_type = task_cfg.get("type", None)
    if task_type is None:
        return None
    cls = _TASK_REGISTRY.get(task_type)
    if cls is None:
        raise ValueError(
            "Unknown task type: %r. Options: %s"
            % (task_type, sorted(_TASK_REGISTRY))
        )
    return cls(config)
