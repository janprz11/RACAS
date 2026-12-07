# -*- coding: ascii -*-

# R9: task abstractions for the closed-loop dynamics study

from __future__ import annotations

import abc
import logging
import math
import random
from typing import Any

log = logging.getLogger(__name__)


class Task(abc.ABC):
    # abstract task: initial conditions, goal test, termination, coords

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
        # return robot_pose and target_pose dicts for reset
        ...

    @abc.abstractmethod
    def is_success(self, ground_truth: dict[str, Any]) -> bool:
        ...

    @abc.abstractmethod
    def is_terminated(
        self, ground_truth: dict[str, Any]
    ) -> tuple[bool, str]:
        # return (done, reason)
        ...

    @abc.abstractmethod
    def task_coordinates(
        self, ground_truth: dict[str, Any]
    ) -> dict[str, float]:
        # task-relative coordinates from ground truth
        ...

    def step(self, ground_truth: dict[str, Any]) -> dict[str, Any]:
        # called after each action; returns task info dict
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
        # reset per-episode state for a new episode
        self._step = 0


# -- helpers -----------------------------------------------------------------

def _yaw_from_quat(q: dict[str, float]) -> float:
    # extract yaw (z-up convention) from a quaternion dict
    siny = 2.0 * (q["w"] * q["z"] + q["x"] * q["y"])
    cosy = 1.0 - 2.0 * (q["y"] * q["y"] + q["z"] * q["z"])
    return math.atan2(siny, cosy)


def _planar_range_bearing(
    robot_pose: dict[str, Any],
    target_pose: dict[str, Any],
) -> tuple[float, float]:
    # compute planar range (m) and bearing (deg) from poses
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


def _collides_with_zones(
    x: float, y: float,
    zones: list[dict[str, float]],
    clearance: float,
) -> bool:
    # return True if (x, y) falls inside any axis-aligned exclusion zone
    for z in zones:
        half_w = z["size_x"] / 2.0 + clearance
        half_h = z["size_y"] / 2.0 + clearance
        if abs(x - z["x"]) < half_w and abs(y - z["y"]) < half_h:
            return True
    return False


# -- concrete tasks ----------------------------------------------------------

class VisualApproach(Task):
    # R9: approach a visible target to within planar distance d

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
        self,
        rng: random.Random | None = None,
        exclusion_zones: list[dict[str, float]] | None = None,
    ) -> dict[str, Any]:
        # When use_scene_positions is set, skip random sampling and let the
        # USD scene's preset positions be used as-is.
        if self.ic.get("use_scene_positions", False):
            return {"robot_pose": None, "target_pose": None}

        if rng is None:
            rng = random.Random()
        x_min = float(self.ic.get("robot_x_min", -5.0))
        x_max = float(self.ic.get("robot_x_max", 5.0))
        y_min = float(self.ic.get("robot_y_min", -5.0))
        y_max = float(self.ic.get("robot_y_max", 5.0))
        z = float(self.ic.get("robot_z", 0.0))
        clearance = float(self.ic.get("robot_clearance", 0.5))

        max_retries = 1000
        zones = exclusion_zones or []

        for attempt in range(max_retries):
            x = rng.uniform(x_min, x_max)
            y = rng.uniform(y_min, y_max)
            if not _collides_with_zones(x, y, zones, clearance):
                break
        else:
            log.warning(
                "sample_initial_conditions: hit %d retries, using last sample "
                "(%.2f, %.2f) which may overlap an obstacle",
                max_retries, x, y,
            )

        yaw = rng.uniform(0, 2 * math.pi)
        robot_pose = {
            "position": {"x": x, "y": y, "z": z},
            "orientation_quat": {
                "w": math.cos(yaw / 2),
                "x": 0.0,
                "y": 0.0,
                "z": math.sin(yaw / 2),
            },
        }

        target_pose = self.ic.get("target_pose", None)
        randomize_target = self.ic.get("randomize_target", False)
        if randomize_target and target_pose is None:
            target_z = float(self.ic.get("target_z", 0.0))
            for _t_attempt in range(max_retries):
                tx = rng.uniform(x_min, x_max)
                ty = rng.uniform(y_min, y_max)
                if not _collides_with_zones(tx, ty, zones, clearance):
                    break
            else:
                log.warning(
                    "sample_initial_conditions: hit %d retries for target, "
                    "using last sample (%.2f, %.2f)",
                    max_retries, tx, ty,
                )
            target_yaw = rng.uniform(0, 2 * math.pi)
            target_pose = {
                "position": {"x": tx, "y": ty, "z": target_z},
                "orientation_quat": {
                    "w": math.cos(target_yaw / 2),
                    "x": 0.0,
                    "y": 0.0,
                    "z": math.sin(target_yaw / 2),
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
    # R9: hold a set-point; measure deviation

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


# -- target trajectories (R9 P1) --------------------------------------------

class TargetTrajectory(abc.ABC):
    # abstract trajectory for a moving target (step-indexed)

    @abc.abstractmethod
    def position_at(self, t: int) -> dict[str, float]:
        # return {"x": ..., "y": ..., "z": ...} at step t
        ...


class StraightTrajectory(TargetTrajectory):
    # constant-velocity straight-line motion

    def __init__(
        self,
        start: dict[str, float],
        velocity_per_step: dict[str, float],
    ) -> None:
        self.start = start
        self.v = velocity_per_step

    def position_at(self, t: int) -> dict[str, float]:
        return {
            "x": self.start["x"] + self.v.get("x", 0.0) * t,
            "y": self.start["y"] + self.v.get("y", 0.0) * t,
            "z": self.start.get("z", 0.0) + self.v.get("z", 0.0) * t,
        }


class CircularTrajectory(TargetTrajectory):
    # circular motion around a centre point

    def __init__(
        self,
        center: dict[str, float],
        radius: float,
        angular_speed_per_step: float,
    ) -> None:
        self.center = center
        self.radius = radius
        self.omega = angular_speed_per_step  # radians per step

    def position_at(self, t: int) -> dict[str, float]:
        angle = self.omega * t
        return {
            "x": self.center["x"] + self.radius * math.cos(angle),
            "y": self.center["y"] + self.radius * math.sin(angle),
            "z": self.center.get("z", 0.0),
        }


class SinusoidalTrajectory(TargetTrajectory):
    # sinusoidal lateral motion along a heading direction

    def __init__(
        self,
        origin: dict[str, float],
        amplitude: float,
        frequency_per_step: float,
        heading_deg: float = 0.0,
    ) -> None:
        self.origin = origin
        self.amplitude = amplitude
        self.freq = frequency_per_step  # cycles per step
        heading_rad = math.radians(heading_deg)
        # forward direction and lateral (perpendicular)
        self._fwd = (math.cos(heading_rad), math.sin(heading_rad))
        self._lat = (-math.sin(heading_rad), math.cos(heading_rad))

    def position_at(self, t: int) -> dict[str, float]:
        # forward motion at 1 unit per step, lateral sinusoidal
        fwd_dist = float(t)
        lat_dist = self.amplitude * math.sin(
            2 * math.pi * self.freq * t
        )
        return {
            "x": self.origin["x"] + fwd_dist * self._fwd[0] + lat_dist * self._lat[0],
            "y": self.origin["y"] + fwd_dist * self._fwd[1] + lat_dist * self._lat[1],
            "z": self.origin.get("z", 0.0),
        }


class RandomWalkTrajectory(TargetTrajectory):
    # random walk: uniform random displacement each step

    def __init__(
        self,
        origin: dict[str, float],
        step_size: float,
        seed: int = 0,
    ) -> None:
        self.origin = origin
        self.step_size = step_size
        self._rng = random.Random(seed)
        # pre-generate is impractical; cache positions lazily
        self._positions: list[dict[str, float]] = [dict(origin)]

    def position_at(self, t: int) -> dict[str, float]:
        while len(self._positions) <= t:
            prev = self._positions[-1]
            angle = self._rng.uniform(0, 2 * math.pi)
            self._positions.append({
                "x": prev["x"] + self.step_size * math.cos(angle),
                "y": prev["y"] + self.step_size * math.sin(angle),
                "z": prev.get("z", 0.0),
            })
        return dict(self._positions[t])


_TRAJECTORY_REGISTRY: dict[str, type[TargetTrajectory]] = {
    "straight": StraightTrajectory,
    "circular": CircularTrajectory,
    "sinusoidal": SinusoidalTrajectory,
    "random_walk": RandomWalkTrajectory,
}


def _make_trajectory(
    path_type: str,
    path_params: dict[str, Any],
) -> TargetTrajectory:
    # build a trajectory from config
    cls = _TRAJECTORY_REGISTRY.get(path_type)
    if cls is None:
        raise ValueError(
            "Unknown path_type: %r. Options: %s"
            % (path_type, sorted(_TRAJECTORY_REGISTRY))
        )
    return cls(**path_params)


# -- moving-target following (R9 P1) ----------------------------------------

class MovingTargetFollowing(Task):
    # R9: follow a moving target along a trajectory

    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__(config)
        task_cfg = config.get("task", {}) or {}
        self.tracking_threshold: float = float(
            task_cfg.get("tracking_threshold", 1.5)
        )
        path_type = task_cfg.get("path_type", "straight")
        path_params = task_cfg.get("path_params", {}) or {}
        self.trajectory = _make_trajectory(path_type, path_params)
        self.ic: dict[str, Any] = (
            task_cfg.get("initial_conditions", {}) or {}
        )

    def sample_initial_conditions(
        self, rng: random.Random | None = None
    ) -> dict[str, Any]:
        if rng is None:
            rng = random.Random()
        # robot starts at a random position near the target's t=0 location
        t0_pos = self.trajectory.position_at(0)
        offset_range = float(self.ic.get("robot_offset_range", 3.0))
        angle = rng.uniform(0, 2 * math.pi)
        dist = rng.uniform(1.0, offset_range)
        z = float(self.ic.get("robot_z", 0.0))
        yaw = rng.uniform(0, 2 * math.pi)
        robot_pose = {
            "position": {
                "x": t0_pos["x"] + dist * math.cos(angle),
                "y": t0_pos["y"] + dist * math.sin(angle),
                "z": z,
            },
            "orientation_quat": {
                "w": math.cos(yaw / 2),
                "x": 0.0,
                "y": 0.0,
                "z": math.sin(yaw / 2),
            },
        }
        target_pose = {
            "position": t0_pos,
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
        rho, _ = _planar_range_bearing(rp, tp)
        return rho <= self.tracking_threshold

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
        tp = gt.get("target_pose")
        if rp is None or tp is None:
            return {
                "tracking_error_m": float("nan"),
                "bearing_deg": float("nan"),
                "target_velocity_mps": float("nan"),
            }
        rho, beta = _planar_range_bearing(rp, tp)
        # approximate target velocity from last two positions
        if self._step >= 1:
            prev = self.trajectory.position_at(self._step - 1)
            curr = self.trajectory.position_at(self._step)
            dx = curr["x"] - prev["x"]
            dy = curr["y"] - prev["y"]
            vel = math.sqrt(dx * dx + dy * dy)
        else:
            vel = 0.0
        return {
            "tracking_error_m": round(rho, 4),
            "bearing_deg": round(beta, 2),
            "target_velocity_mps": round(vel, 4),
        }

    def step(self, ground_truth: dict[str, Any]) -> dict[str, Any]:
        # advance target along trajectory and return task info
        self._step += 1
        # compute new target position
        new_pos = self.trajectory.position_at(self._step)
        target_pose = {
            "position": new_pos,
            "orientation_quat": {
                "w": 1.0, "x": 0.0, "y": 0.0, "z": 0.0
            },
        }
        # update ground truth so coordinates are correct
        ground_truth["target_pose"] = target_pose
        coords = self.task_coordinates(ground_truth)
        success = self.is_success(ground_truth)
        terminated, reason = self.is_terminated(ground_truth)
        return {
            "task_step": self._step,
            "task_coordinates": coords,
            "is_success": success,
            "is_terminated": terminated,
            "termination_reason": reason,
            "target_pose_update": target_pose,
        }

    def reset(self) -> None:
        super().reset()
        # re-seed random walk trajectory if applicable
        if isinstance(self.trajectory, RandomWalkTrajectory):
            self.trajectory._positions = [
                dict(self.trajectory._positions[0])
            ]
            self.trajectory._rng = random.Random(
                self.trajectory._rng.getstate()[1][0]
            )


# -- path following (R9 P1) -------------------------------------------------

def _point_to_segment_projection(
    px: float, py: float,
    ax: float, ay: float,
    bx: float, by: float,
) -> tuple[float, float, float]:
    # project point P onto segment AB; returns (distance, fraction, _)
    abx = bx - ax
    aby = by - ay
    seg_len_sq = abx * abx + aby * aby
    if seg_len_sq < 1e-12:
        # degenerate segment
        dx = px - ax
        dy = py - ay
        return math.sqrt(dx * dx + dy * dy), 0.0, 0.0
    t = ((px - ax) * abx + (py - ay) * aby) / seg_len_sq
    t = max(0.0, min(1.0, t))
    cx = ax + t * abx
    cy = ay + t * aby
    dx = px - cx
    dy = py - cy
    return math.sqrt(dx * dx + dy * dy), t, 0.0


class PathFollowing(Task):
    # R9: follow a geometric path defined by waypoints

    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__(config)
        task_cfg = config.get("task", {}) or {}
        wps = task_cfg.get("waypoints", None)
        if wps is None or len(wps) < 2:
            raise ValueError(
                "PathFollowing requires at least 2 waypoints in task.waypoints"
            )
        self.waypoints: list[dict[str, float]] = [
            {"x": float(w["x"]), "y": float(w["y"])} for w in wps
        ]
        # precompute cumulative segment lengths for along-track fraction
        self._seg_lengths: list[float] = []
        self._total_length: float = 0.0
        for i in range(len(self.waypoints) - 1):
            a = self.waypoints[i]
            b = self.waypoints[i + 1]
            dx = b["x"] - a["x"]
            dy = b["y"] - a["y"]
            seg_len = math.sqrt(dx * dx + dy * dy)
            self._seg_lengths.append(seg_len)
            self._total_length += seg_len
        self.ic: dict[str, Any] = (
            task_cfg.get("initial_conditions", {}) or {}
        )

    def sample_initial_conditions(
        self, rng: random.Random | None = None
    ) -> dict[str, Any]:
        # robot starts near the first waypoint, facing toward second
        w0 = self.waypoints[0]
        w1 = self.waypoints[1]
        heading = math.atan2(
            w1["y"] - w0["y"], w1["x"] - w0["x"]
        )
        z = float(self.ic.get("robot_z", 0.0))
        robot_pose = {
            "position": {"x": w0["x"], "y": w0["y"], "z": z},
            "orientation_quat": {
                "w": math.cos(heading / 2),
                "x": 0.0,
                "y": 0.0,
                "z": math.sin(heading / 2),
            },
        }
        return {"robot_pose": robot_pose, "target_pose": None}

    def is_success(self, gt: dict[str, Any]) -> bool:
        coords = self.task_coordinates(gt)
        return coords.get("along_track_fraction", 0.0) >= 1.0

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
        if rp is None:
            return {
                "cross_track_m": float("nan"),
                "heading_error_deg": float("nan"),
                "along_track_fraction": float("nan"),
            }
        pos = rp["position"]
        px, py = pos["x"], pos["y"]

        # find the nearest segment and project
        best_dist = float("inf")
        best_seg = 0
        best_t = 0.0
        for i in range(len(self.waypoints) - 1):
            a = self.waypoints[i]
            b = self.waypoints[i + 1]
            dist, t, _ = _point_to_segment_projection(
                px, py, a["x"], a["y"], b["x"], b["y"]
            )
            if dist < best_dist:
                best_dist = dist
                best_seg = i
                best_t = t

        # along-track fraction: cumulative length up to best_seg + fraction
        cum = sum(self._seg_lengths[:best_seg])
        cum += best_t * self._seg_lengths[best_seg]
        along_frac = cum / self._total_length if self._total_length > 0 else 0.0

        # heading error: angle between robot heading and segment direction
        a = self.waypoints[best_seg]
        b = self.waypoints[best_seg + 1]
        seg_heading = math.atan2(
            b["y"] - a["y"], b["x"] - a["x"]
        )
        robot_yaw = _yaw_from_quat(rp["orientation_quat"])
        heading_err = seg_heading - robot_yaw
        heading_err = (heading_err + math.pi) % (2 * math.pi) - math.pi

        return {
            "cross_track_m": round(best_dist, 4),
            "heading_error_deg": round(math.degrees(heading_err), 2),
            "along_track_fraction": round(along_frac, 4),
        }


# -- factory -----------------------------------------------------------------

_TASK_REGISTRY: dict[str, type[Task]] = {
    "visual_approach": VisualApproach,
    "station_keeping": StationKeeping,
    "moving_target_following": MovingTargetFollowing,
    "path_following": PathFollowing,
}


def make_task(config: dict[str, Any]) -> Task | None:
    # create a task from config, or None if no task is configured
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
