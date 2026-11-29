# -*- coding: ascii -*-
"""Tests for tasks.py -- Task abstractions (R9)."""

import math
import os
import random
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tasks import (
    CircularTrajectory,
    MovingTargetFollowing,
    PathFollowing,
    RandomWalkTrajectory,
    SinusoidalTrajectory,
    StationKeeping,
    StraightTrajectory,
    Task,
    VisualApproach,
    _make_trajectory,
    _planar_range_bearing,
    _point_to_segment_projection,
    _yaw_from_quat,
    make_task,
)


def _pose(x, y, z=0.0, yaw_deg=0.0):
    """Build a pose dict with given position and yaw."""
    yaw = math.radians(yaw_deg)
    return {
        "position": {"x": x, "y": y, "z": z},
        "orientation_quat": {
            "w": math.cos(yaw / 2),
            "x": 0.0,
            "y": 0.0,
            "z": math.sin(yaw / 2),
        },
    }


def _gt(robot_pose, target_pose=None):
    """Build a minimal ground-truth dict."""
    return {
        "robot_pose": robot_pose,
        "target_pose": target_pose,
    }


class TestYawFromQuat(unittest.TestCase):

    def test_zero_yaw(self):
        q = {"w": 1.0, "x": 0.0, "y": 0.0, "z": 0.0}
        self.assertAlmostEqual(_yaw_from_quat(q), 0.0, places=6)

    def test_90_deg(self):
        yaw = math.pi / 2
        q = {"w": math.cos(yaw / 2), "x": 0.0, "y": 0.0, "z": math.sin(yaw / 2)}
        self.assertAlmostEqual(_yaw_from_quat(q), math.pi / 2, places=6)

    def test_180_deg(self):
        yaw = math.pi
        q = {"w": math.cos(yaw / 2), "x": 0.0, "y": 0.0, "z": math.sin(yaw / 2)}
        self.assertAlmostEqual(abs(_yaw_from_quat(q)), math.pi, places=6)


class TestPlanarRangeBearing(unittest.TestCase):

    def test_target_ahead(self):
        robot = _pose(0, 0, yaw_deg=0)  # facing +x
        target = _pose(3, 0)
        rho, beta = _planar_range_bearing(robot, target)
        self.assertAlmostEqual(rho, 3.0, places=4)
        self.assertAlmostEqual(beta, 0.0, places=2)

    def test_target_left(self):
        robot = _pose(0, 0, yaw_deg=0)  # facing +x
        target = _pose(0, 3)  # directly left (+y is left in z-up)
        rho, beta = _planar_range_bearing(robot, target)
        self.assertAlmostEqual(rho, 3.0, places=4)
        self.assertAlmostEqual(beta, 90.0, places=2)

    def test_target_behind(self):
        robot = _pose(0, 0, yaw_deg=0)
        target = _pose(-3, 0)
        rho, beta = _planar_range_bearing(robot, target)
        self.assertAlmostEqual(rho, 3.0, places=4)
        self.assertAlmostEqual(abs(beta), 180.0, places=2)

    def test_diagonal(self):
        robot = _pose(0, 0, yaw_deg=0)
        target = _pose(1, 1)
        rho, beta = _planar_range_bearing(robot, target)
        self.assertAlmostEqual(rho, math.sqrt(2), places=4)
        self.assertAlmostEqual(beta, 45.0, places=2)


class TestVisualApproach(unittest.TestCase):

    def _make_task(self, **overrides):
        cfg = {
            "task": {
                "type": "visual_approach",
                "goal_distance": 1.0,
                "require_bearing": False,
                "bearing_threshold_deg": 30.0,
                "task_step_budget": 10,
                "initial_conditions": {
                    "robot_x_min": -2.0,
                    "robot_x_max": 2.0,
                    "robot_y_min": -2.0,
                    "robot_y_max": 2.0,
                    "robot_z": 0.0,
                },
            }
        }
        cfg["task"].update(overrides)
        return VisualApproach(cfg)

    def test_success_within_distance(self):
        t = self._make_task(goal_distance=2.0)
        gt = _gt(_pose(0.5, 0), _pose(0, 0))
        self.assertTrue(t.is_success(gt))

    def test_failure_too_far(self):
        t = self._make_task(goal_distance=1.0)
        gt = _gt(_pose(5, 0), _pose(0, 0))
        self.assertFalse(t.is_success(gt))

    def test_success_with_bearing(self):
        t = self._make_task(
            goal_distance=2.0, require_bearing=True, bearing_threshold_deg=45.0
        )
        # robot at (0.5, 0) facing target at (0, 0) -- bearing ~180 deg
        gt = _gt(_pose(0.5, 0, yaw_deg=0), _pose(0, 0))
        # target is behind (-x direction), bearing ~180 -- should fail
        self.assertFalse(t.is_success(gt))

    def test_success_bearing_ok(self):
        t = self._make_task(
            goal_distance=2.0, require_bearing=True, bearing_threshold_deg=45.0
        )
        # robot facing target: at (0.5, 0) facing -x (180 deg)
        gt = _gt(_pose(0.5, 0, yaw_deg=180), _pose(0, 0))
        self.assertTrue(t.is_success(gt))

    def test_termination_goal(self):
        t = self._make_task(goal_distance=2.0, task_step_budget=100)
        t._step = 1
        gt = _gt(_pose(0.5, 0), _pose(0, 0))
        done, reason = t.is_terminated(gt)
        self.assertTrue(done)
        self.assertEqual(reason, "goal")

    def test_termination_budget(self):
        t = self._make_task(goal_distance=0.1, task_step_budget=5)
        t._step = 5
        gt = _gt(_pose(5, 0), _pose(0, 0))
        done, reason = t.is_terminated(gt)
        self.assertTrue(done)
        self.assertEqual(reason, "budget")

    def test_not_terminated(self):
        t = self._make_task(goal_distance=1.0, task_step_budget=100)
        t._step = 3
        gt = _gt(_pose(5, 0), _pose(0, 0))
        done, reason = t.is_terminated(gt)
        self.assertFalse(done)
        self.assertEqual(reason, "")

    def test_task_coordinates(self):
        t = self._make_task()
        gt = _gt(_pose(3, 0, yaw_deg=0), _pose(0, 0))
        coords = t.task_coordinates(gt)
        self.assertIn("range_m", coords)
        self.assertIn("bearing_deg", coords)
        self.assertAlmostEqual(coords["range_m"], 3.0, places=3)

    def test_step_returns_info(self):
        t = self._make_task(goal_distance=2.0, task_step_budget=100)
        gt = _gt(_pose(0.5, 0), _pose(0, 0))
        info = t.step(gt)
        self.assertEqual(info["task_step"], 1)
        self.assertIn("task_coordinates", info)
        self.assertTrue(info["is_success"])
        self.assertTrue(info["is_terminated"])
        self.assertEqual(info["termination_reason"], "goal")

    def test_sample_ic_deterministic(self):
        t = self._make_task()
        ic1 = t.sample_initial_conditions(rng=random.Random(42))
        ic2 = t.sample_initial_conditions(rng=random.Random(42))
        self.assertEqual(
            ic1["robot_pose"]["position"]["x"],
            ic2["robot_pose"]["position"]["x"],
        )

    def test_sample_ic_has_required_keys(self):
        t = self._make_task()
        ic = t.sample_initial_conditions(rng=random.Random(0))
        self.assertIn("robot_pose", ic)
        self.assertIn("target_pose", ic)
        self.assertIn("position", ic["robot_pose"])
        self.assertIn("orientation_quat", ic["robot_pose"])

    def test_reset(self):
        t = self._make_task()
        gt = _gt(_pose(5, 0), _pose(0, 0))
        t.step(gt)
        t.step(gt)
        self.assertEqual(t._step, 2)
        t.reset()
        self.assertEqual(t._step, 0)

    def test_none_poses_handled(self):
        t = self._make_task()
        gt = _gt(None, None)
        self.assertFalse(t.is_success(gt))
        coords = t.task_coordinates(gt)
        self.assertTrue(math.isnan(coords["range_m"]))


class TestStationKeeping(unittest.TestCase):

    def _make_task(self, **overrides):
        cfg = {
            "task": {
                "type": "station_keeping",
                "task_step_budget": 50,
                "setpoint": {"x": 1.0, "y": 2.0, "z": 0.0},
                "deviation_threshold": 0.5,
            }
        }
        cfg["task"].update(overrides)
        return StationKeeping(cfg)

    def test_deviation_at_setpoint(self):
        t = self._make_task()
        gt = _gt(_pose(1.0, 2.0))
        coords = t.task_coordinates(gt)
        self.assertAlmostEqual(coords["deviation_m"], 0.0, places=4)

    def test_deviation_away(self):
        t = self._make_task()
        gt = _gt(_pose(4.0, 6.0))  # 3^2 + 4^2 = 25, sqrt = 5
        coords = t.task_coordinates(gt)
        self.assertAlmostEqual(coords["deviation_m"], 5.0, places=4)

    def test_terminates_at_budget(self):
        t = self._make_task(task_step_budget=10)
        t._step = 10
        gt = _gt(_pose(1.0, 2.0))
        done, reason = t.is_terminated(gt)
        self.assertTrue(done)
        self.assertEqual(reason, "budget")

    def test_not_terminated_early(self):
        t = self._make_task(task_step_budget=10)
        t._step = 5
        gt = _gt(_pose(1.0, 2.0))
        done, reason = t.is_terminated(gt)
        self.assertFalse(done)

    def test_sample_ic_at_setpoint(self):
        t = self._make_task()
        ic = t.sample_initial_conditions()
        self.assertAlmostEqual(ic["robot_pose"]["position"]["x"], 1.0)
        self.assertAlmostEqual(ic["robot_pose"]["position"]["y"], 2.0)
        self.assertIsNone(ic["target_pose"])

    def test_default_setpoint(self):
        cfg = {"task": {"type": "station_keeping", "task_step_budget": 10}}
        t = StationKeeping(cfg)
        self.assertEqual(t.setpoint, {"x": 0.0, "y": 0.0, "z": 0.0})


# ---------------------------------------------------------------------------
# Tests: target trajectories (R9 P1)
# ---------------------------------------------------------------------------

class TestStraightTrajectory(unittest.TestCase):

    def test_position_at_zero(self):
        traj = StraightTrajectory(
            start={"x": 1.0, "y": 2.0, "z": 0.0},
            velocity_per_step={"x": 0.5, "y": -0.1},
        )
        pos = traj.position_at(0)
        self.assertAlmostEqual(pos["x"], 1.0)
        self.assertAlmostEqual(pos["y"], 2.0)

    def test_position_at_t(self):
        traj = StraightTrajectory(
            start={"x": 0.0, "y": 0.0},
            velocity_per_step={"x": 1.0, "y": 0.5},
        )
        pos = traj.position_at(10)
        self.assertAlmostEqual(pos["x"], 10.0)
        self.assertAlmostEqual(pos["y"], 5.0)


class TestCircularTrajectory(unittest.TestCase):

    def test_position_at_zero(self):
        traj = CircularTrajectory(
            center={"x": 0.0, "y": 0.0},
            radius=3.0,
            angular_speed_per_step=math.pi / 4,
        )
        pos = traj.position_at(0)
        self.assertAlmostEqual(pos["x"], 3.0, places=6)
        self.assertAlmostEqual(pos["y"], 0.0, places=6)

    def test_quarter_turn(self):
        traj = CircularTrajectory(
            center={"x": 0.0, "y": 0.0},
            radius=2.0,
            angular_speed_per_step=math.pi / 2,
        )
        pos = traj.position_at(1)
        self.assertAlmostEqual(pos["x"], 0.0, places=6)
        self.assertAlmostEqual(pos["y"], 2.0, places=6)

    def test_full_revolution(self):
        omega = math.pi / 4  # 8 steps for full revolution
        traj = CircularTrajectory(
            center={"x": 1.0, "y": 1.0},
            radius=1.0,
            angular_speed_per_step=omega,
        )
        pos = traj.position_at(8)
        self.assertAlmostEqual(pos["x"], 2.0, places=5)
        self.assertAlmostEqual(pos["y"], 1.0, places=5)


class TestSinusoidalTrajectory(unittest.TestCase):

    def test_origin(self):
        traj = SinusoidalTrajectory(
            origin={"x": 0.0, "y": 0.0},
            amplitude=1.0,
            frequency_per_step=0.1,
            heading_deg=0.0,
        )
        pos = traj.position_at(0)
        self.assertAlmostEqual(pos["x"], 0.0)
        self.assertAlmostEqual(pos["y"], 0.0)

    def test_moves_forward(self):
        traj = SinusoidalTrajectory(
            origin={"x": 0.0, "y": 0.0},
            amplitude=1.0,
            frequency_per_step=0.1,
            heading_deg=0.0,
        )
        pos = traj.position_at(5)
        # should have moved forward in x
        self.assertGreater(pos["x"], 0.0)


class TestRandomWalkTrajectory(unittest.TestCase):

    def test_starts_at_origin(self):
        traj = RandomWalkTrajectory(
            origin={"x": 1.0, "y": 2.0}, step_size=0.5, seed=42
        )
        pos = traj.position_at(0)
        self.assertAlmostEqual(pos["x"], 1.0)
        self.assertAlmostEqual(pos["y"], 2.0)

    def test_deterministic(self):
        traj1 = RandomWalkTrajectory(
            origin={"x": 0.0, "y": 0.0}, step_size=1.0, seed=123
        )
        traj2 = RandomWalkTrajectory(
            origin={"x": 0.0, "y": 0.0}, step_size=1.0, seed=123
        )
        for t in range(10):
            p1 = traj1.position_at(t)
            p2 = traj2.position_at(t)
            self.assertAlmostEqual(p1["x"], p2["x"])
            self.assertAlmostEqual(p1["y"], p2["y"])

    def test_step_distance(self):
        traj = RandomWalkTrajectory(
            origin={"x": 0.0, "y": 0.0}, step_size=2.0, seed=0
        )
        p0 = traj.position_at(0)
        p1 = traj.position_at(1)
        dx = p1["x"] - p0["x"]
        dy = p1["y"] - p0["y"]
        dist = math.sqrt(dx * dx + dy * dy)
        self.assertAlmostEqual(dist, 2.0, places=6)


class TestMakeTrajectory(unittest.TestCase):

    def test_straight(self):
        t = _make_trajectory("straight", {
            "start": {"x": 0, "y": 0},
            "velocity_per_step": {"x": 1, "y": 0},
        })
        self.assertIsInstance(t, StraightTrajectory)

    def test_circular(self):
        t = _make_trajectory("circular", {
            "center": {"x": 0, "y": 0},
            "radius": 1.0,
            "angular_speed_per_step": 0.1,
        })
        self.assertIsInstance(t, CircularTrajectory)

    def test_unknown_raises(self):
        with self.assertRaises(ValueError):
            _make_trajectory("unknown", {})


# ---------------------------------------------------------------------------
# Tests: MovingTargetFollowing (R9 P1)
# ---------------------------------------------------------------------------

class TestMovingTargetFollowing(unittest.TestCase):

    def _make_task(self, **overrides):
        cfg = {
            "task": {
                "type": "moving_target_following",
                "task_step_budget": 20,
                "tracking_threshold": 1.5,
                "path_type": "straight",
                "path_params": {
                    "start": {"x": 0.0, "y": 0.0},
                    "velocity_per_step": {"x": 0.5, "y": 0.0},
                },
            }
        }
        cfg["task"].update(overrides)
        return MovingTargetFollowing(cfg)

    def test_step_returns_target_pose_update(self):
        t = self._make_task()
        gt = _gt(_pose(0, 0), _pose(0, 0))
        info = t.step(gt)
        self.assertIn("target_pose_update", info)
        self.assertIn("position", info["target_pose_update"])

    def test_target_moves_along_trajectory(self):
        t = self._make_task()
        gt = _gt(_pose(0, 0), _pose(0, 0))
        info1 = t.step(gt)
        tp1 = info1["target_pose_update"]["position"]
        info2 = t.step(gt)
        tp2 = info2["target_pose_update"]["position"]
        # straight trajectory at 0.5 x/step
        self.assertAlmostEqual(tp1["x"], 0.5)
        self.assertAlmostEqual(tp2["x"], 1.0)

    def test_tracking_error_computed(self):
        t = self._make_task()
        gt = _gt(_pose(0, 0, yaw_deg=0), _pose(0, 0))
        info = t.step(gt)
        coords = info["task_coordinates"]
        self.assertIn("tracking_error_m", coords)
        self.assertIn("bearing_deg", coords)
        self.assertIn("target_velocity_mps", coords)

    def test_success_when_close(self):
        t = self._make_task(tracking_threshold=5.0)
        gt = _gt(_pose(0.3, 0), _pose(0, 0))
        info = t.step(gt)
        self.assertTrue(info["is_success"])

    def test_failure_when_far(self):
        t = self._make_task(tracking_threshold=0.1)
        gt = _gt(_pose(10, 0), _pose(0, 0))
        info = t.step(gt)
        self.assertFalse(info["is_success"])

    def test_terminates_at_budget(self):
        t = self._make_task(task_step_budget=3)
        gt = _gt(_pose(10, 0), _pose(0, 0))
        for _ in range(3):
            info = t.step(gt)
        self.assertTrue(info["is_terminated"])
        self.assertEqual(info["termination_reason"], "budget")

    def test_sample_ic(self):
        t = self._make_task()
        ic = t.sample_initial_conditions(rng=random.Random(42))
        self.assertIn("robot_pose", ic)
        self.assertIn("target_pose", ic)
        # target should be at trajectory t=0
        self.assertAlmostEqual(ic["target_pose"]["position"]["x"], 0.0)

    def test_velocity_mps(self):
        t = self._make_task()
        gt = _gt(_pose(0, 0), _pose(0, 0))
        info = t.step(gt)
        # velocity at step 1 uses positions at step 0 and 1
        # step 0 -> (0, 0), step 1 -> (0.5, 0), so vel = 0.5
        self.assertAlmostEqual(
            info["task_coordinates"]["target_velocity_mps"], 0.5, places=3
        )


# ---------------------------------------------------------------------------
# Tests: PathFollowing (R9 P1)
# ---------------------------------------------------------------------------

class TestPointToSegmentProjection(unittest.TestCase):

    def test_point_on_segment(self):
        dist, t, _ = _point_to_segment_projection(
            0.5, 0.0, 0.0, 0.0, 1.0, 0.0
        )
        self.assertAlmostEqual(dist, 0.0, places=6)
        self.assertAlmostEqual(t, 0.5, places=6)

    def test_point_perpendicular(self):
        dist, t, _ = _point_to_segment_projection(
            0.5, 1.0, 0.0, 0.0, 1.0, 0.0
        )
        self.assertAlmostEqual(dist, 1.0, places=6)
        self.assertAlmostEqual(t, 0.5, places=6)

    def test_point_before_segment(self):
        dist, t, _ = _point_to_segment_projection(
            -1.0, 0.0, 0.0, 0.0, 1.0, 0.0
        )
        self.assertAlmostEqual(dist, 1.0, places=6)
        self.assertAlmostEqual(t, 0.0, places=6)

    def test_point_after_segment(self):
        dist, t, _ = _point_to_segment_projection(
            2.0, 0.0, 0.0, 0.0, 1.0, 0.0
        )
        self.assertAlmostEqual(dist, 1.0, places=6)
        self.assertAlmostEqual(t, 1.0, places=6)


class TestPathFollowing(unittest.TestCase):

    def _make_task(self, **overrides):
        cfg = {
            "task": {
                "type": "path_following",
                "task_step_budget": 50,
                "waypoints": [
                    {"x": 0.0, "y": 0.0},
                    {"x": 10.0, "y": 0.0},
                ],
            }
        }
        cfg["task"].update(overrides)
        return PathFollowing(cfg)

    def test_requires_waypoints(self):
        with self.assertRaises(ValueError):
            PathFollowing({"task": {"waypoints": None}})
        with self.assertRaises(ValueError):
            PathFollowing({"task": {"waypoints": [{"x": 0, "y": 0}]}})

    def test_on_path_zero_cross_track(self):
        t = self._make_task()
        gt = _gt(_pose(5, 0, yaw_deg=0))
        coords = t.task_coordinates(gt)
        self.assertAlmostEqual(coords["cross_track_m"], 0.0, places=4)

    def test_off_path_positive_cross_track(self):
        t = self._make_task()
        gt = _gt(_pose(5, 3, yaw_deg=0))
        coords = t.task_coordinates(gt)
        self.assertAlmostEqual(coords["cross_track_m"], 3.0, places=4)

    def test_along_track_fraction(self):
        t = self._make_task()
        # at x=5 on a path from (0,0) to (10,0), fraction = 0.5
        gt = _gt(_pose(5, 0, yaw_deg=0))
        coords = t.task_coordinates(gt)
        self.assertAlmostEqual(coords["along_track_fraction"], 0.5, places=4)

    def test_along_track_at_end(self):
        t = self._make_task()
        gt = _gt(_pose(10, 0, yaw_deg=0))
        coords = t.task_coordinates(gt)
        self.assertAlmostEqual(coords["along_track_fraction"], 1.0, places=4)

    def test_success_at_end(self):
        t = self._make_task()
        gt = _gt(_pose(10, 0, yaw_deg=0))
        self.assertTrue(t.is_success(gt))

    def test_not_success_midway(self):
        t = self._make_task()
        gt = _gt(_pose(5, 0, yaw_deg=0))
        self.assertFalse(t.is_success(gt))

    def test_heading_error_aligned(self):
        t = self._make_task()
        # path goes in +x direction, robot facing +x
        gt = _gt(_pose(5, 0, yaw_deg=0))
        coords = t.task_coordinates(gt)
        self.assertAlmostEqual(coords["heading_error_deg"], 0.0, places=2)

    def test_heading_error_perpendicular(self):
        t = self._make_task()
        # path goes in +x, robot facing +y (90 deg)
        gt = _gt(_pose(5, 0, yaw_deg=90))
        coords = t.task_coordinates(gt)
        self.assertAlmostEqual(abs(coords["heading_error_deg"]), 90.0, places=1)

    def test_multi_segment_path(self):
        t = self._make_task(waypoints=[
            {"x": 0.0, "y": 0.0},
            {"x": 5.0, "y": 0.0},
            {"x": 5.0, "y": 5.0},
        ])
        # at (5, 2.5) -- on the second segment, halfway
        gt = _gt(_pose(5, 2.5, yaw_deg=90))
        coords = t.task_coordinates(gt)
        self.assertAlmostEqual(coords["cross_track_m"], 0.0, places=4)
        # total length = 5 + 5 = 10, along = 5 + 2.5 = 7.5 -> 0.75
        self.assertAlmostEqual(coords["along_track_fraction"], 0.75, places=3)

    def test_sample_ic(self):
        t = self._make_task()
        ic = t.sample_initial_conditions()
        self.assertIn("robot_pose", ic)
        # robot starts at first waypoint
        self.assertAlmostEqual(ic["robot_pose"]["position"]["x"], 0.0)

    def test_terminates_at_budget(self):
        t = self._make_task(task_step_budget=5)
        t._step = 5
        gt = _gt(_pose(2, 0))
        done, reason = t.is_terminated(gt)
        self.assertTrue(done)
        self.assertEqual(reason, "budget")

    def test_none_pose_handled(self):
        t = self._make_task()
        gt = _gt(None)
        coords = t.task_coordinates(gt)
        self.assertTrue(math.isnan(coords["cross_track_m"]))


# ---------------------------------------------------------------------------
# Tests: make_task factory
# ---------------------------------------------------------------------------

class TestMakeTask(unittest.TestCase):

    def test_none_when_no_task(self):
        self.assertIsNone(make_task({}))
        self.assertIsNone(make_task({"task": {"type": None}}))

    def test_visual_approach(self):
        cfg = {"task": {"type": "visual_approach"}}
        t = make_task(cfg)
        self.assertIsInstance(t, VisualApproach)

    def test_station_keeping(self):
        cfg = {"task": {"type": "station_keeping"}}
        t = make_task(cfg)
        self.assertIsInstance(t, StationKeeping)

    def test_moving_target_following(self):
        cfg = {"task": {
            "type": "moving_target_following",
            "path_type": "straight",
            "path_params": {
                "start": {"x": 0, "y": 0},
                "velocity_per_step": {"x": 1, "y": 0},
            },
        }}
        t = make_task(cfg)
        self.assertIsInstance(t, MovingTargetFollowing)

    def test_path_following(self):
        cfg = {"task": {
            "type": "path_following",
            "waypoints": [{"x": 0, "y": 0}, {"x": 1, "y": 0}],
        }}
        t = make_task(cfg)
        self.assertIsInstance(t, PathFollowing)

    def test_unknown_type_raises(self):
        cfg = {"task": {"type": "nonexistent"}}
        with self.assertRaises(ValueError):
            make_task(cfg)


if __name__ == "__main__":
    unittest.main()
