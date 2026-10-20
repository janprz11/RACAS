# -*- coding: ascii -*-
"""Tests for tasks.py -- Task abstractions (R9)."""

import math
import os
import random
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tasks import (
    StationKeeping,
    Task,
    VisualApproach,
    _planar_range_bearing,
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

    def test_unknown_type_raises(self):
        cfg = {"task": {"type": "nonexistent"}}
        with self.assertRaises(ValueError):
            make_task(cfg)


if __name__ == "__main__":
    unittest.main()
