# -*- coding: ascii -*-
"""Tests for policy_probe.py -- R13 policy-probing mode."""

import json
import math
import os
import sys
import tempfile
import unittest
from unittest.mock import MagicMock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from study.policy_probe import (
    ProbePoint,
    _make_point_id,
    _pose_from_polar,
    make_probe_grid,
    run_probe,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_mock_mindstorm(action="move_forward"):
    """Create a mock Mindstorm that returns a fixed action."""
    ms = MagicMock()
    ms.default_query = "Navigate to the target."
    ms.last_interaction = {
        "query": "Navigate to the target.",
        "monitor_prompt": "What do you see?",
        "monitor_responses": ["cam_front: I see a target."],
        "thinking_content": "I should move forward.",
        "command": action,
        "parse_status": "ok",
        "previous_reasoning": "(none yet)",
        "registry_version": 0,
        "environment_memory": "Memory disabled.",
        "full_response": (
            "<think>\nI should move forward.\n</think>\n"
            "<result>move_forward</result>"
        ),
        "system_prompt_hash": "abc123",
        "action_distribution": None,
        "action_distribution_detail": None,
    }
    ms.__call__ = MagicMock(return_value=action)
    ms.reset_state = MagicMock()
    ms.set_simulation_images = MagicMock()
    ms._render_react_history = MagicMock(return_value="1. Reset position.")
    ms.pipeline = MagicMock()
    ms.pipeline.history = [
        {"role": "system", "content": "test"},
        {"role": "assistant", "content": "move_forward"},
    ]
    ms.close = MagicMock()
    return ms


def _sample_config(**overrides):
    """Minimal config for probe testing."""
    cfg = {
        "task": {
            "type": "visual_approach",
            "goal_distance": 1.0,
            "task_step_budget": 100,
            "initial_conditions": {
                "robot_x_min": -5.0,
                "robot_x_max": 5.0,
                "robot_y_min": -5.0,
                "robot_y_max": 5.0,
                "robot_z": 0.0,
            },
        },
        "probe": {
            "mode": "sample",
            "n_points": 5,
            "seed": 42,
            "n_controller_calls": 1,
            "use_r3_readout": False,
            "context": {},
        },
    }
    cfg.update(overrides)
    return cfg


# ---------------------------------------------------------------------------
# Tests: grid generation
# ---------------------------------------------------------------------------

class TestPoseFromPolar(unittest.TestCase):

    def test_basic(self):
        target = {"x": 0.0, "y": 0.0, "z": 0.0}
        pose = _pose_from_polar(5.0, 0.0, target)
        # robot should be 5m away from origin along x-axis
        self.assertAlmostEqual(pose["position"]["x"], -5.0, places=4)
        self.assertAlmostEqual(pose["position"]["y"], 0.0, places=4)

    def test_bearing_90(self):
        target = {"x": 0.0, "y": 0.0, "z": 0.0}
        pose = _pose_from_polar(3.0, 90.0, target)
        self.assertAlmostEqual(pose["position"]["x"], 0.0, places=4)
        self.assertAlmostEqual(pose["position"]["y"], -3.0, places=4)

    def test_has_orientation(self):
        target = {"x": 0.0, "y": 0.0, "z": 0.0}
        pose = _pose_from_polar(5.0, 45.0, target)
        q = pose["orientation_quat"]
        # quaternion should be valid (norm ~1)
        norm = math.sqrt(q["w"]**2 + q["x"]**2 + q["y"]**2 + q["z"]**2)
        self.assertAlmostEqual(norm, 1.0, places=6)


class TestMakeProbeGrid(unittest.TestCase):

    def test_sample_mode(self):
        cfg = _sample_config()
        points = make_probe_grid(cfg)
        self.assertEqual(len(points), 5)
        for pt in points:
            self.assertIn("x", pt.robot_pose["position"])
            self.assertIn("y", pt.robot_pose["position"])

    def test_sample_mode_deterministic(self):
        cfg = _sample_config()
        points1 = make_probe_grid(cfg)
        points2 = make_probe_grid(cfg)
        for p1, p2 in zip(points1, points2):
            self.assertEqual(
                p1.robot_pose["position"]["x"],
                p2.robot_pose["position"]["x"],
            )

    def test_grid_mode(self):
        cfg = _sample_config()
        cfg["probe"]["mode"] = "grid"
        cfg["probe"]["grid"] = {
            "range_min": 1.0,
            "range_max": 3.0,
            "range_steps": 3,
            "bearing_min": -90.0,
            "bearing_max": 90.0,
            "bearing_steps": 3,
        }
        points = make_probe_grid(cfg)
        # 3 ranges x 3 bearings = 9 points
        self.assertEqual(len(points), 9)

    def test_explicit_mode(self):
        cfg = _sample_config()
        cfg["probe"]["mode"] = "explicit"
        cfg["probe"]["points"] = [
            {
                "robot_pose": {
                    "position": {"x": 1.0, "y": 2.0, "z": 0.0},
                    "orientation_quat": {
                        "w": 1.0, "x": 0.0, "y": 0.0, "z": 0.0,
                    },
                },
            },
            {
                "robot_pose": {
                    "position": {"x": 3.0, "y": 4.0, "z": 0.0},
                    "orientation_quat": {
                        "w": 1.0, "x": 0.0, "y": 0.0, "z": 0.0,
                    },
                },
                "target_pose": {
                    "position": {"x": 0.0, "y": 0.0, "z": 0.0},
                    "orientation_quat": {
                        "w": 1.0, "x": 0.0, "y": 0.0, "z": 0.0,
                    },
                },
            },
        ]
        points = make_probe_grid(cfg)
        self.assertEqual(len(points), 2)
        self.assertAlmostEqual(points[0].robot_pose["position"]["x"], 1.0)
        self.assertIsNone(points[0].target_pose)
        self.assertIsNotNone(points[1].target_pose)

    def test_invalid_mode_raises(self):
        cfg = _sample_config()
        cfg["probe"]["mode"] = "nonexistent"
        with self.assertRaises(ValueError):
            make_probe_grid(cfg)

    def test_sample_without_task_raises(self):
        cfg = _sample_config()
        cfg["task"]["type"] = None
        with self.assertRaises(ValueError):
            make_probe_grid(cfg)

    def test_context_passed_through(self):
        cfg = _sample_config()
        cfg["probe"]["context"] = {
            "previous_reasoning": "I was going left.",
            "step": 5,
        }
        points = make_probe_grid(cfg)
        for pt in points:
            self.assertEqual(pt.previous_reasoning, "I was going left.")
            self.assertEqual(pt.step, 5)


class TestMakePointId(unittest.TestCase):

    def test_deterministic(self):
        cfg = _sample_config()
        id1 = _make_point_id(cfg, 0)
        id2 = _make_point_id(cfg, 0)
        self.assertEqual(id1, id2)

    def test_different_indices(self):
        cfg = _sample_config()
        id0 = _make_point_id(cfg, 0)
        id1 = _make_point_id(cfg, 1)
        self.assertNotEqual(id0, id1)

    def test_format(self):
        cfg = _sample_config()
        pid = _make_point_id(cfg, 42)
        self.assertTrue(pid.startswith("probe_"))
        self.assertTrue(pid.endswith("_0042"))


# ---------------------------------------------------------------------------
# Tests: run_probe
# ---------------------------------------------------------------------------

class TestRunProbe(unittest.TestCase):

    def test_basic(self):
        ms = _make_mock_mindstorm()
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = _sample_config()
            cfg["probe"]["n_points"] = 3
            cfg["probe"]["log_dir"] = tmpdir
            result = run_probe(cfg, ms, interface=None)
            self.assertEqual(result["points_completed"], 3)
            self.assertTrue(os.path.exists(
                os.path.join(tmpdir, "steps.jsonl")
            ))

    def test_resume_skips_completed(self):
        ms = _make_mock_mindstorm()
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = _sample_config()
            cfg["probe"]["n_points"] = 3
            cfg["probe"]["log_dir"] = tmpdir

            # first run
            run_probe(cfg, ms, interface=None)
            call_count_1 = ms.__call__.call_count

            # second run should skip all completed points
            ms2 = _make_mock_mindstorm()
            run_probe(cfg, ms2, interface=None)
            self.assertEqual(ms2.__call__.call_count, 0)

    def test_with_interface(self):
        ms = _make_mock_mindstorm()
        iface = MagicMock()
        iface.reset_state = MagicMock()
        iface.get_images = MagicMock(return_value={"cam": "img"})
        iface.get_ground_truth = MagicMock(return_value={
            "robot_pose": {"position": {"x": 0, "y": 0, "z": 0}},
            "target_pose": {"position": {"x": 1, "y": 1, "z": 0}},
        })

        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = _sample_config()
            cfg["probe"]["n_points"] = 2
            cfg["probe"]["log_dir"] = tmpdir
            result = run_probe(cfg, ms, interface=iface)
            self.assertEqual(result["points_completed"], 2)
            self.assertEqual(iface.reset_state.call_count, 2)
            self.assertEqual(iface.get_images.call_count, 2)

    def test_progress_callback(self):
        ms = _make_mock_mindstorm()
        log = []

        def cb(i, total, pid):
            log.append((i, total, pid))

        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = _sample_config()
            cfg["probe"]["n_points"] = 3
            cfg["probe"]["log_dir"] = tmpdir
            run_probe(cfg, ms, interface=None, progress_callback=cb)
            self.assertEqual(len(log), 3)

    def test_log_format(self):
        ms = _make_mock_mindstorm()
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = _sample_config()
            cfg["probe"]["n_points"] = 2
            cfg["probe"]["log_dir"] = tmpdir
            run_probe(cfg, ms, interface=None)

            jsonl_path = os.path.join(tmpdir, "steps.jsonl")
            with open(jsonl_path) as f:
                records = [json.loads(line) for line in f if line.strip()]

            # 2 step records + 1 summary
            self.assertEqual(len(records), 3)
            self.assertIn("point_id", records[0])
            self.assertEqual(records[2]["type"], "probe_summary")


if __name__ == "__main__":
    unittest.main()
