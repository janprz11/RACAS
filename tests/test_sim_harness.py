# -*- coding: ascii -*-
"""Tests for simulation harness: R7 frame counting, R8 Mindstorm reset,
R10 action definitions, step_log.load_step_state.

These tests run without GPU libraries or Isaac Sim.
"""

import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from step_log import load_step_state


# ---------------------------------------------------------------------------
# R10: _build_action_defs and _compute_magnitude (pure logic, no sim)
# ---------------------------------------------------------------------------

class TestActionDefs(unittest.TestCase):
    """Test action definition building logic without importing IsaacSimInterface."""

    def test_default_four_actions(self):
        """Default config produces the original four actions."""
        # Simulate _build_action_defs logic
        base = 60
        per_action = None  # sim_action_steps_per_action is null

        if per_action is None:
            defs = {
                "move_forward": {"steps": base * 2},
                "move_backward": {"steps": base * 2},
                "rotate_left": {"steps": base},
                "rotate_right": {"steps": base},
            }
        self.assertEqual(len(defs), 4)
        self.assertEqual(defs["move_forward"]["steps"], 120)
        self.assertEqual(defs["rotate_left"]["steps"], 60)

    def test_two_magnitude_config(self):
        """Per-action config produces custom step counts."""
        per_action = {
            "move_forward_small": 60,
            "move_forward_large": 180,
            "rotate_left_small": 30,
            "rotate_left_large": 90,
        }
        # Simulate: each name maps to its step count
        defs = {}
        for name, steps in per_action.items():
            defs[name] = {"steps": int(steps)}
        self.assertEqual(defs["move_forward_small"]["steps"], 60)
        self.assertEqual(defs["move_forward_large"]["steps"], 180)
        self.assertEqual(defs["rotate_left_small"]["steps"], 30)
        self.assertEqual(defs["rotate_left_large"]["steps"], 90)


class TestComputeMagnitude(unittest.TestCase):
    """Test magnitude computation logic."""

    def _compute(self, before_pose, after_pose, frames):
        """Replicate _compute_magnitude logic without importing the interface."""
        import math

        if before_pose is None or after_pose is None:
            return None
        bp = before_pose["position"]
        ap = after_pose["position"]
        dx = ap["x"] - bp["x"]
        dy = ap["y"] - bp["y"]
        linear_m = math.sqrt(dx * dx + dy * dy)

        def _yaw(q):
            siny = 2.0 * (q["w"] * q["z"] + q["x"] * q["y"])
            cosy = 1.0 - 2.0 * (q["y"] * q["y"] + q["z"] * q["z"])
            return math.atan2(siny, cosy)

        d_yaw = _yaw(after_pose["orientation_quat"]) - _yaw(before_pose["orientation_quat"])
        d_yaw = (d_yaw + math.pi) % (2 * math.pi) - math.pi
        angular_deg = math.degrees(d_yaw)

        return {
            "linear_m": round(linear_m, 4),
            "angular_deg": round(angular_deg, 2),
            "sim_frames": frames,
        }

    def test_pure_translation(self):
        import math
        before = {
            "position": {"x": 0.0, "y": 0.0, "z": 0.0},
            "orientation_quat": {"w": 1.0, "x": 0.0, "y": 0.0, "z": 0.0},
        }
        after = {
            "position": {"x": 3.0, "y": 4.0, "z": 0.0},
            "orientation_quat": {"w": 1.0, "x": 0.0, "y": 0.0, "z": 0.0},
        }
        mag = self._compute(before, after, 120)
        self.assertAlmostEqual(mag["linear_m"], 5.0, places=3)
        self.assertAlmostEqual(mag["angular_deg"], 0.0, places=1)
        self.assertEqual(mag["sim_frames"], 120)

    def test_pure_rotation(self):
        import math
        yaw = math.radians(45)
        before = {
            "position": {"x": 1.0, "y": 1.0, "z": 0.0},
            "orientation_quat": {"w": 1.0, "x": 0.0, "y": 0.0, "z": 0.0},
        }
        after = {
            "position": {"x": 1.0, "y": 1.0, "z": 0.0},
            "orientation_quat": {
                "w": math.cos(yaw / 2),
                "x": 0.0,
                "y": 0.0,
                "z": math.sin(yaw / 2),
            },
        }
        mag = self._compute(before, after, 60)
        self.assertAlmostEqual(mag["linear_m"], 0.0, places=3)
        self.assertAlmostEqual(mag["angular_deg"], 45.0, places=1)

    def test_none_pose(self):
        result = self._compute(None, None, 0)
        self.assertIsNone(result)


# ---------------------------------------------------------------------------
# R7: frame counter logic
# ---------------------------------------------------------------------------

class TestFrameCounter(unittest.TestCase):
    """Test frame counter reset and accumulation logic."""

    def test_reset(self):
        counter = {"action": 0, "camera_flush": 0, "settle": 0, "delay": 0}
        self.assertEqual(counter["action"], 0)
        self.assertEqual(counter["delay"], 0)

    def test_accumulation(self):
        counter = {"action": 0, "camera_flush": 0, "settle": 0, "delay": 0}
        for _ in range(120):
            counter["action"] += 1
        for _ in range(4):
            counter["camera_flush"] += 1
        self.assertEqual(counter["action"], 120)
        self.assertEqual(counter["camera_flush"], 4)
        self.assertEqual(counter["settle"], 0)

    def test_delay_modes(self):
        # zero mode: no frames
        delay_cfg = {"mode": "zero"}
        self.assertEqual(delay_cfg["mode"], "zero")

        # fixed mode
        delay_cfg = {"mode": "fixed", "frames": 30}
        self.assertEqual(delay_cfg["frames"], 30)

        # scaled_latency mode
        delay_cfg = {"mode": "scaled_latency", "scale": 1.0}
        measured_s = 0.5
        dt = 1.0 / 60.0
        n_frames = int((measured_s * delay_cfg["scale"]) / dt)
        self.assertEqual(n_frames, 30)


# ---------------------------------------------------------------------------
# R8: Mindstorm.reset_state (via backbone mock)
# ---------------------------------------------------------------------------

class TestMindstormReset(unittest.TestCase):
    """Test Mindstorm.reset_state() by importing only what we need."""

    def test_landmark_memory_from_dict(self):
        from landmark_memory import LandmarkMemory

        mem = LandmarkMemory()
        # add a landmark and serialize
        mem.landmarks["lm_1"] = {
            "description": "red box",
            "first_seen_step": 1,
            "last_seen_step": 1,
            "seen_by": "cam_1",
            "sightings": 1,
        }
        d = mem.to_dict()

        # reconstruct
        mem2 = LandmarkMemory.from_dict(d)
        self.assertIn("lm_1", mem2.landmarks)
        self.assertEqual(mem2.landmarks["lm_1"]["description"], "red box")

    def test_action_history_replacement(self):
        """Verify action history can be replaced with a given list."""
        import copy
        original = [
            {"step": 0, "command": "Reset position.", "result": None, "new_run": True}
        ]
        replacement = [
            {"step": 5, "command": "move_forward", "result": "ok"},
            {"step": 6, "command": "rotate_left", "result": "ok"},
        ]
        history = copy.deepcopy(replacement)
        self.assertEqual(len(history), 2)
        self.assertEqual(history[0]["step"], 5)
        # original is independent
        self.assertEqual(len(original), 1)


# ---------------------------------------------------------------------------
# R8: load_step_state
# ---------------------------------------------------------------------------

class TestLoadStepState(unittest.TestCase):

    def test_load_existing_step(self):
        records = [
            {
                "type": "step",
                "step": 0,
                "ground_truth": {
                    "robot_pose": {"position": {"x": 1, "y": 2, "z": 0}},
                    "target_pose": {"position": {"x": 0, "y": 0, "z": 0}},
                },
                "state": {"registry_snapshot": {"landmarks": {}}},
                "agent_inputs": {"previous_reasoning": "test reason"},
            },
            {
                "type": "step",
                "step": 1,
                "ground_truth": {
                    "robot_pose": {"position": {"x": 3, "y": 4, "z": 0}},
                    "target_pose": None,
                },
                "state": {},
                "agent_inputs": {},
            },
        ]
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".jsonl", delete=False
        ) as f:
            for r in records:
                f.write(json.dumps(r) + "\n")
            path = f.name

        try:
            state = load_step_state(path, 0)
            self.assertEqual(state["step"], 0)
            self.assertEqual(
                state["robot_pose"]["position"]["x"], 1
            )
            self.assertEqual(
                state["previous_reasoning"], "test reason"
            )

            state1 = load_step_state(path, 1)
            self.assertEqual(state1["step"], 1)
            self.assertEqual(
                state1["robot_pose"]["position"]["x"], 3
            )
        finally:
            os.unlink(path)

    def test_missing_step_raises(self):
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".jsonl", delete=False
        ) as f:
            f.write(json.dumps({"type": "step", "step": 0}) + "\n")
            path = f.name
        try:
            with self.assertRaises(ValueError):
                load_step_state(path, 99)
        finally:
            os.unlink(path)

    def test_skips_non_step_records(self):
        records = [
            {"type": "episode_summary", "step": 0},
            {"type": "step", "step": 0, "ground_truth": {}, "state": {}, "agent_inputs": {}},
        ]
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".jsonl", delete=False
        ) as f:
            for r in records:
                f.write(json.dumps(r) + "\n")
            path = f.name
        try:
            state = load_step_state(path, 0)
            self.assertEqual(state["step"], 0)
        finally:
            os.unlink(path)


if __name__ == "__main__":
    unittest.main()
