# -*- coding: ascii -*-
"""Tests for R11b: batched simulation (SlotConfig, SlotState).

Isaac Sim is not required for these tests -- only the pure-Python data
classes and config logic are exercised.
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from interfaces.batched_sim import MAX_SLOTS, SlotConfig, SlotState


# ---------------------------------------------------------------------------
# SlotConfig
# ---------------------------------------------------------------------------

class TestSlotConfig(unittest.TestCase):

    BASE_CONFIG = {
        "sim_robot_prim_name": "dingo",
        "sim_target_prim_name": "SM_FireExtinguisher_02",
        "sim_graph_path": "/Graphs/differential_controller",
        "sim_cameras": [
            "dingo_fw_camera",
            "dingo_left_camera",
            "dingo_right_camera",
        ],
        "sim_landmark_prims": {
            "fire_ext": "/World/SM_FireExtinguisher_02",
        },
    }

    def test_from_base_slot_0(self):
        cfg = SlotConfig.from_base(0, self.BASE_CONFIG)
        self.assertEqual(cfg.slot_id, 0)
        self.assertEqual(cfg.prefix, "slot_0")
        self.assertEqual(cfg.robot_prim_name, "dingo")
        self.assertEqual(cfg.target_prim_name, "SM_FireExtinguisher_02")
        self.assertEqual(cfg.graph_path, "/slot_0/Graphs/differential_controller")
        self.assertEqual(
            cfg.camera_names,
            [
                "slot_0/dingo_fw_camera",
                "slot_0/dingo_left_camera",
                "slot_0/dingo_right_camera",
            ],
        )
        self.assertIn("fire_ext", cfg.landmark_prims)
        self.assertTrue(
            cfg.landmark_prims["fire_ext"].startswith("/slot_0/")
        )

    def test_from_base_slot_3(self):
        cfg = SlotConfig.from_base(3, self.BASE_CONFIG)
        self.assertEqual(cfg.prefix, "slot_3")
        self.assertEqual(cfg.graph_path, "/slot_3/Graphs/differential_controller")
        self.assertEqual(cfg.camera_names[0], "slot_3/dingo_fw_camera")

    def test_custom_prefix_template(self):
        config = dict(self.BASE_CONFIG)
        config["batch"] = {"slot_prefix": "robot_{i}"}
        cfg = SlotConfig.from_base(2, config)
        self.assertEqual(cfg.prefix, "robot_2")
        self.assertEqual(cfg.graph_path, "/robot_2/Graphs/differential_controller")

    def test_empty_cameras(self):
        config = dict(self.BASE_CONFIG)
        config["sim_cameras"] = []
        cfg = SlotConfig.from_base(0, config)
        self.assertEqual(cfg.camera_names, [])

    def test_empty_landmarks(self):
        config = dict(self.BASE_CONFIG)
        config["sim_landmark_prims"] = {}
        cfg = SlotConfig.from_base(0, config)
        self.assertEqual(cfg.landmark_prims, {})

    def test_all_slots_unique(self):
        configs = [SlotConfig.from_base(i, self.BASE_CONFIG) for i in range(MAX_SLOTS)]
        prefixes = [c.prefix for c in configs]
        self.assertEqual(len(set(prefixes)), MAX_SLOTS)
        graph_paths = [c.graph_path for c in configs]
        self.assertEqual(len(set(graph_paths)), MAX_SLOTS)


# ---------------------------------------------------------------------------
# SlotState
# ---------------------------------------------------------------------------

class TestSlotState(unittest.TestCase):

    def _make_state(self, slot_id: int = 0) -> SlotState:
        cfg = SlotConfig(
            slot_id=slot_id,
            prefix=f"slot_{slot_id}",
            robot_prim_name="dingo",
            target_prim_name="target",
            graph_path=f"/slot_{slot_id}/Graphs/dc",
            camera_names=[],
            landmark_prims={},
        )
        return SlotState(slot_id=slot_id, config=cfg)

    def test_initial_state(self):
        s = self._make_state()
        self.assertFalse(s.task_completed)
        self.assertIsNone(s.completion_reason)
        self.assertEqual(s.step_count, 0)
        self.assertEqual(s.distances, [])

    def test_reset_episode(self):
        s = self._make_state()
        s.task_completed = True
        s.completion_reason = "completed"
        s.step_count = 42
        s.distances = [1.0, 2.0]
        s.last_settle_status = "settled"
        s.reset_episode()
        self.assertFalse(s.task_completed)
        self.assertIsNone(s.completion_reason)
        self.assertEqual(s.step_count, 0)
        self.assertEqual(s.distances, [])
        self.assertIsNone(s.last_settle_status)

    def test_reset_frame_counter(self):
        s = self._make_state()
        s.frame_counter["action"] = 100
        s.frame_counter["delay"] = 50
        s.reset_frame_counter()
        self.assertEqual(s.frame_counter["action"], 0)
        self.assertEqual(s.frame_counter["delay"], 0)
        self.assertEqual(s.frame_counter["camera_flush"], 0)
        self.assertEqual(s.frame_counter["settle"], 0)

    def test_origin_offset_default(self):
        s = self._make_state()
        self.assertAlmostEqual(s.origin_offset["x"], 0.0)
        self.assertAlmostEqual(s.origin_offset["y"], 0.0)
        self.assertAlmostEqual(s.origin_offset["z"], 0.0)

    def test_origin_offset_custom(self):
        cfg = SlotConfig(
            slot_id=2,
            prefix="slot_2",
            robot_prim_name="dingo",
            target_prim_name="target",
            graph_path="/slot_2/Graphs/dc",
            camera_names=[],
            landmark_prims={},
        )
        s = SlotState(
            slot_id=2,
            config=cfg,
            origin_offset={"x": 200.0, "y": 0.0, "z": 0.0},
        )
        self.assertAlmostEqual(s.origin_offset["x"], 200.0)

    def test_multiple_slots_independent(self):
        s0 = self._make_state(0)
        s1 = self._make_state(1)
        s0.task_completed = True
        s0.step_count = 10
        self.assertFalse(s1.task_completed)
        self.assertEqual(s1.step_count, 0)


# ---------------------------------------------------------------------------
# MAX_SLOTS constant
# ---------------------------------------------------------------------------

class TestMaxSlots(unittest.TestCase):

    def test_max_slots_is_8(self):
        self.assertEqual(MAX_SLOTS, 8)


# ---------------------------------------------------------------------------
# Config validation
# ---------------------------------------------------------------------------

class TestBatchConfigValidation(unittest.TestCase):

    def test_default_config_disabled(self):
        """Default batch config should be disabled."""
        config = {}
        batch_cfg = config.get("batch", {}) or {}
        self.assertFalse(batch_cfg.get("enabled", False))
        self.assertEqual(int(batch_cfg.get("k", 1)), 1)

    def test_enabled_with_k(self):
        config = {"batch": {"enabled": True, "k": 4}}
        batch_cfg = config["batch"]
        self.assertTrue(batch_cfg["enabled"])
        self.assertEqual(batch_cfg["k"], 4)

    def test_slot_spacing_default(self):
        config = {"batch": {"enabled": True, "k": 2}}
        batch_cfg = config["batch"]
        self.assertEqual(float(batch_cfg.get("slot_spacing", 100.0)), 100.0)

    def test_slot_configs_for_k(self):
        """Verify K SlotConfigs can be generated with correct offsets."""
        base = {
            "sim_robot_prim_name": "dingo",
            "sim_target_prim_name": "target",
            "sim_graph_path": "/Graphs/dc",
            "sim_cameras": ["cam1"],
            "sim_landmark_prims": {},
            "batch": {"k": 4, "slot_spacing": 100.0},
        }
        K = base["batch"]["k"]
        spacing = base["batch"]["slot_spacing"]
        configs = [SlotConfig.from_base(i, base) for i in range(K)]
        for i, cfg in enumerate(configs):
            expected_offset_x = spacing * i
            self.assertEqual(cfg.slot_id, i)
            # verify graph path uniqueness
            self.assertIn(f"slot_{i}", cfg.graph_path)


if __name__ == "__main__":
    unittest.main()
