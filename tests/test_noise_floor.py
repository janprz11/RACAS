# -*- coding: ascii -*-
"""Tests for noise_floor.py -- R15 noise-floor runner."""

import json
import math
import os
import sys
import tempfile
import unittest
from unittest.mock import MagicMock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from study.noise_floor import compute_variability, run_noise_floor


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_mock_mindstorm(actions=None):
    """Create a mock Mindstorm that cycles through actions."""
    if actions is None:
        actions = ["move_forward"]

    call_count = [0]

    def _call(query=None):
        idx = call_count[0] % len(actions)
        action = actions[idx]
        call_count[0] += 1
        ms.last_interaction = {
            "query": "Navigate to the target.",
            "monitor_prompt": "What do you see?",
            "monitor_responses": ["cam_front: I see a target."],
            "thinking_content": f"Reasoning for {action}.",
            "command": action,
            "parse_status": "ok",
            "previous_reasoning": "(none yet)",
            "registry_version": 0,
            "environment_memory": "Memory disabled.",
            "full_response": (
                f"<think>\nReasoning for {action}.\n</think>\n"
                f"<result>{action}</result>"
            ),
            "system_prompt_hash": "abc123",
            "action_distribution": None,
            "action_distribution_detail": None,
        }
        return action

    ms = MagicMock(side_effect=_call)
    ms.reset_state = MagicMock()
    ms.set_simulation_images = MagicMock()
    ms.pipeline = MagicMock()
    ms.pipeline.set_decoding_params = MagicMock()
    ms.close = MagicMock()
    return ms


def _sample_config(**overrides):
    """Minimal config for noise-floor testing."""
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
        "noise_floor": {
            "n_repetitions": 5,
            "freeze_monitors": False,
            "freeze_reasoning": False,
            "use_r3_readout": False,
            "source": "sample",
            "seed": 42,
        },
        "decoding": {},
    }
    cfg.update(overrides)
    return cfg


# ---------------------------------------------------------------------------
# Tests: compute_variability
# ---------------------------------------------------------------------------

class TestComputeVariability(unittest.TestCase):

    def test_empty(self):
        stats = compute_variability([])
        self.assertEqual(stats["n_repetitions"], 0)
        self.assertEqual(stats["action_entropy"], 0.0)

    def test_all_same_action(self):
        results = [
            {"action": "move_forward", "thinking_content": "go"},
            {"action": "move_forward", "thinking_content": "go"},
            {"action": "move_forward", "thinking_content": "go"},
        ]
        stats = compute_variability(results)
        self.assertEqual(stats["n_repetitions"], 3)
        self.assertEqual(stats["n_unique_actions"], 1)
        self.assertAlmostEqual(stats["action_entropy"], 0.0)
        self.assertEqual(stats["action_counts"]["move_forward"], 3)

    def test_mixed_actions(self):
        results = [
            {"action": "move_forward"},
            {"action": "rotate_left"},
            {"action": "move_forward"},
            {"action": "rotate_right"},
        ]
        stats = compute_variability(results)
        self.assertEqual(stats["n_unique_actions"], 3)
        self.assertGreater(stats["action_entropy"], 0.0)

    def test_unique_reasonings(self):
        results = [
            {"action": "a", "thinking_content": "reason A"},
            {"action": "a", "thinking_content": "reason B"},
            {"action": "a", "thinking_content": "reason A"},
        ]
        stats = compute_variability(results)
        self.assertEqual(stats["n_unique_reasonings"], 2)

    def test_with_distributions(self):
        results = [
            {
                "action": "a",
                "action_distribution": {"a": 0.7, "b": 0.3},
            },
            {
                "action": "a",
                "action_distribution": {"a": 0.5, "b": 0.5},
            },
        ]
        stats = compute_variability(results)
        self.assertIn("mean_distribution", stats)
        self.assertIn("distribution_variance", stats)
        self.assertAlmostEqual(stats["mean_distribution"]["a"], 0.6, places=5)
        self.assertAlmostEqual(stats["mean_distribution"]["b"], 0.4, places=5)
        # variance of [0.7, 0.5] = mean of squared diffs from 0.6
        # = ((0.1)^2 + (-0.1)^2) / 2 = 0.01
        self.assertAlmostEqual(
            stats["distribution_variance"]["a"], 0.01, places=6
        )

    def test_entropy_binary(self):
        # two equally likely actions: entropy = ln(2)
        results = [{"action": "a"}, {"action": "b"}]
        stats = compute_variability(results)
        self.assertAlmostEqual(
            stats["action_entropy"], math.log(2), places=5
        )


# ---------------------------------------------------------------------------
# Tests: run_noise_floor
# ---------------------------------------------------------------------------

class TestRunNoiseFloor(unittest.TestCase):

    def test_basic(self):
        ms = _make_mock_mindstorm(["move_forward"])
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = _sample_config()
            cfg["noise_floor"]["n_repetitions"] = 3
            cfg["noise_floor"]["log_dir"] = tmpdir
            result = run_noise_floor(cfg, ms, interface=None)
            self.assertEqual(len(result["raw_results"]), 3)
            self.assertIn("variability", result)
            self.assertEqual(
                result["variability"]["n_repetitions"], 3
            )

    def test_resume_skips_completed(self):
        ms = _make_mock_mindstorm(["move_forward"])
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = _sample_config()
            cfg["noise_floor"]["n_repetitions"] = 3
            cfg["noise_floor"]["log_dir"] = tmpdir
            run_noise_floor(cfg, ms, interface=None)

            # second run should skip all
            ms2 = _make_mock_mindstorm(["move_forward"])
            run_noise_floor(cfg, ms2, interface=None)
            self.assertEqual(ms2.call_count, 0)

    def test_decoding_seeds(self):
        ms = _make_mock_mindstorm(["move_forward"])
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = _sample_config()
            cfg["noise_floor"]["n_repetitions"] = 3
            cfg["noise_floor"]["log_dir"] = tmpdir
            result = run_noise_floor(cfg, ms, interface=None)

            # each rep should have a different decoding seed
            seeds = [r["decoding_seed"] for r in result["raw_results"]]
            self.assertEqual(len(set(seeds)), 3)

    def test_log_output(self):
        ms = _make_mock_mindstorm(["move_forward"])
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = _sample_config()
            cfg["noise_floor"]["n_repetitions"] = 2
            cfg["noise_floor"]["log_dir"] = tmpdir
            run_noise_floor(cfg, ms, interface=None)

            jsonl_path = os.path.join(tmpdir, "steps.jsonl")
            with open(jsonl_path) as f:
                records = [json.loads(line) for line in f if line.strip()]
            # 2 step records + 1 summary
            self.assertEqual(len(records), 3)
            self.assertEqual(records[2]["type"], "noise_floor_summary")

    def test_with_interface(self):
        ms = _make_mock_mindstorm(["move_forward"])
        iface = MagicMock()
        iface.reset_state = MagicMock()
        iface.get_images = MagicMock(return_value={"cam": "img"})

        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = _sample_config()
            cfg["noise_floor"]["n_repetitions"] = 2
            cfg["noise_floor"]["log_dir"] = tmpdir
            run_noise_floor(cfg, ms, interface=iface)
            # state reset once, images captured once
            self.assertEqual(iface.reset_state.call_count, 1)
            self.assertEqual(iface.get_images.call_count, 1)

    def test_invalid_source_raises(self):
        ms = _make_mock_mindstorm()
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = _sample_config()
            cfg["noise_floor"]["source"] = "nonexistent"
            cfg["noise_floor"]["log_dir"] = tmpdir
            with self.assertRaises(ValueError):
                run_noise_floor(cfg, ms, interface=None)

    def test_progress_callback(self):
        ms = _make_mock_mindstorm(["move_forward"])
        log = []

        def cb(i, total):
            log.append((i, total))

        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = _sample_config()
            cfg["noise_floor"]["n_repetitions"] = 3
            cfg["noise_floor"]["log_dir"] = tmpdir
            run_noise_floor(cfg, ms, interface=None, progress_callback=cb)
            self.assertEqual(len(log), 3)


if __name__ == "__main__":
    unittest.main()
