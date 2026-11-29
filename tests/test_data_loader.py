# -*- coding: ascii -*-
"""Tests for data_loader.py -- R17 data loader and derived quantities."""

import json
import math
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from study.data_loader import (
    _flatten_record,
    _match_landmarks,
    add_action_entropy,
    add_intended_action,
    add_observer_errors,
    add_reversal_flags,
    add_task_coordinates,
    enrich,
    load_run,
    load_runs,
)

import pandas as pd


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_step_record(
    run_id: str = "test_run",
    step: int = 0,
    action: str = "move_forward",
    robot_pose: dict | None = None,
    target_pose: dict | None = None,
    landmark_poses: dict | None = None,
    registry_snapshot: dict | None = None,
    action_distribution: dict | None = None,
    previous_reasoning: str | None = None,
    task_info: dict | None = None,
) -> dict:
    """Build a minimal step record dict."""
    record = {
        "schema_version": "1.0",
        "type": "step",
        "run_id": run_id,
        "step": step,
        "wall_time_start": 1000.0,
        "wall_time_end": 1001.0,
        "wall_time_s": 1.0,
        "latencies": {},
        "token_counts": {},
        "ground_truth": {
            "robot_pose": robot_pose,
            "robot_velocity": None,
            "settle_status": None,
            "target_pose": target_pose,
            "target_velocity": None,
            "landmark_poses": landmark_poses,
        },
        "agent_inputs": {
            "proprioceptive_state": None,
            "visual_query": "What do you see?",
            "image_refs": [],
            "monitor_descriptions": ["I see a target."],
            "previous_reasoning": previous_reasoning,
            "rendered_history": "1. Reset position.",
            "rendered_registry": "",
            "registry_version": 0,
        },
        "agent_outputs": {
            "raw_responses": {"controller": f"<result>{action}</result>"},
            "think_content": "I should move.",
            "parsed_action": action,
            "action_distribution": action_distribution,
            "parse_status": "ok",
        },
        "state": {
            "registry_snapshot": registry_snapshot,
            "curator_delta": None,
            "curator_merge_result": None,
            "curator_start_time": None,
            "curator_end_time": None,
        },
        "execution": {
            "hal_command": action,
            "action_magnitudes": None,
            "before_pose": robot_pose,
            "after_pose": robot_pose,
            "executed_result": None,
        },
        "events": {
            "perturbations": [],
        },
    }
    if task_info is not None:
        record["task"] = task_info
    return record


def _make_episode_summary(
    run_id: str = "test_run",
    steps: int = 10,
    outcome: str = "completed",
) -> dict:
    return {
        "schema_version": "1.0",
        "type": "episode_summary",
        "run_id": run_id,
        "outcome": outcome,
        "termination_reason": "goal",
        "steps": steps,
        "censored": False,
        "initial_state": {},
        "wall_time": 1010.0,
    }


def _pose(x: float, y: float, z: float = 0.0, yaw_deg: float = 0.0) -> dict:
    """Build a pose dict with position and orientation quaternion."""
    yaw_rad = math.radians(yaw_deg)
    return {
        "position": {"x": x, "y": y, "z": z},
        "orientation_quat": {
            "w": math.cos(yaw_rad / 2),
            "x": 0.0,
            "y": 0.0,
            "z": math.sin(yaw_rad / 2),
        },
    }


def _write_jsonl(path: str, records: list[dict]) -> None:
    with open(path, "w") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")


# ---------------------------------------------------------------------------
# Tests: flattening
# ---------------------------------------------------------------------------

class TestFlattenRecord(unittest.TestCase):

    def test_basic_flatten(self):
        rec = _make_step_record(action="rotate_left")
        flat = _flatten_record(rec)
        self.assertEqual(flat["action"], "rotate_left")
        self.assertEqual(flat["run_id"], "test_run")
        self.assertEqual(flat["step"], 0)
        self.assertEqual(flat["type"], "step")
        self.assertIsNone(flat["gt_robot_pose"])
        self.assertEqual(flat["parse_status"], "ok")

    def test_missing_section(self):
        rec = {"type": "step", "run_id": "r", "step": 0}
        flat = _flatten_record(rec)
        self.assertIsNone(flat.get("action"))
        self.assertIsNone(flat.get("gt_robot_pose"))

    def test_custom_fields_preserved(self):
        rec = _make_step_record()
        rec["system_prompt_hash"] = "abc123"
        rec["task"] = {"type": "visual_approach"}
        flat = _flatten_record(rec)
        self.assertEqual(flat["system_prompt_hash"], "abc123")
        self.assertEqual(flat["task"]["type"], "visual_approach")


# ---------------------------------------------------------------------------
# Tests: loading
# ---------------------------------------------------------------------------

class TestLoadRun(unittest.TestCase):

    def test_basic_load(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            records = [
                _make_step_record(step=0),
                _make_step_record(step=1),
                _make_step_record(step=2),
                _make_episode_summary(steps=3),
            ]
            _write_jsonl(os.path.join(tmpdir, "steps.jsonl"), records)

            steps, episodes, events = load_run(tmpdir)
            self.assertEqual(len(steps), 3)
            self.assertEqual(len(episodes), 1)
            self.assertEqual(episodes.iloc[0]["outcome"], "completed")

    def test_episode_column(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            records = [
                _make_step_record(step=0),
                _make_step_record(step=1),
                _make_episode_summary(steps=2),
                _make_step_record(step=0),
                _make_episode_summary(steps=1),
            ]
            _write_jsonl(os.path.join(tmpdir, "steps.jsonl"), records)

            steps, episodes, _ = load_run(tmpdir)
            self.assertEqual(len(steps), 3)
            self.assertEqual(len(episodes), 2)
            # First two steps: episode 0; third step: episode 1
            self.assertEqual(steps.iloc[0]["episode"], 0)
            self.assertEqual(steps.iloc[1]["episode"], 0)
            self.assertEqual(steps.iloc[2]["episode"], 1)

    def test_empty_log(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            _write_jsonl(os.path.join(tmpdir, "steps.jsonl"), [])
            steps, episodes, events = load_run(tmpdir)
            self.assertTrue(steps.empty)
            self.assertTrue(episodes.empty)

    def test_log_dir_column(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            records = [_make_step_record(), _make_episode_summary()]
            _write_jsonl(os.path.join(tmpdir, "steps.jsonl"), records)

            steps, episodes, _ = load_run(tmpdir)
            self.assertEqual(steps.iloc[0]["log_dir"], tmpdir)
            self.assertEqual(episodes.iloc[0]["log_dir"], tmpdir)


class TestLoadRuns(unittest.TestCase):

    def test_concatenation(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            dir1 = os.path.join(tmpdir, "run1")
            dir2 = os.path.join(tmpdir, "run2")
            os.makedirs(dir1)
            os.makedirs(dir2)

            _write_jsonl(
                os.path.join(dir1, "steps.jsonl"),
                [_make_step_record(run_id="r1"), _make_episode_summary(run_id="r1")],
            )
            _write_jsonl(
                os.path.join(dir2, "steps.jsonl"),
                [_make_step_record(run_id="r2"), _make_episode_summary(run_id="r2")],
            )

            steps, episodes, _ = load_runs([dir1, dir2])
            self.assertEqual(len(steps), 2)
            self.assertEqual(len(episodes), 2)
            self.assertIn(dir1, steps["log_dir"].tolist())
            self.assertIn(dir2, steps["log_dir"].tolist())


class TestLoadRunNoGroundTruth(unittest.TestCase):

    def test_no_ground_truth(self):
        rec = {
            "schema_version": "1.0",
            "type": "step",
            "run_id": "r",
            "step": 0,
            "wall_time_start": 0.0,
            "wall_time_end": 1.0,
            "wall_time_s": 1.0,
            "latencies": {},
            "token_counts": {},
            "agent_inputs": {
                "previous_reasoning": None,
                "registry_version": 0,
            },
            "agent_outputs": {
                "parsed_action": "move_forward",
                "action_distribution": None,
                "parse_status": "ok",
            },
            # No ground_truth section at all
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            _write_jsonl(os.path.join(tmpdir, "steps.jsonl"), [rec])
            steps, _, _ = load_run(tmpdir)
            self.assertEqual(len(steps), 1)
            self.assertIsNone(steps.iloc[0]["gt_robot_pose"])
            self.assertIsNone(steps.iloc[0]["gt_target_pose"])


# ---------------------------------------------------------------------------
# Tests: task coordinates
# ---------------------------------------------------------------------------

class TestTaskCoordinates(unittest.TestCase):

    def test_from_poses(self):
        robot = _pose(0.0, 0.0, yaw_deg=0.0)
        target = _pose(3.0, 4.0)
        rec = _make_step_record(robot_pose=robot, target_pose=target)

        with tempfile.TemporaryDirectory() as tmpdir:
            _write_jsonl(os.path.join(tmpdir, "steps.jsonl"), [rec])
            steps, _, _ = load_run(tmpdir)

        steps = add_task_coordinates(steps)
        self.assertAlmostEqual(steps.iloc[0]["range_m"], 5.0, places=4)
        self.assertFalse(math.isnan(steps.iloc[0]["bearing_deg"]))

    def test_from_task_field(self):
        rec = _make_step_record(
            task_info={"task_coordinates": {"range_m": 2.5, "bearing_deg": 30.0}}
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            _write_jsonl(os.path.join(tmpdir, "steps.jsonl"), [rec])
            steps, _, _ = load_run(tmpdir)

        steps = add_task_coordinates(steps)
        self.assertAlmostEqual(steps.iloc[0]["range_m"], 2.5)
        self.assertAlmostEqual(steps.iloc[0]["bearing_deg"], 30.0)

    def test_no_ground_truth_nan(self):
        rec = _make_step_record()  # no poses
        with tempfile.TemporaryDirectory() as tmpdir:
            _write_jsonl(os.path.join(tmpdir, "steps.jsonl"), [rec])
            steps, _, _ = load_run(tmpdir)

        steps = add_task_coordinates(steps)
        self.assertTrue(math.isnan(steps.iloc[0]["range_m"]))
        self.assertTrue(math.isnan(steps.iloc[0]["bearing_deg"]))


# ---------------------------------------------------------------------------
# Tests: observer errors
# ---------------------------------------------------------------------------

class TestObserverErrors(unittest.TestCase):

    def test_basic_matching(self):
        gt_landmarks = {
            "red_cone": {"x": 1.0, "y": 0.0, "z": 0.0},
            "blue_box": {"x": 0.0, "y": 1.0, "z": 0.0},
            "green_cylinder": {"x": 0.0, "y": 0.0, "z": 1.0},
        }
        registry = {
            "landmarks": {
                "red_cone": {"description": "A red cone", "sightings": 1},
                "blue_box": {"description": "A blue box", "sightings": 2},
                "ghost_object": {"description": "Something imaginary", "sightings": 1},
            },
            "relations": [],
        }
        rec = _make_step_record(
            landmark_poses=gt_landmarks,
            registry_snapshot=registry,
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            _write_jsonl(os.path.join(tmpdir, "steps.jsonl"), [rec])
            steps, _, _ = load_run(tmpdir)

        steps = add_observer_errors(steps)
        row = steps.iloc[0]
        self.assertEqual(row["registry_size"], 3)
        self.assertEqual(row["hallucinated_landmarks"], 1)  # ghost_object
        self.assertEqual(row["missed_landmarks"], 1)  # green_cylinder
        self.assertEqual(row["duplicated_landmarks"], 0)

    def test_no_ground_truth_nan(self):
        rec = _make_step_record()  # no landmark_poses or registry
        with tempfile.TemporaryDirectory() as tmpdir:
            _write_jsonl(os.path.join(tmpdir, "steps.jsonl"), [rec])
            steps, _, _ = load_run(tmpdir)

        steps = add_observer_errors(steps)
        self.assertTrue(math.isnan(steps.iloc[0]["registry_size"]))

    def test_explicit_mapping(self):
        gt_landmarks = {"SimCone_01": {"x": 1.0, "y": 0.0, "z": 0.0}}
        registry = {
            "landmarks": {"cone_near_wall": {"description": "cone", "sightings": 1}},
            "relations": [],
        }
        rec = _make_step_record(
            landmark_poses=gt_landmarks,
            registry_snapshot=registry,
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            _write_jsonl(os.path.join(tmpdir, "steps.jsonl"), [rec])
            steps, _, _ = load_run(tmpdir)

        # Without mapping: no match (slugs differ)
        steps_no_map = add_observer_errors(steps.copy())
        self.assertEqual(steps_no_map.iloc[0]["hallucinated_landmarks"], 1)
        self.assertEqual(steps_no_map.iloc[0]["missed_landmarks"], 1)

        # With explicit mapping
        steps_mapped = add_observer_errors(
            steps.copy(),
            gt_to_registry_map={"SimCone_01": "cone_near_wall"},
        )
        self.assertEqual(steps_mapped.iloc[0]["hallucinated_landmarks"], 0)
        self.assertEqual(steps_mapped.iloc[0]["missed_landmarks"], 0)


class TestMatchLandmarks(unittest.TestCase):

    def test_slug_matching(self):
        gt = {"Red Cone": {}, "Blue Box": {}}
        reg = {"red_cone": {}, "blue_box": {}, "yellow_star": {}}
        matched_gt, reg_to_gt = _match_landmarks(gt, reg)
        self.assertEqual(matched_gt, {"Red Cone", "Blue Box"})
        self.assertEqual(len(reg_to_gt), 2)
        self.assertNotIn("yellow_star", reg_to_gt)


# ---------------------------------------------------------------------------
# Tests: reversal flags
# ---------------------------------------------------------------------------

class TestReversalFlags(unittest.TestCase):

    def test_basic_reversals(self):
        actions = ["move_forward", "move_backward", "move_forward",
                    "move_backward", "rotate_left"]
        steps = pd.DataFrame({
            "action": actions,
            "episode": [0] * 5,
        })
        result = add_reversal_flags(steps)
        self.assertFalse(result.iloc[0]["reversal"])
        self.assertTrue(result.iloc[1]["reversal"])
        self.assertTrue(result.iloc[2]["reversal"])
        self.assertTrue(result.iloc[3]["reversal"])
        self.assertFalse(result.iloc[4]["reversal"])

    def test_abab_pattern(self):
        actions = ["move_forward", "move_backward", "move_forward",
                    "move_backward", "rotate_left"]
        steps = pd.DataFrame({
            "action": actions,
            "episode": [0] * 5,
        })
        result = add_reversal_flags(steps)
        self.assertTrue(result.iloc[0]["abab_member"])
        self.assertTrue(result.iloc[1]["abab_member"])
        self.assertTrue(result.iloc[2]["abab_member"])
        self.assertTrue(result.iloc[3]["abab_member"])
        self.assertFalse(result.iloc[4]["abab_member"])

    def test_episode_boundary(self):
        actions = ["move_forward", "move_backward", "move_forward", "move_backward"]
        steps = pd.DataFrame({
            "action": actions,
            "episode": [0, 0, 1, 1],
        })
        result = add_reversal_flags(steps)
        # Step 2 is episode boundary, no reversal
        self.assertFalse(result.iloc[2]["reversal"])
        # No ABAB across episodes
        self.assertFalse(result.iloc[0]["abab_member"])

    def test_empty_dataframe(self):
        steps = pd.DataFrame({"action": [], "episode": []})
        result = add_reversal_flags(steps)
        self.assertEqual(len(result), 0)


# ---------------------------------------------------------------------------
# Tests: action entropy
# ---------------------------------------------------------------------------

class TestActionEntropy(unittest.TestCase):

    def test_uniform_four(self):
        dist = {"a": 0.25, "b": 0.25, "c": 0.25, "d": 0.25}
        steps = pd.DataFrame({"action_distribution": [dist]})
        result = add_action_entropy(steps)
        self.assertAlmostEqual(
            result.iloc[0]["action_entropy"], math.log(4), places=5
        )

    def test_single_action(self):
        dist = {"move_forward": 1.0}
        steps = pd.DataFrame({"action_distribution": [dist]})
        result = add_action_entropy(steps)
        self.assertAlmostEqual(result.iloc[0]["action_entropy"], 0.0)

    def test_none_distribution(self):
        steps = pd.DataFrame({"action_distribution": [None]})
        result = add_action_entropy(steps)
        self.assertTrue(math.isnan(result.iloc[0]["action_entropy"]))

    def test_binary(self):
        dist = {"a": 0.5, "b": 0.5}
        steps = pd.DataFrame({"action_distribution": [dist]})
        result = add_action_entropy(steps)
        self.assertAlmostEqual(
            result.iloc[0]["action_entropy"], math.log(2), places=5
        )


# ---------------------------------------------------------------------------
# Tests: intended action
# ---------------------------------------------------------------------------

class TestIntendedAction(unittest.TestCase):

    def test_intent_phrase(self):
        steps = pd.DataFrame({
            "previous_reasoning": ["I should move_forward to approach the target."]
        })
        result = add_intended_action(steps)
        self.assertEqual(result.iloc[0]["intended_action"], "move_forward")

    def test_will_phrase(self):
        steps = pd.DataFrame({
            "previous_reasoning": ["I will rotate_left to get a better view."]
        })
        result = add_intended_action(steps)
        self.assertEqual(result.iloc[0]["intended_action"], "rotate_left")

    def test_no_intent(self):
        steps = pd.DataFrame({
            "previous_reasoning": ["The situation is unclear."]
        })
        result = add_intended_action(steps)
        self.assertIsNone(result.iloc[0]["intended_action"])

    def test_none_reasoning(self):
        steps = pd.DataFrame({"previous_reasoning": [None]})
        result = add_intended_action(steps)
        self.assertIsNone(result.iloc[0]["intended_action"])

    def test_fallback_mention(self):
        steps = pd.DataFrame({
            "previous_reasoning": ["move_backward is the right choice here."]
        })
        result = add_intended_action(steps)
        self.assertEqual(result.iloc[0]["intended_action"], "move_backward")


# ---------------------------------------------------------------------------
# Tests: enrich
# ---------------------------------------------------------------------------

class TestEnrich(unittest.TestCase):

    def test_all_columns_present(self):
        rec = _make_step_record(
            action="move_forward",
            robot_pose=_pose(0.0, 0.0),
            target_pose=_pose(3.0, 4.0),
            action_distribution={"move_forward": 0.8, "rotate_left": 0.2},
            previous_reasoning="I should move_forward.",
            registry_snapshot={"landmarks": {}, "relations": []},
            landmark_poses={},
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            _write_jsonl(os.path.join(tmpdir, "steps.jsonl"), [rec])
            steps, _, _ = load_run(tmpdir)

        result = enrich(steps)
        expected_cols = {
            "range_m", "bearing_deg",
            "registry_size", "hallucinated_landmarks",
            "missed_landmarks", "duplicated_landmarks",
            "reversal", "abab_member",
            "action_entropy",
            "intended_action",
        }
        for col in expected_cols:
            self.assertIn(col, result.columns, f"Missing column: {col}")


# ---------------------------------------------------------------------------
# Tests: events extraction
# ---------------------------------------------------------------------------

class TestEvents(unittest.TestCase):

    def test_no_events(self):
        rec = _make_step_record()
        with tempfile.TemporaryDirectory() as tmpdir:
            _write_jsonl(os.path.join(tmpdir, "steps.jsonl"), [rec])
            _, _, events = load_run(tmpdir)
        self.assertEqual(len(events), 0)
        self.assertIn("run_id", events.columns)

    def test_with_events(self):
        rec = _make_step_record()
        rec["events"]["perturbations"] = [
            {"type": "plant_displacement", "magnitude": 0.5},
            {"type": "sensor_noise", "magnitude": 0.1},
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            _write_jsonl(os.path.join(tmpdir, "steps.jsonl"), [rec])
            _, _, events = load_run(tmpdir)
        self.assertEqual(len(events), 2)
        self.assertEqual(events.iloc[0]["type"], "plant_displacement")


if __name__ == "__main__":
    unittest.main()
