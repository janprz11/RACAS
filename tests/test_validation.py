# -*- coding: ascii -*-
"""Tests for validation.py -- R19 validation checks."""

import json
import math
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from study.validation import (
    validate_all,
    validate_completeness,
    validate_determinism,
    validate_readout_vs_sampling,
    validate_schema,
    validate_schema_records,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _valid_step_record(step: int = 1, prompt_hash: str = "abc123") -> dict:
    """Build a minimal valid step record."""
    return {
        "schema_version": "1.0",
        "type": "step",
        "run_id": "test_run",
        "step": step,
        "wall_time_start": 1000.0,
        "wall_time_end": 1001.0,
        "wall_time_s": 1.0,
        "latencies": {},
        "token_counts": {},
        "ground_truth": {
            "robot_pose": None,
            "target_pose": None,
            "landmark_poses": None,
        },
        "agent_inputs": {
            "proprioceptive_state": "x=0 y=0",
            "visual_query": "What do you see?",
            "image_refs": [],
            "monitor_descriptions": ["I see a target."],
            "previous_reasoning": "(none yet)",
            "rendered_history": "1. Reset position.",
            "rendered_registry": "No landmarks.",
            "registry_version": 0,
        },
        "agent_outputs": {
            "raw_responses": {"controller": "<result>move_forward</result>"},
            "think_content": "I should move.",
            "parsed_action": "move_forward",
            "action_distribution": None,
            "parse_status": "ok",
        },
        "state": {
            "registry_snapshot": {"landmarks": {}, "relations": []},
            "curator_delta": None,
            "curator_merge_result": None,
        },
        "execution": {
            "hal_command": "move_forward",
            "before_pose": None,
            "after_pose": None,
        },
        "events": {"perturbations": []},
        "system_prompt_hash": prompt_hash,
        "action_history": [{"step": 0, "command": "reset", "result": None}],
    }


def _valid_episode_summary() -> dict:
    return {
        "schema_version": "1.0",
        "type": "episode_summary",
        "run_id": "test_run",
        "outcome": "completed",
        "termination_reason": "goal",
        "steps": 5,
        "censored": False,
        "initial_state": {},
        "wall_time": 1010.0,
    }


def _write_jsonl(path: str, records: list[dict]) -> None:
    with open(path, "w") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")


# ---------------------------------------------------------------------------
# Tests: schema validation
# ---------------------------------------------------------------------------

class TestValidateSchema(unittest.TestCase):

    def test_valid_records(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            records = [
                _valid_step_record(step=1),
                _valid_step_record(step=2),
                _valid_episode_summary(),
            ]
            _write_jsonl(os.path.join(tmpdir, "steps.jsonl"), records)
            issues = validate_schema(tmpdir)
            self.assertEqual(issues, [])

    def test_missing_agent_outputs(self):
        rec = _valid_step_record()
        del rec["agent_outputs"]
        issues = validate_schema_records([rec])
        fields = [i["field"] for i in issues]
        self.assertIn("agent_outputs", fields)

    def test_missing_agent_inputs(self):
        rec = _valid_step_record()
        del rec["agent_inputs"]
        issues = validate_schema_records([rec])
        fields = [i["field"] for i in issues]
        self.assertIn("agent_inputs", fields)

    def test_wrong_schema_version(self):
        rec = _valid_step_record()
        rec["schema_version"] = "2.0"
        issues = validate_schema_records([rec])
        fields = [i["field"] for i in issues]
        self.assertIn("schema_version", fields)

    def test_missing_top_level_field(self):
        rec = _valid_step_record()
        del rec["wall_time_s"]
        issues = validate_schema_records([rec])
        fields = [i["field"] for i in issues]
        self.assertIn("wall_time_s", fields)

    def test_invalid_json(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "steps.jsonl")
            with open(path, "w") as f:
                f.write("not valid json\n")
            issues = validate_schema(tmpdir)
            self.assertEqual(len(issues), 1)
            self.assertIn("Invalid JSON", issues[0]["issue"])


class TestValidateSchemaFields(unittest.TestCase):

    def test_missing_parsed_action(self):
        rec = _valid_step_record()
        del rec["agent_outputs"]["parsed_action"]
        issues = validate_schema_records([rec])
        fields = [i["field"] for i in issues]
        self.assertIn("agent_outputs.parsed_action", fields)

    def test_missing_parse_status(self):
        rec = _valid_step_record()
        del rec["agent_outputs"]["parse_status"]
        issues = validate_schema_records([rec])
        fields = [i["field"] for i in issues]
        self.assertIn("agent_outputs.parse_status", fields)

    def test_missing_previous_reasoning(self):
        rec = _valid_step_record()
        del rec["agent_inputs"]["previous_reasoning"]
        issues = validate_schema_records([rec])
        fields = [i["field"] for i in issues]
        self.assertIn("agent_inputs.previous_reasoning", fields)

    def test_missing_registry_version(self):
        rec = _valid_step_record()
        del rec["agent_inputs"]["registry_version"]
        issues = validate_schema_records([rec])
        fields = [i["field"] for i in issues]
        self.assertIn("agent_inputs.registry_version", fields)


class TestValidateEpisodeSummary(unittest.TestCase):

    def test_valid(self):
        issues = validate_schema_records([_valid_episode_summary()])
        self.assertEqual(issues, [])

    def test_missing_outcome(self):
        rec = _valid_episode_summary()
        del rec["outcome"]
        issues = validate_schema_records([rec])
        fields = [i["field"] for i in issues]
        self.assertIn("outcome", fields)

    def test_missing_censored(self):
        rec = _valid_episode_summary()
        del rec["censored"]
        issues = validate_schema_records([rec])
        fields = [i["field"] for i in issues]
        self.assertIn("censored", fields)


# ---------------------------------------------------------------------------
# Tests: completeness validation
# ---------------------------------------------------------------------------

class TestValidateCompleteness(unittest.TestCase):

    def test_complete_record(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            records = [_valid_step_record(step=1)]
            _write_jsonl(os.path.join(tmpdir, "steps.jsonl"), records)
            issues = validate_completeness(tmpdir)
            self.assertEqual(issues, [])

    def test_missing_system_prompt_hash(self):
        rec = _valid_step_record()
        del rec["system_prompt_hash"]
        with tempfile.TemporaryDirectory() as tmpdir:
            _write_jsonl(os.path.join(tmpdir, "steps.jsonl"), [rec])
            issues = validate_completeness(tmpdir)
            fields = [i["field"] for i in issues]
            self.assertIn("system_prompt_hash", fields)

    def test_missing_action_history(self):
        rec = _valid_step_record()
        del rec["action_history"]
        with tempfile.TemporaryDirectory() as tmpdir:
            _write_jsonl(os.path.join(tmpdir, "steps.jsonl"), [rec])
            issues = validate_completeness(tmpdir)
            fields = [i["field"] for i in issues]
            self.assertIn("action_history", fields)

    def test_missing_registry_snapshot(self):
        rec = _valid_step_record()
        del rec["state"]["registry_snapshot"]
        with tempfile.TemporaryDirectory() as tmpdir:
            _write_jsonl(os.path.join(tmpdir, "steps.jsonl"), [rec])
            issues = validate_completeness(tmpdir)
            fields = [i["field"] for i in issues]
            self.assertIn("state.registry_snapshot", fields)

    def test_missing_rendered_history(self):
        rec = _valid_step_record()
        del rec["agent_inputs"]["rendered_history"]
        with tempfile.TemporaryDirectory() as tmpdir:
            _write_jsonl(os.path.join(tmpdir, "steps.jsonl"), [rec])
            issues = validate_completeness(tmpdir)
            fields = [i["field"] for i in issues]
            self.assertIn("agent_inputs.rendered_history", fields)

    def test_episode_summary_skipped(self):
        """Episode summaries are not checked for completeness."""
        with tempfile.TemporaryDirectory() as tmpdir:
            records = [_valid_step_record(), _valid_episode_summary()]
            _write_jsonl(os.path.join(tmpdir, "steps.jsonl"), records)
            issues = validate_completeness(tmpdir)
            self.assertEqual(issues, [])


# ---------------------------------------------------------------------------
# Tests: readout vs sampling
# ---------------------------------------------------------------------------

class TestValidateReadoutVsSampling(unittest.TestCase):

    def test_identical_distributions(self):
        actions = ["move_forward", "rotate_left"]
        readouts = [{"move_forward": 0.5, "rotate_left": 0.5}] * 10
        samples = ["move_forward"] * 5 + ["rotate_left"] * 5
        result = validate_readout_vs_sampling(readouts, samples, actions)
        self.assertAlmostEqual(result["total_variation"], 0.0, places=4)
        self.assertTrue(result["passed"])

    def test_divergent_distributions(self):
        actions = ["move_forward", "rotate_left"]
        readouts = [{"move_forward": 1.0, "rotate_left": 0.0}] * 10
        samples = ["rotate_left"] * 10
        result = validate_readout_vs_sampling(readouts, samples, actions)
        self.assertAlmostEqual(result["total_variation"], 1.0, places=4)
        self.assertFalse(result["passed"])

    def test_threshold(self):
        actions = ["a", "b"]
        readouts = [{"a": 0.6, "b": 0.4}] * 10
        samples = ["a"] * 5 + ["b"] * 5
        result = validate_readout_vs_sampling(
            readouts, samples, actions, tv_threshold=0.2
        )
        # TV = 0.5 * (|0.6-0.5| + |0.4-0.5|) = 0.1
        self.assertAlmostEqual(result["total_variation"], 0.1, places=4)
        self.assertTrue(result["passed"])

    def test_empty_samples(self):
        actions = ["a", "b"]
        readouts = [{"a": 0.5, "b": 0.5}]
        result = validate_readout_vs_sampling(readouts, [], actions)
        self.assertEqual(result["n_samples"], 0)
        # empirical is all zeros, TV = 0.5
        self.assertAlmostEqual(result["total_variation"], 0.5, places=4)

    def test_kl_divergence_positive(self):
        actions = ["a", "b"]
        readouts = [{"a": 0.7, "b": 0.3}]
        samples = ["a"] * 3 + ["b"] * 7
        result = validate_readout_vs_sampling(readouts, samples, actions)
        self.assertGreater(result["kl_divergence"], 0.0)

    def test_per_action_discrepancy(self):
        actions = ["a", "b", "c"]
        readouts = [{"a": 0.5, "b": 0.3, "c": 0.2}]
        samples = ["a"] * 5 + ["b"] * 3 + ["c"] * 2
        result = validate_readout_vs_sampling(readouts, samples, actions)
        for action in actions:
            self.assertIn(action, result["per_action_discrepancy"])
            self.assertAlmostEqual(
                result["per_action_discrepancy"][action], 0.0, places=4
            )


# ---------------------------------------------------------------------------
# Tests: determinism
# ---------------------------------------------------------------------------

class TestValidateDeterminism(unittest.TestCase):

    def test_matching_hashes(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            dir_a = os.path.join(tmpdir, "run_a")
            dir_b = os.path.join(tmpdir, "run_b")
            os.makedirs(dir_a)
            os.makedirs(dir_b)

            records = [
                _valid_step_record(step=1, prompt_hash="hash1"),
                _valid_step_record(step=2, prompt_hash="hash2"),
            ]
            _write_jsonl(os.path.join(dir_a, "steps.jsonl"), records)
            _write_jsonl(os.path.join(dir_b, "steps.jsonl"), records)

            issues = validate_determinism(dir_a, dir_b)
            self.assertEqual(issues, [])

    def test_mismatched_hashes(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            dir_a = os.path.join(tmpdir, "run_a")
            dir_b = os.path.join(tmpdir, "run_b")
            os.makedirs(dir_a)
            os.makedirs(dir_b)

            records_a = [
                _valid_step_record(step=1, prompt_hash="hash_a"),
            ]
            records_b = [
                _valid_step_record(step=1, prompt_hash="hash_b"),
            ]
            _write_jsonl(os.path.join(dir_a, "steps.jsonl"), records_a)
            _write_jsonl(os.path.join(dir_b, "steps.jsonl"), records_b)

            issues = validate_determinism(dir_a, dir_b)
            self.assertEqual(len(issues), 1)
            self.assertEqual(issues[0]["step"], 1)
            self.assertEqual(issues[0]["hash_a"], "hash_a")
            self.assertEqual(issues[0]["hash_b"], "hash_b")

    def test_different_step_counts(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            dir_a = os.path.join(tmpdir, "run_a")
            dir_b = os.path.join(tmpdir, "run_b")
            os.makedirs(dir_a)
            os.makedirs(dir_b)

            _write_jsonl(
                os.path.join(dir_a, "steps.jsonl"),
                [_valid_step_record(step=1), _valid_step_record(step=2)],
            )
            _write_jsonl(
                os.path.join(dir_b, "steps.jsonl"),
                [_valid_step_record(step=1)],
            )

            issues = validate_determinism(dir_a, dir_b)
            # At least the step count mismatch
            self.assertTrue(len(issues) >= 1)
            self.assertIn("Step count mismatch", issues[0]["issue"])


# ---------------------------------------------------------------------------
# Tests: validate_all
# ---------------------------------------------------------------------------

class TestValidateAll(unittest.TestCase):

    def test_all_valid(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            records = [
                _valid_step_record(step=1),
                _valid_episode_summary(),
            ]
            _write_jsonl(os.path.join(tmpdir, "steps.jsonl"), records)
            result = validate_all(tmpdir)
            self.assertTrue(result["passed"])
            self.assertEqual(result["n_schema_issues"], 0)
            self.assertEqual(result["n_completeness_issues"], 0)

    def test_with_issues(self):
        rec = _valid_step_record()
        del rec["system_prompt_hash"]
        del rec["agent_outputs"]["parse_status"]
        with tempfile.TemporaryDirectory() as tmpdir:
            _write_jsonl(os.path.join(tmpdir, "steps.jsonl"), [rec])
            result = validate_all(tmpdir)
            self.assertFalse(result["passed"])
            self.assertGreater(result["n_schema_issues"], 0)
            self.assertGreater(result["n_completeness_issues"], 0)


if __name__ == "__main__":
    unittest.main()
