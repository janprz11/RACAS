# -*- coding: ascii -*-
"""Tests for step_log.py -- schema, StepRecord, StepLogger."""

import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from step_log import (
    SCHEMA_VERSION,
    EpisodeSummary,
    StepLogger,
    StepRecord,
    content_hash,
    validate_step_record,
)


class TestStepRecord(unittest.TestCase):

    def test_basic_fields(self):
        rec = StepRecord(run_id="test_001", step=5)
        data = rec.finalise()
        self.assertEqual(data["run_id"], "test_001")
        self.assertEqual(data["step"], 5)
        self.assertEqual(data["schema_version"], SCHEMA_VERSION)
        self.assertEqual(data["type"], "step")
        self.assertIn("wall_time_s", data)

    def test_timing(self):
        rec = StepRecord(run_id="t", step=0)
        rec.start_timer("controller")
        rec.stop_timer("controller")
        data = rec.finalise()
        self.assertIn("controller_s", data["latencies"])
        self.assertGreaterEqual(data["latencies"]["controller_s"], 0)

    def test_token_counts(self):
        rec = StepRecord(run_id="t", step=0)
        rec.record_tokens("controller", prompt=100, completion=50)
        data = rec.finalise()
        self.assertEqual(data["token_counts"]["controller"]["prompt_tokens"], 100)
        self.assertEqual(data["token_counts"]["controller"]["completion_tokens"], 50)

    def test_ground_truth(self):
        rec = StepRecord(run_id="t", step=0)
        rec.set_ground_truth(robot_pose={"x": 1.0, "y": 2.0})
        data = rec.finalise()
        self.assertEqual(data["ground_truth"]["robot_pose"]["x"], 1.0)

    def test_agent_inputs(self):
        rec = StepRecord(run_id="t", step=0)
        rec.set_agent_inputs(
            visual_query="What do you see?",
            registry_version=3,
        )
        data = rec.finalise()
        self.assertEqual(data["agent_inputs"]["visual_query"], "What do you see?")
        self.assertEqual(data["agent_inputs"]["registry_version"], 3)

    def test_agent_outputs(self):
        rec = StepRecord(run_id="t", step=0)
        rec.set_agent_outputs(
            parsed_action="move_forward",
            parse_status="ok",
        )
        data = rec.finalise()
        self.assertEqual(data["agent_outputs"]["parsed_action"], "move_forward")

    def test_set_arbitrary(self):
        rec = StepRecord(run_id="t", step=0)
        rec.set("custom_field", 42)
        data = rec.finalise()
        self.assertEqual(data["custom_field"], 42)


class TestEpisodeSummary(unittest.TestCase):

    def test_basic(self):
        s = EpisodeSummary(
            run_id="test_001",
            outcome="completed",
            termination_reason="goal",
            steps=50,
        )
        data = s.to_dict()
        self.assertEqual(data["type"], "episode_summary")
        self.assertEqual(data["run_id"], "test_001")
        self.assertEqual(data["outcome"], "completed")
        self.assertEqual(data["steps"], 50)
        self.assertFalse(data["censored"])

    def test_censored(self):
        s = EpisodeSummary(
            run_id="t", outcome="budget", termination_reason="budget",
            steps=100, censored=True,
        )
        self.assertTrue(s.to_dict()["censored"])


class TestStepLogger(unittest.TestCase):

    def test_write_and_read(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            sl = StepLogger(tmpdir, run_id="test_001")

            rec = StepRecord(run_id="test_001", step=0)
            rec.set_agent_outputs(parsed_action="move_forward", parse_status="ok")
            sl.write_step(rec)

            rec2 = StepRecord(run_id="test_001", step=1)
            rec2.set_agent_outputs(parsed_action="rotate_left", parse_status="ok")
            sl.write_step(rec2)

            summary = EpisodeSummary(
                run_id="test_001", outcome="completed",
                termination_reason="goal", steps=2,
            )
            sl.write_summary(summary)

            # read and verify
            with open(sl.jsonl_path) as f:
                lines = f.readlines()
            self.assertEqual(len(lines), 3)

            step0 = json.loads(lines[0])
            self.assertEqual(step0["step"], 0)
            self.assertEqual(step0["agent_outputs"]["parsed_action"], "move_forward")

            step1 = json.loads(lines[1])
            self.assertEqual(step1["step"], 1)

            summ = json.loads(lines[2])
            self.assertEqual(summ["type"], "episode_summary")


class TestValidation(unittest.TestCase):

    def test_valid_record(self):
        rec = StepRecord(run_id="t", step=0)
        data = rec.finalise()
        issues = validate_step_record(data)
        self.assertEqual(len(issues), 0)

    def test_missing_step(self):
        data = {"schema_version": SCHEMA_VERSION, "type": "step", "run_id": "t"}
        issues = validate_step_record(data)
        self.assertTrue(any("step" in i for i in issues))

    def test_wrong_version(self):
        data = {"schema_version": "0.0", "type": "step", "run_id": "t", "step": 0}
        issues = validate_step_record(data)
        self.assertTrue(any("version" in i for i in issues))


class TestContentHash(unittest.TestCase):

    def test_deterministic(self):
        h1 = content_hash("hello")
        h2 = content_hash("hello")
        self.assertEqual(h1, h2)

    def test_differs(self):
        h1 = content_hash("hello")
        h2 = content_hash("world")
        self.assertNotEqual(h1, h2)


class TestParquetConsolidation(unittest.TestCase):

    def test_roundtrip(self):
        try:
            import pandas as pd
        except ImportError:
            self.skipTest("pandas not installed")
        try:
            import pyarrow  # noqa: F401
        except ImportError:
            self.skipTest("pyarrow not installed")

        from step_log import consolidate_to_parquet

        with tempfile.TemporaryDirectory() as tmpdir:
            sl = StepLogger(tmpdir, run_id="parquet_test")

            for i in range(3):
                rec = StepRecord("parquet_test", i)
                rec.set_agent_outputs(
                    parsed_action="move_forward", parse_status="ok"
                )
                sl.write_step(rec)

            summary = EpisodeSummary(
                "parquet_test", "completed", "goal", 3
            )
            sl.write_summary(summary)

            parquet_path = consolidate_to_parquet(sl.jsonl_path)
            self.assertTrue(os.path.exists(parquet_path))

            df = pd.read_parquet(parquet_path)
            self.assertEqual(len(df), 4)  # 3 steps + 1 summary
            self.assertEqual(
                df[df["type"] == "step"].shape[0], 3
            )
            self.assertEqual(
                df[df["type"] == "episode_summary"].shape[0], 1
            )


if __name__ == "__main__":
    unittest.main()
