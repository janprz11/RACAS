# -*- coding: ascii -*-
"""Tests for batch_runner.py -- R11a batched probing infrastructure."""

import json
import os
import sys
import tempfile
import unittest
from unittest.mock import MagicMock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from study.batch_runner import (
    BatchCall,
    BatchResult,
    JobQueue,
    report_throughput,
    run_batch,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_mock_vlm(responses=None):
    """Create a mock VLM that returns controlled responses.

    The mock supports _send_payload with return_token_counts=True,
    set_decoding_params, and _lock.
    """
    if responses is None:
        responses = ["<think>\nreasoning\n</think>\n<result>move_forward</result>"]

    call_count = [0]
    decoding_log = []

    def _send_payload(payload, max_new_tokens=256, prefill=False,
                      return_token_counts=False):
        idx = call_count[0] % len(responses)
        call_count[0] += 1
        resp = responses[idx]
        if return_token_counts:
            return resp, 100, len(resp)
        return resp

    vlm = MagicMock()
    vlm._send_payload = MagicMock(side_effect=_send_payload)
    vlm._lock = MagicMock()
    vlm._lock.__enter__ = MagicMock(return_value=None)
    vlm._lock.__exit__ = MagicMock(return_value=False)
    vlm._decoding_params = {}

    def _set_decoding(params):
        vlm._decoding_params = dict(params) if params else {}
        decoding_log.append(dict(params) if params else {})

    vlm.set_decoding_params = MagicMock(side_effect=_set_decoding)
    vlm._decoding_log = decoding_log

    return vlm


# ---------------------------------------------------------------------------
# Tests: run_batch
# ---------------------------------------------------------------------------

class TestRunBatch(unittest.TestCase):

    def test_basic(self):
        vlm = _make_mock_vlm(["resp_A", "resp_B", "resp_C"])
        calls = [
            BatchCall(payload=[{"role": "user", "content": "q1"}],
                      role="controller", metadata={"idx": 0}),
            BatchCall(payload=[{"role": "user", "content": "q2"}],
                      role="monitor", metadata={"idx": 1}),
            BatchCall(payload=[{"role": "user", "content": "q3"}],
                      role="curator", metadata={"idx": 2}),
        ]
        results = run_batch(vlm, calls)
        self.assertEqual(len(results), 3)
        self.assertEqual(results[0].response, "resp_A")
        self.assertEqual(results[1].response, "resp_B")
        self.assertEqual(results[2].response, "resp_C")
        self.assertEqual(results[0].call_index, 0)
        self.assertEqual(results[2].call_index, 2)
        self.assertEqual(results[0].metadata, {"idx": 0})
        # All should have positive latency
        for r in results:
            self.assertGreater(r.latency_s, 0)
            self.assertEqual(r.prompt_tokens, 100)

    def test_empty(self):
        vlm = _make_mock_vlm()
        results = run_batch(vlm, [])
        self.assertEqual(results, [])

    def test_decoding_overrides(self):
        vlm = _make_mock_vlm(["ok"])
        calls = [
            BatchCall(
                payload=[],
                role="controller",
                decoding_overrides={"temperature": 0.5, "top_p": 0.9},
            ),
        ]
        run_batch(vlm, calls)
        # set_decoding_params should have been called twice:
        # once to set overrides, once to restore
        self.assertEqual(vlm.set_decoding_params.call_count, 2)
        # First call: the override
        first_call_args = vlm.set_decoding_params.call_args_list[0][0][0]
        self.assertEqual(first_call_args["temperature"], 0.5)

    def test_progress_callback(self):
        vlm = _make_mock_vlm(["a", "b"])
        calls = [
            BatchCall(payload=[], role="controller"),
            BatchCall(payload=[], role="controller"),
        ]
        progress_log = []

        def cb(index, total, result):
            progress_log.append((index, total, result.response))

        run_batch(vlm, calls, progress_callback=cb)
        self.assertEqual(len(progress_log), 2)
        self.assertEqual(progress_log[0], (0, 2, "a"))
        self.assertEqual(progress_log[1], (1, 2, "b"))

    def test_prefill_passed_through(self):
        vlm = _make_mock_vlm(["ok"])
        calls = [
            BatchCall(payload=[], role="controller", prefill=True,
                      max_tokens=512),
        ]
        run_batch(vlm, calls)
        # Verify _send_payload was called with the right args
        call_kwargs = vlm._send_payload.call_args
        self.assertTrue(call_kwargs[1]["prefill"])
        self.assertEqual(call_kwargs[1]["max_new_tokens"], 512)


# ---------------------------------------------------------------------------
# Tests: JobQueue
# ---------------------------------------------------------------------------

class TestJobQueue(unittest.TestCase):

    def test_basic(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            q = JobQueue(tmpdir)
            self.assertFalse(q.is_completed("job_001"))
            q.mark_completed("job_001", {"steps": 10})
            self.assertTrue(q.is_completed("job_001"))
            self.assertFalse(q.is_completed("job_002"))
            self.assertEqual(q.completed_count(), 1)

    def test_resume_from_disk(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            q1 = JobQueue(tmpdir)
            q1.mark_completed("job_A")
            q1.mark_completed("job_B", {"note": "done"})

            # Create a new queue from the same directory
            q2 = JobQueue(tmpdir)
            self.assertTrue(q2.is_completed("job_A"))
            self.assertTrue(q2.is_completed("job_B"))
            self.assertFalse(q2.is_completed("job_C"))
            self.assertEqual(q2.completed_count(), 2)

    def test_skip_completed(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            q = JobQueue(tmpdir)
            q.mark_completed("job_1")
            q.mark_completed("job_3")

            all_jobs = ["job_1", "job_2", "job_3", "job_4"]
            pending = [j for j in all_jobs if not q.is_completed(j)]
            self.assertEqual(pending, ["job_2", "job_4"])

    def test_empty_dir(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            q = JobQueue(tmpdir)
            self.assertEqual(q.completed_count(), 0)

    def test_status_file_is_jsonl(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            q = JobQueue(tmpdir)
            q.mark_completed("j1", {"x": 1})
            q.mark_completed("j2", {"x": 2})

            status_file = os.path.join(tmpdir, "job_status.jsonl")
            with open(status_file) as f:
                lines = [json.loads(line) for line in f if line.strip()]
            self.assertEqual(len(lines), 2)
            self.assertEqual(lines[0]["job_id"], "j1")
            self.assertEqual(lines[1]["job_id"], "j2")
            self.assertEqual(lines[0]["status"], "completed")


# ---------------------------------------------------------------------------
# Tests: report_throughput
# ---------------------------------------------------------------------------

class TestReportThroughput(unittest.TestCase):

    def test_basic(self):
        results = [
            BatchResult("a", 100, 50, 10.0, 0),
            BatchResult("b", 100, 60, 12.0, 1),
            BatchResult("c", 100, 40, 8.0, 2),
        ]
        stats = report_throughput(results)
        self.assertEqual(stats["total_calls"], 3)
        self.assertAlmostEqual(stats["total_time_s"], 30.0)
        self.assertEqual(stats["total_tokens"], 150)
        self.assertAlmostEqual(stats["tokens_per_second"], 5.0)
        self.assertAlmostEqual(stats["calls_per_minute"], 6.0)

    def test_empty(self):
        stats = report_throughput([])
        self.assertEqual(stats["total_calls"], 0)
        self.assertEqual(stats["total_time_s"], 0.0)


if __name__ == "__main__":
    unittest.main()
