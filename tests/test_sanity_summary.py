# -*- coding: ascii -*-
"""Tests for sanity_summary.py -- R18 sanity summaries."""

import math
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd

from study.sanity_summary import compute_summary, print_summary


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_episodes(
    n_success: int = 3,
    n_censored: int = 2,
    success_steps: int = 15,
    censored_steps: int = 100,
) -> pd.DataFrame:
    """Build a synthetic episodes DataFrame."""
    rows = []
    for i in range(n_success):
        rows.append({
            "run_id": f"run_{i}",
            "outcome": "completed",
            "termination_reason": "goal",
            "steps": success_steps,
            "censored": False,
        })
    for i in range(n_censored):
        rows.append({
            "run_id": f"run_{n_success + i}",
            "outcome": "timeout",
            "termination_reason": "budget",
            "steps": censored_steps,
            "censored": True,
        })
    return pd.DataFrame(rows)


def _make_steps(
    actions: list[str] | None = None,
    parse_statuses: list[str] | None = None,
    latencies: list[float] | None = None,
    n: int = 10,
) -> pd.DataFrame:
    """Build a synthetic steps DataFrame."""
    # Infer n from the first provided list
    if actions is not None:
        n = len(actions)
    elif parse_statuses is not None:
        n = len(parse_statuses)
    elif latencies is not None:
        n = len(latencies)
    if actions is None:
        actions = ["move_forward"] * n
    if parse_statuses is None:
        parse_statuses = ["ok"] * n
    if latencies is None:
        latencies = [1.0] * n

    return pd.DataFrame({
        "action": actions,
        "parse_status": parse_statuses,
        "wall_time_s": latencies,
        "episode": [0] * n,
        "token_counts": [
            {"controller": {"prompt_tokens": 100, "completion_tokens": 50}}
        ] * n,
    })


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestComputeSummary(unittest.TestCase):

    def test_basic_stats(self):
        episodes = _make_episodes(n_success=3, n_censored=2)
        steps = _make_steps()
        summary = compute_summary(steps, episodes)

        self.assertEqual(summary["n_episodes"], 5)
        self.assertEqual(summary["n_successes"], 3)
        self.assertEqual(summary["n_steps"], 10)
        self.assertIsInstance(summary["success_rate"], float)
        self.assertIsInstance(summary["reversal_rate"], float)

    def test_all_keys_present(self):
        episodes = _make_episodes()
        steps = _make_steps()
        summary = compute_summary(steps, episodes)

        expected_keys = {
            "n_episodes", "n_successes", "success_rate",
            "outcome_counts", "termination_counts", "censored_count",
            "hitting_time_mean", "hitting_time_median", "hitting_time_std",
            "hitting_time_q25", "hitting_time_q75",
            "hitting_time_success_mean", "hitting_time_censored_mean",
            "n_steps", "reversal_rate", "abab_rate",
            "parse_failure_rate",
            "latency_mean_s", "latency_median_s", "latency_std_s",
            "tokens_per_step_mean",
        }
        for key in expected_keys:
            self.assertIn(key, summary, f"Missing key: {key}")


class TestSuccessRate(unittest.TestCase):

    def test_mixed(self):
        episodes = _make_episodes(n_success=3, n_censored=2)
        steps = _make_steps()
        summary = compute_summary(steps, episodes)
        self.assertAlmostEqual(summary["success_rate"], 0.6)

    def test_all_success(self):
        episodes = _make_episodes(n_success=5, n_censored=0)
        steps = _make_steps()
        summary = compute_summary(steps, episodes)
        self.assertAlmostEqual(summary["success_rate"], 1.0)

    def test_no_success(self):
        episodes = _make_episodes(n_success=0, n_censored=3)
        steps = _make_steps()
        summary = compute_summary(steps, episodes)
        self.assertAlmostEqual(summary["success_rate"], 0.0)


class TestHittingTimes(unittest.TestCase):

    def test_known_values(self):
        episodes = _make_episodes(
            n_success=2, n_censored=1,
            success_steps=10, censored_steps=100,
        )
        steps = _make_steps()
        summary = compute_summary(steps, episodes)

        # mean of [10, 10, 100] = 40
        self.assertAlmostEqual(summary["hitting_time_mean"], 40.0)
        # median = 10
        self.assertAlmostEqual(summary["hitting_time_median"], 10.0)
        # success mean = 10
        self.assertAlmostEqual(summary["hitting_time_success_mean"], 10.0)
        # censored mean = 100
        self.assertAlmostEqual(summary["hitting_time_censored_mean"], 100.0)

    def test_censored_separation(self):
        episodes = _make_episodes(
            n_success=3, n_censored=2,
            success_steps=20, censored_steps=100,
        )
        steps = _make_steps()
        summary = compute_summary(steps, episodes)

        self.assertAlmostEqual(summary["hitting_time_success_mean"], 20.0)
        self.assertAlmostEqual(summary["hitting_time_censored_mean"], 100.0)
        self.assertGreater(
            summary["hitting_time_censored_mean"],
            summary["hitting_time_success_mean"],
        )


class TestReversalRate(unittest.TestCase):

    def test_known_sequence(self):
        # fwd, bwd, fwd, bwd, left -> 3 reversals out of 5 steps
        actions = ["move_forward", "move_backward", "move_forward",
                    "move_backward", "rotate_left"]
        steps = _make_steps(actions=actions)
        summary = compute_summary(steps, pd.DataFrame(columns=["outcome", "termination_reason", "steps", "censored"]))
        # reversals at indices 1, 2, 3 -> 3/5 = 0.6
        self.assertAlmostEqual(summary["reversal_rate"], 0.6)

    def test_no_reversals(self):
        actions = ["move_forward"] * 5
        steps = _make_steps(actions=actions)
        summary = compute_summary(steps, pd.DataFrame(columns=["outcome", "termination_reason", "steps", "censored"]))
        self.assertAlmostEqual(summary["reversal_rate"], 0.0)


class TestParseFailureRate(unittest.TestCase):

    def test_mixed_statuses(self):
        statuses = ["ok", "ok", "ok", "reask_1", "parse_failure"]
        steps = _make_steps(parse_statuses=statuses)
        summary = compute_summary(steps, pd.DataFrame(columns=["outcome", "termination_reason", "steps", "censored"]))
        # 2 failures out of 5
        self.assertAlmostEqual(summary["parse_failure_rate"], 0.4)

    def test_all_ok(self):
        statuses = ["ok"] * 5
        steps = _make_steps(parse_statuses=statuses)
        summary = compute_summary(steps, pd.DataFrame(columns=["outcome", "termination_reason", "steps", "censored"]))
        self.assertAlmostEqual(summary["parse_failure_rate"], 0.0)


class TestLatency(unittest.TestCase):

    def test_known_values(self):
        latencies = [1.0, 2.0, 3.0]
        steps = _make_steps(
            actions=["move_forward"] * 3,
            latencies=latencies,
        )
        summary = compute_summary(steps, pd.DataFrame(columns=["outcome", "termination_reason", "steps", "censored"]))
        self.assertAlmostEqual(summary["latency_mean_s"], 2.0)
        self.assertAlmostEqual(summary["latency_median_s"], 2.0)


class TestTokens(unittest.TestCase):

    def test_token_count(self):
        steps = _make_steps(n=3)
        summary = compute_summary(steps, pd.DataFrame(columns=["outcome", "termination_reason", "steps", "censored"]))
        # each step: 100 prompt + 50 completion = 150
        self.assertAlmostEqual(summary["tokens_per_step_mean"], 150.0)


class TestEmptyData(unittest.TestCase):

    def test_empty_episodes(self):
        steps = pd.DataFrame()
        episodes = pd.DataFrame()
        summary = compute_summary(steps, episodes)
        self.assertEqual(summary["n_episodes"], 0)
        self.assertEqual(summary["n_steps"], 0)
        self.assertTrue(math.isnan(summary["success_rate"]))
        self.assertTrue(math.isnan(summary["reversal_rate"]))

    def test_empty_steps_with_episodes(self):
        episodes = _make_episodes(n_success=1, n_censored=0)
        steps = pd.DataFrame()
        summary = compute_summary(steps, episodes)
        self.assertEqual(summary["n_episodes"], 1)
        self.assertEqual(summary["n_steps"], 0)
        self.assertAlmostEqual(summary["success_rate"], 1.0)
        self.assertTrue(math.isnan(summary["reversal_rate"]))


class TestPrintSummary(unittest.TestCase):

    def test_smoke(self):
        episodes = _make_episodes()
        steps = _make_steps()
        summary = compute_summary(steps, episodes)
        # Should not raise
        print_summary(summary)

    def test_empty_smoke(self):
        summary = compute_summary(pd.DataFrame(), pd.DataFrame())
        print_summary(summary)


if __name__ == "__main__":
    unittest.main()
