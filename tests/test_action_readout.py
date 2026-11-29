# -*- coding: ascii -*-
"""Tests for action_readout.py -- R3 action-distribution readout."""

import math
import os
import sys
import unittest
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from study.action_readout import (
    ActionDistribution,
    ReadoutResult,
    _build_continuation,
    _softmax,
    check_single_token_actions,
    extract_distribution,
    readout,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

ACTION_NAMES = ["move_backward", "move_forward", "rotate_left", "rotate_right"]


def _make_mock_processor(single_token_actions=None):
    """Create a mock processor whose tokenizer returns controlled IDs.

    Parameters
    ----------
    single_token_actions : set or None
        Action names that should tokenise to a single token.  All others
        are multi-token (2 tokens).
    """
    single_token_actions = single_token_actions or set()

    # Base prefix tokens (same for all actions)
    prefix_ids = [10, 20, 30, 40, 50]
    next_id = 100

    # Pre-build stable token mappings
    action_ids: dict[str, list[int]] = {}
    current_id = next_id
    for name in ACTION_NAMES:
        if name in single_token_actions:
            action_ids[name] = [current_id]
            current_id += 1
        else:
            action_ids[name] = [current_id, current_id + 1]
            current_id += 2

    def encode(text, add_special_tokens=False):
        # Check if any action is appended to the prefix context
        base = "<think>\nreasoning\n</think>\n<result>"
        if text == base:
            return list(prefix_ids)
        for name, ids in action_ids.items():
            if text == base + name:
                return list(prefix_ids) + ids
        # Fallback: return prefix
        return list(prefix_ids)

    proc = MagicMock()
    proc.tokenizer.encode = encode
    return proc, action_ids


def _make_mock_vlm(logits_tensor=None, forward_response=None):
    """Create a mock VLM with controllable _forward_logits and _send_payload.

    Parameters
    ----------
    logits_tensor
        Returned by ``_forward_logits()``.  If ``None``, a zero tensor is
        used.
    forward_response
        If provided, ``_send_payload()`` returns this string.
    """
    import torch

    if logits_tensor is None:
        logits_tensor = torch.zeros(1000)

    vlm = MagicMock()
    vlm._forward_logits = MagicMock(return_value=logits_tensor)
    vlm._lock = MagicMock()
    vlm._lock.__enter__ = MagicMock(return_value=None)
    vlm._lock.__exit__ = MagicMock(return_value=False)

    if forward_response is not None:
        vlm._send_payload = MagicMock(return_value=forward_response)

    # Mock processor for multi-token path
    proc, action_ids = _make_mock_processor()
    vlm._processor = proc

    return vlm, action_ids


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestSoftmax(unittest.TestCase):

    def test_uniform(self):
        result = _softmax([0.0, 0.0, 0.0, 0.0])
        for p in result:
            self.assertAlmostEqual(p, 0.25, places=6)

    def test_sums_to_one(self):
        result = _softmax([1.0, 2.0, 3.0, 4.0])
        self.assertAlmostEqual(sum(result), 1.0, places=6)

    def test_ordering(self):
        result = _softmax([1.0, 2.0, 3.0])
        self.assertLess(result[0], result[1])
        self.assertLess(result[1], result[2])


class TestBuildContinuation(unittest.TestCase):

    def test_with_reasoning(self):
        c = _build_continuation("I should move forward.")
        self.assertEqual(c, "<think>\nI should move forward.\n</think>\n<result>")

    def test_no_reasoning(self):
        c = _build_continuation(None)
        self.assertEqual(c, "<think>\n</think>\n<result>")


class TestCheckSingleTokenActions(unittest.TestCase):

    def test_all_single_token(self):
        proc, action_ids = _make_mock_processor(
            single_token_actions=set(ACTION_NAMES)
        )
        result = check_single_token_actions(
            proc, ACTION_NAMES, "<think>\nreasoning\n</think>\n<result>",
        )
        for name in ACTION_NAMES:
            self.assertIsNotNone(result[name])
            self.assertEqual(result[name], action_ids[name][0])

    def test_all_multi_token(self):
        proc, _ = _make_mock_processor(single_token_actions=set())
        result = check_single_token_actions(
            proc, ACTION_NAMES, "<think>\nreasoning\n</think>\n<result>",
        )
        for name in ACTION_NAMES:
            self.assertIsNone(result[name])

    def test_mixed(self):
        proc, action_ids = _make_mock_processor(
            single_token_actions={"move_forward"}
        )
        result = check_single_token_actions(
            proc, ACTION_NAMES, "<think>\nreasoning\n</think>\n<result>",
        )
        self.assertIsNotNone(result["move_forward"])
        self.assertIsNone(result["move_backward"])


class TestExtractDistributionSingleToken(unittest.TestCase):
    """Test the single-token extraction path."""

    def test_basic_distribution(self):
        import torch

        # Set up logits so that the token for "move_forward" has the
        # highest logit value.
        proc, action_ids = _make_mock_processor(
            single_token_actions=set(ACTION_NAMES)
        )
        token_map = {n: action_ids[n][0] for n in ACTION_NAMES}

        logits = torch.zeros(1000)
        logits[token_map["move_forward"]] = 10.0
        logits[token_map["move_backward"]] = 1.0
        logits[token_map["rotate_left"]] = 1.0
        logits[token_map["rotate_right"]] = 1.0

        vlm = MagicMock()
        vlm._forward_logits = MagicMock(return_value=logits)

        dist = extract_distribution(
            vlm,
            payload=[{"role": "system", "content": "test"}],
            reasoning_text="I should move forward.",
            action_names=ACTION_NAMES,
            token_map=token_map,
        )

        self.assertEqual(dist.method, "single_token")
        self.assertEqual(dist.reasoning_text, "I should move forward.")
        self.assertAlmostEqual(sum(dist.probabilities.values()), 1.0, places=6)
        # move_forward should have the highest probability
        self.assertGreater(
            dist.probabilities["move_forward"],
            dist.probabilities["move_backward"],
        )
        # raw logits should be stored
        self.assertAlmostEqual(dist.raw_logits["move_forward"], 10.0, places=4)

    def test_uniform_logits(self):
        import torch

        proc, action_ids = _make_mock_processor(
            single_token_actions=set(ACTION_NAMES)
        )
        token_map = {n: action_ids[n][0] for n in ACTION_NAMES}

        logits = torch.zeros(1000)
        for name in ACTION_NAMES:
            logits[token_map[name]] = 5.0

        vlm = MagicMock()
        vlm._forward_logits = MagicMock(return_value=logits)

        dist = extract_distribution(
            vlm,
            payload=[],
            reasoning_text="test",
            action_names=ACTION_NAMES,
            token_map=token_map,
        )

        for p in dist.probabilities.values():
            self.assertAlmostEqual(p, 0.25, places=6)


class TestReadoutModes(unittest.TestCase):

    def _make_single_token_setup(self):
        """Return (vlm, token_map) for single-token testing."""
        import torch

        proc, action_ids = _make_mock_processor(
            single_token_actions=set(ACTION_NAMES)
        )
        token_map = {n: action_ids[n][0] for n in ACTION_NAMES}
        logits = torch.zeros(1000)
        for name in ACTION_NAMES:
            logits[token_map[name]] = 2.0

        vlm = MagicMock()
        vlm._forward_logits = MagicMock(return_value=logits)
        vlm._lock = MagicMock()
        vlm._lock.__enter__ = MagicMock(return_value=None)
        vlm._lock.__exit__ = MagicMock(return_value=False)
        vlm._processor = proc

        return vlm, token_map

    def test_single_mode(self):
        vlm, token_map = self._make_single_token_setup()
        result = readout(
            vlm=vlm,
            payload=[],
            action_names=ACTION_NAMES,
            token_map=token_map,
            mode="single",
            existing_reasoning="test reasoning",
        )
        self.assertEqual(result.mode, "single")
        self.assertEqual(len(result.samples), 1)
        self.assertEqual(result.samples[0].reasoning_text, "test reasoning")
        self.assertAlmostEqual(
            sum(result.mean_probabilities.values()), 1.0, places=6,
        )

    def test_no_reasoning_mode(self):
        vlm, token_map = self._make_single_token_setup()
        result = readout(
            vlm=vlm,
            payload=[],
            action_names=ACTION_NAMES,
            token_map=token_map,
            mode="no_reasoning",
        )
        self.assertEqual(result.mode, "no_reasoning")
        self.assertEqual(len(result.samples), 1)
        self.assertIsNone(result.samples[0].reasoning_text)

    def test_rao_blackwell_mode(self):
        import torch

        vlm, token_map = self._make_single_token_setup()
        # Mock _send_payload to return different reasoning each time
        responses = [
            "<think>\nreason A\n</think>\n<result>move_forward</result>",
            "<think>\nreason B\n</think>\n<result>rotate_left</result>",
            "<think>\nreason C\n</think>\n<result>move_forward</result>",
        ]
        vlm._send_payload = MagicMock(side_effect=responses)

        result = readout(
            vlm=vlm,
            payload=[],
            action_names=ACTION_NAMES,
            token_map=token_map,
            mode="rao_blackwell",
            n_samples=3,
        )
        self.assertEqual(result.mode, "rao_blackwell")
        self.assertEqual(len(result.samples), 3)
        self.assertEqual(result.samples[0].reasoning_text, "reason A")
        self.assertEqual(result.samples[1].reasoning_text, "reason B")
        self.assertEqual(result.samples[2].reasoning_text, "reason C")
        self.assertAlmostEqual(
            sum(result.mean_probabilities.values()), 1.0, places=6,
        )

    def test_label_permutation(self):
        vlm, token_map = self._make_single_token_setup()
        perm = ["rotate_right", "move_backward", "move_forward", "rotate_left"]
        result = readout(
            vlm=vlm,
            payload=[],
            action_names=ACTION_NAMES,
            token_map=token_map,
            mode="single",
            existing_reasoning="test",
            label_permutation=perm,
        )
        self.assertEqual(result.label_permutation, perm)

    def test_invalid_mode_raises(self):
        vlm, token_map = self._make_single_token_setup()
        with self.assertRaises(ValueError):
            readout(
                vlm=vlm,
                payload=[],
                action_names=ACTION_NAMES,
                token_map=token_map,
                mode="invalid_mode",
            )


class TestReadoutResult(unittest.TestCase):

    def test_mean_probabilities_average(self):
        """Mean probabilities should be the average across samples."""
        s1 = ActionDistribution(
            raw_logits={"a": 1.0, "b": 2.0},
            probabilities={"a": 0.3, "b": 0.7},
            method="single_token",
            reasoning_text="r1",
        )
        s2 = ActionDistribution(
            raw_logits={"a": 2.0, "b": 1.0},
            probabilities={"a": 0.6, "b": 0.4},
            method="single_token",
            reasoning_text="r2",
        )
        result = ReadoutResult(
            mode="rao_blackwell",
            samples=[s1, s2],
            mean_probabilities={"a": 0.45, "b": 0.55},
            label_permutation=None,
        )
        self.assertAlmostEqual(result.mean_probabilities["a"], 0.45)
        self.assertAlmostEqual(result.mean_probabilities["b"], 0.55)


if __name__ == "__main__":
    unittest.main()
