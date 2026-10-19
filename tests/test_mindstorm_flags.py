# -*- coding: ascii -*-
"""Tests for Phase 1a loop corrections (M1-M8) in mindstorm.py.

These tests run without GPUs by monkey-patching the model pipeline.
"""

import json
import os
import sys
import threading
import time
import unittest
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# ---------------------------------------------------------------------------
# Fixtures: a minimal config and a mock pipeline that returns scripted outputs
# ---------------------------------------------------------------------------

PROMPTS_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "prompts",
)
SIM_PROMPTS_DIR = os.path.join(PROMPTS_DIR, "prompts_dingo_simulation")


def _prompt_path(name: str) -> str:
    return os.path.join(PROMPTS_DIR, name)


def _sim_prompt_path(name: str) -> str:
    return os.path.join(SIM_PROMPTS_DIR, name)


def _make_config(**overrides) -> dict:
    """Minimal config that lets Mindstorm.__init__ succeed."""
    cfg = {
        "model": "ChatGPT56Sol",
        "interface": "isaac_sim",
        "n_monitor_runs": 1,
        "use_memory": True,
        "use_registry": True,
        "use_action_history": True,
        "use_previous_reasoning": True,
        "persistent_memory": False,
        "clear_action_history": False,
        "parse_mode": "strict",
        "parse_max_reasks": 1,
        "decoding": {"temperature": None, "top_p": None, "seed": None},
        "settle": {"enabled": False},
        "tools_definition_file": _sim_prompt_path("tools.json"),
        "controller_system_prompt_file": _sim_prompt_path(
            "controller_system_prompt.txt"
        ),
        "monitor_system_prompt_file": _prompt_path("monitor_system_prompt.txt"),
        "controller_to_monitor_prompt_file": _prompt_path(
            "controller_to_monitor_prompt.txt"
        ),
        "controller_to_response_prompt_file": _prompt_path(
            "controller_to_response_prompt.txt"
        ),
        "default_query_file": _sim_prompt_path("default_query.txt"),
        "memory_update_prompt_file": _prompt_path("memory_update_prompt.txt"),
        "meta_analysis_prompt_file": _prompt_path("meta_analysis_prompt.txt"),
        "command_execution_event_file": _prompt_path(
            "command_execution_event.txt"
        ),
        "object_detection_event_file": _prompt_path(
            "object_detection_event.txt"
        ),
        "memory_curator_prompt_file": _prompt_path("memory_curator.txt"),
        "sim_cameras": [],
    }
    cfg.update(overrides)
    return cfg


class _MockPipeline:
    """Mimics a backbone pipeline that returns scripted responses."""

    def __init__(self, responses=None):
        self._responses = list(responses or [])
        self._call_count = 0
        self._decoding_params = {}

    def __call__(self, prompt, image=None, max_new_tokens=256):
        if self._call_count < len(self._responses):
            resp = self._responses[self._call_count]
        else:
            resp = "<think>ok</think>\n<result>move_forward</result>"
        self._call_count += 1
        return resp

    def clone(self):
        c = _MockPipeline(self._responses)
        c._decoding_params = dict(self._decoding_params)
        return c

    def reset(self, system_prompt=None, use_history=True):
        pass

    def set_decoding_params(self, params):
        self._decoding_params = dict(params) if params else {}


def _make_mindstorm(config_overrides=None, responses=None):
    """Build a Mindstorm with a mock pipeline, bypassing real model loading."""
    cfg = _make_config(**(config_overrides or {}))

    mock_pipeline = _MockPipeline(responses)

    with patch("mindstorm.ChatGPT56Sol", return_value=mock_pipeline):
        from mindstorm import Mindstorm
        ms = Mindstorm(cfg)

    return ms


# ---------------------------------------------------------------------------
# M1: Curator barrier regression test
# ---------------------------------------------------------------------------

class TestCuratorBarrier(unittest.TestCase):
    """M1: _wait_for_memory_updates must block before the controller sees
    the registry.  This test verifies that a slow background update
    completes before __call__ reads the registry."""

    def test_barrier_blocks_until_memory_update_completes(self):
        ms = _make_mindstorm()

        # simulate a slow memory update in the background
        update_completed = threading.Event()
        original_version = ms._registry_version

        def slow_update(current_item, step):
            time.sleep(0.3)
            ms._registry_version += 1
            update_completed.set()

        # manually queue a background task (mimics what _update_memory does)
        ms._pending_memory_futures.append(
            ms._memory_executor.submit(slow_update, "test", 1)
        )

        # _wait_for_memory_updates should block until slow_update finishes
        ms._wait_for_memory_updates()
        self.assertTrue(update_completed.is_set())
        self.assertEqual(ms._registry_version, original_version + 1)

    def test_registry_version_logged_in_interaction(self):
        """The registry version used at each step must be recorded."""
        responses = [
            "What do you see?",  # visual query
            "<think>reasoning</think>\n<result>move_forward</result>",
        ]
        ms = _make_mindstorm(responses=responses)
        ms()
        self.assertIn("registry_version", ms.last_interaction)
        self.assertEqual(ms.last_interaction["registry_version"], 0)


# ---------------------------------------------------------------------------
# M2: Previous reasoning
# ---------------------------------------------------------------------------

class TestPreviousReasoning(unittest.TestCase):

    def test_previous_reasoning_logged(self):
        responses = [
            "What do you see?",
            "<think>my plan</think>\n<result>move_forward</result>",
        ]
        ms = _make_mindstorm(responses=responses)
        ms()
        self.assertIn("previous_reasoning", ms.last_interaction)

    def test_previous_reasoning_disabled(self):
        responses = [
            "What do you see?",
            "<think>my plan</think>\n<result>move_forward</result>",
        ]
        ms = _make_mindstorm(
            config_overrides={"use_previous_reasoning": False},
            responses=responses,
        )
        ms()
        self.assertEqual(
            ms.last_interaction["previous_reasoning"],
            "(previous reasoning disabled)",
        )


# ---------------------------------------------------------------------------
# M3: Split use_memory
# ---------------------------------------------------------------------------

class TestSplitUseMemory(unittest.TestCase):

    def test_use_memory_false_disables_all(self):
        ms = _make_mindstorm(config_overrides={"use_memory": False})
        self.assertFalse(ms.use_registry)
        self.assertFalse(ms.use_action_history)
        self.assertFalse(ms.use_previous_reasoning)

    def test_individual_flags_respected(self):
        ms = _make_mindstorm(config_overrides={
            "use_memory": True,
            "use_registry": True,
            "use_action_history": False,
            "use_previous_reasoning": True,
        })
        self.assertTrue(ms.use_registry)
        self.assertFalse(ms.use_action_history)
        self.assertTrue(ms.use_previous_reasoning)

    def test_history_disabled_returns_marker(self):
        ms = _make_mindstorm(config_overrides={
            "use_action_history": False,
        })
        self.assertEqual(ms._history_for_prompt(), "History disabled.")


# ---------------------------------------------------------------------------
# M4: Initial state snapshot
# ---------------------------------------------------------------------------

class TestInitialState(unittest.TestCase):

    def test_initial_state_captured(self):
        ms = _make_mindstorm()
        self.assertIsInstance(ms._initial_registry, dict)
        self.assertIsInstance(ms._initial_history, list)
        self.assertIsInstance(ms._initial_reasoning, str)


# ---------------------------------------------------------------------------
# M7: Strict parsing
# ---------------------------------------------------------------------------

class TestStrictParsing(unittest.TestCase):

    def test_valid_action_ok(self):
        ms = _make_mindstorm()
        action, status = ms._parse_action(
            "<think>ok</think>\n<result>move_forward</result>"
        )
        self.assertEqual(action, "move_forward")
        self.assertEqual(status, "ok")

    def test_invalid_action_raises(self):
        ms = _make_mindstorm(config_overrides={"parse_max_reasks": 0})
        with self.assertRaises(ValueError) as ctx:
            ms._parse_action("<result>fly_away</result>")
        self.assertIn("parse_failure", str(ctx.exception))

    def test_no_result_tags_raises(self):
        ms = _make_mindstorm(config_overrides={"parse_max_reasks": 0})
        with self.assertRaises(ValueError) as ctx:
            ms._parse_action("I think we should go forward")
        self.assertIn("parse_failure", str(ctx.exception))

    def test_legacy_mode_allows_invalid(self):
        ms = _make_mindstorm(config_overrides={"parse_mode": "legacy"})
        action, status = ms._parse_action(
            "<result>some_invalid_thing</result>"
        )
        self.assertEqual(action, "some_invalid_thing")
        self.assertEqual(status, "legacy_fallback")

    def test_valid_actions_loaded(self):
        ms = _make_mindstorm()
        actions = ms._get_valid_actions()
        self.assertIn("move_forward", actions)
        self.assertIn("rotate_left", actions)
        self.assertEqual(len(actions), 4)


if __name__ == "__main__":
    unittest.main()
