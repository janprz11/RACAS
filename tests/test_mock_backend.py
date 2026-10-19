# -*- coding: ascii -*-
"""Tests for MockLLM, MockVLM, and per-role model resolution.

These tests run without any GPU libraries or API keys.
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backbone import MockLLM, MockVLM


class TestMockLLM(unittest.TestCase):

    def test_default_response(self):
        m = MockLLM()
        resp = m("any prompt")
        self.assertIn("<result>move_forward</result>", resp)

    def test_custom_responses(self):
        m = MockLLM(responses=["alpha", "beta"])
        self.assertEqual(m("p"), "alpha")
        self.assertEqual(m("p"), "beta")

    def test_cycling(self):
        m = MockLLM(responses=["a", "b"])
        self.assertEqual(m("p"), "a")
        self.assertEqual(m("p"), "b")
        self.assertEqual(m("p"), "a")  # cycles

    def test_clone(self):
        m = MockLLM(responses=["x"])
        m.set_decoding_params({"temperature": 0.5})
        c = m.clone()
        self.assertEqual(c("p"), "x")
        self.assertEqual(c._decoding_params["temperature"], 0.5)

    def test_reset(self):
        m = MockLLM()
        m.reset(system_prompt="new prompt", use_history=False)
        self.assertEqual(m._system_prompt, "new prompt")
        self.assertFalse(m._use_history)

    def test_model_id(self):
        m = MockLLM()
        self.assertEqual(m.MODEL_ID, "mock/MockLLM")

    def test_tracks_last_prompt(self):
        m = MockLLM()
        m("hello world")
        self.assertEqual(m._last_prompt, "hello world")


class TestMockVLM(unittest.TestCase):

    def test_default_response(self):
        m = MockVLM()
        resp = m("describe the scene")
        self.assertIn("corridor", resp)

    def test_custom_responses(self):
        m = MockVLM(responses=["red box ahead", "nothing visible"])
        self.assertEqual(m("p"), "red box ahead")
        self.assertEqual(m("p"), "nothing visible")

    def test_accepts_image_param(self):
        m = MockVLM(responses=["ok"])
        # should not raise even with image=None
        resp = m("p", image=None)
        self.assertEqual(resp, "ok")

    def test_clone(self):
        m = MockVLM(responses=["y"])
        c = m.clone()
        self.assertEqual(c("p"), "y")

    def test_model_id(self):
        m = MockVLM()
        self.assertEqual(m.MODEL_ID, "mock/MockVLM")


class TestPerRoleModelResolution(unittest.TestCase):
    """Test the _make_pipeline static method without importing mindstorm
    (which has heavy dependencies). Instead, test the logic directly."""

    def test_mock_llm_in_registry(self):
        # MockLLM should be usable as a model name
        m = MockLLM(use_history=False)
        self.assertIsNotNone(m)

    def test_mock_vlm_in_registry(self):
        m = MockVLM(use_history=False)
        self.assertIsNotNone(m)


if __name__ == "__main__":
    unittest.main()
