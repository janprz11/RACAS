# -*- coding: ascii -*-
"""Tests for cache.py -- R14 caching, replay, component freezing."""

import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cache import ComponentFreezer, ContentCache, CounterfactualRunner


# ---------------------------------------------------------------------------
# ContentCache
# ---------------------------------------------------------------------------

class TestContentCache(unittest.TestCase):

    def test_make_key_deterministic(self):
        inputs = {"prompt": "hello", "action": "move"}
        k1 = ContentCache.make_key(inputs)
        k2 = ContentCache.make_key(inputs)
        self.assertEqual(k1, k2)
        self.assertEqual(len(k1), 64)  # SHA-256 hex

    def test_make_key_order_independent(self):
        k1 = ContentCache.make_key({"a": 1, "b": 2})
        k2 = ContentCache.make_key({"b": 2, "a": 1})
        self.assertEqual(k1, k2)

    def test_make_key_different_inputs(self):
        k1 = ContentCache.make_key({"x": 1})
        k2 = ContentCache.make_key({"x": 2})
        self.assertNotEqual(k1, k2)

    def test_put_get_roundtrip(self):
        cache = ContentCache()
        cache.put("key1", {"response": "hello"})
        self.assertEqual(cache.get("key1"), {"response": "hello"})

    def test_get_missing_returns_none(self):
        cache = ContentCache()
        self.assertIsNone(cache.get("nonexistent"))

    def test_has(self):
        cache = ContentCache()
        cache.put("key1", "value")
        self.assertTrue(cache.has("key1"))
        self.assertFalse(cache.has("key2"))

    def test_clear(self):
        cache = ContentCache()
        cache.put("k", "v")
        self.assertEqual(len(cache), 1)
        cache.clear()
        self.assertEqual(len(cache), 0)

    def test_disk_persistence(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cache1 = ContentCache(cache_dir=tmpdir)
            cache1.put("abc", {"data": 42})

            # new cache instance, same dir
            cache2 = ContentCache(cache_dir=tmpdir)
            self.assertEqual(cache2.get("abc"), {"data": 42})

    def test_disk_has(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cache1 = ContentCache(cache_dir=tmpdir)
            cache1.put("abc", "hello")

            cache2 = ContentCache(cache_dir=tmpdir)
            self.assertTrue(cache2.has("abc"))
            self.assertFalse(cache2.has("xyz"))


# ---------------------------------------------------------------------------
# ComponentFreezer
# ---------------------------------------------------------------------------

class TestComponentFreezer(unittest.TestCase):

    def test_nothing_frozen_by_default(self):
        freezer = ComponentFreezer({})
        self.assertFalse(freezer.should_freeze("monitor"))
        self.assertFalse(freezer.should_freeze("controller"))
        self.assertFalse(freezer.should_freeze("curator"))
        self.assertFalse(freezer.any_frozen)

    def test_freeze_monitor(self):
        config = {"cache": {"freeze": {"monitor": True}}}
        freezer = ComponentFreezer(config)
        self.assertTrue(freezer.should_freeze("monitor"))
        self.assertFalse(freezer.should_freeze("controller"))
        self.assertTrue(freezer.any_frozen)

    def test_cache_output_and_retrieve(self):
        freezer = ComponentFreezer({})
        freezer.cache_output("monitor", "key1", {"desc": "I see a wall"})
        result = freezer.get_cached("monitor", "key1")
        self.assertEqual(result, {"desc": "I see a wall"})

    def test_get_cached_missing(self):
        freezer = ComponentFreezer({})
        self.assertIsNone(freezer.get_cached("monitor", "missing"))

    def test_unknown_module_not_frozen(self):
        config = {"cache": {"freeze": {"monitor": True}}}
        freezer = ComponentFreezer(config)
        self.assertFalse(freezer.should_freeze("unknown_module"))


# ---------------------------------------------------------------------------
# CounterfactualRunner
# ---------------------------------------------------------------------------

def _write_step_jsonl(path, records):
    with open(path, "w") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")


def _make_step_record(step=1, action="move_forward"):
    return {
        "schema_version": "1.0",
        "type": "step",
        "run_id": "test",
        "step": step,
        "agent_inputs": {
            "proprioceptive_state": "x=0 y=0",
            "visual_query": "What do you see?",
            "monitor_descriptions": ["I see a target."],
            "previous_reasoning": "I should move forward.",
            "rendered_history": "1. reset",
            "rendered_registry": "{}",
            "registry_version": 0,
        },
        "agent_outputs": {
            "raw_responses": {"controller": f"<result>{action}</result>"},
            "parsed_action": action,
            "parse_status": "ok",
        },
        "state": {
            "registry_snapshot": {"landmarks": {}, "relations": []},
        },
        "action_history": [{"step": 0, "command": "reset", "result": None}],
        "system_prompt_hash": "abc123",
    }


class TestCounterfactualRunner(unittest.TestCase):

    def test_load_step(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "steps.jsonl")
            _write_step_jsonl(path, [
                _make_step_record(step=1),
                _make_step_record(step=2, action="rotate_left"),
                _make_step_record(step=3),
            ])
            runner = CounterfactualRunner({})
            rec = runner.load_step(path, 2)
            self.assertIsNotNone(rec)
            self.assertEqual(rec["step"], 2)
            self.assertEqual(
                rec["agent_outputs"]["parsed_action"], "rotate_left"
            )

    def test_load_step_not_found(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "steps.jsonl")
            _write_step_jsonl(path, [_make_step_record(step=1)])
            runner = CounterfactualRunner({})
            self.assertIsNone(runner.load_step(path, 99))

    def test_apply_modifications(self):
        runner = CounterfactualRunner({})
        rec = _make_step_record(step=1)
        modified = runner.apply_modifications(rec, {
            "previous_reasoning": "I should rotate.",
            "step": 5,
        })
        self.assertEqual(
            modified["agent_inputs"]["previous_reasoning"],
            "I should rotate.",
        )
        self.assertEqual(modified["step"], 5)
        # original unchanged
        self.assertEqual(
            rec["agent_inputs"]["previous_reasoning"],
            "I should move forward.",
        )
        self.assertEqual(rec["step"], 1)

    def test_apply_modifications_registry(self):
        runner = CounterfactualRunner({})
        rec = _make_step_record()
        modified = runner.apply_modifications(rec, {
            "registry_snapshot": {"landmarks": {"wall": {}}, "relations": []},
        })
        self.assertIn("wall", modified["state"]["registry_snapshot"]["landmarks"])

    def test_run_without_mindstorm(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "steps.jsonl")
            _write_step_jsonl(path, [_make_step_record(step=1)])
            runner = CounterfactualRunner({})
            result = runner.run(
                jsonl_path=path, step=1,
                modifications={"previous_reasoning": "changed"},
            )
            self.assertEqual(result["original_step"], 1)
            self.assertEqual(result["original_action"], "move_forward")
            self.assertIsNone(result["counterfactual_action"])
            self.assertIn("previous_reasoning", result["modifications_applied"])

    def test_run_missing_step_raises(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "steps.jsonl")
            _write_step_jsonl(path, [_make_step_record(step=1)])
            runner = CounterfactualRunner({})
            with self.assertRaises(ValueError):
                runner.run(jsonl_path=path, step=99)

    def test_run_missing_source_raises(self):
        runner = CounterfactualRunner({})
        with self.assertRaises(ValueError):
            runner.run()


if __name__ == "__main__":
    unittest.main()
