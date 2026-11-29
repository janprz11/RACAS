# -*- coding: ascii -*-
"""Tests for perturbations.py -- R12 perturbation framework."""

import os
import random
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from study.perturbations import (
    ActuatorDrop,
    ActuatorPartial,
    ActuatorStall,
    DescriptionInjection,
    ObserverCorrupt,
    ObserverDelete,
    ObserverInsert,
    PerturbationEngine,
    PerturbationSchedule,
    PlantDisplacement,
    ReasoningCorruption,
    SensorFrameDrop,
    validate_perturbation_config,
)


# ---------------------------------------------------------------------------
# Plant perturbations
# ---------------------------------------------------------------------------

class TestPlantDisplacement(unittest.TestCase):

    def test_displace_robot(self):
        p = PlantDisplacement(target="robot", dx=1.0, dy=2.0, dz=0.5)
        ctx = {
            "robot_pose": {"position": {"x": 0.0, "y": 0.0, "z": 0.0}},
        }
        record = p.apply(ctx, random.Random(0))
        self.assertAlmostEqual(ctx["robot_pose"]["position"]["x"], 1.0)
        self.assertAlmostEqual(ctx["robot_pose"]["position"]["y"], 2.0)
        self.assertAlmostEqual(ctx["robot_pose"]["position"]["z"], 0.5)
        self.assertEqual(record["type"], "plant_displacement")

    def test_displace_target(self):
        p = PlantDisplacement(target="target", dx=-0.5)
        ctx = {
            "target_pose": {"position": {"x": 3.0, "y": 0.0, "z": 0.0}},
        }
        p.apply(ctx, random.Random(0))
        self.assertAlmostEqual(ctx["target_pose"]["position"]["x"], 2.5)

    def test_missing_pose_no_error(self):
        p = PlantDisplacement(target="robot", dx=1.0)
        ctx = {}
        record = p.apply(ctx, random.Random(0))
        self.assertEqual(record["type"], "plant_displacement")


# ---------------------------------------------------------------------------
# Sensor perturbations (description)
# ---------------------------------------------------------------------------

class TestDescriptionInjection(unittest.TestCase):

    def test_replace(self):
        p = DescriptionInjection(mode="replace", text="nothing here")
        ctx = {"monitor_descriptions": ["I see a target."]}
        p.apply(ctx, random.Random(0))
        self.assertEqual(ctx["monitor_descriptions"], ["nothing here"])

    def test_prepend(self):
        p = DescriptionInjection(mode="prepend", text="WARNING:")
        ctx = {"monitor_descriptions": ["I see a target."]}
        p.apply(ctx, random.Random(0))
        self.assertEqual(
            ctx["monitor_descriptions"], ["WARNING: I see a target."]
        )

    def test_append(self):
        p = DescriptionInjection(mode="append", text="(noisy)")
        ctx = {"monitor_descriptions": ["I see a target."]}
        p.apply(ctx, random.Random(0))
        self.assertEqual(
            ctx["monitor_descriptions"], ["I see a target. (noisy)"]
        )

    def test_invalid_mode_raises(self):
        with self.assertRaises(ValueError):
            DescriptionInjection(mode="invalid")


# ---------------------------------------------------------------------------
# Observer perturbations
# ---------------------------------------------------------------------------

class TestObserverInsert(unittest.TestCase):

    def test_insert_landmark(self):
        p = ObserverInsert(
            landmark_name="phantom_wall",
            position={"x": 5.0, "y": 3.0, "z": 0.0},
        )
        ctx = {"registry": {"landmarks": {}, "relations": []}}
        record = p.apply(ctx, random.Random(0))
        self.assertIn("phantom_wall", ctx["registry"]["landmarks"])
        self.assertEqual(record["type"], "observer_insert")


class TestObserverDelete(unittest.TestCase):

    def test_delete_named(self):
        p = ObserverDelete(landmark_name="wall_1")
        ctx = {"registry": {"landmarks": {"wall_1": {}, "door_1": {}}}}
        record = p.apply(ctx, random.Random(0))
        self.assertNotIn("wall_1", ctx["registry"]["landmarks"])
        self.assertTrue(record["deleted"])

    def test_delete_random(self):
        p = ObserverDelete()
        ctx = {"registry": {"landmarks": {"only_one": {"pos": {}}}}}
        record = p.apply(ctx, random.Random(0))
        self.assertEqual(len(ctx["registry"]["landmarks"]), 0)
        self.assertTrue(record["deleted"])

    def test_delete_from_empty(self):
        p = ObserverDelete()
        ctx = {"registry": {"landmarks": {}}}
        record = p.apply(ctx, random.Random(0))
        self.assertFalse(record["deleted"])


class TestObserverCorrupt(unittest.TestCase):

    def test_corrupt_position(self):
        p = ObserverCorrupt(landmark_name="wall_1", dx=10.0)
        ctx = {
            "registry": {
                "landmarks": {
                    "wall_1": {"position": {"x": 1.0, "y": 0.0, "z": 0.0}},
                }
            }
        }
        record = p.apply(ctx, random.Random(0))
        self.assertAlmostEqual(
            ctx["registry"]["landmarks"]["wall_1"]["position"]["x"], 11.0
        )
        self.assertTrue(record["corrupted"])


# ---------------------------------------------------------------------------
# Controller state perturbations
# ---------------------------------------------------------------------------

class TestReasoningCorruption(unittest.TestCase):

    def test_replace(self):
        p = ReasoningCorruption(mode="replace", text="I am confused.")
        ctx = {"previous_reasoning": "I should move forward."}
        p.apply(ctx, random.Random(0))
        self.assertEqual(ctx["previous_reasoning"], "I am confused.")

    def test_truncate(self):
        p = ReasoningCorruption(mode="truncate", fraction=0.5)
        ctx = {"previous_reasoning": "A" * 100}
        p.apply(ctx, random.Random(0))
        self.assertEqual(len(ctx["previous_reasoning"]), 50)

    def test_append(self):
        p = ReasoningCorruption(mode="append", text="(noise)")
        ctx = {"previous_reasoning": "original"}
        p.apply(ctx, random.Random(0))
        self.assertEqual(ctx["previous_reasoning"], "original (noise)")


# ---------------------------------------------------------------------------
# Actuator perturbations
# ---------------------------------------------------------------------------

class TestActuatorDrop(unittest.TestCase):

    def test_drop_command(self):
        p = ActuatorDrop(replacement="no_op")
        ctx = {"command": "move_forward"}
        record = p.apply(ctx, random.Random(0))
        self.assertEqual(ctx["command"], "no_op")
        self.assertEqual(record["original_command"], "move_forward")


class TestActuatorPartial(unittest.TestCase):

    def test_sets_fraction(self):
        p = ActuatorPartial(fraction=0.3)
        ctx = {"command": "move_forward"}
        p.apply(ctx, random.Random(0))
        self.assertAlmostEqual(ctx["execution_fraction"], 0.3)


class TestActuatorStall(unittest.TestCase):

    def test_sets_stalled(self):
        p = ActuatorStall()
        ctx = {"command": "move_forward"}
        record = p.apply(ctx, random.Random(0))
        self.assertTrue(ctx["stalled"])
        self.assertEqual(record["original_command"], "move_forward")


# ---------------------------------------------------------------------------
# Schedule
# ---------------------------------------------------------------------------

class TestPerturbationSchedule(unittest.TestCase):

    def test_specific_step(self):
        sched = PerturbationSchedule([
            {"step": 5, "type": "actuator_drop", "point": "before_execute",
             "params": {"replacement": "no_op"}},
        ])
        # step 5: should fire
        perts = sched.perturbations_at(5, "before_execute")
        self.assertEqual(len(perts), 1)
        # step 3: should not fire
        perts = sched.perturbations_at(3, "before_execute")
        self.assertEqual(len(perts), 0)

    def test_wildcard_step(self):
        sched = PerturbationSchedule([
            {"step": "*", "type": "actuator_drop", "point": "before_execute",
             "params": {}},
        ])
        for s in [1, 5, 10, 100]:
            perts = sched.perturbations_at(s, "before_execute")
            self.assertEqual(len(perts), 1)

    def test_wrong_point_returns_empty(self):
        sched = PerturbationSchedule([
            {"step": 1, "type": "actuator_drop", "point": "before_execute",
             "params": {}},
        ])
        perts = sched.perturbations_at(1, "after_image")
        self.assertEqual(len(perts), 0)

    def test_invalid_point_raises(self):
        with self.assertRaises(ValueError):
            PerturbationSchedule([
                {"step": 1, "type": "actuator_drop", "point": "invalid_point",
                 "params": {}},
            ])

    def test_unknown_type_raises(self):
        with self.assertRaises(ValueError):
            PerturbationSchedule([
                {"step": 1, "type": "nonexistent", "point": "after_action",
                 "params": {}},
            ])


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------

class TestPerturbationEngine(unittest.TestCase):

    def test_disabled_by_default(self):
        engine = PerturbationEngine({})
        self.assertFalse(engine.enabled)
        records = engine.apply_at(1, "after_action", {})
        self.assertEqual(records, [])

    def test_disabled_explicit(self):
        engine = PerturbationEngine({"perturbations": {"enabled": False}})
        self.assertFalse(engine.enabled)

    def test_enabled_applies(self):
        config = {
            "perturbations": {
                "enabled": True,
                "seed": 42,
                "schedule": [
                    {"step": 1, "type": "actuator_drop",
                     "point": "before_execute",
                     "params": {"replacement": "no_op"}},
                ],
            }
        }
        engine = PerturbationEngine(config)
        self.assertTrue(engine.enabled)
        ctx = {"command": "move_forward"}
        records = engine.apply_at(1, "before_execute", ctx)
        self.assertEqual(len(records), 1)
        self.assertEqual(ctx["command"], "no_op")

    def test_no_perturbation_at_wrong_step(self):
        config = {
            "perturbations": {
                "enabled": True,
                "seed": 42,
                "schedule": [
                    {"step": 5, "type": "actuator_drop",
                     "point": "before_execute", "params": {}},
                ],
            }
        }
        engine = PerturbationEngine(config)
        ctx = {"command": "move_forward"}
        records = engine.apply_at(1, "before_execute", ctx)
        self.assertEqual(records, [])
        self.assertEqual(ctx["command"], "move_forward")

    def test_zero_footprint_no_rng(self):
        engine = PerturbationEngine({"perturbations": {"enabled": False}})
        self.assertIsNone(engine._rng)
        self.assertIsNone(engine._schedule)


# ---------------------------------------------------------------------------
# Config validation
# ---------------------------------------------------------------------------

class TestValidatePerturbationConfig(unittest.TestCase):

    def test_valid_disabled(self):
        errors = validate_perturbation_config(
            {"perturbations": {"enabled": False}}
        )
        self.assertEqual(errors, [])

    def test_valid_enabled_with_schedule(self):
        errors = validate_perturbation_config({
            "perturbations": {
                "enabled": True,
                "schedule": [
                    {"step": 1, "type": "actuator_drop",
                     "point": "before_execute", "params": {}},
                ],
            }
        })
        self.assertEqual(errors, [])

    def test_enabled_empty_schedule(self):
        errors = validate_perturbation_config({
            "perturbations": {"enabled": True, "schedule": []}
        })
        self.assertEqual(len(errors), 1)
        self.assertIn("empty", errors[0])

    def test_disabled_nonempty_schedule(self):
        errors = validate_perturbation_config({
            "perturbations": {
                "enabled": False,
                "schedule": [
                    {"step": 1, "type": "actuator_drop",
                     "point": "before_execute", "params": {}},
                ],
            }
        })
        self.assertEqual(len(errors), 1)
        self.assertIn("non-empty", errors[0])

    def test_no_perturbation_config(self):
        errors = validate_perturbation_config({})
        self.assertEqual(errors, [])


# ---------------------------------------------------------------------------
# Frame drop (no PIL dependency required for test)
# ---------------------------------------------------------------------------

class TestSensorFrameDrop(unittest.TestCase):

    def test_record_type(self):
        p = SensorFrameDrop()
        ctx = {"images": {}}
        record = p.apply(ctx, random.Random(0))
        self.assertEqual(record["type"], "sensor_frame_drop")


if __name__ == "__main__":
    unittest.main()
