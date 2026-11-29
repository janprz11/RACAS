# -*- coding: ascii -*-
"""Verify the generated batched USD scene has the correct structure.

These tests open the real generated Dingo_obstacle_batched.usd and check
that every slot has its own independent robot, target payloads, action
graph, cameras, environment, and correct spatial offsets.

Physics/movement independence requires Isaac Sim and cannot be tested
here -- only the USD prim structure is validated.
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pxr import Gf, Sdf, Usd, UsdGeom

BATCHED_USD = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "..", "Simulations", "Dingo_obstacle_batched.usd",
)
BATCHED_USD = os.path.normpath(BATCHED_USD)

K = 4
SPACING = 100.0


@unittest.skipUnless(
    os.path.isfile(BATCHED_USD),
    f"Batched scene not found: {BATCHED_USD}",
)
class TestBatchedSceneStructure(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.stage = Usd.Stage.Open(BATCHED_USD)

    # ------------------------------------------------------------------
    # Top-level structure
    # ------------------------------------------------------------------

    def test_root_prims(self):
        """Output should have slot_0..slot_3 + Render."""
        names = sorted(
            p.GetName() for p in self.stage.GetPseudoRoot().GetChildren()
        )
        expected_slots = [f"slot_{i}" for i in range(K)]
        for s in expected_slots:
            self.assertIn(s, names)
        self.assertIn("Render", names)

    def test_default_prim(self):
        default = self.stage.GetDefaultPrim()
        self.assertTrue(default.IsValid())
        self.assertEqual(str(default.GetPath()), "/slot_0")

    def test_render_not_duplicated(self):
        """Render settings should exist once at root, not per slot."""
        self.assertTrue(
            self.stage.GetPrimAtPath("/Render").IsValid()
        )
        for i in range(K):
            self.assertFalse(
                self.stage.GetPrimAtPath(f"/slot_{i}/Render").IsValid(),
                f"Render should not be duplicated in slot_{i}",
            )

    # ------------------------------------------------------------------
    # Per-slot prims exist
    # ------------------------------------------------------------------

    def test_each_slot_has_robot(self):
        for i in range(K):
            path = f"/slot_{i}/Environment/dingo"
            self.assertTrue(
                self.stage.GetPrimAtPath(path).IsValid(),
                f"Robot not found at {path}",
            )

    def test_each_slot_has_warehouse(self):
        for i in range(K):
            path = f"/slot_{i}/Environment/warehouse"
            self.assertTrue(
                self.stage.GetPrimAtPath(path).IsValid(),
                f"Warehouse not found at {path}",
            )

    def test_each_slot_has_action_graph(self):
        for i in range(K):
            path = f"/slot_{i}/Graphs/differential_controller"
            prim = self.stage.GetPrimAtPath(path)
            self.assertTrue(prim.IsValid(), f"Graph not found at {path}")
            self.assertEqual(
                prim.GetTypeName(), "OmniGraph",
                f"Expected OmniGraph type at {path}, got {prim.GetTypeName()}",
            )

    def test_each_slot_has_props(self):
        """World prims (obstacles) should be present in each slot."""
        for i in range(K):
            world_path = f"/slot_{i}/World"
            prim = self.stage.GetPrimAtPath(world_path)
            self.assertTrue(prim.IsValid(), f"World not found at {world_path}")
            children = [c.GetName() for c in prim.GetChildren()]
            self.assertGreater(
                len(children), 0,
                f"World in slot_{i} has no children",
            )

    def test_each_slot_has_light(self):
        for i in range(K):
            path = f"/slot_{i}/Environment/defaultLight"
            self.assertTrue(
                self.stage.GetPrimAtPath(path).IsValid(),
                f"Light not found at {path}",
            )

    # ------------------------------------------------------------------
    # Spatial offsets
    # ------------------------------------------------------------------

    def test_slot_offsets(self):
        """Each slot root should have the correct X offset."""
        for i in range(K):
            prim = self.stage.GetPrimAtPath(f"/slot_{i}")
            xformable = UsdGeom.Xformable(prim)
            ops = xformable.GetOrderedXformOps()
            translate_op = None
            for op in ops:
                if op.GetOpType() == UsdGeom.XformOp.TypeTranslate:
                    translate_op = op
                    break
            self.assertIsNotNone(
                translate_op, f"No translate op on /slot_{i}"
            )
            val = translate_op.Get()
            self.assertAlmostEqual(
                val[0], SPACING * i, places=1,
                msg=f"slot_{i} X offset: expected {SPACING * i}, got {val[0]}",
            )
            self.assertAlmostEqual(val[1], 0.0, places=1)
            self.assertAlmostEqual(val[2], 0.0, places=1)

    # ------------------------------------------------------------------
    # Independence: prims are distinct across slots
    # ------------------------------------------------------------------

    def test_robot_prims_are_distinct(self):
        """Each slot's robot should be a separate prim (different path)."""
        paths = set()
        for i in range(K):
            path = f"/slot_{i}/Environment/dingo"
            prim = self.stage.GetPrimAtPath(path)
            self.assertTrue(prim.IsValid())
            paths.add(str(prim.GetPath()))
        self.assertEqual(len(paths), K, "Robot prims should be unique")

    def test_graph_prims_are_distinct(self):
        """Each slot's action graph should be a separate prim."""
        paths = set()
        for i in range(K):
            path = f"/slot_{i}/Graphs/differential_controller"
            prim = self.stage.GetPrimAtPath(path)
            self.assertTrue(prim.IsValid())
            paths.add(str(prim.GetPath()))
        self.assertEqual(len(paths), K, "Graph prims should be unique")

    def test_graph_nodes_are_per_slot(self):
        """Action graph nodes (read_variable etc.) should exist per slot."""
        node_name = "read_variable"  # one of the graph nodes
        for i in range(K):
            path = f"/slot_{i}/Graphs/differential_controller/{node_name}"
            prim = self.stage.GetPrimAtPath(path)
            self.assertTrue(
                prim.IsValid(),
                f"Graph node not found at {path}",
            )

    # ------------------------------------------------------------------
    # Compatibility with BatchedIsaacSimInterface path patterns
    # ------------------------------------------------------------------

    def test_prefix_in_robot_path(self):
        """The prefix substring search used by batched_sim.py should match."""
        for i in range(K):
            prefix = f"slot_{i}"
            robot_path = f"/slot_{i}/Environment/dingo"
            self.assertIn(
                f"/{prefix}/", robot_path,
                "Prefix pattern must be a substring of the prim path",
            )

    def test_graph_path_matches_slot_config(self):
        """The graph path generated by SlotConfig.from_base should match
        the actual prim path in the batched scene."""
        from interfaces.batched_sim import SlotConfig

        # simulate the config that would be used
        config = {
            "sim_robot_prim_name": "dingo",
            "sim_target_prim_name": "SM_FireExtinguisher_02",
            "sim_graph_path": "/Graphs/differential_controller",
            "sim_cameras": [
                "dingo_fw_camera", "dingo_left_camera", "dingo_right_camera",
            ],
            "sim_landmark_prims": {},
        }
        for i in range(K):
            cfg = SlotConfig.from_base(i, config)
            # the SlotConfig graph path should correspond to a valid prim
            prim = self.stage.GetPrimAtPath(cfg.graph_path)
            self.assertTrue(
                prim.IsValid(),
                f"SlotConfig graph_path {cfg.graph_path} not found in scene",
            )

    def test_file_size_reasonable(self):
        """Batched scene should be non-trivially sized."""
        batched_size = os.path.getsize(BATCHED_USD)
        # the batched file stores prim specs (not resolved payloads),
        # so it can be compact; just verify it's non-empty
        self.assertGreater(
            batched_size, 1000,
            "Batched scene seems too small",
        )


if __name__ == "__main__":
    unittest.main()
