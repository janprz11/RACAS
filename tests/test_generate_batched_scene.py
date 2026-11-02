# -*- coding: ascii -*-
"""Tests for tools/generate_batched_scene.py.

Creates a minimal base USD scene, runs the generator, and verifies the
output structure.
"""

import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

from tools.generate_batched_scene import generate_batched_scene, inspect_scene


def _create_base_scene(path: str) -> str:
    """Create a minimal base USD that mimics Dingo_obstacle.usd."""
    stage = Usd.Stage.CreateNew(path)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)

    # /World
    world = stage.DefinePrim("/World", "Xform")
    stage.SetDefaultPrim(world)

    # robot: /World/dingo
    robot = stage.DefinePrim("/World/dingo", "Xform")
    # add a child with RigidBodyAPI
    body = stage.DefinePrim("/World/dingo/body", "Xform")
    UsdPhysics.RigidBodyAPI.Apply(body)

    # target: /World/SM_FireExtinguisher_02
    stage.DefinePrim("/World/SM_FireExtinguisher_02", "Xform")

    # cameras
    stage.DefinePrim("/World/dingo_fw_camera", "Camera")
    stage.DefinePrim("/World/dingo_left_camera", "Camera")
    stage.DefinePrim("/World/dingo_right_camera", "Camera")

    # action graph (root-level, outside /World)
    stage.DefinePrim("/Graphs", "Scope")
    stage.DefinePrim("/Graphs/differential_controller", "Scope")

    # some warehouse geometry
    stage.DefinePrim("/World/Warehouse", "Xform")
    stage.DefinePrim("/World/Warehouse/Wall_North", "Mesh")
    stage.DefinePrim("/World/Warehouse/Wall_South", "Mesh")

    stage.GetRootLayer().Save()
    return path


class TestGenerateBatchedScene(unittest.TestCase):

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()
        self.base_usd = os.path.join(self.tmpdir, "Dingo_obstacle.usd")
        _create_base_scene(self.base_usd)

    def tearDown(self):
        # clean up generated files
        import shutil
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_generate_k4(self):
        out = os.path.join(self.tmpdir, "Dingo_obstacle_batched.usd")
        result = generate_batched_scene(
            base_usd=self.base_usd,
            output_usd=out,
            k=4,
            spacing=100.0,
        )
        self.assertEqual(result, out)
        self.assertTrue(os.path.isfile(out))

        # open and verify structure
        stage = Usd.Stage.Open(out)
        root_names = [
            str(p.GetName())
            for p in stage.GetPseudoRoot().GetChildren()
        ]
        self.assertEqual(
            sorted(root_names),
            ["slot_0", "slot_1", "slot_2", "slot_3"],
        )

    def test_each_slot_has_robot(self):
        out = os.path.join(self.tmpdir, "batched.usd")
        generate_batched_scene(
            base_usd=self.base_usd, output_usd=out, k=4,
        )
        stage = Usd.Stage.Open(out)
        for i in range(4):
            robot_path = f"/slot_{i}/World/dingo"
            prim = stage.GetPrimAtPath(robot_path)
            self.assertTrue(
                prim.IsValid(), f"Robot not found at {robot_path}"
            )

    def test_each_slot_has_target(self):
        out = os.path.join(self.tmpdir, "batched.usd")
        generate_batched_scene(
            base_usd=self.base_usd, output_usd=out, k=4,
        )
        stage = Usd.Stage.Open(out)
        for i in range(4):
            target_path = f"/slot_{i}/World/SM_FireExtinguisher_02"
            prim = stage.GetPrimAtPath(target_path)
            self.assertTrue(
                prim.IsValid(), f"Target not found at {target_path}"
            )

    def test_each_slot_has_cameras(self):
        out = os.path.join(self.tmpdir, "batched.usd")
        generate_batched_scene(
            base_usd=self.base_usd, output_usd=out, k=4,
        )
        stage = Usd.Stage.Open(out)
        cam_names = [
            "dingo_fw_camera", "dingo_left_camera", "dingo_right_camera",
        ]
        for i in range(4):
            for cam in cam_names:
                cam_path = f"/slot_{i}/World/{cam}"
                prim = stage.GetPrimAtPath(cam_path)
                self.assertTrue(
                    prim.IsValid(), f"Camera not found at {cam_path}"
                )

    def test_each_slot_has_action_graph(self):
        out = os.path.join(self.tmpdir, "batched.usd")
        generate_batched_scene(
            base_usd=self.base_usd, output_usd=out, k=4,
        )
        stage = Usd.Stage.Open(out)
        for i in range(4):
            graph_path = f"/slot_{i}/Graphs/differential_controller"
            prim = stage.GetPrimAtPath(graph_path)
            self.assertTrue(
                prim.IsValid(), f"Graph not found at {graph_path}"
            )

    def test_each_slot_has_rigid_body(self):
        out = os.path.join(self.tmpdir, "batched.usd")
        generate_batched_scene(
            base_usd=self.base_usd, output_usd=out, k=4,
        )
        stage = Usd.Stage.Open(out)
        for i in range(4):
            body_path = f"/slot_{i}/World/dingo/body"
            prim = stage.GetPrimAtPath(body_path)
            self.assertTrue(prim.IsValid(), f"Body not found at {body_path}")
            self.assertTrue(
                prim.HasAPI(UsdPhysics.RigidBodyAPI),
                f"RigidBodyAPI missing at {body_path}",
            )

    def test_spatial_offsets(self):
        out = os.path.join(self.tmpdir, "batched.usd")
        generate_batched_scene(
            base_usd=self.base_usd, output_usd=out,
            k=4, spacing=100.0, axis="x",
        )
        stage = Usd.Stage.Open(out)
        for i in range(4):
            prim = stage.GetPrimAtPath(f"/slot_{i}")
            xformable = UsdGeom.Xformable(prim)
            ops = xformable.GetOrderedXformOps()
            # find the translate op
            translate_op = None
            for op in ops:
                if op.GetOpType() == UsdGeom.XformOp.TypeTranslate:
                    translate_op = op
                    break
            self.assertIsNotNone(
                translate_op, f"No translate op on /slot_{i}"
            )
            val = translate_op.Get()
            self.assertAlmostEqual(val[0], 100.0 * i, places=1)
            self.assertAlmostEqual(val[1], 0.0, places=1)
            self.assertAlmostEqual(val[2], 0.0, places=1)

    def test_y_axis_offset(self):
        out = os.path.join(self.tmpdir, "batched.usd")
        generate_batched_scene(
            base_usd=self.base_usd, output_usd=out,
            k=2, spacing=50.0, axis="y",
        )
        stage = Usd.Stage.Open(out)
        prim = stage.GetPrimAtPath("/slot_1")
        xformable = UsdGeom.Xformable(prim)
        ops = xformable.GetOrderedXformOps()
        translate_op = None
        for op in ops:
            if op.GetOpType() == UsdGeom.XformOp.TypeTranslate:
                translate_op = op
                break
        val = translate_op.Get()
        self.assertAlmostEqual(val[0], 0.0, places=1)
        self.assertAlmostEqual(val[1], 50.0, places=1)

    def test_custom_prefix(self):
        out = os.path.join(self.tmpdir, "batched.usd")
        generate_batched_scene(
            base_usd=self.base_usd, output_usd=out,
            k=2, slot_prefix="robot_{i}",
        )
        stage = Usd.Stage.Open(out)
        root_names = [
            str(p.GetName())
            for p in stage.GetPseudoRoot().GetChildren()
        ]
        self.assertIn("robot_0", root_names)
        self.assertIn("robot_1", root_names)
        # verify prims exist under custom prefix
        self.assertTrue(
            stage.GetPrimAtPath("/robot_0/World/dingo").IsValid()
        )

    def test_k1_single_slot(self):
        out = os.path.join(self.tmpdir, "batched.usd")
        generate_batched_scene(
            base_usd=self.base_usd, output_usd=out, k=1,
        )
        stage = Usd.Stage.Open(out)
        root_names = [
            str(p.GetName())
            for p in stage.GetPseudoRoot().GetChildren()
        ]
        self.assertEqual(root_names, ["slot_0"])

    def test_k8_max_slots(self):
        out = os.path.join(self.tmpdir, "batched.usd")
        generate_batched_scene(
            base_usd=self.base_usd, output_usd=out, k=8,
        )
        stage = Usd.Stage.Open(out)
        root_names = sorted(
            str(p.GetName())
            for p in stage.GetPseudoRoot().GetChildren()
        )
        expected = [f"slot_{i}" for i in range(8)]
        self.assertEqual(root_names, expected)

    def test_invalid_k(self):
        out = os.path.join(self.tmpdir, "batched.usd")
        with self.assertRaises(ValueError):
            generate_batched_scene(
                base_usd=self.base_usd, output_usd=out, k=0,
            )
        with self.assertRaises(ValueError):
            generate_batched_scene(
                base_usd=self.base_usd, output_usd=out, k=9,
            )

    def test_missing_base(self):
        out = os.path.join(self.tmpdir, "batched.usd")
        with self.assertRaises(FileNotFoundError):
            generate_batched_scene(
                base_usd="/nonexistent/scene.usd", output_usd=out,
            )

    def test_warehouse_geometry_copied(self):
        out = os.path.join(self.tmpdir, "batched.usd")
        generate_batched_scene(
            base_usd=self.base_usd, output_usd=out, k=2,
        )
        stage = Usd.Stage.Open(out)
        for i in range(2):
            wall = stage.GetPrimAtPath(
                f"/slot_{i}/World/Warehouse/Wall_North"
            )
            self.assertTrue(wall.IsValid(), f"Wall not found in slot {i}")

    def test_overwrite_existing(self):
        out = os.path.join(self.tmpdir, "batched.usd")
        # generate once
        generate_batched_scene(
            base_usd=self.base_usd, output_usd=out, k=2,
        )
        # generate again with different k -- should overwrite
        generate_batched_scene(
            base_usd=self.base_usd, output_usd=out, k=3,
        )
        stage = Usd.Stage.Open(out)
        root_names = sorted(
            str(p.GetName())
            for p in stage.GetPseudoRoot().GetChildren()
        )
        self.assertEqual(root_names, ["slot_0", "slot_1", "slot_2"])

    def test_inspect_runs(self):
        """Smoke test: inspect_scene should not raise."""
        inspect_scene(self.base_usd, max_depth=2)

    def test_slots_are_independent(self):
        """Verify prims in different slots are distinct objects."""
        out = os.path.join(self.tmpdir, "batched.usd")
        generate_batched_scene(
            base_usd=self.base_usd, output_usd=out, k=2,
        )
        stage = Usd.Stage.Open(out)
        robot_0 = stage.GetPrimAtPath("/slot_0/World/dingo")
        robot_1 = stage.GetPrimAtPath("/slot_1/World/dingo")
        self.assertNotEqual(
            str(robot_0.GetPath()), str(robot_1.GetPath())
        )

    def test_default_prim_set(self):
        out = os.path.join(self.tmpdir, "batched.usd")
        generate_batched_scene(
            base_usd=self.base_usd, output_usd=out, k=4,
        )
        stage = Usd.Stage.Open(out)
        default = stage.GetDefaultPrim()
        self.assertTrue(default.IsValid())
        self.assertEqual(str(default.GetPath()), "/slot_0")


if __name__ == "__main__":
    unittest.main()
