# -*- coding: ascii -*-
"""Test robot independence in the batched scene.

Run with Isaac Sim's Python:

    ~/.local/share/ov/pkg/isaac-sim-*/python.sh \
        tools/test_robot_independence.py \
        --usd /path/to/Dingo_obstacle_batched.usd \
        --k 4

For each slot, this script activates the Forward variable on that slot's
action graph only, steps the simulation, and checks whether the other
robots stayed still.  A pass means the robots are independent.
"""

from __future__ import annotations

import argparse
import math
import sys
import time


def get_robot_positions(stage, slots, xform_cache):
    """Read world-space position of each slot's robot."""
    from pxr import UsdGeom

    positions = {}
    for slot_id, info in slots.items():
        prim = stage.GetPrimAtPath(info["robot_body"])
        xform = xform_cache.GetLocalToWorldTransform(prim)
        pos = xform.ExtractTranslation()
        positions[slot_id] = (float(pos[0]), float(pos[1]), float(pos[2]))
    return positions


def distance(a, b):
    return math.sqrt(sum((ai - bi) ** 2 for ai, bi in zip(a, b)))


def main():
    parser = argparse.ArgumentParser(
        description="Test robot independence in the batched scene.",
    )
    parser.add_argument(
        "--usd", required=True,
        help="Path to the batched USD scene.",
    )
    parser.add_argument(
        "--k", type=int, default=4,
        help="Number of slots to test (default: 4).",
    )
    parser.add_argument(
        "--steps", type=int, default=120,
        help="Physics steps per movement test (default: 120).",
    )
    parser.add_argument(
        "--headless", action="store_true", default=True,
        help="Run headless (default: True).",
    )
    args = parser.parse_args()

    # ---- start Isaac Sim ----
    from isaacsim import SimulationApp

    sim_config = {
        "headless": args.headless,
        "width": 1280,
        "height": 720,
        "anti_aliasing": 0,
    }
    print("Starting Isaac Sim...", flush=True)
    app = SimulationApp(launch_config=sim_config)

    import carb
    settings = carb.settings.get_settings()
    settings.set("/app/asyncRendering", True)
    settings.set("/log/level", "error")
    settings.set("/log/fileLogLevel", "error")
    settings.set("/log/outputStreamLevel", "error")

    import omni.usd
    import omni.graph.core as og
    from isaacsim.core.api import World
    from isaacsim.core.utils.stage import is_stage_loading
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    # ---- load scene ----
    print(f"Loading scene: {args.usd}", flush=True)
    omni.usd.get_context().open_stage(args.usd)
    while is_stage_loading():
        app.update()
    print("Scene loaded.", flush=True)

    stage = omni.usd.get_context().get_stage()
    world = World(stage_units_in_meters=1.0)

    import omni.timeline
    timeline = omni.timeline.get_timeline_interface()
    world.play()

    # ---- discover slots ----
    K = args.k
    slots = {}

    for i in range(K):
        prefix = f"slot_{i}"
        info = {"prefix": prefix}

        # find action graph
        graph_path = f"/{prefix}/Graphs/differential_controller"
        graph = og.get_graph_by_path(graph_path)
        if graph is None:
            print(f"ERROR: graph not found at {graph_path}")
            sys.exit(1)
        info["graph"] = graph
        info["context"] = graph.get_default_graph_context()
        info["var_forward"] = graph.find_variable("Forward")
        info["var_backward"] = graph.find_variable("Backward")
        info["var_left"] = graph.find_variable("Left")
        info["var_right"] = graph.find_variable("Right")

        if info["var_forward"] is None:
            print(f"ERROR: Forward variable not found in {graph_path}")
            sys.exit(1)

        # find robot rigid body
        robot_body = None
        for prim in stage.Traverse():
            prim_path = str(prim.GetPath())
            if (
                prim.GetName() == "dingo"
                and prim.IsA(UsdGeom.Xformable)
                and f"/{prefix}/" in prim_path
            ):
                # search for rigid body child
                for child in Usd.PrimRange(prim):
                    if child.HasAPI(UsdPhysics.RigidBodyAPI):
                        robot_body = str(child.GetPath())
                        break
                break

        if robot_body is None:
            print(f"ERROR: robot body not found for {prefix}")
            sys.exit(1)

        info["robot_body"] = robot_body
        slots[i] = info
        print(f"  {prefix}: graph={graph_path}, body={robot_body}")

    # ---- warmup ----
    print("\nWarming up (60 frames)...", flush=True)
    for _ in range(60):
        world.step(render=True)
    print("Warmup done.\n", flush=True)

    # ---- test: move each robot individually ----
    xform_cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    all_passed = True
    move_threshold = 0.01   # meters: anything above this counts as movement
    still_threshold = 0.005  # meters: anything below this counts as still

    for active_slot in range(K):
        print(f"=== Test: activate Forward on slot {active_slot} only ===")

        # record positions before
        pos_before = get_robot_positions(stage, slots, xform_cache)
        for sid, pos in sorted(pos_before.items()):
            print(f"  before slot {sid}: x={pos[0]:.4f} y={pos[1]:.4f} z={pos[2]:.4f}")

        # activate Forward on the active slot
        info = slots[active_slot]
        info["var_forward"].set(info["context"], True)

        # step simulation
        for _ in range(args.steps):
            world.step(render=True)

        # deactivate
        info["var_forward"].set(info["context"], False)

        # let physics settle
        for _ in range(30):
            world.step(render=True)

        # record positions after
        xform_cache = UsdGeom.XformCache(Usd.TimeCode.Default())
        pos_after = get_robot_positions(stage, slots, xform_cache)
        for sid, pos in sorted(pos_after.items()):
            print(f"  after  slot {sid}: x={pos[0]:.4f} y={pos[1]:.4f} z={pos[2]:.4f}")

        # check results
        print()
        test_passed = True
        for sid in range(K):
            d = distance(pos_before[sid], pos_after[sid])
            if sid == active_slot:
                if d > move_threshold:
                    print(f"  slot {sid}: MOVED {d:.4f}m  [OK - this was the active slot]")
                else:
                    print(f"  slot {sid}: STILL {d:.4f}m  [FAIL - active slot should have moved!]")
                    test_passed = False
            else:
                if d < still_threshold:
                    print(f"  slot {sid}: STILL {d:.4f}m  [OK - should not move]")
                else:
                    print(f"  slot {sid}: MOVED {d:.4f}m  [FAIL - inactive slot moved!]")
                    test_passed = False

        status = "PASS" if test_passed else "FAIL"
        print(f"  >>> Test slot {active_slot}: {status}\n")
        if not test_passed:
            all_passed = False

    # ---- also test rotation ----
    print("=== Test: activate Left rotation on slot 0 only ===")

    def get_robot_yaws(stage, slots, xform_cache):
        yaws = {}
        for slot_id, info in slots.items():
            prim = stage.GetPrimAtPath(info["robot_body"])
            xform = xform_cache.GetLocalToWorldTransform(prim)
            rot = xform.ExtractRotationQuat()
            w = float(rot.GetReal())
            imag = rot.GetImaginary()
            x, y, z = float(imag[0]), float(imag[1]), float(imag[2])
            siny = 2.0 * (w * z + x * y)
            cosy = 1.0 - 2.0 * (y * y + z * z)
            yaws[slot_id] = math.degrees(math.atan2(siny, cosy))
        return yaws

    xform_cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    yaw_before = get_robot_yaws(stage, slots, xform_cache)
    for sid, yaw in sorted(yaw_before.items()):
        print(f"  before slot {sid}: yaw={yaw:.2f} deg")

    info = slots[0]
    info["var_left"].set(info["context"], True)
    for _ in range(args.steps):
        world.step(render=True)
    info["var_left"].set(info["context"], False)
    for _ in range(30):
        world.step(render=True)

    xform_cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    yaw_after = get_robot_yaws(stage, slots, xform_cache)
    for sid, yaw in sorted(yaw_after.items()):
        print(f"  after  slot {sid}: yaw={yaw:.2f} deg")

    print()
    rot_threshold = 0.5  # degrees
    rot_test_passed = True
    for sid in range(K):
        d_yaw = abs(yaw_after[sid] - yaw_before[sid])
        if sid == 0:
            if d_yaw > rot_threshold:
                print(f"  slot {sid}: ROTATED {d_yaw:.2f} deg  [OK - active slot]")
            else:
                print(f"  slot {sid}: STILL   {d_yaw:.2f} deg  [FAIL - should have rotated]")
                rot_test_passed = False
        else:
            if d_yaw < rot_threshold:
                print(f"  slot {sid}: STILL   {d_yaw:.2f} deg  [OK - should not rotate]")
            else:
                print(f"  slot {sid}: ROTATED {d_yaw:.2f} deg  [FAIL - should not rotate]")
                rot_test_passed = False

    status = "PASS" if rot_test_passed else "FAIL"
    print(f"  >>> Rotation test: {status}\n")
    if not rot_test_passed:
        all_passed = False

    # ---- summary ----
    print("=" * 50)
    if all_passed:
        print("ALL TESTS PASSED: robots are independent.")
    else:
        print("SOME TESTS FAILED: robots are NOT fully independent.")
    print("=" * 50)

    app.close()
    sys.exit(0 if all_passed else 1)


if __name__ == "__main__":
    main()
