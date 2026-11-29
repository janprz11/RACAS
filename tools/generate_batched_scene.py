# -*- coding: ascii -*-
"""Generate a batched USD scene from a base scene.

Duplicates all prims from the base scene K times, each under a
``slot_{i}/`` prefix with a spatial offset.  Action graphs, cameras,
robots, targets, and all other prims are copied faithfully.

Whenever the base scene changes, re-run this script to regenerate the
batched scene -- it is a single-command operation.

Usage (standalone -- requires ``pxr`` / OpenUSD, or Isaac Sim Python):

    python tools/generate_batched_scene.py \\
        --base  /path/to/Dingo_obstacle.usd \\
        --out   /path/to/Dingo_obstacle_batched.usd \\
        --k     4 \\
        --spacing 100.0

Usage (from Python):

    from tools.generate_batched_scene import generate_batched_scene
    generate_batched_scene(
        base_usd="/path/to/Dingo_obstacle.usd",
        output_usd="/path/to/Dingo_obstacle_batched.usd",
        k=4,
        spacing=100.0,
    )
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Any


def _collect_root_prims(stage: Any) -> list[str]:
    """Return names of all root-level prims in a stage."""
    root = stage.GetPseudoRoot()
    return [str(child.GetName()) for child in root.GetChildren()]


# Root prims that are global (not per-slot) and should be copied once
# rather than duplicated under every slot prefix.
GLOBAL_PRIMS = {"Render"}


def _fix_path_references(
    stage: Any, prefix: str, slot_prims: list[str]
) -> None:
    """Rewrite relationship targets that still point to original paths.

    After ``Sdf.CopySpec``, relationships inside copied prims (e.g. the
    ArticulationController's ``inputs:targetPrim``) still point to the
    original un-prefixed paths like ``/Environment/dingo``.  This function
    rewrites them to ``/{prefix}/Environment/dingo``.
    """
    from pxr import Sdf

    slot_root = f"/{prefix}"
    # build the set of original root paths that were copied into this slot
    original_roots = [f"/{p}" for p in slot_prims]

    fixed = 0
    for prim in stage.Traverse():
        prim_path = str(prim.GetPath())
        # only process prims under this slot
        if not prim_path.startswith(slot_root + "/"):
            continue
        for rel in prim.GetRelationships():
            targets = rel.GetTargets()
            new_targets = []
            changed = False
            for target in targets:
                target_str = str(target)
                # if target points to an original root (not yet prefixed)
                # and doesn't already start with the slot prefix, fix it
                if (
                    not target_str.startswith(slot_root + "/")
                    and any(
                        target_str == root or target_str.startswith(root + "/")
                        for root in original_roots
                    )
                ):
                    new_target = Sdf.Path(f"{slot_root}{target_str}")
                    new_targets.append(new_target)
                    changed = True
                else:
                    new_targets.append(target)
            if changed:
                rel.SetTargets(new_targets)
                fixed += 1
                print(
                    f"  fixed {prim_path} {rel.GetName()}: "
                    f"{[str(t) for t in targets]} -> "
                    f"{[str(t) for t in new_targets]}"
                )
    if fixed:
        print(f"  fixed {fixed} path reference(s)")


def generate_batched_scene(
    base_usd: str,
    output_usd: str,
    k: int = 4,
    spacing: float = 100.0,
    slot_prefix: str = "slot_{i}",
    axis: str = "x",
) -> str:
    """Create a batched USD by copying base scene prims K times.

    Parameters
    ----------
    base_usd : str
        Path to the single-robot base scene.
    output_usd : str
        Where to write the batched scene.
    k : int
        Number of slots (1..8).
    spacing : float
        Meters between slot origins along *axis*.
    slot_prefix : str
        Naming template; ``{i}`` is replaced with the slot index.
    axis : str
        Offset axis: ``"x"`` (default), ``"y"``, or ``"z"``.

    Returns
    -------
    str
        Absolute path of the written USD file.
    """
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux

    if k < 1 or k > 8:
        raise ValueError(f"k must be 1..8, got {k}")

    if not os.path.isfile(base_usd):
        raise FileNotFoundError(f"Base USD not found: {base_usd}")

    base_usd = os.path.abspath(base_usd)
    output_usd = os.path.abspath(output_usd)

    # ---- open base stage (read-only) ----
    src_stage = Usd.Stage.Open(base_usd)
    src_layer = src_stage.GetRootLayer()
    root_prims = _collect_root_prims(src_stage)
    print(f"Base scene: {base_usd}")
    print(f"  root prims: {root_prims}")

    # separate per-slot prims from global prims
    slot_prims = [p for p in root_prims if p not in GLOBAL_PRIMS]
    global_prims = [p for p in root_prims if p in GLOBAL_PRIMS]
    if global_prims:
        print(f"  global (copied once): {global_prims}")
    print(f"  per-slot (copied K times): {slot_prims}")

    # ---- create output stage ----
    # remove existing file to start fresh
    if os.path.exists(output_usd):
        os.remove(output_usd)
    dst_stage = Usd.Stage.CreateNew(output_usd)
    dst_layer = dst_stage.GetRootLayer()

    # copy stage metadata (up axis, meters per unit)
    if UsdGeom.GetStageUpAxis(src_stage):
        UsdGeom.SetStageUpAxis(dst_stage, UsdGeom.GetStageUpAxis(src_stage))
    if UsdGeom.GetStageMetersPerUnit(src_stage) != 1.0:
        UsdGeom.SetStageMetersPerUnit(
            dst_stage, UsdGeom.GetStageMetersPerUnit(src_stage)
        )

    # ---- copy global prims once at root level ----
    for prim_name in global_prims:
        src_path = Sdf.Path(f"/{prim_name}")
        dst_path = Sdf.Path(f"/{prim_name}")
        ok = Sdf.CopySpec(src_layer, src_path, dst_layer, dst_path)
        if ok:
            print(f"  global: copied /{prim_name} -> {dst_path}")
        else:
            print(f"  WARNING: failed to copy global /{prim_name}")

    # ---- copy per-slot prims K times ----
    axis_index = {"x": 0, "y": 1, "z": 2}[axis.lower()]

    for i in range(k):
        prefix = slot_prefix.replace("{i}", str(i))
        print(f"\n--- Slot {i}: {prefix} ---")

        # create the slot root xform
        slot_root_path = Sdf.Path(f"/{prefix}")
        dst_stage.DefinePrim(slot_root_path, "Xform")

        # copy every per-slot root prim under this slot
        for prim_name in slot_prims:
            src_path = Sdf.Path(f"/{prim_name}")
            dst_path = Sdf.Path(f"/{prefix}/{prim_name}")

            ok = Sdf.CopySpec(src_layer, src_path, dst_layer, dst_path)
            if ok:
                print(f"  copied /{prim_name} -> {dst_path}")
            else:
                print(f"  WARNING: failed to copy /{prim_name} -> {dst_path}")

        # fix up internal prim path references in copied prims
        # (e.g. action graph nodes that reference the robot articulation)
        _fix_path_references(dst_stage, prefix, slot_prims)

        # apply spatial offset to the slot root
        slot_prim = dst_stage.GetPrimAtPath(slot_root_path)
        slot_xform = UsdGeom.Xformable(slot_prim)
        offset = [0.0, 0.0, 0.0]
        offset[axis_index] = spacing * i
        slot_xform.AddTranslateOp(
            opSuffix="slot_offset"
        ).Set(Gf.Vec3d(*offset))
        print(f"  offset: {offset}")

    # set default prim to the first slot (Isaac Sim needs a default prim)
    first_prefix = slot_prefix.replace("{i}", "0")
    default_prim = dst_stage.GetPrimAtPath(f"/{first_prefix}")
    if default_prim:
        dst_stage.SetDefaultPrim(default_prim)

    dst_stage.GetRootLayer().Save()
    print(f"\nBatched scene written to: {output_usd}")
    print(f"  slots: {k}, spacing: {spacing}m, axis: {axis}")
    print(f"  per-slot prims: {slot_prims}")
    if global_prims:
        print(f"  global prims: {global_prims}")

    # summary: list resulting top-level structure
    result_prims = _collect_root_prims(dst_stage)
    print(f"  output root prims: {result_prims}")

    return output_usd


def inspect_scene(usd_path: str, max_depth: int = 3) -> None:
    """Print the prim hierarchy of a USD scene (for debugging)."""
    from pxr import Usd

    stage = Usd.Stage.Open(usd_path)
    print(f"\nScene: {usd_path}")
    default = stage.GetDefaultPrim()
    print(f"Default prim: {default.GetPath() if default else '(none)'}")
    print(f"Up axis: {stage.GetMetadata('upAxis')}")
    print(f"\nPrim hierarchy (depth <= {max_depth}):")

    def _walk(prim: Any, depth: int) -> None:
        if depth > max_depth:
            return
        indent = "  " * depth
        type_name = prim.GetTypeName() or "(untyped)"
        print(f"{indent}{prim.GetPath()} [{type_name}]")
        for child in prim.GetChildren():
            _walk(child, depth + 1)

    for prim in stage.GetPseudoRoot().GetChildren():
        _walk(prim, 0)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate a batched USD scene from a base scene.",
    )
    sub = parser.add_subparsers(dest="command")

    # --- generate ---
    gen = sub.add_parser("generate", help="Generate batched scene.")
    gen.add_argument(
        "--base", required=True,
        help="Path to the base (single-robot) USD scene.",
    )
    gen.add_argument(
        "--out", required=True,
        help="Output path for the batched USD scene.",
    )
    gen.add_argument(
        "--k", type=int, default=4,
        help="Number of slots (default: 4, max: 8).",
    )
    gen.add_argument(
        "--spacing", type=float, default=100.0,
        help="Meters between slot origins (default: 100.0).",
    )
    gen.add_argument(
        "--prefix", default="slot_{i}",
        help="Slot naming template (default: 'slot_{i}').",
    )
    gen.add_argument(
        "--axis", default="x", choices=["x", "y", "z"],
        help="Offset axis (default: x).",
    )

    # --- inspect ---
    ins = sub.add_parser("inspect", help="Print scene prim hierarchy.")
    ins.add_argument("usd", help="Path to USD scene.")
    ins.add_argument(
        "--depth", type=int, default=3,
        help="Max hierarchy depth (default: 3).",
    )

    args = parser.parse_args()

    if args.command == "generate":
        generate_batched_scene(
            base_usd=args.base,
            output_usd=args.out,
            k=args.k,
            spacing=args.spacing,
            slot_prefix=args.prefix,
            axis=args.axis,
        )
    elif args.command == "inspect":
        inspect_scene(args.usd, max_depth=args.depth)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
