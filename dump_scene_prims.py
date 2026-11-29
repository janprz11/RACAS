#!/usr/bin/env python3
# -*- coding: ascii -*-

# dump all mesh/xform prims in the loaded isaac sim stage with positions;
# run after the simulation starts (e.g. add to batched_sim.py temporarily,
# or run via isaac sim script editor)

import json
import sys


def dump_prims(stage: object, output_path: str = "scene_prims.json") -> None:
    from pxr import Usd, UsdGeom, Gf

    xform_cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    bbox_cache = UsdGeom.BBoxCache(
        Usd.TimeCode.Default(), [UsdGeom.Tokens.default_]
    )

    results = list()
    for prim in stage.Traverse():
        # skip deep mesh children, graph nodes, render prims, cameras
        path = str(prim.GetPath())
        if any(skip in path for skip in ["/Graphs/", "/Render/", "/Looks/"]):
            continue

        # only include prims that are xform or mesh at the object level;
        # skip deeply nested sub-meshes
        if not (prim.IsA(UsdGeom.Xformable)):
            continue

        # heuristic: only include prims at depth 2-4
        depth = path.count("/")
        if depth < 2 or depth > 4:
            continue

        try:
            xform = xform_cache.GetLocalToWorldTransform(prim)
            pos = xform.ExtractTranslation()
        except Exception:
            continue

        # try to get bounding box
        extent = None
        try:
            bbox = bbox_cache.ComputeWorldBound(prim)
            rng = bbox.ComputeAlignedRange()
            if not rng.IsEmpty():
                mn = rng.GetMin()
                mx = rng.GetMax()
                extent = {
                    "min": [round(mn[0], 3), round(mn[1], 3), round(mn[2], 3)],
                    "max": [round(mx[0], 3), round(mx[1], 3), round(mx[2], 3)],
                    "size": [
                        round(mx[0] - mn[0], 3),
                        round(mx[1] - mn[1], 3),
                        round(mx[2] - mn[2], 3),
                    ],
                }
        except Exception:
            pass

        results.append({
            "path": path,
            "type": prim.GetTypeName(),
            "position": {
                "x": round(float(pos[0]), 3),
                "y": round(float(pos[1]), 3),
                "z": round(float(pos[2]), 3),
            },
            "extent": extent,
        })

    # sort by path for readability
    results.sort(key=lambda r: r["path"])

    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Dumped {len(results)} prims to {output_path}")

    # also print a human-readable summary
    for r in results:
        ext = ""
        if r["extent"]:
            s = r["extent"]["size"]
            ext = f"  size=({s[0]:.1f} x {s[1]:.1f} x {s[2]:.1f})"
        p = r["position"]
        print(f"  {r['path']:60s}  pos=({p['x']:7.2f}, {p['y']:7.2f}, {p['z']:7.2f}){ext}")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        # standalone mode: load usd file
        from pxr import Usd
        stage = Usd.Stage.Open(sys.argv[1])
        dump_prims(stage)
    else:
        # isaac sim mode: use already-loaded stage
        import omni.usd
        stage = omni.usd.get_context().get_stage()
        dump_prims(stage)
