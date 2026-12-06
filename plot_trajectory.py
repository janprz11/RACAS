#!/usr/bin/env python3
# -*- coding: ascii -*-

# top-view trajectory plot with obstacles from a batched run log directory

import argparse
import json
import math
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np


# non-obstacle prim name fragments to skip; matches batched_sim.py filtering
_SKIP_NAMES = (
    "warehouse", "SM_floor", "FloorDecal", "WallA", "SM_Ceiling",
    "SM_Light", "RectLight", "PillarPartA_9M",
)

# colour lookup by prim name substring
_COLOUR_MAP = [
    ("CardBox",       "#c49a6c"),
    ("Palette",       "#a07840"),
    ("PaletteA",      "#a07840"),
    ("WetFloorSign",  "#e8d44d"),
    ("TrafficCone",   "#ff6600"),
    ("Pillar",        "#999999"),
    ("RackFrame",     "#555555"),
    ("Rackshield",    "#555555"),
    ("RackLong",      "#7a7a7a"),
    ("Pushcart",      "#4477aa"),
    ("FuseBox",       "#888888"),
    ("FireExt",       "#cc3333"),
    ("Barel",         "#5588bb"),
    ("Monitor",       "#336699"),
    ("SM_PC",         "#336699"),
    ("Boxes",         "#c49a6c"),
    ("KLT_Bins",      "#667788"),
]


def _colour_for_prim(name: str) -> str:
    for substr, colour in _COLOUR_MAP:
        if substr in name:
            return colour
    return "#aaaaaa"


def load_obstacles_from_scene_prims(scene_prims_path: Path) -> list[dict]:
    # load obstacle rectangles from a scene_prims.json dump
    with open(scene_prims_path) as f:
        prims = json.load(f)

    obstacles = list()
    seen = set()

    for p in prims:
        path = p["path"]
        # only slot_0 prims or non-batched root prims
        if not (path.startswith("/slot_0/") or not path.startswith("/slot_")):
            continue

        ext = p.get("extent")
        if ext is None:
            continue

        depth = path.count("/")
        if depth < 2 or depth > 5:
            continue

        name = path.rsplit("/", 1)[-1]
        if any(skip in name for skip in _SKIP_NAMES):
            continue

        # ground-level only
        if ext["min"][2] > 0.5:
            continue

        sx, sy = ext["size"][0], ext["size"][1]
        if sx < 0.05 and sy < 0.05:
            continue

        # de-duplicate overlapping parent/child bboxes
        cx = (ext["min"][0] + ext["max"][0]) / 2.0
        cy = (ext["min"][1] + ext["max"][1]) / 2.0
        key = (round(cx, 1), round(cy, 1), round(sx, 1), round(sy, 1))
        if key in seen:
            continue
        seen.add(key)

        obstacles.append({
            "label": None,
            "xy": (cx, cy),
            "size": (sx, sy),
            "yaw_deg": 0.0,
            "color": _colour_for_prim(path),
        })

    return obstacles


# warehouse wall bounds from scene_prims.json wall segments at z=0;
# inner edges of the 0.2m-thick wall panels
WAREHOUSE_WALLS = {
    "x_min": -10.33,
    "x_max": 9.41,
    "y_min": -12.20,
    "y_max": 18.00,
    "thickness": 0.2,
}


def quat_to_yaw(w: float, z: float) -> float:
    # convert a z-up quaternion (w, x=0, y=0, z) to yaw in degrees
    return math.degrees(2 * math.atan2(z, w))


def load_slot_trajectory(slot_dir: Path, slot_id: int,
                         slot_spacing: float = 100.0) -> tuple[list[float], list[float], list[float], tuple[float, float] | None, dict | None]:
    # return lists of (x, y, yaw_deg) for robot, plus target (x, y) and bbox;
    # coordinates in steps.jsonl are in slot-local frame; for backward
    # compatibility with older logs that stored world-frame coordinates,
    # the per-slot x offset is subtracted when the first robot x position
    # suggests world-frame values
    steps_file = slot_dir / "steps.jsonl"
    xs, ys, yaws = list(), list(), list()
    target_xy = None
    warehouse_bbox = None
    x_offset = 0.0
    with open(steps_file) as f:
        for line in f:
            d = json.loads(line)
            gt = d.get("ground_truth")
            if gt is None:
                continue
            rp = gt["robot_pose"]["position"]
            # auto-detect world-frame logs: if the first x is far from
            # the expected local range, assume world-frame coordinates
            if not xs and slot_id > 0:
                expected_offset = slot_spacing * slot_id
                if abs(rp["x"]) > expected_offset * 0.5:
                    x_offset = expected_offset
            xs.append(rp["x"] - x_offset)
            ys.append(rp["y"])
            rq = gt["robot_pose"]["orientation_quat"]
            yaws.append(quat_to_yaw(rq["w"], rq["z"]))
            if target_xy is None:
                tp = gt["target_pose"]["position"]
                target_xy = (tp["x"] - x_offset, tp["y"])
            if warehouse_bbox is None and gt.get("warehouse_bbox"):
                wb = gt["warehouse_bbox"]
                warehouse_bbox = {
                    "min_x": wb["min"]["x"] - x_offset,
                    "min_y": wb["min"]["y"],
                    "max_x": wb["max"]["x"] - x_offset,
                    "max_y": wb["max"]["y"],
                }
    return xs, ys, yaws, target_xy, warehouse_bbox


def draw_obstacle(ax: plt.Axes, info: dict) -> None:
    # draw a rotated rectangle for an obstacle
    cx, cy = info["xy"]
    w, h = info["size"]
    angle = info.get("yaw_deg", 0)
    rect = mpatches.FancyBboxPatch(
        (-w / 2, -h / 2), w, h,
        boxstyle="round,pad=0.02",
        facecolor=info["color"],
        edgecolor="black",
        linewidth=0.8,
        alpha=0.7,
    )
    t = (
        plt.matplotlib.transforms.Affine2D()
        .rotate_deg(angle)
        .translate(cx, cy)
        + ax.transData
    )
    rect.set_transform(t)
    ax.add_patch(rect)


def plot(log_dir: Path, slots: list[int] | None = None,
         scene_prims: Path | None = None) -> None:
    # discover available slot directories; supports both old naming
    # (slot_0/) and multi-episode naming (slot_0_ep1/, slot_0_ep2/, ...)
    import re
    _slot_re = re.compile(r"^slot_(\d+)(?:_ep(\d+))?$")
    slot_dirs: dict[int, list[Path]] = {}
    for p in log_dir.iterdir():
        if not p.is_dir():
            continue
        m = _slot_re.match(p.name)
        if m is None:
            continue
        sid = int(m.group(1))
        ep = int(m.group(2)) if m.group(2) else 0
        slot_dirs.setdefault(sid, []).append(p)
    # sort episode dirs within each slot by name so ep1 < ep2 < ...
    for sid in slot_dirs:
        slot_dirs[sid].sort(key=lambda p: p.name)

    all_slots = sorted(slot_dirs.keys())
    if slots is not None:
        all_slots = [s for s in all_slots if s in slots]

    # read slot_spacing from resolved config if present
    slot_spacing = 100.0
    resolved_cfg = log_dir / "resolved_config.json"
    if resolved_cfg.exists():
        with open(resolved_cfg) as f:
            cfg = json.load(f)
        slot_spacing = float(
            cfg.get("batch", {}).get("slot_spacing", slot_spacing)
        )

    # load obstacles from scene_prims.json
    if scene_prims is None:
        scene_prims = Path("scene_prims.json")
    if scene_prims.exists():
        obstacles = load_obstacles_from_scene_prims(scene_prims)
        print(f"Loaded {len(obstacles)} obstacles from {scene_prims}")
    else:
        obstacles = list()
        print(f"Warning: {scene_prims} not found, plotting without obstacles")

    colours = plt.cm.tab10.colors

    fig, ax = plt.subplots(figsize=(12, 10))

    # draw obstacles
    for info in obstacles:
        draw_obstacle(ax, info)

    # plot each slot trajectory (all episodes concatenated per slot)
    warehouse_bbox = None
    for idx, slot_id in enumerate(all_slots):
        dirs = slot_dirs[slot_id]
        c = colours[idx % len(colours)]
        total_steps = 0

        for ep_idx, ep_dir in enumerate(dirs):
            xs, ys, yaws, target_xy, slot_bbox = load_slot_trajectory(
                ep_dir, slot_id, slot_spacing
            )
            if not xs:
                continue
            if warehouse_bbox is None and slot_bbox is not None:
                warehouse_bbox = slot_bbox
            total_steps += len(xs)

            # trajectory line; label only on first episode
            label = (f"Slot {slot_id}" if ep_idx == 0 else None)
            ax.plot(xs, ys, "-", color=c, linewidth=1.5, alpha=0.8,
                    label=label)

            # start marker
            ax.plot(xs[0], ys[0], "o", color=c, markersize=6, zorder=5)

            # end marker
            ax.plot(xs[-1], ys[-1], "s", color=c, markersize=6, zorder=5)

            # heading arrows every few steps
            step = max(1, len(xs) // 10)
            for i in range(0, len(xs), step):
                dx = 0.25 * math.cos(math.radians(yaws[i]))
                dy = 0.25 * math.sin(math.radians(yaws[i]))
                ax.arrow(xs[i], ys[i], dx, dy,
                         head_width=0.1, head_length=0.05,
                         fc=c, ec=c, alpha=0.6)

            # target
            if target_xy:
                ax.plot(*target_xy, "*", color="red", markersize=15,
                        zorder=10)

        # update legend label with total step count
        for line in ax.get_lines():
            if line.get_label() == f"Slot {slot_id}":
                n_eps = len(dirs)
                line.set_label(
                    f"Slot {slot_id} ({n_eps} eps, {total_steps} steps)"
                )

    # draw warehouse walls; use runtime bbox if logged, else hardcoded bounds
    if warehouse_bbox is not None:
        wx, wy = warehouse_bbox["min_x"], warehouse_bbox["min_y"]
        wx2, wy2 = warehouse_bbox["max_x"], warehouse_bbox["max_y"]
    else:
        w = WAREHOUSE_WALLS
        wx, wy, wx2, wy2 = w["x_min"], w["y_min"], w["x_max"], w["y_max"]

    wall_rect = mpatches.Rectangle(
        (wx, wy), wx2 - wx, wy2 - wy,
        linewidth=2, edgecolor="#555555", facecolor="#f0f0f0",
        linestyle="-", alpha=0.2, zorder=0, label="Warehouse walls",
    )
    ax.add_patch(wall_rect)
    margin = 1.5
    ax.set_xlim(wx - margin, wx2 + margin)
    ax.set_ylim(wy - margin, wy2 + margin)

    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_title(f"Top-View Trajectory -- {log_dir.name}")
    ax.set_aspect("equal")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(True, alpha=0.3)

    out_path = log_dir / "trajectory_map.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"Saved -> {out_path}")
    plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot top-view robot trajectory")
    parser.add_argument("log_dir", type=Path, help="Batched run log directory")
    parser.add_argument("--slot", type=int, nargs="+", default=None,
                        help="Slot(s) to plot (default: all)")
    parser.add_argument("--scene-prims", type=Path, default=None,
                        help="Path to scene_prims.json (default: ./scene_prims.json)")
    args = parser.parse_args()
    plot(args.log_dir, args.slot, args.scene_prims)
