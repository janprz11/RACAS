#!/usr/bin/env python3
# -*- coding: ascii -*-

# visualize legal robot starting positions over the warehouse obstacle map;
# produces a side-by-side plot: obstacles only (left) vs obstacles + target
# exclusion zone (right)

import argparse
import json
import random
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt

# defaults matching Dingo_simulation_batched.yaml
SPAWN_X_MIN = -7.5
SPAWN_X_MAX = 8.0
SPAWN_Y_MIN = -10.0
SPAWN_Y_MAX = 16.5
ROBOT_CLEARANCE = 1.0

WAREHOUSE_WALLS = {
    "x_min": -10.33, "x_max": 9.41,
    "y_min": -12.20, "y_max": 18.00,
}

# same skip/colour logic as plot_trajectory.py and batched_sim.py
_SKIP_NAMES = (
    "Environment", "warehouse", "GroundPlane",
    "SM_floor", "FloorDecal", "WallA", "SM_Ceiling",
    "SM_Light", "RectLight", "DistantLight", "Camera",
    "FireExtinguisher", "PillarPartA_9M",
)

_MAX_OBSTACLE_SIZE = 5.0

_COLOUR_MAP = [
    ("CardBox",      "#c49a6c"),
    ("Palette",      "#a07840"),
    ("WetFloorSign", "#e8d44d"),
    ("TrafficCone",  "#ff6600"),
    ("Pillar",       "#999999"),
    ("RackFrame",    "#555555"),
    ("Rackshield",   "#555555"),
    ("RackLong",     "#7a7a7a"),
    ("Pushcart",     "#4477aa"),
    ("FuseBox",      "#888888"),
    ("FireExt",      "#cc3333"),
    ("Barel",        "#5588bb"),
    ("Monitor",      "#336699"),
    ("SM_PC",        "#336699"),
    ("Boxes",        "#c49a6c"),
    ("KLT_Bins",     "#667788"),
]


def _colour_for_prim(name: str) -> str:
    for substr, colour in _COLOUR_MAP:
        if substr in name:
            return colour
    return "#aaaaaa"


def load_zones_from_scene_prims(path: Path) -> list[dict]:
    # load obstacle zones from scene_prims.json; same logic as batched_sim
    with open(path) as f:
        prims = json.load(f)

    zones = list()
    seen = set()
    for p in prims:
        ppath = p["path"]
        if not (ppath.startswith("/slot_0/") or not ppath.startswith("/slot_")):
            continue
        ext = p.get("extent")
        if ext is None:
            continue
        depth = ppath.count("/")
        if depth < 2 or depth > 5:
            continue
        name = ppath.rsplit("/", 1)[-1]
        if any(skip in name for skip in _SKIP_NAMES):
            continue
        if ext["min"][2] > 0.5:
            continue
        sx, sy = ext["size"][0], ext["size"][1]
        if sx < 0.05 and sy < 0.05:
            continue
        if sx > _MAX_OBSTACLE_SIZE or sy > _MAX_OBSTACLE_SIZE:
            continue
        cx = (ext["min"][0] + ext["max"][0]) / 2.0
        cy = (ext["min"][1] + ext["max"][1]) / 2.0
        key = (round(cx, 2), round(cy, 2), round(sx, 2), round(sy, 2))
        if key in seen:
            continue
        seen.add(key)
        zones.append({
            "x": cx, "y": cy, "size_x": sx, "size_y": sy,
            "color": _colour_for_prim(ppath),
            "name": name,
        })
    return zones


def collides(x: float, y: float, zones: list[dict], clearance: float) -> bool:
    for z in zones:
        half_w = z["size_x"] / 2.0 + clearance
        half_h = z["size_y"] / 2.0 + clearance
        if abs(x - z["x"]) < half_w and abs(y - z["y"]) < half_h:
            return True
    return False


def _draw_panel(ax: plt.Axes, zones: list[dict], clearance: float,
                title: str, samples: int, seed: int = 123) -> float:
    # draw one spawn-map panel on the given axes
    w = WAREHOUSE_WALLS

    # warehouse walls
    wall_rect = mpatches.Rectangle(
        (w["x_min"], w["y_min"]),
        w["x_max"] - w["x_min"], w["y_max"] - w["y_min"],
        linewidth=2, edgecolor="#555555", facecolor="#f0f0f0",
        alpha=0.2, zorder=0,
    )
    ax.add_patch(wall_rect)

    # spawn bounds
    spawn_rect = mpatches.Rectangle(
        (SPAWN_X_MIN, SPAWN_Y_MIN),
        SPAWN_X_MAX - SPAWN_X_MIN, SPAWN_Y_MAX - SPAWN_Y_MIN,
        linewidth=2, edgecolor="blue", facecolor="none",
        linestyle="--", zorder=1, label="Spawn bounds",
    )
    ax.add_patch(spawn_rect)

    # obstacle zones
    for z in zones:
        rect = mpatches.Rectangle(
            (z["x"] - z["size_x"] / 2, z["y"] - z["size_y"] / 2),
            z["size_x"], z["size_y"],
            facecolor=z["color"], edgecolor="black",
            linewidth=0.8, alpha=0.7, zorder=2,
        )
        ax.add_patch(rect)

        buf_rect = mpatches.Rectangle(
            (z["x"] - z["size_x"] / 2 - clearance,
             z["y"] - z["size_y"] / 2 - clearance),
            z["size_x"] + 2 * clearance,
            z["size_y"] + 2 * clearance,
            facecolor="none", edgecolor="orange",
            linewidth=0.5, linestyle=":", alpha=0.5, zorder=2,
        )
        ax.add_patch(buf_rect)

    # sample random points
    rng = random.Random(seed)
    legal_x, legal_y = list(), list()
    blocked_x, blocked_y = list(), list()
    for _ in range(samples):
        x = rng.uniform(SPAWN_X_MIN, SPAWN_X_MAX)
        y = rng.uniform(SPAWN_Y_MIN, SPAWN_Y_MAX)
        if collides(x, y, zones, clearance):
            blocked_x.append(x)
            blocked_y.append(y)
        else:
            legal_x.append(x)
            legal_y.append(y)

    pct = 100.0 * len(legal_x) / samples if samples else 0

    ax.scatter(blocked_x, blocked_y, c="red", s=1, alpha=0.3,
               zorder=3, label=f"Blocked ({len(blocked_x)})")
    ax.scatter(legal_x, legal_y, c="green", s=1, alpha=0.3,
               zorder=3, label=f"Legal ({len(legal_x)})")

    margin = 1.5
    ax.set_xlim(w["x_min"] - margin, w["x_max"] + margin)
    ax.set_ylim(w["y_min"] - margin, w["y_max"] + margin)
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_title(f"{title}\n{pct:.1f}% legal (clearance={clearance}m)")
    ax.set_aspect("equal")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(True, alpha=0.3)

    return pct


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize legal spawn positions")
    parser.add_argument("--scene-prims", type=Path, default=Path("scene_prims.json"),
                        help="Path to scene_prims.json")
    parser.add_argument("--samples", type=int, default=10000)
    parser.add_argument("--clearance", type=float, default=ROBOT_CLEARANCE)
    parser.add_argument("--target-x", type=float, default=-8.64,
                        help="Target X (fire extinguisher)")
    parser.add_argument("--target-y", type=float, default=-3.47,
                        help="Target Y (fire extinguisher)")
    parser.add_argument("--min-spawn-dist", type=float, default=5.0)
    parser.add_argument("-o", "--output", type=Path, default=Path("spawn_map.png"))
    args = parser.parse_args()

    # load obstacle zones
    if args.scene_prims.exists():
        obstacle_zones = load_zones_from_scene_prims(args.scene_prims)
        print(f"Loaded {len(obstacle_zones)} obstacle zones from {args.scene_prims}")
    else:
        obstacle_zones = list()
        print(f"Warning: {args.scene_prims} not found")

    # build the two zone lists
    zones_no_target = list(obstacle_zones)
    zones_with_target = list(obstacle_zones)
    zones_with_target.append({
        "x": args.target_x, "y": args.target_y,
        "size_x": args.min_spawn_dist * 2,
        "size_y": args.min_spawn_dist * 2,
        "color": "#ff000030", "name": "target_exclusion",
    })

    # create side-by-side figure
    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(24, 11))

    _draw_panel(ax_left, zones_no_target, args.clearance,
                "Obstacles Only", args.samples)
    _draw_panel(ax_right, zones_with_target, args.clearance,
                f"Obstacles + Target Exclusion ({args.min_spawn_dist}m)",
                args.samples)

    fig.suptitle("Legal Spawn Positions — Warehouse Map", fontsize=16, y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(args.output, dpi=150, bbox_inches="tight")
    print(f"Saved -> {args.output}")
    plt.show()


if __name__ == "__main__":
    main()
