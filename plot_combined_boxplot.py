#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Box plot of steps per episode across all experiments.

The Alhakami et al. modified robotic limb group compares the agent against
random input (February 2026 runs). Their CSV run logs were removed from the
working tree, so they are read from git history at ``LIMB_CSV_COMMIT`` unless
a copy exists at the given path.
The other groups compare the agent with vs. without landmark memory and read
the per-run step count from ``logs/<timestamp><suffix>/step_counts.npy``.
Output goes to ``results/combined_steps_boxplot.{png,pdf}``, with the
per-variant summary statistics in ``results/combined_steps_stats.csv``.

Runs that hit the instruction budget without reaching the target still count
with their full step count (e.g. 50 for the simulation), so a box near the
budget means the robot mostly failed to finish.
"""

import csv
import glob
import io
import os
import subprocess

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

MEMORY_COLOR = "#4C72B0"
NO_MEMORY_COLOR = "#DD8452"
RANDOM_COLOR = "#999999"

# last commit that still contained the limb run log CSVs
LIMB_CSV_COMMIT = "01b3e60"

# (experiment label, [(legend key, data source), ...]); order within a group
# is left-to-right on the plot. A source ending in ".csv" is a run log CSV
# with a "steps" column, anything else is a glob for run log directories.
GROUPS = [
    (
        "Alhakami\net al. Limb",
        [
            ("random", "results/V2_random/random_run_log.csv"),
            ("memory", "results/V2_localisation/mindstorm_run_log.csv"),
        ],
    ),
    (
        "Clearpath Dingo\nReal Life",
        [
            ("no_memory", "logs/*_dingo_completed_no_memory"),
            ("memory", "logs/*_dingo_completed"),
        ],
    ),
    (
        "BlueROV2\nPool",
        [
            # the wildcard after "compl" also picks up the mis-typed
            # "ROV_complerted_no_memory" run without matching "_backup_" dirs
            ("no_memory", "logs/*_ROV_compl*_no_memory"),
            ("memory", "logs/*_ROV_completed"),
        ],
    ),
    (
        "Clearpath Dingo\nSimulation",
        [
            ("no_memory", "logs/*_sim_finished_no_memory"),
            ("memory", "logs/*_sim_finished"),
        ],
    ),
]

COLORS = {
    "memory": MEMORY_COLOR,
    "no_memory": NO_MEMORY_COLOR,
    "random": RANDOM_COLOR,
}
LABELS = {
    "memory": "Agent (with memory)",
    "no_memory": "Agent (no memory)",
    "random": "Random input",
}


def load_csv_steps(path: str, exclude_completed_no_tag: bool) -> list[int]:
    """Loads steps per episode from a run log CSV.

    With ``exclude_completed_no_tag`` set, rows whose outcome is "completed"
    but where the april tag was never seen are dropped. This is used for the
    random-input runs, where such a row means the run was stopped without
    the target actually being reached, so its step count is not comparable.
    """
    if os.path.exists(path):
        text = open(path).read()
    else:
        text = subprocess.check_output(
            ["git", "show", f"{LIMB_CSV_COMMIT}:{path}"], text=True
        )
    steps = []
    with io.StringIO(text) as f:
        for row in csv.DictReader(f):
            if (
                exclude_completed_no_tag
                and row["outcome"] == "completed"
                and row["april_tag_seen"] == "False"
            ):
                continue
            steps.append(int(row["steps"]))
    if not steps:
        print(f"warning: no usable rows in {path}")
    return steps


def load_steps(pattern: str, key: str) -> list[int]:
    """Loads one step count per run for the data source ``pattern``."""
    if pattern.endswith(".csv"):
        return load_csv_steps(pattern, exclude_completed_no_tag=(key == "random"))
    steps = []
    for run_dir in sorted(glob.glob(pattern)):
        path = os.path.join(run_dir, "step_counts.npy")
        if not os.path.exists(path):
            print(f"warning: no step_counts.npy in {run_dir}, skipping")
            continue
        steps.append(int(np.load(path)[0]))
    if not steps:
        print(f"warning: no runs matched {pattern}")
    return steps


def main() -> None:
    all_data: list[list[int]] = []
    all_positions: list[int] = []
    all_colors: list[str] = []
    group_midpoints: list[float] = []
    group_labels: list[str] = []
    stats_rows: list[dict] = []

    gap = 1  # extra positions skipped between experiment groups
    pos = 1
    for grp_label, entries in GROUPS:
        grp_positions = list(range(pos, pos + len(entries)))
        for key, pattern in entries:
            data = load_steps(pattern, key)
            print(
                f"{grp_label.replace(chr(10), ' ')} / {LABELS[key]}: "
                f"n={len(data)} median={np.median(data) if data else float('nan'):.1f} "
                f"steps={data}"
            )
            all_data.append(data)
            all_positions.append(pos)
            all_colors.append(COLORS[key])
            stats_rows.append(
                {
                    "experiment": grp_label.replace("\n", " "),
                    "variant": LABELS[key],
                    "n": len(data),
                    "mean": round(float(np.mean(data)), 2) if data else "",
                    "std": (
                        round(float(np.std(data, ddof=1)), 2) if len(data) > 1 else ""
                    ),
                    "median": float(np.median(data)) if data else "",
                    "min": min(data) if data else "",
                    "max": max(data) if data else "",
                }
            )
            pos += 1
        group_midpoints.append(float(np.mean(grp_positions)))
        group_labels.append(grp_label)
        pos += gap

    fig, ax = plt.subplots(figsize=(10, 4))

    bp = ax.boxplot(
        all_data,
        positions=all_positions,
        patch_artist=True,
        widths=0.55,
        medianprops=dict(color="black", linewidth=2),
        whiskerprops=dict(color="#555555", linewidth=1.2),
        capprops=dict(color="#555555", linewidth=1.2),
        flierprops=dict(
            marker="o",
            markerfacecolor="#888888",
            markeredgecolor="#888888",
            markersize=4,
            alpha=0.6,
            linestyle="none",
        ),
        boxprops=dict(linewidth=1.2),
    )
    for patch, color in zip(bp["boxes"], all_colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.8)

    ax.grid(True, alpha=0.3, axis="y", zorder=0)
    ax.set_axisbelow(True)

    # hide default x-ticks; add group labels manually below the plot
    ax.set_xticks([])
    ax.set_xlim(min(all_positions) - 1, max(all_positions) + 1)

    y_min, y_max = ax.get_ylim()
    label_offset = 0.07 * (y_max - y_min)
    for mid, label in zip(group_midpoints, group_labels):
        ax.text(
            mid,
            y_min - label_offset,
            label,
            ha="center",
            va="top",
            fontsize=9,
            fontweight="bold",
            multialignment="center",
        )

    # sample size under each box
    for x, data in zip(all_positions, all_data):
        ax.text(
            x,
            y_min - 0.015 * (y_max - y_min),
            f"n={len(data)}",
            ha="center",
            va="top",
            fontsize=7,
            color="#555555",
        )

    # light vertical separators between experiment groups
    for i in range(len(GROUPS) - 1):
        sep_x = group_midpoints[i] + (group_midpoints[i + 1] - group_midpoints[i]) / 2
        ax.axvline(sep_x, color="#cccccc", linewidth=1, linestyle="--", zorder=0)

    ax.set_ylabel("Steps per Episode", fontsize=10)
    ax.set_title(
        "Steps per Episode — All Experiments",
        fontsize=11,
        fontweight="bold",
        pad=6,
    )

    handles = [
        mpatches.Patch(facecolor=COLORS[k], alpha=0.8, label=LABELS[k])
        for k in ("memory", "no_memory", "random")
    ]
    ax.legend(handles=handles, fontsize=9, loc="upper right")

    plt.subplots_adjust(bottom=0.2)
    os.makedirs("results", exist_ok=True)

    # summary statistics per variant; std is the sample standard deviation
    stats_path = "results/combined_steps_stats.csv"
    with open(stats_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(stats_rows[0].keys()))
        writer.writeheader()
        writer.writerows(stats_rows)
    print(f"saved to {stats_path}")

    for ext in ("png", "pdf"):
        out = f"results/combined_steps_boxplot.{ext}"
        plt.savefig(out, bbox_inches="tight", dpi=200)
        print(f"saved to {out}")


if __name__ == "__main__":
    main()
