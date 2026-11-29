# -*- coding: ascii -*-
"""R13: Policy-probing mode.

For a list or grid of task coordinates and a specified agent context
(M, H, R, t), places the robot and target, renders observations, runs
the Monitors and Controller (or uses R3 readout), and stores everything.
No actions are executed -- this is a purely observational tool.

Batched through R11a.  Supports synthetic contexts (e.g. a specific
registry, action history, or previous reasoning).
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
import math
import os
import random
import time
from typing import Any, Callable

from study.batch_runner import (
    BatchCall,
    JobQueue,
    report_throughput,
    run_batch,
    run_batch_readout,
)
from step_log import StepLogger, StepRecord

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class ProbePoint:
    """One point in the probing grid."""

    point_id: str
    """Deterministic identifier (used as JobQueue key)."""

    robot_pose: dict[str, Any]
    """Robot position and orientation."""

    target_pose: dict[str, Any] | None = None
    """Target position (None = use scene default)."""

    registry: dict[str, Any] | None = None
    """Registry M_t to inject (None = empty)."""

    action_history: list[dict[str, Any]] | None = None
    """Action history H_t (None = default reset entry)."""

    previous_reasoning: str | None = None
    """Previous reasoning R_{t-1} (None = default)."""

    step: int = 0
    """Step index t."""


# ---------------------------------------------------------------------------
# Grid generation
# ---------------------------------------------------------------------------

def _pose_from_polar(
    range_m: float,
    bearing_deg: float,
    target_pos: dict[str, float],
    z: float = 0.0,
) -> dict[str, Any]:
    """Build a robot pose at (range, bearing) from a target position.

    The robot faces toward the target.
    """
    bearing_rad = math.radians(bearing_deg)
    # robot position relative to target
    rx = target_pos["x"] - range_m * math.cos(bearing_rad)
    ry = target_pos["y"] - range_m * math.sin(bearing_rad)
    # robot faces toward the target
    yaw = bearing_rad
    return {
        "position": {"x": rx, "y": ry, "z": z},
        "orientation_quat": {
            "w": math.cos(yaw / 2),
            "x": 0.0,
            "y": 0.0,
            "z": math.sin(yaw / 2),
        },
    }


def make_probe_grid(config: dict[str, Any]) -> list[ProbePoint]:
    """Generate probe points from config.

    Supports three modes:

    - ``"sample"``: use the task's initial-condition sampler with
      deterministic seeds.
    - ``"grid"``: for visual_approach tasks, build a grid over
      (range, bearing) coordinates.
    - ``"explicit"``: use a list of poses provided in the config.
    """
    probe_cfg = config.get("probe", {}) or {}
    mode = probe_cfg.get("mode", "sample")
    n_points = int(probe_cfg.get("n_points", 20))
    seed = int(probe_cfg.get("seed", 42))
    context = probe_cfg.get("context", {}) or {}

    points: list[ProbePoint] = []

    if mode == "sample":
        from tasks import make_task
        task = make_task(config)
        if task is None:
            raise ValueError(
                "probe mode='sample' requires a task to be configured"
            )
        rng = random.Random(seed)
        for i in range(n_points):
            ic = task.sample_initial_conditions(rng)
            pid = _make_point_id(config, i)
            points.append(ProbePoint(
                point_id=pid,
                robot_pose=ic["robot_pose"],
                target_pose=ic.get("target_pose"),
                registry=context.get("registry"),
                action_history=context.get("action_history"),
                previous_reasoning=context.get("previous_reasoning"),
                step=int(context.get("step", 0)),
            ))

    elif mode == "grid":
        grid_cfg = probe_cfg.get("grid", {}) or {}
        range_min = float(grid_cfg.get("range_min", 1.0))
        range_max = float(grid_cfg.get("range_max", 5.0))
        range_steps = int(grid_cfg.get("range_steps", 5))
        bearing_min = float(grid_cfg.get("bearing_min", -180.0))
        bearing_max = float(grid_cfg.get("bearing_max", 180.0))
        bearing_steps = int(grid_cfg.get("bearing_steps", 8))
        target_pos = grid_cfg.get(
            "target_position", {"x": 0.0, "y": 0.0, "z": 0.0}
        )
        z = float(grid_cfg.get("robot_z", 0.0))

        ranges = [
            range_min + i * (range_max - range_min) / max(range_steps - 1, 1)
            for i in range(range_steps)
        ]
        bearings = [
            bearing_min
            + i * (bearing_max - bearing_min) / max(bearing_steps - 1, 1)
            for i in range(bearing_steps)
        ]

        idx = 0
        for rho in ranges:
            for beta in bearings:
                pid = _make_point_id(config, idx)
                robot_pose = _pose_from_polar(rho, beta, target_pos, z)
                target_pose = {
                    "position": dict(target_pos),
                    "orientation_quat": {
                        "w": 1.0, "x": 0.0, "y": 0.0, "z": 0.0,
                    },
                }
                points.append(ProbePoint(
                    point_id=pid,
                    robot_pose=robot_pose,
                    target_pose=target_pose,
                    registry=context.get("registry"),
                    action_history=context.get("action_history"),
                    previous_reasoning=context.get("previous_reasoning"),
                    step=int(context.get("step", 0)),
                ))
                idx += 1

    elif mode == "explicit":
        explicit_points = probe_cfg.get("points", [])
        for i, pt in enumerate(explicit_points):
            pid = _make_point_id(config, i)
            points.append(ProbePoint(
                point_id=pid,
                robot_pose=pt["robot_pose"],
                target_pose=pt.get("target_pose"),
                registry=pt.get("registry") or context.get("registry"),
                action_history=(
                    pt.get("action_history")
                    or context.get("action_history")
                ),
                previous_reasoning=(
                    pt.get("previous_reasoning")
                    or context.get("previous_reasoning")
                ),
                step=int(pt.get("step", context.get("step", 0))),
            ))

    else:
        raise ValueError(f"Unknown probe mode: {mode!r}")

    return points


def _make_point_id(config: dict[str, Any], index: int) -> str:
    """Deterministic point ID from config hash and index."""
    probe_cfg = config.get("probe", {}) or {}
    key = json.dumps(probe_cfg, sort_keys=True, default=str)
    h = hashlib.sha256(key.encode("utf-8")).hexdigest()[:12]
    return f"probe_{h}_{index:04d}"


# ---------------------------------------------------------------------------
# Probe runner
# ---------------------------------------------------------------------------

def run_probe(
    config: dict[str, Any],
    mindstorm: Any,
    interface: Any | None = None,
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> dict[str, Any]:
    """Run the policy probe (R13).

    Parameters
    ----------
    config
        Full experiment config dict.
    mindstorm
        A ``Mindstorm`` instance (provides the model pipeline).
    interface
        Simulation interface with ``reset_state()`` and image capture.
        ``None`` for headless / test runs (images must be pre-set).
    progress_callback
        Optional ``(index, total, point_id)`` callback after each point.

    Returns
    -------
    dict with ``points_completed``, ``throughput``, and ``log_dir``.
    """
    probe_cfg = config.get("probe", {}) or {}
    n_controller_calls = int(probe_cfg.get("n_controller_calls", 1))
    use_r3 = probe_cfg.get("use_r3_readout", False)

    points = make_probe_grid(config)
    logger.info("R13: %d probe points generated", len(points))

    # job queue for crash recovery
    log_dir = probe_cfg.get("log_dir") or os.path.join(
        "logs", f"probe_{int(time.time())}"
    )
    os.makedirs(log_dir, exist_ok=True)
    queue = JobQueue(log_dir)
    step_logger = StepLogger(log_dir, "probe")

    # save the probe config for reproducibility
    with open(os.path.join(log_dir, "probe_config.json"), "w") as f:
        json.dump(probe_cfg, f, indent=2, default=str)

    all_batch_results = []
    points_completed = 0

    for i, point in enumerate(points):
        if queue.is_completed(point.point_id):
            logger.info(
                "R13: skipping completed point %s (%d/%d)",
                point.point_id, i + 1, len(points),
            )
            points_completed += 1
            continue

        logger.info(
            "R13: probing point %s (%d/%d)",
            point.point_id, i + 1, len(points),
        )

        # 1. Reset simulation state
        if interface is not None:
            reset_fn = getattr(interface, "reset_state", None)
            if reset_fn is not None:
                reset_fn(
                    robot_pose=point.robot_pose,
                    target_pose=point.target_pose,
                )

        # 2. Reset agent state
        mindstorm.reset_state(
            registry_dict=point.registry,
            action_history=point.action_history,
            previous_reasoning=point.previous_reasoning,
            step=point.step,
        )

        # 3. Capture images
        if interface is not None:
            update_fn = getattr(interface, "get_images", None)
            if update_fn is not None:
                images = update_fn()
                mindstorm.set_simulation_images(images)

        # 4. Run the full pipeline (monitors + controller)
        t0 = time.monotonic()
        response = mindstorm()
        elapsed = time.monotonic() - t0
        li = mindstorm.last_interaction

        # 5. Additional controller calls if n_controller_calls > 1
        extra_results = []
        if n_controller_calls > 1 and not use_r3:
            # Build BatchCalls for the remaining N_c - 1 calls using
            # the same payload (system prompt + monitor responses are
            # already in the pipeline history)
            payload = list(mindstorm.pipeline.history[:-1])
            extra_calls = [
                BatchCall(
                    payload=payload,
                    role="controller",
                    max_tokens=8192,
                    prefill=True,
                    metadata={"point_id": point.point_id, "rep": r + 1},
                )
                for r in range(n_controller_calls - 1)
            ]
            extra_results = run_batch(mindstorm.pipeline, extra_calls)
            all_batch_results.extend(extra_results)

        # 6. R3 readout (if enabled via probe config or Mindstorm's own R3)
        r3_result = li.get("action_distribution")

        # 7. Log the probe result
        rec = StepRecord("probe", i)
        rec.set("type", "probe")
        rec.set("point_id", point.point_id)
        rec.set("probe_point", dataclasses.asdict(point))

        # ground truth from sim
        if interface is not None:
            get_gt = getattr(interface, "get_ground_truth", None)
            if get_gt is not None:
                gt = get_gt()
                rec.set_ground_truth(
                    robot_pose=gt.get("robot_pose"),
                    robot_velocity=gt.get("robot_velocity"),
                    target_pose=gt.get("target_pose"),
                    landmark_poses=gt.get("landmark_poses"),
                )

        rec.set_agent_inputs(
            visual_query=li.get("monitor_prompt"),
            monitor_descriptions=li.get("monitor_responses"),
            previous_reasoning=li.get("previous_reasoning"),
            rendered_history=mindstorm._render_react_history(),
            rendered_registry=li.get("environment_memory"),
            registry_version=li.get("registry_version"),
        )
        rec.set_agent_outputs(
            raw_responses={"controller": li.get("full_response")},
            think_content=li.get("thinking_content"),
            parsed_action=li.get("command"),
            action_distribution=r3_result,
            parse_status=li.get("parse_status"),
        )
        if li.get("action_distribution_detail"):
            rec.set(
                "action_distribution_detail",
                li["action_distribution_detail"],
            )

        # extra controller calls
        if extra_results:
            rec.set("extra_controller_responses", [
                {"response": r.response, "latency_s": r.latency_s}
                for r in extra_results
            ])

        rec.set("probe_latency_s", elapsed)
        step_logger.write_step(rec)

        # mark completed in job queue
        queue.mark_completed(point.point_id, {
            "action": li.get("command"),
            "latency_s": elapsed,
        })
        points_completed += 1

        if progress_callback is not None:
            progress_callback(i, len(points), point.point_id)

    # throughput summary
    throughput = {
        "points_total": len(points),
        "points_completed": points_completed,
        "points_skipped": len(points) - points_completed,
    }
    if all_batch_results:
        throughput["batch_stats"] = report_throughput(all_batch_results)

    # write summary
    summary = {
        "type": "probe_summary",
        "throughput": throughput,
        "log_dir": log_dir,
        "timestamp": time.time(),
    }
    step_logger.write_raw(summary)
    logger.info("R13: probe complete -- %s", throughput)

    return {
        "points_completed": points_completed,
        "throughput": throughput,
        "log_dir": log_dir,
    }
